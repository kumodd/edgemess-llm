package com.edgemesh.llm.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import com.edgemesh.llm.EdgeMeshApplication
import com.edgemesh.llm.MainActivity
import com.edgemesh.llm.R
import com.edgemesh.llm.model.DeviceRole
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

/**
 * Resilient Primary Device Orchestrator Foreground Service:
 * Keeps TLS 1.3 Control/Tensor sockets, NSD advertisement, heartbeats, and llama.cpp context
 * active when the app is minimized, screen is off, or Activity is swiped away from Recents.
 */
class PrimaryClusterService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var observeJob: Job? = null
    private val statusThrottle = NotificationUpdateThrottle(minIntervalMs = 30_000L)
    private val downloadThrottle = NotificationUpdateThrottle(minIntervalMs = 2_000L)

    override fun onCreate() {
        super.onCreate()
        isRunning = true
        createNotificationChannel()
        ensureLocksHeld()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val app = application as EdgeMeshApplication
        if (intent?.action == ACTION_STOP) {
            isRunning = false
            BackgroundResilienceManager.cancelKeepAliveWatchdog(this)
            app.primaryCoordinator.shutdownCluster(clearSavedSession = true)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        ensureLocksHeld()
        val notif = buildNotification("EdgeMesh Cluster Orchestrator", "Private offline TLS 1.3 AI cluster active")
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
            } else {
                startForeground(NOTIFICATION_ID, notif)
            }
            isRunning = true
        } catch (e: Exception) {
            Log.e(TAG, "Primary startForeground failed; stopping service safely: ${e.message}", e)
            isRunning = false
            stopSelf()
            return START_NOT_STICKY
        }

        statusThrottle.reset()
        downloadThrottle.reset()
        BackgroundResilienceManager.scheduleKeepAliveWatchdog(this)

        // Restore persisted Primary cluster automatically if process restarted
        scope.launch(Dispatchers.IO) {
            app.primaryCoordinator.restoreSavedSessionIfNeeded()
        }

        observeJob?.cancel()
        observeJob = scope.launch {
            app.primaryCoordinator.state.collectLatest { st ->
                val activeDl = st.downloads.values.firstOrNull {
                    it.status == com.edgemesh.llm.model.DownloadStatus.DOWNLOADING ||
                        it.status == com.edgemesh.llm.model.DownloadStatus.VERIFYING
                }
                if (activeDl != null) {
                    val dlKey = "dl:${activeDl.modelName}:${activeDl.status.name}"
                    if (!downloadThrottle.shouldNotify(dlKey)) return@collectLatest
                    val pct = (activeDl.progressFraction * 100).toInt()
                    val title = "Downloading ${activeDl.modelName} ($pct%)"
                    val speed = com.edgemesh.llm.cluster.ModelDownloadManager.formatSpeed(activeDl.speedBytesPerSec)
                    val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                    nm.notify(NOTIFICATION_ID, buildNotification(title, "$speed • Resumable HTTPS transfer"))
                } else if (st.clusterId.isNotBlank()) {
                    val key = "cluster:${st.clusterId}:${st.health.activeNodeCount}:${st.stage.name}"
                    if (!statusThrottle.shouldNotify(key)) return@collectLatest
                    val title = "EdgeMesh Primary (${st.clusterId}) • ${st.health.activeNodeCount} Node(s) Online"
                    val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                    nm.notify(NOTIFICATION_ID, buildNotification(title, st.statusBanner))
                }
            }
        }
        return START_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        val app = application as EdgeMeshApplication
        if (app.sessionStore.read().activeRole == DeviceRole.PRIMARY) {
            BackgroundResilienceManager.scheduleIdleSafeRevivalAlarm(applicationContext, DeviceRole.PRIMARY)
        }
        super.onTaskRemoved(rootIntent)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Primary FGS onTimeout(startId=$startId, fgsType=$fgsType) — releasing & scheduling revival")
        val app = application as? EdgeMeshApplication
        if (app?.sessionStore?.read()?.activeRole == DeviceRole.PRIMARY) {
            BackgroundResilienceManager.scheduleIdleSafeRevivalAlarm(applicationContext, DeviceRole.PRIMARY, delayMs = 2_000L)
        }
        stopSelf(startId)
    }

    private fun ensureLocksHeld() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val wl = wakeLock ?: pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "EdgeMeshLLM::PrimaryWakeLock").apply {
            setReferenceCounted(false)
        }.also { wakeLock = it }
        if (!wl.isHeld) {
            runCatching { wl.acquire() }.onFailure { Log.w(TAG, "Failed to acquire Primary WakeLock: ${it.message}") }
        }
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        val wifiLockMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            WifiManager.WIFI_MODE_FULL_LOW_LATENCY
        } else {
            @Suppress("DEPRECATION")
            WifiManager.WIFI_MODE_FULL_HIGH_PERF
        }
        val wifi = wifiLock ?: wm?.createWifiLock(wifiLockMode, "EdgeMeshLLM::PrimaryWifiLock")?.apply {
            setReferenceCounted(false)
        }?.also { wifiLock = it }
        if (wifi != null && !wifi.isHeld) {
            runCatching { wifi.acquire() }.onFailure { Log.w(TAG, "Failed to acquire Primary WifiLock: ${it.message}") }
        }
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.primary_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.primary_channel_desc)
        }
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(title: String, text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, PrimaryClusterService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setContentTitle(title)
            .setContentText(text)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setSilent(true)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Stop Cluster", stopIntent)
            .build()
    }

    override fun onDestroy() {
        isRunning = false
        observeJob?.cancel()
        scope.cancel()
        runCatching { if (wakeLock?.isHeld == true) wakeLock?.release() }
        runCatching { if (wifiLock?.isHeld == true) wifiLock?.release() }
        wakeLock = null
        wifiLock = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val TAG = "EdgeMeshPrimaryFGS"
        private const val CHANNEL_ID = "edgemesh_primary_channel"
        private const val NOTIFICATION_ID = 2002
        const val ACTION_STOP = "com.edgemesh.llm.action.STOP_PRIMARY"

        @Volatile
        var isRunning: Boolean = false
            private set

        fun start(context: Context, fromForegroundUi: Boolean = true): Boolean {
            return BackgroundResilienceManager.tryStartClusterService(
                context = context,
                role = DeviceRole.PRIMARY,
                fromForegroundUi = fromForegroundUi
            )
        }

        fun stop(context: Context) {
            BackgroundResilienceManager.cancelKeepAliveWatchdog(context)
            runCatching { context.stopService(Intent(context, PrimaryClusterService::class.java)) }
        }
    }
}
