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
import com.edgemesh.llm.model.NodeConnectionState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

/**
 * Resilient Supporting Device Foreground Service (system_design.md §2B.1):
 * Keeps Worker TLS 1.3 sockets, auto-reconnection supervisor, and native mmap shard execution
 * alive across screen-off, app backgrounding, and Recents swipe-away (onTaskRemoved).
 */
class WorkerForegroundService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var observeJob: Job? = null
    private val notificationThrottle = NotificationUpdateThrottle(minIntervalMs = 30_000L)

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
            app.workerEngine.disconnect(clearSavedSession = true)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        ensureLocksHeld()
        val initialNotification = buildNotification("EdgeMesh Worker Active", "Maintaining encrypted TLS 1.3 cluster link")
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIFICATION_ID, initialNotification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
            } else {
                startForeground(NOTIFICATION_ID, initialNotification)
            }
            isRunning = true
        } catch (e: Exception) {
            Log.e(TAG, "Worker startForeground failed; stopping service safely: ${e.message}", e)
            isRunning = false
            stopSelf()
            return START_NOT_STICKY
        }

        notificationThrottle.reset()
        BackgroundResilienceManager.scheduleKeepAliveWatchdog(this)

        // Ensure saved Worker session is restored if service restarted after process death
        app.workerEngine.restoreSavedSessionIfNeeded()

        observeJob?.cancel()
        observeJob = scope.launch {
            app.workerEngine.state.collectLatest { st ->
                val persistedRole = app.sessionStore.read().activeRole
                if (persistedRole != DeviceRole.WORKER &&
                    !st.isSessionActive &&
                    !st.isAutoReconnecting &&
                    st.connectionState == NodeConnectionState.DISCONNECTED
                ) {
                    isRunning = false
                    BackgroundResilienceManager.cancelKeepAliveWatchdog(this@WorkerForegroundService)
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    return@collectLatest
                }
                val stateKey = when {
                    st.isAutoReconnecting -> "reconnecting:${st.isStandbyReconnecting}"
                    st.assignment != null -> "assigned:${st.connectionState.name}:${st.assignment.layerLabel}"
                    else -> "state:${st.connectionState.name}:${st.isSessionActive}"
                }
                if (!notificationThrottle.shouldNotify(stateKey)) return@collectLatest

                val title = when {
                    st.isAutoReconnecting -> "EdgeMesh Worker • Reconnecting (${st.reconnectAttempt}/${st.maxReconnectAttempts})"
                    st.assignment != null -> "EdgeMesh Worker • ${st.assignment.layerLabel} Online"
                    else -> "EdgeMesh Worker Active"
                }
                val detail = buildString {
                    append(st.statusMessage)
                    st.telemetry?.let { t ->
                        append(" • ${t.batteryPercent}% • ${"%.1f".format(t.batteryTempCelsius)}°C")
                    }
                }
                val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                nm.notify(NOTIFICATION_ID, buildNotification(title, detail))
            }
        }
        return START_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        val app = application as EdgeMeshApplication
        if (app.sessionStore.read().activeRole == DeviceRole.WORKER) {
            BackgroundResilienceManager.scheduleIdleSafeRevivalAlarm(applicationContext, DeviceRole.WORKER)
        }
        super.onTaskRemoved(rootIntent)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Worker FGS onTimeout(startId=$startId, fgsType=$fgsType) — releasing & scheduling revival")
        val app = application as? EdgeMeshApplication
        if (app?.sessionStore?.read()?.activeRole == DeviceRole.WORKER) {
            BackgroundResilienceManager.scheduleIdleSafeRevivalAlarm(applicationContext, DeviceRole.WORKER, delayMs = 2_000L)
        }
        stopSelf(startId)
    }

    private fun ensureLocksHeld() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val wl = wakeLock ?: pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "EdgeMeshLLM::WorkerWakeLock").apply {
            setReferenceCounted(false)
        }.also { wakeLock = it }
        if (!wl.isHeld) {
            runCatching { wl.acquire() }.onFailure { Log.w(TAG, "Failed to acquire Worker WakeLock: ${it.message}") }
        }

        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        val wifiLockMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            WifiManager.WIFI_MODE_FULL_LOW_LATENCY
        } else {
            @Suppress("DEPRECATION")
            WifiManager.WIFI_MODE_FULL_HIGH_PERF
        }
        val wifi = wifiLock ?: wm?.createWifiLock(wifiLockMode, "EdgeMeshLLM::LowLatencyWifi")?.apply {
            setReferenceCounted(false)
        }?.also { wifiLock = it }
        if (wifi != null && !wifi.isHeld) {
            runCatching { wifi.acquire() }.onFailure { Log.w(TAG, "Failed to acquire Worker WifiLock: ${it.message}") }
        }
    }

    private fun releaseLocks() {
        runCatching { if (wakeLock?.isHeld == true) wakeLock?.release() }
        runCatching { if (wifiLock?.isHeld == true) wifiLock?.release() }
        wakeLock = null
        wifiLock = null
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.worker_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.worker_channel_desc)
        }
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(title: String, content: String): Notification {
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
            1,
            Intent(this, WorkerForegroundService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setContentTitle(title)
            .setContentText(content)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setSilent(true)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Leave Cluster", stopIntent)
            .build()
    }

    override fun onDestroy() {
        isRunning = false
        observeJob?.cancel()
        scope.cancel()
        releaseLocks()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val TAG = "EdgeMeshWorkerFGS"
        private const val CHANNEL_ID = "edgemesh_worker_channel"
        private const val NOTIFICATION_ID = 2001
        const val ACTION_STOP = "com.edgemesh.llm.action.STOP_WORKER"

        @Volatile
        var isRunning: Boolean = false
            private set

        fun start(context: Context, fromForegroundUi: Boolean = true): Boolean {
            return BackgroundResilienceManager.tryStartClusterService(
                context = context,
                role = DeviceRole.WORKER,
                fromForegroundUi = fromForegroundUi
            )
        }

        fun stop(context: Context) {
            BackgroundResilienceManager.cancelKeepAliveWatchdog(context)
            runCatching { context.stopService(Intent(context, WorkerForegroundService::class.java)) }
        }
    }
}
