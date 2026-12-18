package com.edgemesh.llm.service

import android.app.AlarmManager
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
import android.os.SystemClock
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

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "EdgeMeshLLM::PrimaryWakeLock").apply {
            setReferenceCounted(false)
            acquire()
        }
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        val wifiLockMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            WifiManager.WIFI_MODE_FULL_LOW_LATENCY
        } else {
            @Suppress("DEPRECATION")
            WifiManager.WIFI_MODE_FULL_HIGH_PERF
        }
        wifiLock = wm?.createWifiLock(wifiLockMode, "EdgeMeshLLM::PrimaryWifiLock")?.apply {
            setReferenceCounted(false)
            acquire()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val app = application as EdgeMeshApplication
        if (intent?.action == ACTION_STOP) {
            app.primaryCoordinator.shutdownCluster(clearSavedSession = true)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val notif = buildNotification("EdgeMesh Cluster Orchestrator", "Private offline TLS 1.3 AI cluster active")
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
            } else {
                startForeground(NOTIFICATION_ID, notif)
            }
        }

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
                    val pct = (activeDl.progressFraction * 100).toInt()
                    val title = "Downloading ${activeDl.modelName} ($pct%)"
                    val speed = com.edgemesh.llm.cluster.ModelDownloadManager.formatSpeed(activeDl.speedBytesPerSec)
                    val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                    nm.notify(NOTIFICATION_ID, buildNotification(title, "$speed • Resumable HTTPS transfer"))
                } else if (st.clusterId.isNotBlank()) {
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
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        val canStartFgsFromBg = Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
            (pm?.isIgnoringBatteryOptimizations(packageName) == true)
        if (app.sessionStore.read().activeRole == DeviceRole.PRIMARY && canStartFgsFromBg) {
            val restartIntent = Intent(applicationContext, PrimaryClusterService::class.java)
            val pending = PendingIntent.getForegroundService(
                applicationContext,
                3002,
                restartIntent,
                PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE
            )
            val am = getSystemService(Context.ALARM_SERVICE) as AlarmManager
            am.set(AlarmManager.ELAPSED_REALTIME_WAKEUP, SystemClock.elapsedRealtime() + 800L, pending)
        }
        super.onTaskRemoved(rootIntent)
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
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setContentTitle(title)
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .build()
    }

    override fun onDestroy() {
        observeJob?.cancel()
        scope.cancel()
        runCatching { if (wakeLock?.isHeld == true) wakeLock?.release() }
        runCatching { if (wifiLock?.isHeld == true) wifiLock?.release() }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val CHANNEL_ID = "edgemesh_primary_channel"
        private const val NOTIFICATION_ID = 2002
        const val ACTION_STOP = "com.edgemesh.llm.action.STOP_PRIMARY"

        fun start(context: Context) {
            context.startForegroundService(Intent(context, PrimaryClusterService::class.java))
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, PrimaryClusterService::class.java)) }
        }
    }
}
