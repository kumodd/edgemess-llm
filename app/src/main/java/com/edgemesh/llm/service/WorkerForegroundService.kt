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

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        acquireLocks()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val app = application as EdgeMeshApplication
        if (intent?.action == ACTION_STOP) {
            app.workerEngine.disconnect(clearSavedSession = true)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val initialNotification = buildNotification("EdgeMesh Worker Active", "Maintaining encrypted TLS 1.3 cluster link")
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIFICATION_ID, initialNotification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
            } else {
                startForeground(NOTIFICATION_ID, initialNotification)
            }
        }

        // Ensure saved Worker session is restored if service restarted after process death
        app.workerEngine.restoreSavedSessionIfNeeded()

        observeJob?.cancel()
        observeJob = scope.launch {
            app.workerEngine.state.collectLatest { st ->
                if (!st.isSessionActive && !st.isAutoReconnecting && st.connectionState == NodeConnectionState.DISCONNECTED) {
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    return@collectLatest
                }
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
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        val canStartFgsFromBg = Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
            (pm?.isIgnoringBatteryOptimizations(packageName) == true)
        if (app.sessionStore.read().activeRole == DeviceRole.WORKER && canStartFgsFromBg) {
            // Ensure service revives immediately on OEM skins that aggressively kill tasks swiped from Recents
            val restartIntent = Intent(applicationContext, WorkerForegroundService::class.java)
            val pending = PendingIntent.getForegroundService(
                applicationContext,
                3001,
                restartIntent,
                PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE
            )
            val am = getSystemService(Context.ALARM_SERVICE) as AlarmManager
            am.set(AlarmManager.ELAPSED_REALTIME_WAKEUP, SystemClock.elapsedRealtime() + 800L, pending)
        }
        super.onTaskRemoved(rootIntent)
    }

    private fun acquireLocks() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "EdgeMeshLLM::WorkerWakeLock").apply {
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
        wifiLock = wm?.createWifiLock(wifiLockMode, "EdgeMeshLLM::LowLatencyWifi")?.apply {
            setReferenceCounted(false)
            acquire()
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
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Leave Cluster", stopIntent)
            .build()
    }

    override fun onDestroy() {
        observeJob?.cancel()
        scope.cancel()
        releaseLocks()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val CHANNEL_ID = "edgemesh_worker_channel"
        private const val NOTIFICATION_ID = 2001
        const val ACTION_STOP = "com.edgemesh.llm.action.STOP_WORKER"

        fun start(context: Context) {
            val intent = Intent(context, WorkerForegroundService::class.java)
            context.startForegroundService(intent)
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, WorkerForegroundService::class.java)) }
        }
    }
}
