package com.edgemesh.llm.service

import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlarmManager
import android.app.ForegroundServiceStartNotAllowedException
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import androidx.core.content.ContextCompat
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import com.edgemesh.llm.model.DeviceRole
import java.util.concurrent.TimeUnit

/**
 * Centralizes Android 12–16 background survival policies for multi-day Worker & Primary execution:
 * - Battery optimization exemption checks & intent launching
 * - Background-safe Foreground Service starts (prevents ForegroundServiceStartNotAllowedException)
 * - Doze-safe AlarmManager revival (`setAndAllowWhileIdle`)
 * - Periodic 15-minute WorkManager watchdog scheduling
 * - Notification update rate-limiting to avoid OEM NotificationManager throttling & kills
 */
object BackgroundResilienceManager {

    private const val TAG = "EdgeMeshResilience"
    const val WATCHDOG_WORK_NAME = "edgemesh_cluster_keepalive"
    private const val REQ_CODE_WORKER_REVIVAL = 3001
    private const val REQ_CODE_PRIMARY_REVIVAL = 3002

    fun isBatteryOptimizationExempt(context: Context): Boolean {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return false
        return pm.isIgnoringBatteryOptimizations(context.packageName)
    }

    fun canStartFgsFromBackground(context: Context): Boolean {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.S || isBatteryOptimizationExempt(context)
    }

    @SuppressLint("BatteryLife")
    fun requestBatteryOptimizationExemption(context: Context) {
        val addNewTask = context !is Activity
        val packageUri = Uri.parse("package:${context.packageName}")

        val directIntent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, packageUri).apply {
            if (addNewTask) addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        if (tryStartActivity(context, directIntent)) return

        val listIntent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS).apply {
            if (addNewTask) addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        if (tryStartActivity(context, listIntent)) return

        val detailsIntent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, packageUri).apply {
            if (addNewTask) addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        tryStartActivity(context, detailsIntent)
    }

    private fun tryStartActivity(context: Context, intent: Intent): Boolean {
        return try {
            context.startActivity(intent)
            true
        } catch (e: Exception) {
            Log.w(TAG, "Unable to open battery settings intent ${intent.action}: ${e.message}")
            false
        }
    }

    /**
     * Safely starts the foreground service for [role].
     * When [fromForegroundUi] is false on Android 12+, requires battery optimization exemption
     * so we never trigger ForegroundServiceStartNotAllowedException.
     */
    fun tryStartClusterService(
        context: Context,
        role: DeviceRole,
        fromForegroundUi: Boolean
    ): Boolean {
        val targetClass = when (role) {
            DeviceRole.WORKER -> WorkerForegroundService::class.java
            DeviceRole.PRIMARY -> PrimaryClusterService::class.java
            DeviceRole.UNASSIGNED -> return false
        }

        if (!fromForegroundUi && !canStartFgsFromBackground(context)) {
            Log.w(
                TAG,
                "Deferring background FGS start for $role: battery optimization exemption not granted"
            )
            return false
        }

        return try {
            ContextCompat.startForegroundService(context, Intent(context, targetClass))
            true
        } catch (e: Exception) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && e is ForegroundServiceStartNotAllowedException) {
                Log.w(TAG, "OS blocked FGS start for $role (fromForegroundUi=$fromForegroundUi): ${e.message}")
            } else {
                Log.w(TAG, "Failed to start FGS for $role: ${e.message}")
            }
            false
        }
    }

    /**
     * Schedules a Doze-safe one-shot foreground-service revival alarm after task removal
     * or OS timeout, only when allowed to start FGS from background.
     */
    fun scheduleIdleSafeRevivalAlarm(
        context: Context,
        role: DeviceRole,
        delayMs: Long = 1_200L
    ) {
        if (!canStartFgsFromBackground(context)) {
            Log.w(TAG, "Skipping revival alarm for $role: battery optimization exemption not granted")
            return
        }
        val (targetClass, reqCode) = when (role) {
            DeviceRole.WORKER -> WorkerForegroundService::class.java to REQ_CODE_WORKER_REVIVAL
            DeviceRole.PRIMARY -> PrimaryClusterService::class.java to REQ_CODE_PRIMARY_REVIVAL
            DeviceRole.UNASSIGNED -> return
        }
        val restartIntent = Intent(context.applicationContext, targetClass)
        val pending = PendingIntent.getForegroundService(
            context.applicationContext,
            reqCode,
            restartIntent,
            PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE
        )
        val am = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        val triggerAt = SystemClock.elapsedRealtime() + delayMs.coerceAtLeast(500L)
        runCatching {
            am.setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, triggerAt, pending)
        }.onFailure { err ->
            Log.w(TAG, "Failed to schedule revival alarm for $role: ${err.message}")
        }
    }

    fun scheduleKeepAliveWatchdog(context: Context) {
        runCatching {
            val request = PeriodicWorkRequestBuilder<ClusterKeepAliveWorker>(15, TimeUnit.MINUTES)
                .build()
            WorkManager.getInstance(context.applicationContext).enqueueUniquePeriodicWork(
                WATCHDOG_WORK_NAME,
                ExistingPeriodicWorkPolicy.KEEP,
                request
            )
        }.onFailure { err ->
            Log.w(TAG, "Failed to schedule keep-alive watchdog: ${err.message}")
        }
    }

    fun cancelKeepAliveWatchdog(context: Context) {
        runCatching {
            WorkManager.getInstance(context.applicationContext).cancelUniqueWork(WATCHDOG_WORK_NAME)
        }.onFailure { err ->
            Log.w(TAG, "Failed to cancel keep-alive watchdog: ${err.message}")
        }
    }
}

/**
 * Throttles foreground-service `NotificationManager.notify()` calls so 1 Hz telemetry updates
 * do not trip Android/OEM notification rate limits or battery-killer heuristics.
 * Updates pass immediately whenever [key] changes (structural state transition) or [force] is true.
 */
class NotificationUpdateThrottle(
    private val minIntervalMs: Long = 30_000L,
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    private var lastKey: String? = null
    private var lastNotifyAtMs: Long = Long.MIN_VALUE

    @Synchronized
    fun shouldNotify(key: String, force: Boolean = false): Boolean {
        val now = clockMs()
        val elapsed = if (lastNotifyAtMs == Long.MIN_VALUE) Long.MAX_VALUE else now - lastNotifyAtMs
        if (force || key != lastKey || elapsed >= minIntervalMs) {
            lastKey = key
            lastNotifyAtMs = now
            return true
        }
        return false
    }

    @Synchronized
    fun reset() {
        lastKey = null
        lastNotifyAtMs = Long.MIN_VALUE
    }
}
