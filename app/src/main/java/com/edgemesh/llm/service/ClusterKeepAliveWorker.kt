package com.edgemesh.llm.service

import android.content.Context
import android.util.Log
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import com.edgemesh.llm.EdgeMeshApplication
import com.edgemesh.llm.model.DeviceRole

/**
 * Periodic 15-minute WorkManager watchdog that verifies an active Primary or Worker
 * foreground service is still running across multi-day background operation.
 */
class ClusterKeepAliveWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val app = applicationContext as? EdgeMeshApplication ?: return Result.success()
        val saved = app.sessionStore.read()
        when (saved.activeRole) {
            DeviceRole.UNASSIGNED -> {
                BackgroundResilienceManager.cancelKeepAliveWatchdog(app)
            }
            DeviceRole.PRIMARY -> {
                if (!PrimaryClusterService.isRunning) {
                    val started = BackgroundResilienceManager.tryStartClusterService(
                        context = app,
                        role = DeviceRole.PRIMARY,
                        fromForegroundUi = false
                    )
                    Log.i(TAG, "Watchdog Primary FGS revive attempted: started=$started")
                }
                app.clusterManager.ensurePrimarySessionHealthy()
            }
            DeviceRole.WORKER -> {
                if (!WorkerForegroundService.isRunning) {
                    val started = BackgroundResilienceManager.tryStartClusterService(
                        context = app,
                        role = DeviceRole.WORKER,
                        fromForegroundUi = false
                    )
                    Log.i(TAG, "Watchdog Worker FGS revive attempted: started=$started")
                }
                app.clusterManager.nudgeWorkerReconnect()
            }
        }
        return Result.success()
    }

    companion object {
        private const val TAG = "EdgeMeshWatchdog"
    }
}
