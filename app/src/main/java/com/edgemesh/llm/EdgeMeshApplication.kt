package com.edgemesh.llm

import android.app.Application
import android.content.ComponentCallbacks2
import com.edgemesh.llm.cluster.ClusterManager
import com.edgemesh.llm.cluster.ClusterSessionStore
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.WorkerNodeEngine
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.service.BackgroundResilienceManager
import com.edgemesh.llm.service.PrimaryClusterService
import com.edgemesh.llm.service.WorkerForegroundService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class EdgeMeshApplication : Application() {

    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    lateinit var sessionStore: ClusterSessionStore
        private set

    lateinit var wifiClusterManager: WifiDirectClusterManager
        private set

    lateinit var primaryCoordinator: PrimaryClusterCoordinator
        private set

    lateinit var workerEngine: WorkerNodeEngine
        private set

    lateinit var clusterManager: ClusterManager
        private set

    override fun onCreate() {
        super.onCreate()
        sessionStore = ClusterSessionStore(this)
        wifiClusterManager = WifiDirectClusterManager(this)
        primaryCoordinator = PrimaryClusterCoordinator(this, wifiClusterManager, sessionStore)
        workerEngine = WorkerNodeEngine(
            context = this,
            sessionStore = sessionStore,
            wifiManager = wifiClusterManager
        )
        clusterManager = ClusterManager(
            wifiManager = wifiClusterManager,
            primaryCoordinator = primaryCoordinator,
            workerEngine = workerEngine,
            sessionStore = sessionStore
        )

        // Automatically resume active Primary or Worker cluster session in background if persisted
        val saved = sessionStore.read()
        when (saved.activeRole) {
            DeviceRole.PRIMARY -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(this)
                BackgroundResilienceManager.tryStartClusterService(this, DeviceRole.PRIMARY, fromForegroundUi = false)
                appScope.launch {
                    primaryCoordinator.restoreSavedSessionIfNeeded()
                }
            }
            DeviceRole.WORKER -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(this)
                BackgroundResilienceManager.tryStartClusterService(this, DeviceRole.WORKER, fromForegroundUi = false)
                // Restore Worker session synchronously (<1 ms) so UI opens directly in active Worker dashboard
                workerEngine.restoreSavedSessionIfNeeded()
                appScope.launch {
                    wifiClusterManager.initialize(preferLoopback = false)
                    wifiClusterManager.startPeerDiscovery()
                }
            }
            DeviceRole.UNASSIGNED -> Unit
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL) {
            clusterManager.handleMemoryPressure()
        }
    }
}
