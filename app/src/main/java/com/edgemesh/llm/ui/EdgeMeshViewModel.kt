package com.edgemesh.llm.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.edgemesh.llm.EdgeMeshApplication
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.WorkerNodeEngine
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterStage
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.service.PrimaryClusterService
import com.edgemesh.llm.service.WorkerForegroundService
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.launch

sealed class EdgeMeshRoute(val route: String) {
    data object RoleSelection : EdgeMeshRoute("role_selection")
    data object ClusterSetup : EdgeMeshRoute("cluster_setup")
    data object WorkerMode : EdgeMeshRoute("worker_mode")
    data object PrimaryWorkspace : EdgeMeshRoute("primary_workspace")
}

class EdgeMeshViewModel(application: Application) : AndroidViewModel(application) {

    private val app = application as EdgeMeshApplication
    private val coordinator: PrimaryClusterCoordinator = app.primaryCoordinator
    private val workerEngine: WorkerNodeEngine = app.workerEngine
    private val wifiManager: WifiDirectClusterManager = app.wifiClusterManager

    val primaryState: StateFlow<PrimaryClusterCoordinator.CoordinatorUiState> = coordinator.state
    val workerState: StateFlow<WorkerNodeEngine.WorkerUiState> = workerEngine.state
    val networkState: StateFlow<WifiDirectClusterManager.NetworkState> = wifiManager.networkState
    val discoveredPeers: StateFlow<List<WifiDirectClusterManager.DiscoveredPeer>> = wifiManager.discoveredPeers

    private val _toastMessage = MutableStateFlow<String?>(null)
    val toastMessage: StateFlow<String?> = _toastMessage.asStateFlow()

    private val _navEvents = Channel<EdgeMeshRoute>(Channel.BUFFERED)
    val navEvents = _navEvents.receiveAsFlow()

    init {
        viewModelScope.launch {
            coordinator.userNotices.collect { notice ->
                _toastMessage.value = notice
            }
        }
    }

    /**
     * Resolves the correct destination whenever MainActivity opens or reopens so active Primary
     * or Worker sessions resume seamlessly without manual reconnection.
     */
    fun resolveInitialRoute(): EdgeMeshRoute {
        val saved = app.sessionStore.read()
        val liveStage = primaryState.value.stage
        if (liveStage in setOf(ClusterStage.READY, ClusterStage.INFERRING, ClusterStage.RECOVERING_FAILOVER)) {
            return EdgeMeshRoute.PrimaryWorkspace
        }
        if (saved.activeRole == DeviceRole.PRIMARY && saved.primarySession?.isDistributedReady == true) {
            return EdgeMeshRoute.PrimaryWorkspace
        }
        if (liveStage != ClusterStage.IDLE) {
            return EdgeMeshRoute.ClusterSetup
        }
        if (workerState.value.isSessionActive || saved.activeRole == DeviceRole.WORKER) {
            return EdgeMeshRoute.WorkerMode
        }

        return when (saved.activeRole) {
            DeviceRole.PRIMARY -> EdgeMeshRoute.ClusterSetup
            DeviceRole.WORKER -> EdgeMeshRoute.WorkerMode
            DeviceRole.UNASSIGNED -> EdgeMeshRoute.RoleSelection
        }
    }

    /**
     * Called whenever MainActivity opens or returns to foreground to ensure background services
     * and automatic socket synchronization are active without manual user intervention.
     */
    fun onAppResumed() {
        val saved = app.sessionStore.read()
        when (saved.activeRole) {
            DeviceRole.PRIMARY -> {
                runCatching { PrimaryClusterService.start(app) }
                coordinator.ensureSessionActiveAndHealthy()
            }
            DeviceRole.WORKER -> {
                runCatching { WorkerForegroundService.start(app) }
                workerEngine.nudgeReconnectIfNeeded()
            }
            DeviceRole.UNASSIGNED -> Unit
        }
    }

    fun startAsPrimary(loopbackTestbed: Boolean = false) {
        viewModelScope.launch {
            runCatching { PrimaryClusterService.start(app) }
            coordinator.startPrimaryCluster(preferLoopbackTestbed = loopbackTestbed)
            _navEvents.send(EdgeMeshRoute.ClusterSetup)
        }
    }

    fun startAsWorker() {
        viewModelScope.launch {
            wifiManager.initialize(preferLoopback = false)
            wifiManager.startPeerDiscovery()
            _navEvents.send(EdgeMeshRoute.WorkerMode)
        }
    }

    fun refreshPeerDiscovery() {
        wifiManager.startPeerDiscovery()
    }

    fun connectWorkerViaUri(uriText: String) {
        val parsed = PairingPayload.parseUri(uriText)
        parsed.onSuccess { payload ->
            runCatching { WorkerForegroundService.start(app) }
            workerEngine.connectToPrimary(payload)
        }.onFailure { err ->
            _toastMessage.value = err.message ?: "Invalid pairing QR/URI"
        }
    }

    fun connectWorkerManual(host: String, pin: String, clusterId: String, port: Int = PairingPayload.DEFAULT_CONTROL_PORT) {
        val cleanHost = host.trim()
        val cleanPin = pin.trim()
        if (cleanHost.isEmpty() || cleanPin.length != 6) {
            _toastMessage.value = "Enter Primary private IP and 6-digit pairing PIN"
            return
        }
        val payload = PairingPayload(
            clusterId = clusterId.trim().ifBlank { "EM-MANUAL" },
            primaryHost = cleanHost,
            controlPort = port,
            pin = cleanPin,
            certFingerprintSha256 = ""
        )
        runCatching { WorkerForegroundService.start(app) }
        workerEngine.connectToPrimary(payload)
    }

    fun connectWifiDirectPeer(deviceAddress: String) {
        wifiManager.connectToWifiDirectPeer(deviceAddress)
    }

    fun disconnectWorkerAndReturnHome() {
        viewModelScope.launch {
            workerEngine.disconnect(clearSavedSession = true)
            runCatching { WorkerForegroundService.stop(app) }
            _navEvents.send(EdgeMeshRoute.RoleSelection)
        }
    }

    fun importLocalGguf(uri: Uri) {
        viewModelScope.launch {
            _toastMessage.value = "Parsing GGUF header & tensor table…"
            val res = coordinator.partitioner.importLocalGguf(uri)
            res.onSuccess { meta ->
                coordinator.selectModel(meta)
                _toastMessage.value = "Loaded ${meta.modelName} (${meta.layerCount} layers, ${meta.quantizationLabel})"
            }.onFailure { err ->
                _toastMessage.value = "GGUF import failed: ${err.message}"
            }
        }
    }

    fun selectModel(model: GgufModelMetadata) {
        coordinator.selectModel(model)
    }

    fun switchModelLive(model: GgufModelMetadata) {
        viewModelScope.launch {
            val ok = coordinator.switchModelLive(model)
            _toastMessage.value = if (ok) {
                "Active cluster model switched to ${model.modelName}"
            } else {
                "Failed to redistribute ${model.modelName}"
            }
        }
    }

    fun downloadCatalogModel(model: GgufModelMetadata, bearerToken: String? = null, autoSwitchWhenDone: Boolean = false) {
        coordinator.downloadCatalogModel(model, bearerToken = bearerToken, autoSwitchWhenDone = autoSwitchWhenDone)
    }

    fun downloadCustomModelUrl(url: String, fileName: String? = null, bearerToken: String? = null) {
        coordinator.downloadCustomModelUrl(url, customFileName = fileName, bearerToken = bearerToken)
    }

    fun pauseModelDownload(catalogId: String) {
        coordinator.pauseModelDownload(catalogId)
    }

    fun cancelModelDownload(catalogId: String, filePath: String) {
        coordinator.cancelModelDownload(catalogId, filePath)
    }

    fun deleteDownloadedModel(model: GgufModelMetadata) {
        coordinator.deleteDownloadedModel(model)
    }

    fun attachFileInChat(uri: Uri) {
        viewModelScope.launch {
            val res = coordinator.attachFileUri(uri)
            res.onSuccess { att ->
                _toastMessage.value = "Attached ${att.fileName} (${att.summaryLabel})"
            }.onFailure { err ->
                _toastMessage.value = err.message ?: "Could not attach file"
            }
        }
    }

    fun removePendingAttachment(attachmentId: String) {
        coordinator.removePendingAttachment(attachmentId)
    }

    fun distributeAndLaunchChat() {
        viewModelScope.launch {
            val ok = coordinator.distributeAndInitializeCluster(isFailover = false)
            if (ok) {
                _navEvents.send(EdgeMeshRoute.PrimaryWorkspace)
            } else {
                _toastMessage.value = "Shard distribution or SHA-256 verification failed"
            }
        }
    }

    fun openWorkspaceIfReady() {
        viewModelScope.launch {
            _navEvents.send(EdgeMeshRoute.PrimaryWorkspace)
        }
    }

    fun openSetupFromWorkspace() {
        viewModelScope.launch {
            _navEvents.send(EdgeMeshRoute.ClusterSetup)
        }
    }

    fun sendPrompt(prompt: String) {
        coordinator.sendPrompt(prompt)
    }

    fun stopGeneration() {
        coordinator.stopGeneration()
    }

    fun clearConversation() {
        coordinator.clearConversationAndKvCache()
    }

    fun updateSettings(transform: (InferenceSettings) -> InferenceSettings) {
        coordinator.updateSettings(transform)
    }

    fun handleAlertAction(alert: ClusterAlert) {
        coordinator.handleAlertAction(alert)
    }

    fun simulateWorkerDisconnect(nodeId: String) {
        coordinator.simulateOrForceDisconnectWorker(nodeId)
    }

    fun shutdownAndReturnHome() {
        viewModelScope.launch {
            coordinator.shutdownCluster(clearSavedSession = true)
            workerEngine.disconnect(clearSavedSession = true)
            runCatching { PrimaryClusterService.stop(app) }
            runCatching { WorkerForegroundService.stop(app) }
            _navEvents.send(EdgeMeshRoute.RoleSelection)
        }
    }

    fun clearToast() {
        _toastMessage.value = null
    }
}
