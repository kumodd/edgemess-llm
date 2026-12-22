package com.edgemesh.llm.ui

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.edgemesh.llm.EdgeMeshApplication
import com.edgemesh.llm.cluster.ClusterManager
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.WorkerNodeEngine
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterStage
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.service.BackgroundResilienceManager
import com.edgemesh.llm.service.PrimaryClusterService
import com.edgemesh.llm.service.WorkerForegroundService
import com.edgemesh.llm.ui.theme.ThemeMode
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
    private val clusterManager: ClusterManager = app.clusterManager
    private val uiPrefs = application.getSharedPreferences("edgemesh_ui_prefs", Context.MODE_PRIVATE)

    val primaryState: StateFlow<PrimaryClusterCoordinator.CoordinatorUiState> = clusterManager.primaryState
    val workerState: StateFlow<WorkerNodeEngine.WorkerUiState> = clusterManager.workerState
    val networkState: StateFlow<WifiDirectClusterManager.NetworkState> = clusterManager.networkState
    val discoveredPeers: StateFlow<List<WifiDirectClusterManager.DiscoveredPeer>> = clusterManager.discoveredPeers

    private val _themeMode = MutableStateFlow(readSavedThemeMode())
    val themeMode: StateFlow<ThemeMode> = _themeMode.asStateFlow()

    private val _toastMessage = MutableStateFlow<String?>(null)
    val toastMessage: StateFlow<String?> = _toastMessage.asStateFlow()

    private val _navEvents = Channel<EdgeMeshRoute>(Channel.BUFFERED)
    val navEvents = _navEvents.receiveAsFlow()

    init {
        viewModelScope.launch {
            clusterManager.userNotices.collect { notice ->
                _toastMessage.value = notice
            }
        }
    }

    /**
     * Resolves the correct destination whenever MainActivity opens or reopens so active Primary
     * or Worker sessions resume seamlessly without manual reconnection.
     */
    fun resolveInitialRoute(): EdgeMeshRoute {
        val saved = clusterManager.readPersistedSession()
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

    fun onAppResumed() {
        val saved = clusterManager.readPersistedSession()
        when (saved.activeRole) {
            DeviceRole.PRIMARY -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
                BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.PRIMARY, fromForegroundUi = true)
                clusterManager.ensurePrimarySessionHealthy()
            }
            DeviceRole.WORKER -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
                BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.WORKER, fromForegroundUi = true)
                clusterManager.nudgeWorkerReconnect()
            }
            DeviceRole.UNASSIGNED -> Unit
        }
    }

    fun startAsPrimary(loopbackTestbed: Boolean = false) {
        viewModelScope.launch {
            BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
            BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.PRIMARY, fromForegroundUi = true)
            clusterManager.startPrimaryCluster(loopbackTestbed = loopbackTestbed)
            _navEvents.send(EdgeMeshRoute.ClusterSetup)
        }
    }

    fun startAsWorker() {
        viewModelScope.launch {
            BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
            BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.WORKER, fromForegroundUi = true)
            clusterManager.startWorkerDiscoveryAndAdvertisement()
            _navEvents.send(EdgeMeshRoute.WorkerMode)
        }
    }

    fun refreshPeerDiscovery() {
        clusterManager.refreshWorkerPeerDiscovery()
    }

    fun scanForClusterDevices() {
        clusterManager.scanForDevices()
    }

    fun connectDiscoveredDevice(peerIdOrAddress: String) {
        clusterManager.connectDiscoveredDeviceFromPrimary(peerIdOrAddress)
    }

    fun disconnectClusterDevice(nodeId: String) {
        clusterManager.disconnectWorkerFromPrimary(nodeId)
    }

    fun setDeviceParticipationMode(nodeId: String, mode: NodeParticipationMode) {
        clusterManager.setDeviceParticipationMode(nodeId, mode)
    }

    fun setMaxClusterDevices(maxDevices: Int) {
        clusterManager.setMaxClusterDevices(maxDevices)
    }

    fun expandConfigurableDeviceCeiling() {
        clusterManager.expandConfigurableDeviceCeiling(step = 10)
    }

    fun setAutoSelectOptimalDevices(enabled: Boolean) {
        clusterManager.setAutoSelectOptimalDevices(enabled)
    }

    fun applyRecommendedClusterSize() {
        clusterManager.applyRecommendedClusterSize()
    }

    fun spawnAdditionalTestbedPhone() {
        clusterManager.spawnAdditionalTestbedPhone()
    }

    fun connectWorkerViaUri(uriText: String) {
        val parsed = PairingPayload.parseUri(uriText)
        parsed.onSuccess { payload ->
            BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
            BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.WORKER, fromForegroundUi = true)
            clusterManager.connectWorkerToPrimary(payload)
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
        BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
        BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.WORKER, fromForegroundUi = true)
        clusterManager.connectWorkerToPrimary(payload)
    }

    fun connectWifiDirectPeer(deviceAddress: String) {
        BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
        BackgroundResilienceManager.tryStartClusterService(app, DeviceRole.WORKER, fromForegroundUi = true)
        clusterManager.connectWifiDirectPeer(deviceAddress)
    }

    fun disconnectWorkerAndReturnHome() {
        viewModelScope.launch {
            BackgroundResilienceManager.cancelKeepAliveWatchdog(app)
            clusterManager.disconnectLocalWorker()
            runCatching { WorkerForegroundService.stop(app) }
            _navEvents.send(EdgeMeshRoute.RoleSelection)
        }
    }

    fun importLocalGguf(uri: Uri) {
        viewModelScope.launch {
            _toastMessage.value = "Parsing GGUF header & tensor table…"
            val res = clusterManager.importLocalGguf(uri)
            res.onSuccess { meta ->
                clusterManager.selectModel(meta)
                _toastMessage.value = "Loaded ${meta.modelName} (${meta.layerCount} layers, ${meta.quantizationLabel})"
            }.onFailure { err ->
                _toastMessage.value = "GGUF import failed: ${err.message}"
            }
        }
    }

    fun selectModel(model: GgufModelMetadata) {
        clusterManager.selectModel(model)
    }

    fun switchModelLive(model: GgufModelMetadata) {
        viewModelScope.launch {
            val ok = clusterManager.switchModelLive(model)
            _toastMessage.value = if (ok) {
                "Active cluster model switched to ${model.modelName}"
            } else {
                "Failed to redistribute ${model.modelName}"
            }
        }
    }

    fun downloadCatalogModel(model: GgufModelMetadata, bearerToken: String? = null, autoSwitchWhenDone: Boolean = false) {
        clusterManager.downloadCatalogModel(model, bearerToken = bearerToken, autoSwitchWhenDone = autoSwitchWhenDone)
    }

    fun downloadCustomModelUrl(url: String, fileName: String? = null, bearerToken: String? = null) {
        clusterManager.downloadCustomModelUrl(url, fileName = fileName, bearerToken = bearerToken)
    }

    fun pauseModelDownload(catalogId: String) {
        clusterManager.pauseModelDownload(catalogId)
    }

    fun cancelModelDownload(catalogId: String, filePath: String) {
        clusterManager.cancelModelDownload(catalogId, filePath)
    }

    fun deleteDownloadedModel(model: GgufModelMetadata) {
        clusterManager.deleteDownloadedModel(model)
    }

    fun attachFileInChat(uri: Uri) {
        viewModelScope.launch {
            val res = clusterManager.attachFileUri(uri)
            res.onSuccess { att ->
                _toastMessage.value = "Attached ${att.fileName} (${att.summaryLabel})"
            }.onFailure { err ->
                _toastMessage.value = err.message ?: "Could not attach file"
            }
        }
    }

    fun removePendingAttachment(attachmentId: String) {
        clusterManager.removePendingAttachment(attachmentId)
    }

    fun distributeAndLaunchChat() {
        viewModelScope.launch {
            val ok = clusterManager.distributeAndInitializeCluster(isFailover = false)
            if (ok) {
                _navEvents.send(EdgeMeshRoute.PrimaryWorkspace)
            }
        }
    }

    fun cancelDistribution() {
        clusterManager.cancelDistribution()
    }

    fun dismissAlert(alertId: String) {
        clusterManager.dismissAlert(alertId)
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
        clusterManager.sendPrompt(prompt)
    }

    fun stopGeneration() {
        clusterManager.stopGeneration()
    }

    fun clearConversation() {
        clusterManager.clearConversation()
    }

    fun updateSettings(transform: (InferenceSettings) -> InferenceSettings) {
        clusterManager.updateInferenceSettings(transform)
    }

    fun handleAlertAction(alert: ClusterAlert) {
        clusterManager.handleAlertAction(alert)
    }

    fun simulateWorkerDisconnect(nodeId: String) {
        clusterManager.simulateWorkerFault(nodeId)
    }

    fun shutdownAndReturnHome() {
        viewModelScope.launch {
            BackgroundResilienceManager.cancelKeepAliveWatchdog(app)
            clusterManager.shutdownAll(clearSavedSession = true)
            runCatching { PrimaryClusterService.stop(app) }
            runCatching { WorkerForegroundService.stop(app) }
            _navEvents.send(EdgeMeshRoute.RoleSelection)
        }
    }

    fun clearToast() {
        _toastMessage.value = null
    }

    fun setThemeMode(mode: ThemeMode) {
        _themeMode.value = mode
        uiPrefs.edit().putString("theme_mode", mode.name).apply()
    }

    fun toggleLightDark(currentlyDark: Boolean) {
        setThemeMode(if (currentlyDark) ThemeMode.LIGHT else ThemeMode.DARK)
    }

    private fun readSavedThemeMode(): ThemeMode {
        val raw = uiPrefs.getString("theme_mode", null) ?: return ThemeMode.SYSTEM
        return runCatching { ThemeMode.valueOf(raw) }.getOrDefault(ThemeMode.SYSTEM)
    }
}
