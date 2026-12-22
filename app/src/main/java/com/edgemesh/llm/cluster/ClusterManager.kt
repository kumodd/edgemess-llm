package com.edgemesh.llm.cluster

import android.net.Uri
import com.edgemesh.llm.model.ChatAttachment
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.ClusterSizingRecommendation
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.DiscoveredPeerNode
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.PairingPayload
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Central Dynamic Cluster Manager enforcing clean separation of concerns across:
 * 1. Network Layer ([WifiDirectClusterManager] — 5 GHz Wi-Fi Direct + bidirectional DNS-SD)
 * 2. Device Management Layer ([DynamicDeviceRegistry] — deduplicated active/idle/disconnected registry)
 * 3. Inference Coordination Layer ([PrimaryClusterCoordinator], [WorkerNodeEngine], [ShardPlanner], [ClusterBenchmarkAdvisor])
 * 4. User Interface Layer (`EdgeMeshViewModel` & Compose screens never manage raw sockets directly)
 */
class ClusterManager(
    private val wifiManager: WifiDirectClusterManager,
    private val primaryCoordinator: PrimaryClusterCoordinator,
    private val workerEngine: WorkerNodeEngine,
    private val sessionStore: ClusterSessionStore
) {
    val primaryState: StateFlow<PrimaryClusterCoordinator.CoordinatorUiState> = primaryCoordinator.state
    val workerState: StateFlow<WorkerNodeEngine.WorkerUiState> = workerEngine.state
    val networkState: StateFlow<WifiDirectClusterManager.NetworkState> = wifiManager.networkState
    val discoveredPeers: StateFlow<List<WifiDirectClusterManager.DiscoveredPeer>> = wifiManager.discoveredPeers
    val registrySnapshot: StateFlow<DynamicDeviceRegistry.RegistrySnapshot> = primaryCoordinator.deviceRegistry.snapshot
    val userNotices: SharedFlow<String> = primaryCoordinator.userNotices

    val deviceRegistry: DynamicDeviceRegistry
        get() = primaryCoordinator.deviceRegistry

    // ---- Lifecycle & Session Recovery ----

    fun readPersistedSession(): ClusterSessionStore.PersistedEnvelope = sessionStore.read()

    suspend fun startPrimaryCluster(loopbackTestbed: Boolean = false) {
        primaryCoordinator.startPrimaryCluster(preferLoopbackTestbed = loopbackTestbed)
    }

    fun startWorkerDiscoveryAndAdvertisement() {
        wifiManager.initialize(preferLoopback = false)
        workerEngine.advertiseAvailableWorkerNode()
        wifiManager.startPeerDiscovery(timeoutMs = 20_000L)
    }

    fun ensurePrimarySessionHealthy() {
        primaryCoordinator.ensureSessionActiveAndHealthy()
    }

    fun nudgeWorkerReconnect() {
        workerEngine.nudgeReconnectIfNeeded()
    }

    fun handleMemoryPressure() {
        primaryCoordinator.onCriticalMemoryPressure()
        workerEngine.onCriticalMemoryPressure()
    }

    fun shutdownAll(clearSavedSession: Boolean = true) {
        primaryCoordinator.shutdownCluster(clearSavedSession = clearSavedSession)
        workerEngine.disconnect(clearSavedSession = clearSavedSession)
    }

    // ---- Dynamic Device Discovery & Connection Management ----

    fun scanForDevices() {
        primaryCoordinator.scanForDevices()
    }

    fun refreshWorkerPeerDiscovery() {
        workerEngine.advertiseAvailableWorkerNode()
        wifiManager.startPeerDiscovery(timeoutMs = 15_000L)
    }

    fun connectDiscoveredDeviceFromPrimary(peerIdOrAddress: String) {
        primaryCoordinator.connectDiscoveredPeer(peerIdOrAddress)
    }

    fun connectWorkerToPrimary(payload: PairingPayload) {
        workerEngine.connectToPrimary(payload)
    }

    fun connectWifiDirectPeer(deviceAddress: String) {
        wifiManager.connectToWifiDirectPeer(deviceAddress)
    }

    fun disconnectWorkerFromPrimary(nodeId: String) {
        primaryCoordinator.disconnectWorkerNode(nodeId)
    }

    fun simulateWorkerFault(nodeId: String) {
        primaryCoordinator.simulateOrForceDisconnectWorker(nodeId)
    }

    fun disconnectLocalWorker() {
        workerEngine.disconnect(clearSavedSession = true)
    }

    // ---- Dynamic Device Selection, Limits & Layer Allocation ----

    fun setDeviceParticipationMode(nodeId: String, mode: NodeParticipationMode) {
        primaryCoordinator.setWorkerParticipationMode(nodeId = nodeId, mode = mode, disableAutoSelect = true)
    }

    fun setMaxClusterDevices(maxDevices: Int) {
        primaryCoordinator.updateClusterConfig { cur ->
            val expandedUpper = maxOf(cur.configurableUpperBound, maxDevices)
            cur.copy(
                maxDevices = maxDevices.coerceAtLeast(1),
                configurableUpperBound = expandedUpper
            )
        }
    }

    fun expandConfigurableDeviceCeiling(step: Int = 10) {
        primaryCoordinator.updateClusterConfig { cur ->
            val nextUpper = (cur.configurableUpperBound + step.coerceAtLeast(1)).coerceAtMost(128)
            cur.copy(configurableUpperBound = nextUpper)
        }
    }

    fun setAutoSelectOptimalDevices(enabled: Boolean) {
        primaryCoordinator.updateClusterConfig { it.copy(autoSelectOptimalDevices = enabled) }
    }

    fun applyRecommendedClusterSize() {
        primaryCoordinator.applyRecommendedClusterSelection()
    }

    fun spawnAdditionalTestbedPhone() {
        primaryCoordinator.spawnAdditionalLoopbackWorker()
    }

    fun evaluateClusterRecommendation(
        nodes: List<ClusterNodeState> = primaryState.value.nodes.filter { it.isOnline },
        model: GgufModelMetadata? = primaryState.value.selectedModel,
        config: ClusterConfig = primaryState.value.clusterConfig
    ): ClusterSizingRecommendation {
        return ClusterBenchmarkAdvisor.evaluateCluster(
            onlineNodes = nodes,
            model = model,
            config = config,
            precision = primaryState.value.settings.activationPrecision,
            requestedContextTokens = primaryState.value.settings.maxContextTokens,
            thermalCooldownMs = primaryState.value.health.thermalCooldownMs
        )
    }

    fun getDiscoveredDevices(): List<DiscoveredPeerNode> = primaryState.value.discoveredPeers

    // ---- Model Management & Inference Coordination ----

    suspend fun importLocalGguf(uri: Uri): Result<GgufModelMetadata> =
        primaryCoordinator.partitioner.importLocalGguf(uri)

    fun selectModel(model: GgufModelMetadata) {
        primaryCoordinator.selectModel(model)
    }

    suspend fun distributeAndInitializeCluster(isFailover: Boolean = false): Boolean =
        primaryCoordinator.distributeAndInitializeCluster(isFailover = isFailover)

    fun cancelDistribution() {
        primaryCoordinator.cancelDistribution()
    }

    fun dismissAlert(alertId: String) {
        primaryCoordinator.dismissAlert(alertId)
    }

    suspend fun switchModelLive(model: GgufModelMetadata): Boolean =
        primaryCoordinator.switchModelLive(model)

    fun downloadCatalogModel(model: GgufModelMetadata, bearerToken: String? = null, autoSwitchWhenDone: Boolean = false) {
        primaryCoordinator.downloadCatalogModel(model, bearerToken, autoSwitchWhenDone)
    }

    fun downloadCustomModelUrl(url: String, fileName: String? = null, bearerToken: String? = null) {
        primaryCoordinator.downloadCustomModelUrl(url, fileName, bearerToken)
    }

    fun pauseModelDownload(catalogId: String) {
        primaryCoordinator.pauseModelDownload(catalogId)
    }

    fun cancelModelDownload(catalogId: String, filePath: String) {
        primaryCoordinator.cancelModelDownload(catalogId, filePath)
    }

    fun deleteDownloadedModel(model: GgufModelMetadata) {
        primaryCoordinator.deleteDownloadedModel(model)
    }

    suspend fun attachFileUri(uri: Uri): Result<ChatAttachment> =
        primaryCoordinator.attachFileUri(uri)

    fun removePendingAttachment(attachmentId: String) {
        primaryCoordinator.removePendingAttachment(attachmentId)
    }

    fun sendPrompt(prompt: String) {
        primaryCoordinator.sendPrompt(prompt)
    }

    fun stopGeneration() {
        primaryCoordinator.stopGeneration()
    }

    fun clearConversation() {
        primaryCoordinator.clearConversationAndKvCache()
    }

    fun updateInferenceSettings(transform: (InferenceSettings) -> InferenceSettings) {
        primaryCoordinator.updateSettings(transform)
    }

    fun handleAlertAction(alert: ClusterAlert) {
        primaryCoordinator.handleAlertAction(alert)
    }
}
