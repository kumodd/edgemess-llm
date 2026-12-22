package com.edgemesh.llm.cluster

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.Uri
import android.os.Build
import com.edgemesh.llm.inference.AttachmentProcessor
import com.edgemesh.llm.inference.EdgeMeshTokenizer
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.AlertActionType
import com.edgemesh.llm.model.AlertSeverity
import com.edgemesh.llm.model.ChatAttachment
import com.edgemesh.llm.model.ChatMessage
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.ClusterHealthSummary
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.ClusterSizingRecommendation
import com.edgemesh.llm.model.ClusterStage
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.DiscoveredPeerNode
import com.edgemesh.llm.model.DownloadStatus
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.model.ModelDownloadProgress
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.PerformanceSample
import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.network.ControlFraming
import com.edgemesh.llm.network.ControlMessage
import com.edgemesh.llm.network.ModelTransferChannel
import com.edgemesh.llm.network.NetworkInterfaceBinder
import com.edgemesh.llm.network.TensorHopClient
import com.edgemesh.llm.network.TlsRpcTunnel
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.EphemeralTlsIdentity
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.Spake2Handshake
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.net.InetAddress
import java.net.SocketException
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import javax.net.ssl.SSLServerSocket
import javax.net.ssl.SSLSocket

/**
 * Primary Device (Orchestrator Node) implementing Star-Ring Hybrid Topology (system_design.md §1-§6):
 * - Star Control Plane (Port A, TLS 1.3): SPAKE2 pairing, 500ms heartbeats, thermal/battery watchdog, KV-cache sync
 * - Chunked Model Transfer (Port C, TLS 1.3): GGUF byte-range slicing + SHA-256 verification
 * - Pipeline Parallelism Ring (Port B, TLS 1.3 TCP_NODELAY): Chunked prefill + autoregressive decode loop
 * - Fault Tolerance: 1.5s disconnect detection (3 missed heartbeats), automatic 3-to-2 shard failover, thermal cooldown
 */
class PrimaryClusterCoordinator(
    private val context: Context,
    val wifiManager: WifiDirectClusterManager,
    private val sessionStore: ClusterSessionStore? = null
) {
    data class CoordinatorUiState(
        val clusterId: String = "",
        val stage: ClusterStage = ClusterStage.IDLE,
        val isLoopbackTestbed: Boolean = false,
        val pairingPayload: PairingPayload? = null,
        val nodes: List<ClusterNodeState> = emptyList(),
        val discoveredPeers: List<DiscoveredPeerNode> = emptyList(),
        val clusterConfig: ClusterConfig = ClusterConfig(),
        val sizingRecommendation: ClusterSizingRecommendation = ClusterSizingRecommendation(),
        val pendingReconfigurationNeeded: Boolean = false,
        val selectedModel: GgufModelMetadata? = null,
        val availableModels: List<GgufModelMetadata> = emptyList(),
        val shardPlan: ShardPlanner.ShardPlanResult? = null,
        val messages: List<ChatMessage> = emptyList(),
        val settings: InferenceSettings = InferenceSettings(),
        val alerts: List<ClusterAlert> = emptyList(),
        val health: ClusterHealthSummary = ClusterHealthSummary(),
        val perfHistory: List<PerformanceSample> = emptyList(),
        val activePipelineHopIndex: Int = -1,
        val isGenerating: Boolean = false,
        val pendingAttachments: List<ChatAttachment> = emptyList(),
        val isProcessingAttachment: Boolean = false,
        val isSwitchingModel: Boolean = false,
        val distributionProgress: Float = 0f,
        val downloads: Map<String, ModelDownloadProgress> = emptyMap(),
        val freeModelStorageBytes: Long = 0L,
        val statusBanner: String = "Select a role to create or join a private AI cluster"
    )

    private class WorkerLink(
        val nodeId: String,
        val deviceName: String,
        val host: String,
        val tensorPort: Int,
        val transferPort: Int,
        @Volatile var rpcTlsPort: Int,
        val certFingerprint: String,
        val controlSocket: SSLSocket,
        val controlOut: DataOutputStream,
        val writeMutex: Mutex = Mutex(),
        var tensorClient: TensorHopClient? = null,
        var rpcProxy: TlsRpcTunnel.PrimaryRpcTlsProxy? = null,
        @Volatile var expectedPlanEpoch: Long = 0L,
        var pendingVerifyAck: CompletableDeferred<ControlMessage.ShardVerifiedAck>? = null,
        var lastPongAtMs: Long = System.currentTimeMillis(),
        var missedHeartbeats: Int = 0,
        @Volatile var consecutiveWriteFailures: Int = 0
    ) {
        suspend fun sendControl(msg: ControlMessage) {
            writeMutex.withLock {
                ControlFraming.writeFrame(controlOut, msg)
            }
        }

        fun closeAll() {
            runCatching { rpcProxy?.close() }
            rpcProxy = null
            runCatching { tensorClient?.close() }
            tensorClient = null
            runCatching { controlSocket.close() }
        }
    }

    private val appContext = context.applicationContext
    val profiler = CapabilityProfiler(appContext)
    val partitioner = ModelPartitioner(appContext)
    val attachmentProcessor = AttachmentProcessor(appContext)
    val deviceRegistry = DynamicDeviceRegistry()

    private val exceptionHandler = CoroutineExceptionHandler { _, throwable ->
        android.util.Log.e("EdgeMeshCluster", "Handled background coordinator coroutine error", throwable)
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO + exceptionHandler)
    val downloadManager = ModelDownloadManager(appContext, partitioner, scope)
    private val _state = MutableStateFlow(CoordinatorUiState())
    val state: StateFlow<CoordinatorUiState> = _state.asStateFlow()

    private val _userNotices = MutableSharedFlow<String>(extraBufferCapacity = 8)
    val userNotices: SharedFlow<String> = _userNotices.asSharedFlow()

    init {
        scope.launch {
            downloadManager.downloads.collect { dlMap ->
                val freeBytes = partitioner.getFreeModelStorageBytes()
                _state.update { s ->
                    s.copy(
                        downloads = dlMap,
                        freeModelStorageBytes = freeBytes
                    )
                }
            }
        }
        scope.launch {
            wifiManager.discoveredPeers.collect { peers ->
                val cur = _state.value
                if (cur.stage != ClusterStage.IDLE && !cur.isLoopbackTestbed) {
                    val primaryName = cur.nodes.firstOrNull { it.role == DeviceRole.PRIMARY }?.deviceName.orEmpty()
                    deviceRegistry.syncFromNetworkDiscovery(
                        rawPeers = peers,
                        ownClusterId = cur.clusterId,
                        ownDeviceName = primaryName
                    )
                }
            }
        }
        scope.launch {
            wifiManager.networkState.collect { net ->
                _state.update { cur ->
                    val payload = cur.pairingPayload ?: return@update cur
                    if (cur.isLoopbackTestbed || cur.stage == ClusterStage.IDLE || !net.isGroupFormed || !net.isGroupOwner) {
                        return@update cur
                    }
                    val goIp = net.groupOwnerIp.ifBlank { "192.168.49.1" }
                    val nextSsid = net.groupSsid.ifBlank { payload.wifiDirectSsid }
                    val nextPass = net.groupPassphrase.ifBlank { payload.wifiDirectPassphrase }
                    val shouldUpdateHost = payload.primaryHost == "127.0.0.1" ||
                        payload.primaryHost.isBlank() ||
                        payload.primaryHost.startsWith("192.168.49.")
                    val nextHost = if (shouldUpdateHost) goIp else payload.primaryHost
                    val updatedPayload = payload.copy(
                        primaryHost = nextHost,
                        wifiDirectSsid = nextSsid,
                        wifiDirectPassphrase = nextPass,
                        wifiDirectHost = goIp
                    )
                    val nextBoundIf = if (cur.health.boundInterface == "lo") "p2p0" else cur.health.boundInterface
                    if (updatedPayload == payload && cur.health.boundInterface == nextBoundIf) {
                        return@update cur
                    }
                    cur.copy(
                        pairingPayload = updatedPayload,
                        health = cur.health.copy(boundInterface = nextBoundIf),
                        statusBanner = if (cur.stage == ClusterStage.PAIRING) {
                            "Cluster ${cur.clusterId} active on $nextHost — scan QR or enter PIN ${updatedPayload.pin} on Supporting phones (up to ${cur.clusterConfig.maxDevices} devices)"
                        } else {
                            cur.statusBanner
                        }
                    )
                }
            }
        }
        scope.launch {
            deviceRegistry.snapshot.collect { snap ->
                _state.update { cur ->
                    if (cur.stage == ClusterStage.IDLE && snap.nodes.isEmpty()) {
                        cur
                    } else {
                        val online = snap.nodes.filter { it.isOnline }
                        val rec = ClusterBenchmarkAdvisor.evaluateCluster(
                            onlineNodes = online,
                            model = cur.selectedModel,
                            config = cur.clusterConfig,
                            precision = cur.settings.activationPrecision,
                            requestedContextTokens = cur.settings.maxContextTokens,
                            thermalCooldownMs = thermalCooldownMs
                        )
                        val avgThroughput = online
                            .filter { it.role == DeviceRole.WORKER }
                            .map { it.effectiveThroughputMbps }
                            .takeIf { it.isNotEmpty() }
                            ?.average() ?: 0.0
                        cur.copy(
                            nodes = snap.nodes,
                            discoveredPeers = snap.discoveredPeers,
                            sizingRecommendation = rec,
                            health = cur.health.copy(
                                activeNodeCount = snap.activeInferenceCount,
                                discoveredCount = snap.totalDiscoveredCount,
                                connectedCount = snap.connectedCount,
                                idleNodeCount = snap.idleCount,
                                disconnectedCount = snap.disconnectedCount,
                                recommendedClusterSize = rec.recommendedClusterSize,
                                maxConfiguredDevices = cur.clusterConfig.maxDevices,
                                aggregateThroughputMbps = avgThroughput,
                                totalClusterRamBytes = online.sumOf {
                                    it.telemetry?.availableRamBytes?.takeIf { ram -> ram > 0L } ?: it.capability.availableRamBytes
                                }
                            )
                        )
                    }
                }
            }
        }
    }

    private val primaryNodeId = sessionStore?.getOrCreatePrimaryNodeId()
        ?: "primary-${UUID.randomUUID().toString().take(6)}"
    private var tlsIdentity: EphemeralTlsIdentity? = null
    private var controlServer: SSLServerSocket? = null
    private var acceptJob: Job? = null
    private var watchdogJob: Job? = null
    private var inferenceJob: Job? = null

    private val workerLinks = ConcurrentHashMap<String, WorkerLink>()
    private val provisioningNodes = ConcurrentHashMap.newKeySet<String>()
    private val deferredHotAttachNodeIds = ConcurrentHashMap.newKeySet<String>()
    private val dismissedAlertIds = ConcurrentHashMap.newKeySet<String>()
    private val activeThermalLevels = ConcurrentHashMap<String, AlertSeverity>()
    private val activeLowBatteryNodes = ConcurrentHashMap.newKeySet<String>()
    private val spakeFailureMap = ConcurrentHashMap<String, Pair<Int, Long>>()
    @Volatile
    private var distributionCancelled: Boolean = false
    private val localTestbedWorkers = mutableListOf<WorkerNodeEngine>()
    private val lifecycleMutex = Mutex()
    private val topologySyncMutex = Mutex()
    @Volatile
    private var networkCallbackRegistered: Boolean = false

    private val primaryNetworkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            refreshPrimaryBindIpOnNetworkChange()
        }

        override fun onLost(network: Network) {
            refreshPrimaryBindIpOnNetworkChange()
        }
    }

    @Volatile
    private var savedTopologyAssignments: List<ShardAssignment> = emptyList()

    @Volatile
    private var primaryNativeHandle: Long = -1L

    @Volatile
    private var hasActiveLlamaBackbone: Boolean = false
    @Volatile private var activeEpDeviceOrder: List<String> = emptyList()

    @Volatile
    private var lastHopUiUpdateNs: Long = 0L

    private val thinkBlockRegex = Regex("<think>[\\s\\S]*?</think>\\s*")

    @Volatile
    private var thermalCooldownMs: Long = 0L

    @Volatile
    private var primaryTokensProcessed: Long = 0L

    @Volatile
    private var interruptedPrompt: String? = null

    private var conversationTokens = mutableListOf<Int>()
    private val requestIdSeq = AtomicInteger(1)
    private val heartbeatSeq = AtomicLong(1)
    private val planEpochSeq = AtomicLong(1L)

    suspend fun restoreSavedSessionIfNeeded(): Boolean {
        val saved = sessionStore?.read() ?: return false
        if (saved.activeRole != DeviceRole.PRIMARY) return false
        val ps = saved.primarySession ?: return false
        if (_state.value.stage != ClusterStage.IDLE && controlServer?.isClosed == false) return true

        val restoredId = if (ps.privateKeyBase64.isNotBlank() && ps.certificateBase64.isNotBlank()) {
            runCatching {
                EphemeralTlsIdentity.restore(
                    nodeId = primaryNodeId,
                    privateKeyBase64 = ps.privateKeyBase64,
                    certificateBase64 = ps.certificateBase64,
                    pinnedPeers = ps.pinnedWorkerFingerprints
                )
            }.getOrNull()?.takeUnless { it.isExpiringSoon() }
        } else null

        startPrimaryCluster(
            preferLoopbackTestbed = ps.isLoopbackTestbed,
            restoredSession = ps,
            restoredIdentity = restoredId
        )
        return true
    }

    suspend fun startPrimaryCluster(
        preferLoopbackTestbed: Boolean = false,
        restoredSession: ClusterSessionStore.PersistedPrimarySession? = null,
        restoredIdentity: EphemeralTlsIdentity? = null
    ): Unit = withContext(Dispatchers.IO) {
        lifecycleMutex.withLock {
        if (restoredSession != null && _state.value.stage != ClusterStage.IDLE && controlServer?.isClosed == false) {
            return@withLock
        }
        shutdownClusterInternal(clearSavedSession = false)
        val clusterId = restoredSession?.clusterId ?: PairingPayload.generateClusterId()
        val pin = restoredSession?.pin ?: PairingPayload.generatePin()
        wifiManager.initialize(preferLoopback = preferLoopbackTestbed)

        val bindInfo = NetworkInterfaceBinder.selectPrivateBindAddress(preferLoopback = preferLoopbackTestbed)
        val listenAddress = if (preferLoopbackTestbed) {
            InetAddress.getByName("127.0.0.1")
        } else {
            InetAddress.getByName("0.0.0.0")
        }
        val identity = restoredIdentity ?: EphemeralTlsIdentity.generate(primaryNodeId)
        tlsIdentity = identity

        val preferredPort = restoredSession?.controlPort ?: PairingPayload.DEFAULT_CONTROL_PORT
        // Bind Port A Control Server with SO_REUSEADDR so port 49152 never drifts across restarts
        val server = runCatching {
            identity.createServerSocket(
                port = preferredPort,
                bindAddress = listenAddress,
                requirePinnedPeer = false
            )
        }.getOrElse {
            identity.createServerSocket(
                port = 0,
                bindAddress = listenAddress,
                requirePinnedPeer = false
            )
        }
        controlServer = server
        val boundControlPort = server.localPort

        if (!preferLoopbackTestbed) {
            wifiManager.createPrimaryPrivateGroup(clusterId, boundControlPort)
        }

        val netSnap = wifiManager.networkState.value
        val p2pSsid = if (!preferLoopbackTestbed) {
            netSnap.groupSsid.ifBlank {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) "DIRECT-EM-${clusterId.takeLast(4)}" else ""
            }
        } else ""
        val p2pPass = if (!preferLoopbackTestbed) {
            netSnap.groupPassphrase.ifBlank {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) "EdgeMesh-${clusterId.takeLast(4)}" else ""
            }
        } else ""
        val p2pHost = if (!preferLoopbackTestbed) {
            netSnap.groupOwnerIp.ifBlank { "192.168.49.1" }
        } else ""

        val useP2pFallback = !preferLoopbackTestbed && bindInfo.isLoopback
        val hostIp = if (useP2pFallback) {
            p2pHost
        } else {
            bindInfo.address.hostAddress ?: "127.0.0.1"
        }
        val effectiveBoundIf = if (useP2pFallback) "p2p0" else bindInfo.interfaceName

        val payload = PairingPayload(
            clusterId = clusterId,
            primaryHost = hostIp,
            controlPort = boundControlPort,
            tensorPort = PairingPayload.DEFAULT_TENSOR_PORT,
            transferPort = PairingPayload.DEFAULT_TRANSFER_PORT,
            pin = pin,
            certFingerprintSha256 = identity.fingerprintSha256,
            wifiDirectSsid = p2pSsid,
            wifiDirectPassphrase = p2pPass,
            wifiDirectHost = p2pHost
        )

        val primaryCap = profiler.profileDevice(
            nodeId = primaryNodeId,
            role = DeviceRole.PRIMARY,
            hostAddress = hostIp,
            benchmarkDurationMs = if (preferLoopbackTestbed || restoredSession != null) 80 else 160
        )

        val primaryNode = ClusterNodeState(
            nodeId = primaryNodeId,
            deviceName = primaryCap.deviceName,
            role = DeviceRole.PRIMARY,
            hostAddress = hostIp,
            controlPort = boundControlPort,
            tensorPort = PairingPayload.DEFAULT_TENSOR_PORT,
            transferPort = PairingPayload.DEFAULT_TRANSFER_PORT,
            connectionState = NodeConnectionState.AUTHENTICATED,
            capability = primaryCap,
            lastHeartbeatMs = System.currentTimeMillis(),
            certFingerprintShort = identity.shortFingerprint
        )

        val demoModel = partitioner.ensureDemoQuantizedModel().getOrNull()
        val allModels = partitioner.listLocalModels()
        val selected = allModels.firstOrNull { it.filePath == restoredSession?.selectedModelPath }
            ?: allModels.firstOrNull { it.isDownloaded }
            ?: allModels.firstOrNull { !it.isDemoSynthetic }
            ?: demoModel
            ?: allModels.firstOrNull()
        val freeStorage = partitioner.getFreeModelStorageBytes()

        val restoredConfig = restoredSession?.clusterConfig ?: ClusterConfig()
        val initialPlan = selected?.let {
            ShardPlanner.computePlan(
                nodes = listOf(primaryCap),
                model = it,
                requestedContextTokens = _state.value.settings.maxContextTokens,
                maxDevices = restoredConfig.maxDevices
            )
        }

        if (restoredSession != null && restoredSession.lastVerifiedAssignments.isNotEmpty()) {
            savedTopologyAssignments = restoredSession.lastVerifiedAssignments
        }

        deviceRegistry.clear()
        deviceRegistry.registerOrUpdateNode(primaryNode, preserveParticipationIfPresent = false)

        val initialRec = ClusterBenchmarkAdvisor.evaluateCluster(
            onlineNodes = listOf(primaryNode),
            model = selected,
            config = restoredConfig,
            precision = _state.value.settings.activationPrecision,
            requestedContextTokens = _state.value.settings.maxContextTokens
        )

        sessionStore?.savePrimarySession(
            ClusterSessionStore.PersistedPrimarySession(
                clusterId = clusterId,
                pin = pin,
                controlPort = boundControlPort,
                isLoopbackTestbed = preferLoopbackTestbed,
                isDistributedReady = restoredSession?.isDistributedReady == true,
                selectedModelPath = selected?.filePath.orEmpty(),
                privateKeyBase64 = identity.encodePrivateKeyBase64(),
                certificateBase64 = identity.encodeCertificateBase64(),
                pinnedWorkerFingerprints = identity.exportPinnedPeers(),
                lastVerifiedAssignments = savedTopologyAssignments,
                messages = restoredSession?.messages.orEmpty(),
                clusterConfig = restoredConfig
            )
        )

        _state.update {
            it.copy(
                clusterId = clusterId,
                stage = ClusterStage.PAIRING,
                isLoopbackTestbed = preferLoopbackTestbed,
                pairingPayload = payload,
                nodes = listOf(primaryNode),
                discoveredPeers = emptyList(),
                clusterConfig = restoredConfig,
                sizingRecommendation = initialRec,
                pendingReconfigurationNeeded = false,
                selectedModel = selected,
                availableModels = allModels,
                freeModelStorageBytes = freeStorage,
                downloads = downloadManager.downloads.value,
                shardPlan = initialPlan,
                messages = restoredSession?.messages.orEmpty(),
                alerts = emptyList(),
                health = it.health.copy(
                    activeNodeCount = 1,
                    connectedCount = 1,
                    discoveredCount = 1,
                    idleNodeCount = 0,
                    disconnectedCount = 0,
                    recommendedClusterSize = initialRec.recommendedClusterSize,
                    maxConfiguredDevices = restoredConfig.maxDevices,
                    totalClusterRamBytes = primaryCap.availableRamBytes,
                    boundInterface = effectiveBoundIf,
                    wifiBandLabel = wifiManager.networkState.value.wifiBandLabel,
                    isOfflineVerified = true
                ),
                statusBanner = if (preferLoopbackTestbed) {
                    "Dynamic Multi-Node Loopback Testbed starting (TLS 1.3 + SPAKE2 on 127.0.0.1)…"
                } else {
                    "Cluster $clusterId active on $hostIp — scan QR or enter PIN $pin on Supporting phones (up to ${restoredConfig.maxDevices} devices)"
                }
            )
        }

        startControlAcceptLoop(server, identity, payload)
        startWatchdogLoop()
        if (!preferLoopbackTestbed) {
            registerPrimaryNetworkCallback()
        }

        if (preferLoopbackTestbed) {
            spawnLoopbackTestbedWorkers(payload)
        } else if (restoredSession?.isDistributedReady == true) {
            // Automatically initialize Primary model so reopened app lands directly in ready Chat!
            val savedMsgs = restoredSession.messages
            distributeAndInitializeCluster(isFailover = false)
            if (savedMsgs.isNotEmpty()) {
                _state.update { it.copy(messages = savedMsgs) }
            }
        }
        }
    }

    /**
     * Launches 2 REAL WorkerNodeEngine instances over localhost TLS 1.3 + SPAKE2 so a single Android phone
     * can execute the full 3-device cluster setup, SHA-256 sharding, pipeline ring inference, and 3-to-2 failover!
     */
    private fun spawnLoopbackTestbedWorkers(payload: PairingPayload) {
        scope.launch {
            delay(250)
            val w1 = WorkerNodeEngine(
                context = appContext,
                nodeId = "worker-node-1",
                displayNameOverride = "Pixel 8 Worker (Node 1)",
                preferLoopback = true
            )
            val w2 = WorkerNodeEngine(
                context = appContext,
                nodeId = "worker-node-2",
                displayNameOverride = "Galaxy S24 Worker (Node 2)",
                preferLoopback = true
            )
            synchronized(localTestbedWorkers) {
                localTestbedWorkers.add(w1)
                localTestbedWorkers.add(w2)
            }
            w1.connectToPrimary(payload) { cap ->
                cap.copy(
                    availableRamBytes = maxOf(cap.availableRamBytes, 4_200_000_000L),
                    totalRamBytes = maxOf(cap.totalRamBytes, 8_000_000_000L),
                    batteryPercent = 84,
                    batteryTempCelsius = 33.4f,
                    thermalStatus = ThermalLevel.NOMINAL,
                    capabilityScore = cap.capabilityScore * 1.05
                )
            }
            delay(350)
            w2.connectToPrimary(payload) { cap ->
                cap.copy(
                    availableRamBytes = maxOf(cap.availableRamBytes, 3_900_000_000L),
                    totalRamBytes = maxOf(cap.totalRamBytes, 8_000_000_000L),
                    batteryPercent = 76,
                    batteryTempCelsius = 34.1f,
                    thermalStatus = ThermalLevel.NOMINAL,
                    capabilityScore = cap.capabilityScore * 0.96
                )
            }
        }
    }

    /**
     * Spawns an additional real TLS 1.3 + SPAKE2 WorkerNodeEngine in Loopback Testbed mode so users
     * can scale from 3 up to 4, 5, 8, 10, or 15+ heterogeneous nodes dynamically on a single phone.
     */
    fun spawnAdditionalLoopbackWorker() {
        val cur = _state.value
        val payload = cur.pairingPayload ?: return
        if (!cur.isLoopbackTestbed) return

        scope.launch {
            val nextIdx = synchronized(localTestbedWorkers) { localTestbedWorkers.size + 1 }
            val catalogProfiles = listOf(
                Triple("OnePlus 12 Worker", 5_100_000_000L, 1.14),
                Triple("Xiaomi 14 Pro Worker", 4_600_000_000L, 1.08),
                Triple("Moto Edge 70 Worker", 3_600_000_000L, 0.91),
                Triple("Vivo X100 Worker", 4_400_000_000L, 1.02),
                Triple("Nothing Phone (2a) Worker", 3_100_000_000L, 0.82),
                Triple("ROG Phone 8 Worker", 6_200_000_000L, 1.24),
                Triple("Galaxy A55 Worker", 2_900_000_000L, 0.74),
                Triple("Pixel 9 Pro Worker", 5_400_000_000L, 1.16)
            )
            val (modelLabel, ramOverride, scoreMult) = catalogProfiles[(nextIdx - 1) % catalogProfiles.size]
            val worker = WorkerNodeEngine(
                context = appContext,
                nodeId = "worker-node-$nextIdx",
                displayNameOverride = "$modelLabel (Node $nextIdx)",
                preferLoopback = true
            )
            synchronized(localTestbedWorkers) {
                localTestbedWorkers.add(worker)
            }
            worker.connectToPrimary(payload) { cap ->
                val adjustedGflops = (cap.benchmarkGflops * scoreMult).coerceAtLeast(6.0)
                cap.copy(
                    availableRamBytes = ramOverride,
                    totalRamBytes = maxOf(ramOverride * 2, 8_000_000_000L),
                    benchmarkGflops = adjustedGflops,
                    batteryPercent = (88 - (nextIdx * 3) % 28).coerceIn(45, 95),
                    batteryTempCelsius = 32.8f + (nextIdx % 4) * 0.7f,
                    thermalStatus = ThermalLevel.NOMINAL,
                    capabilityScore = CapabilityProfiler.computeCapabilityScore(
                        gflops = adjustedGflops,
                        availableRamBytes = ramOverride,
                        supportsVulkan = cap.supportsVulkan,
                        thermalLevel = ThermalLevel.NOMINAL,
                        thermalHeadroom = 0.2f,
                        batteryPercent = 82,
                        isCharging = false
                    )
                )
            }
        }
    }

    private fun startControlAcceptLoop(
        server: SSLServerSocket,
        identity: EphemeralTlsIdentity,
        payload: PairingPayload
    ) {
        acceptJob?.cancel()
        acceptJob = scope.launch {
            while (isActive && !server.isClosed) {
                val client = try {
                    server.accept() as SSLSocket
                } catch (_: SocketException) {
                    break
                } catch (_: Exception) {
                    continue
                }
                launch {
                    handleIncomingWorkerControl(client, identity, payload)
                }
            }
        }
    }

    private suspend fun handleIncomingWorkerControl(
        socket: SSLSocket,
        identity: EphemeralTlsIdentity,
        payload: PairingPayload
    ) {
        var registeredNodeId: String? = null
        var registeredLink: WorkerLink? = null
        try {
            val remoteIp = socket.inetAddress?.hostAddress.orEmpty()
            if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(remoteIp)) {
                throw SecurityException("Rejected non-private peer IP $remoteIp")
            }
            socket.tcpNoDelay = true
            socket.keepAlive = true
            socket.soTimeout = 10_000
            socket.startHandshake()
            socket.soTimeout = 45_000
            val peerCertFp = EphemeralTlsIdentity.extractPeerFingerprint(socket)
            val cipher = socket.session.cipherSuite ?: "TLS_AES_256_GCM_SHA384"

            val inp = DataInputStream(BufferedInputStream(socket.inputStream, 32 * 1024))
            val out = DataOutputStream(BufferedOutputStream(socket.outputStream, 32 * 1024))

            val hello = ControlFraming.readFrame(inp) as? ControlMessage.Spake2Hello
                ?: throw SecurityException("Expected SPAKE2 hello")

            val nowMs = System.currentTimeMillis()
            val failRecord = spakeFailureMap[remoteIp]
            if (failRecord != null && failRecord.first >= 5 && (nowMs - failRecord.second) < 30_000L) {
                val waitSec = ((30_000L - (nowMs - failRecord.second)) / 1000L + 1L).coerceAtLeast(1L)
                ControlFraming.writeFrame(
                    out,
                    ControlMessage.PairingResult(
                        accepted = false,
                        reason = "Too many failed PIN attempts — retry in ${waitSec}s"
                    )
                )
                return
            }

            // Dynamic configurable cluster limit (no hardcoded 3-device cap; supports 2–15+ phones + idle standby spares)
            val cfg = _state.value.clusterConfig
            val hardSocketCeiling = maxOf(cfg.configurableUpperBound, cfg.maxDevices * 2)
            if (workerLinks.size >= hardSocketCeiling && !workerLinks.containsKey(hello.nodeId)) {
                ControlFraming.writeFrame(
                    out,
                    ControlMessage.PairingResult(
                        accepted = false,
                        reason = "Cluster connection ceiling ($hardSocketCeiling devices) reached — increase max devices in Cluster Settings"
                    )
                )
                return
            }

            if (!hello.workerCertFingerprint.equals(peerCertFp, ignoreCase = true)) {
                ControlFraming.writeFrame(
                    out,
                    ControlMessage.PairingResult(accepted = false, reason = "Certificate fingerprint mismatch")
                )
                return
            }

            val spake = Spake2Handshake(
                isPrimary = true,
                clusterId = payload.clusterId,
                pin = payload.pin,
                localNodeId = primaryNodeId,
                localCertFingerprintHex = identity.fingerprintSha256
            )
            val schedule = spake.finish(
                peerNodeId = hello.nodeId,
                peerPublicShareHex = hello.workerPublicShareHex,
                peerCertFingerprintHex = peerCertFp
            )

            ControlFraming.writeFrame(
                out,
                ControlMessage.Spake2Challenge(
                    clusterId = payload.clusterId,
                    primaryNodeId = primaryNodeId,
                    primaryPublicShareHex = spake.publicShareHex(),
                    primaryCertFingerprint = identity.fingerprintSha256,
                    primaryConfirmHex = spake.localConfirmationHex()
                )
            )

            val verify = ControlFraming.readFrame(inp) as? ControlMessage.Spake2Verify
                ?: throw SecurityException("Expected SPAKE2 verify")

            if (!spake.verifyPeerConfirmation(verify.workerConfirmHex)) {
                val prevCount = spakeFailureMap[remoteIp]?.first ?: 0
                spakeFailureMap[remoteIp] = (prevCount + 1) to System.currentTimeMillis()
                ControlFraming.writeFrame(
                    out,
                    ControlMessage.PairingResult(accepted = false, reason = "SPAKE2 PIN verification failed")
                )
                return
            }

            spakeFailureMap.remove(remoteIp)
            // Authenticated! Pin worker certificate for Port B & Port C
            identity.pinPeerFingerprint(peerCertFp)
            ControlFraming.writeFrame(
                out,
                ControlMessage.PairingResult(
                    accepted = true,
                    reason = "Paired securely via SPAKE2 + TLS 1.3",
                    sessionIdHex = schedule.sessionIdHex
                )
            )

            // Replace any stale previous socket for this same worker cleanly
            val previousLink = workerLinks.remove(hello.nodeId)
            previousLink?.closeAll()

            val socketPeerIp = socket.inetAddress?.hostAddress.orEmpty()
            val resolvedWorkerHost = when {
                socketPeerIp.isNotBlank() && !socketPeerIp.startsWith("127.") -> socketPeerIp
                hello.workerHost.isNotBlank() -> hello.workerHost
                else -> socketPeerIp.ifBlank { "127.0.0.1" }
            }

            val link = WorkerLink(
                nodeId = hello.nodeId,
                deviceName = hello.deviceName,
                host = resolvedWorkerHost,
                tensorPort = hello.workerTensorPort,
                transferPort = hello.workerTransferPort,
                rpcTlsPort = hello.workerRpcTlsPort,
                certFingerprint = peerCertFp,
                controlSocket = socket,
                controlOut = out
            )
            workerLinks[hello.nodeId] = link
            registeredNodeId = hello.nodeId
            registeredLink = link

            val priorNode = deviceRegistry.getNode(hello.nodeId) ?: _state.value.nodes.find { it.nodeId == hello.nodeId }
            val savedAssign = priorNode?.shardAssignment
                ?: savedTopologyAssignments.find { it.nodeId == hello.nodeId }
            val initialThroughputGuess = if (verify.capability.wifiLinkSpeedMbps > 0) {
                verify.capability.wifiLinkSpeedMbps * 0.55
            } else 0.0

            val provisionalNode = ClusterNodeState(
                nodeId = hello.nodeId,
                deviceName = hello.deviceName,
                role = DeviceRole.WORKER,
                hostAddress = link.host,
                controlPort = socket.port,
                tensorPort = hello.workerTensorPort,
                transferPort = hello.workerTransferPort,
                connectionState = NodeConnectionState.AUTHENTICATED,
                capability = verify.capability.copy(hostAddress = link.host),
                shardAssignment = savedAssign,
                lastHeartbeatMs = System.currentTimeMillis(),
                tlsCipherSuite = cipher,
                certFingerprintShort = peerCertFp.take(16).chunked(4).joinToString(":"),
                participationMode = priorNode?.participationMode ?: NodeParticipationMode.ACTIVE,
                networkThroughputMbps = priorNode?.networkThroughputMbps?.takeIf { it > 0.0 } ?: initialThroughputGuess
            )

            deviceRegistry.registerOrUpdateNode(provisionalNode, preserveParticipationIfPresent = false)

            val curSnap = _state.value
            val onlineNow = deviceRegistry.getOnlineNodes()
            val sizingRec = ClusterBenchmarkAdvisor.evaluateCluster(
                onlineNodes = onlineNow,
                model = curSnap.selectedModel,
                config = curSnap.clusterConfig,
                precision = curSnap.settings.activationPrecision,
                requestedContextTokens = curSnap.settings.maxContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )

            val currentActiveCountBeforeDecision = onlineNow.count { it.nodeId != hello.nodeId && it.isActiveParticipant }
            val resolvedMode = when {
                priorNode != null && priorNode.participationMode == NodeParticipationMode.IDLE_STANDBY ->
                    NodeParticipationMode.IDLE_STANDBY
                currentActiveCountBeforeDecision >= curSnap.clusterConfig.maxDevices ->
                    NodeParticipationMode.IDLE_STANDBY
                priorNode != null && savedAssign != null ->
                    NodeParticipationMode.ACTIVE
                // Never silently sideline the single worker when the user intentionally connects 2 phones
                onlineNow.size == 2 && curSnap.clusterConfig.maxDevices >= 2 ->
                    NodeParticipationMode.ACTIVE
                curSnap.clusterConfig.autoSelectOptimalDevices ->
                    if (hello.nodeId in sizingRec.optimalNodeIds) NodeParticipationMode.ACTIVE else NodeParticipationMode.IDLE_STANDBY
                else ->
                    NodeParticipationMode.ACTIVE
            }

            if (resolvedMode == NodeParticipationMode.IDLE_STANDBY) {
                deviceRegistry.setParticipationMode(hello.nodeId, NodeParticipationMode.IDLE_STANDBY)
                runCatching {
                    link.sendControl(
                        ControlMessage.ClusterNotice(
                            code = "SET_IDLE",
                            detail = "Connected in Idle Standby (recommended cluster size: ${sizingRec.recommendedClusterSize} phones)"
                        )
                    )
                }
            }

            val wasAlreadyReady = _state.value.stage == ClusterStage.READY || _state.value.stage == ClusterStage.INFERRING
            val isCurrentlyGenerating = _state.value.isGenerating

            _state.update { current ->
                val latestNodes = deviceRegistry.getNodes()
                val activeCaps = latestNodes.filter { it.isActiveParticipant }.map { node ->
                    val liveAvail = node.telemetry?.availableRamBytes?.takeIf { ram -> ram > 0L }
                        ?: node.capability.availableRamBytes
                    node.capability.copy(availableRamBytes = liveAvail)
                }
                val measuredMap = latestNodes.filter { it.measuredLayerExecMs > 0.05 }.associate { it.nodeId to it.measuredLayerExecMs }
                val replanned = if (wasAlreadyReady && current.shardPlan != null) {
                    current.shardPlan
                } else {
                    current.selectedModel?.takeIf { activeCaps.isNotEmpty() }?.let { model ->
                        ShardPlanner.computePlan(
                            nodes = activeCaps,
                            model = model,
                            requestedContextTokens = current.settings.maxContextTokens,
                            maxDevices = current.clusterConfig.maxDevices,
                            measuredLayerExecMsByNode = measuredMap
                        )
                    }
                }
                val updatedRec = ClusterBenchmarkAdvisor.evaluateCluster(
                    onlineNodes = latestNodes.filter { it.isOnline },
                    model = current.selectedModel,
                    config = current.clusterConfig,
                    precision = current.settings.activationPrecision,
                    requestedContextTokens = current.settings.maxContextTokens,
                    thermalCooldownMs = thermalCooldownMs
                )
                // Latency guidance is displayed inline in ClusterDynamicSummaryCard — do not duplicate as a heavy AlertActionBanner
                val finalAlerts = current.alerts.filterNot {
                    it.id == "disconnect-${hello.nodeId}" || it.id == "latency-guard"
                }
                dismissedAlertIds.remove("disconnect-${hello.nodeId}")

                val connectedNow = latestNodes.count { it.isOnline }
                val activeNow = latestNodes.count { it.isActiveParticipant }
                val idleNow = latestNodes.count { it.isIdleStandby }

                current.copy(
                    nodes = latestNodes,
                    shardPlan = replanned,
                    sizingRecommendation = updatedRec,
                    pendingReconfigurationNeeded = current.pendingReconfigurationNeeded ||
                        (wasAlreadyReady && isCurrentlyGenerating && resolvedMode == NodeParticipationMode.ACTIVE),
                    alerts = finalAlerts,
                    health = current.health.copy(
                        activeNodeCount = activeNow,
                        connectedCount = connectedNow,
                        idleNodeCount = idleNow,
                        recommendedClusterSize = updatedRec.recommendedClusterSize,
                        maxConfiguredDevices = current.clusterConfig.maxDevices,
                        totalClusterRamBytes = latestNodes.filter { it.isOnline }.sumOf { it.capability.availableRamBytes },
                        peakNodeEstimatedRamBytes = replanned?.peakEstimatedRamBytes ?: 0L,
                        activeCipherSuite = cipher
                    ),
                    statusBanner = when {
                        resolvedMode == NodeParticipationMode.IDLE_STANDBY ->
                            "${hello.deviceName} connected as Idle Standby ($activeNow active, $idleNow idle)"
                        wasAlreadyReady && isCurrentlyGenerating ->
                            "${hello.deviceName} connected — will rebalance safely after current generation finishes"
                        else ->
                            "${hello.deviceName} connected ($connectedNow online • $activeNow active / ${current.clusterConfig.maxDevices} max)"
                    }
                )
            }

            persistCoordinatorProgress()

            // Only hot-attach when cluster is READY, NOT actively generating tokens, and node is ACTIVE!
            if (wasAlreadyReady && !isCurrentlyGenerating && resolvedMode == NodeParticipationMode.ACTIVE && provisioningNodes.add(hello.nodeId)) {
                scope.launch {
                    try {
                        hotAttachWorkerToReadyCluster(hello.nodeId, link, identity)
                    } finally {
                        provisioningNodes.remove(hello.nodeId)
                    }
                }
            }

            // Read subsequent control messages (heartbeats, shard verification ACKs)
            while (currentCoroutineContext().isActive && !socket.isClosed) {
                val msg = try {
                    ControlFraming.readFrame(inp)
                } catch (e: java.net.SocketTimeoutException) {
                    val stage = _state.value.stage
                    val isDistStage = stage == ClusterStage.DISTRIBUTING_MODEL ||
                        stage == ClusterStage.VERIFYING_SHARDS ||
                        stage == ClusterStage.RECOVERING_FAILOVER
                    if (isDistStage && link.rpcProxy?.hasRecentActivity(20_000L) == true) {
                        android.util.Log.d(
                            "EdgeMeshCluster",
                            "Control read timeout on ${hello.nodeId} during active bulk RPC transfer; keeping link alive"
                        )
                        continue
                    }
                    throw e
                }
                when (msg) {
                    is ControlMessage.ShardVerifiedAck -> {
                        if (msg.planEpoch == 0L || link.expectedPlanEpoch == 0L || msg.planEpoch == link.expectedPlanEpoch) {
                            link.pendingVerifyAck?.complete(msg)
                        }
                    }
                    is ControlMessage.HeartbeatPong -> {
                        val rtt = (System.currentTimeMillis() - msg.echoSentAtMs).toDouble().coerceAtLeast(0.1)
                        link.lastPongAtMs = System.currentTimeMillis()
                        link.missedHeartbeats = 0
                        link.consecutiveWriteFailures = 0
                        val enriched = msg.telemetry.copy(rttLatencyMs = rtt)
                        updateWorkerTelemetry(hello.nodeId, enriched)
                        val epIdx = activeEpDeviceOrder.indexOf(hello.nodeId)
                        if (epIdx >= 0) {
                            val bwMbps = deviceRegistry.getNodes().firstOrNull { it.nodeId == hello.nodeId }?.effectiveThroughputMbps ?: 50.0
                            NativeInferenceBridge.updateEpPeerTelemetry(
                                deviceIndex = epIdx,
                                rttMs = rtt,
                                throughputMbps = bwMbps.coerceAtLeast(1.0),
                                availableRamBytes = enriched.availableRamBytes.coerceAtLeast(0L),
                                thermalLevel = enriched.thermalStatus.ordinal,
                                isHealthy = true
                            )
                        }
                    }
                    is ControlMessage.ClusterNotice -> {
                        if (msg.code == "MEMORY_PRESSURE") {
                            android.util.Log.w("EdgeMeshCluster", "Worker memory pressure notice (${hello.nodeId}): ${msg.detail}")
                            onCriticalMemoryPressure()
                        }
                    }
                    else -> Unit
                }
            }
        } catch (e: Exception) {
            android.util.Log.w("EdgeMeshCluster", "Worker control channel event (node=$registeredNodeId): ${e.message}")
            if (registeredNodeId != null && registeredLink != null) {
                handleWorkerDisconnected(registeredNodeId, registeredLink, reason = "Connection interrupted")
            }
        } finally {
            runCatching { socket.close() }
        }
    }

    private suspend fun provisionWorkerShard(
        clusterId: String,
        model: GgufModelMetadata,
        modelFile: File?,
        assignment: ShardAssignment,
        link: WorkerLink,
        identity: EphemeralTlsIdentity,
        planEpoch: Long = planEpochSeq.getAndIncrement()
    ): Boolean = withContext(Dispatchers.IO) {
        try {
            val initialAckDeferred = CompletableDeferred<ControlMessage.ShardVerifiedAck>()
            link.expectedPlanEpoch = planEpoch
            link.pendingVerifyAck = initialAckDeferred

            link.sendControl(
                ControlMessage.ShardPlanAssign(
                    clusterId = clusterId,
                    modelName = model.modelName,
                    hiddenDim = model.embeddingLength,
                    assignment = assignment,
                    transferHost = link.host,
                    transferPort = link.transferPort,
                    planEpoch = planEpoch
                )
            )

            // Worker replies in <10 ms with verified=true (ggml-rpc ready or cache hit) or CACHE_MISS
            val initialAck = withTimeoutOrNull(6_000L) { initialAckDeferred.await() }
            val finalAck = if (initialAck != null && initialAck.verified) {
                initialAck
            } else if (assignment.transferBytes > 0L && modelFile != null) {
                val streamAckDeferred = CompletableDeferred<ControlMessage.ShardVerifiedAck>()
                link.pendingVerifyAck = streamAckDeferred
                val transferRes = ModelTransferChannel.streamShardToWorker(
                    tlsIdentity = identity,
                    sourceGgufFile = modelFile,
                    assignment = assignment,
                    workerHost = link.host,
                    workerTransferPort = link.transferPort,
                    workerCertFingerprint = link.certFingerprint,
                    onProgress = { progress ->
                        updateNodeState(assignment.nodeId) {
                            it.copy(
                                connectionState = NodeConnectionState.RECEIVING_SHARD,
                                transferProgress = progress
                            )
                        }
                    }
                )
                if (!transferRes.success) {
                    android.util.Log.w("EdgeMeshCluster", "Port C shard transfer to ${link.deviceName} (${link.host}:${link.transferPort}) failed: ${transferRes.errorMessage}")
                    updateNodeState(assignment.nodeId) { it.copy(connectionState = NodeConnectionState.AUTHENTICATED) }
                    return@withContext false
                }
                if (transferRes.throughputMbps > 0.0) {
                    deviceRegistry.recordMeasuredThroughput(assignment.nodeId, transferRes.throughputMbps)
                }
                updateNodeState(assignment.nodeId) {
                    it.copy(connectionState = NodeConnectionState.VERIFYING_SHARD, transferProgress = 1f)
                }
                withTimeoutOrNull(15_000L) { streamAckDeferred.await() }
            } else {
                initialAck
            }

            val ok = finalAck != null && finalAck.verified
            if (ok && finalAck.workerRpcTlsPort > 0) {
                link.rpcTlsPort = finalAck.workerRpcTlsPort
            }
            if (ok && assignment.transferBytes > 0L) {
                link.tensorClient?.close()
                link.tensorClient = TensorHopClient(
                    tlsIdentity = identity,
                    host = link.host,
                    port = link.tensorPort,
                    peerCertFingerprint = link.certFingerprint
                )
            }
            updateNodeState(assignment.nodeId) {
                it.copy(
                    shardAssignment = assignment,
                    transferProgress = if (ok) 1f else 0f,
                    shardVerifiedSha256 = ok,
                    connectionState = if (ok) NodeConnectionState.READY else NodeConnectionState.AUTHENTICATED
                )
            }
            ok
        } catch (e: Exception) {
            android.util.Log.w("EdgeMeshCluster", "provisionWorkerShard error for ${link.deviceName}: ${e.message}")
            false
        }
    }

    private suspend fun hotAttachWorkerToReadyCluster(
        workerNodeId: String,
        link: WorkerLink,
        identity: EphemeralTlsIdentity
    ) = topologySyncMutex.withLock {
        // Never redistribute model weights mid-token-generation
        if (_state.value.isGenerating) {
            _state.update { it.copy(pendingReconfigurationNeeded = true) }
            return@withLock
        }

        val current = _state.value
        val model = current.selectedModel ?: return@withLock
        if (workerLinks[workerNodeId] !== link) return@withLock
        val nodeEntry = deviceRegistry.getNode(workerNodeId)
        if (nodeEntry?.participationMode == NodeParticipationMode.IDLE_STANDBY) return@withLock

        if (hasActiveLlamaBackbone) {
            // Never tear down a working distributed model & wipe an active conversation automatically.
            if (conversationTokens.isNotEmpty()) {
                deferredHotAttachNodeIds.add(workerNodeId)
                val alertId = "hot-attach-ready-$workerNodeId"
                if (alertId !in dismissedAlertIds) {
                    val notice = ClusterAlert(
                        id = alertId,
                        severity = AlertSeverity.INFO,
                        title = "${link.deviceName} Ready — Rebalance",
                        message = "Connected without interrupting your active chat. Rebalance when ready (resets KV cache).",
                        affectedNodeId = workerNodeId,
                        actionLabel = "Rebalance",
                        actionType = AlertActionType.APPLY_RECOMMENDED_CLUSTER
                    )
                    _state.update { s ->
                        s.copy(
                            pendingReconfigurationNeeded = true,
                            alerts = s.alerts.filterNot { it.id == alertId } + notice,
                            statusBanner = "${link.deviceName} connected — tap Rebalance to include it"
                        )
                    }
                } else {
                    _state.update { it.copy(pendingReconfigurationNeeded = true) }
                }
                return@withLock
            }
            savedTopologyAssignments = emptyList()
            distributeAndInitializeClusterLocked(isFailover = false, overrideAssignments = null)
            return@withLock
        }

        val modelFile = partitioner.ensureModelFileMaterialized(model)
        if (!modelFile.exists()) return@withLock

        val knownSaved = savedTopologyAssignments.find { it.nodeId == workerNodeId && it.expectedSha256.isNotBlank() }
            ?: current.nodes.find { it.nodeId == workerNodeId }?.shardAssignment?.takeIf { it.expectedSha256.isNotBlank() }

        if (knownSaved != null) {
            // Fast-path: Known Worker from our saved topology reconnecting!
            // Ensure Primary's own mmap shard matches savedTopologyAssignments too
            val primarySaved = savedTopologyAssignments.find { it.nodeId == primaryNodeId }
            val currentPrimaryAssign = current.nodes.find { it.nodeId == primaryNodeId }?.shardAssignment
            if (primarySaved != null && currentPrimaryAssign?.endLayer != primarySaved.endLayer) {
                partitioner.materializePrimaryShard(modelFile, primarySaved).onSuccess { pFile ->
                    val oldH = primaryNativeHandle
                    if (oldH > 0L) NativeInferenceBridge.unloadShard(oldH)
                    primaryNativeHandle = NativeInferenceBridge.loadShardMmap(
                        shardPath = pFile.absolutePath,
                        startLayer = primarySaved.startLayer,
                        endLayer = primarySaved.endLayer,
                        hiddenDim = model.embeddingLength,
                        maxContextTokens = primarySaved.maxContextTokens
                    )
                    updateNodeState(primaryNodeId) { it.copy(shardAssignment = primarySaved) }
                }
            }

            val ok = provisionWorkerShard(
                clusterId = current.clusterId,
                model = model,
                modelFile = modelFile,
                assignment = knownSaved,
                link = link,
                identity = identity
            )
            if (ok) {
                _state.update { s ->
                    val onlineNodes = s.nodes.filter { it.connectionState != NodeConnectionState.DISCONNECTED }
                    val activeAssigns = onlineNodes.mapNotNull { it.shardAssignment }.sortedBy { it.startLayer }
                    s.copy(
                        shardPlan = if (activeAssigns.isNotEmpty() && s.shardPlan != null) {
                            s.shardPlan.copy(assignments = activeAssigns)
                        } else s.shardPlan,
                        alerts = s.alerts.filterNot { it.id == "disconnect-$workerNodeId" },
                        health = s.health.copy(activeNodeCount = onlineNodes.size),
                        statusBanner = "${link.deviceName} re-synchronized seamlessly (${onlineNodes.size} devices active)"
                    )
                }
                persistCoordinatorProgress()
            }
            return@withLock
        }

        // Brief coalescing window on initial boot so simultaneous 2nd worker joins the same 3-node split
        if (savedTopologyAssignments.isEmpty() && workerLinks.size == 1) {
            delay(500L)
        }

        // Brand-new ACTIVE Worker joining an already-READY cluster (between sessions) -> compute contiguous split & provision ACTIVE nodes
        val activeHealthy = _state.value.nodes.filter {
            it.role == DeviceRole.PRIMARY ||
                (it.isActiveParticipant && workerLinks.containsKey(it.nodeId))
        }
        val measuredMap = activeHealthy.filter { it.measuredLayerExecMs > 0.05 }.associate { it.nodeId to it.measuredLayerExecMs }
        val rawPlan = ShardPlanner.computePlan(
            nodes = activeHealthy.map { it.capability },
            model = model,
            requestedContextTokens = current.settings.maxContextTokens,
            maxDevices = current.clusterConfig.maxDevices,
            measuredLayerExecMsByNode = measuredMap
        )
        val withSums = partitioner.attachShardChecksums(modelFile, rawPlan.assignments)
        savedTopologyAssignments = withSums

        // Update Primary shard for new contiguous layer range
        val primaryAssign = withSums.firstOrNull { it.role == DeviceRole.PRIMARY }
        if (primaryAssign != null) {
            partitioner.materializePrimaryShard(modelFile, primaryAssign).onSuccess { pFile ->
                val oldH = primaryNativeHandle
                if (oldH > 0L) NativeInferenceBridge.unloadShard(oldH)
                primaryNativeHandle = NativeInferenceBridge.loadShardMmap(
                    shardPath = pFile.absolutePath,
                    startLayer = primaryAssign.startLayer,
                    endLayer = primaryAssign.endLayer,
                    hiddenDim = model.embeddingLength,
                    maxContextTokens = rawPlan.recommendedContextTokens
                )
                updateNodeState(primaryNodeId) { it.copy(shardAssignment = primaryAssign) }
            }
        }

        val workerResults = coroutineScope {
            withSums.filter { it.role == DeviceRole.WORKER }.map { assign ->
                async {
                    val wLink = workerLinks[assign.nodeId] ?: return@async false
                    provisionWorkerShard(
                        clusterId = current.clusterId,
                        model = model,
                        modelFile = modelFile,
                        assignment = assign,
                        link = wLink,
                        identity = identity
                    )
                }
            }.awaitAll()
        }

        if (workerResults.any { it }) {
            _state.update { s ->
                val onlineCount = s.nodes.count { it.connectionState != NodeConnectionState.DISCONNECTED }
                s.copy(
                    shardPlan = rawPlan.copy(assignments = withSums),
                    alerts = s.alerts.filterNot { it.id == "disconnect-$workerNodeId" },
                    health = s.health.copy(activeNodeCount = onlineCount),
                    statusBanner = "${link.deviceName} synchronized ($onlineCount devices active)"
                )
            }
            persistCoordinatorProgress()
        }
    }

    /**
     * Step 5 & 6 of User Journey (FR-05, FR-06, FR-07):
     * Computes optimal proportional layer split, provisions encrypted ggml-rpc workers for real GGUF
     * models (or Port C verified mmap shards in demo mode), and verifies readiness before READY.
     */
    suspend fun distributeAndInitializeCluster(
        isFailover: Boolean = false,
        overrideAssignments: List<ShardAssignment>? = null
    ): Boolean = withContext(Dispatchers.IO) {
        topologySyncMutex.withLock {
            distributeAndInitializeClusterLocked(isFailover = isFailover, overrideAssignments = overrideAssignments)
        }
    }

    private suspend fun distributeAndInitializeClusterLocked(
        isFailover: Boolean,
        overrideAssignments: List<ShardAssignment>?
    ): Boolean {
        try {
        distributionCancelled = false
        deferredHotAttachNodeIds.clear()
        val distAlertIds = setOf("oom-preflight", "dist-load-failed", "dist-error")
        distAlertIds.forEach { dismissedAlertIds.remove(it) }
        val current = _state.value
        val model = current.selectedModel ?: return false
        val identity = tlsIdentity ?: return false

        val allOnlineNodes = current.nodes.filter {
            it.role == DeviceRole.PRIMARY ||
                (it.isOnline && workerLinks.containsKey(it.nodeId))
        }
        if (allOnlineNodes.isEmpty()) return false

        // When autoSelectOptimalDevices is active during fresh setup/failover, align ACTIVE vs IDLE_STANDBY with advisor
        // (never silently sideline the single worker in a user-initiated 2-phone setup).
        if (overrideAssignments == null && current.clusterConfig.autoSelectOptimalDevices &&
            !(allOnlineNodes.size == 2 && current.clusterConfig.maxDevices >= 2)
        ) {
            val rec = ClusterBenchmarkAdvisor.evaluateCluster(
                onlineNodes = allOnlineNodes,
                model = model,
                config = current.clusterConfig,
                precision = current.settings.activationPrecision,
                requestedContextTokens = current.settings.maxContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )
            val optSet = rec.optimalNodeIds.toSet()
            for (n in allOnlineNodes) {
                if (n.role == DeviceRole.WORKER) {
                    val targetMode = if (n.nodeId in optSet) NodeParticipationMode.ACTIVE else NodeParticipationMode.IDLE_STANDBY
                    if (n.participationMode != targetMode) {
                        deviceRegistry.setParticipationMode(n.nodeId, targetMode)
                    }
                    if (targetMode == NodeParticipationMode.IDLE_STANDBY) {
                        runCatching {
                            workerLinks[n.nodeId]?.sendControl(
                                ControlMessage.ClusterNotice("SET_IDLE", "Standing by (recommended cluster size: ${rec.recommendedClusterSize} phones)")
                            )
                        }
                    }
                }
            }
        }

        val healthyNodes = deviceRegistry.getNodes().filter {
            it.role == DeviceRole.PRIMARY ||
                (it.isActiveParticipant && workerLinks.containsKey(it.nodeId))
        }.ifEmpty { listOf(allOnlineNodes.first()) }

        // Track worker shard RAM already allocated by the outgoing model so we don't double-count it
        val hadLoadedModel = hasActiveLlamaBackbone || primaryNativeHandle > 0L
        val workerReclaimableById = if (hadLoadedModel) {
            healthyNodes.filter { it.role == DeviceRole.WORKER }.associate { n ->
                val used = n.telemetry?.usedShardRamBytes ?: 0L
                n.nodeId to (used - 180_000_000L).coerceAtLeast(0L)
            }
        } else emptyMap()

        // Unload previous model & tear down old RPC proxies BEFORE sampling live RAM & running pre-flight!
        if (hadLoadedModel) {
            NativeInferenceBridge.unloadRealLlamaModel()
            hasActiveLlamaBackbone = false
            for (link in workerLinks.values) {
                runCatching { link.rpcProxy?.close() }
                link.rpcProxy = null
            }
            val oldPrimaryHandle = primaryNativeHandle
            primaryNativeHandle = -1L
            if (oldPrimaryHandle > 0L) NativeInferenceBridge.unloadShard(oldPrimaryHandle)
            delay(150L)
        }
        partitioner.clearStalePrimaryShards()

        // Refresh live available RAM per phone before computing feasibility & shard layout
        val primaryLiveRam = profiler.sampleLiveTelemetry(
            nodeId = primaryNodeId,
            nativeHandle = primaryNativeHandle,
            rttLatencyMs = 0.0,
            tokensProcessed = primaryTokensProcessed
        ).availableRamBytes
        val liveCaps = healthyNodes.map { node ->
            val liveRam = if (node.role == DeviceRole.PRIMARY) {
                primaryLiveRam
            } else {
                val rawAvail = node.telemetry?.availableRamBytes?.takeIf { it > 0L } ?: node.capability.availableRamBytes
                val reclaim = workerReclaimableById[node.nodeId] ?: 0L
                (rawAvail + reclaim).coerceAtMost(node.capability.totalRamBytes.coerceAtLeast(rawAvail))
            }
            node.capability.copy(availableRamBytes = liveRam)
        }

        _state.update {
            it.copy(
                stage = if (isFailover) ClusterStage.RECOVERING_FAILOVER else ClusterStage.DISTRIBUTING_MODEL,
                distributionProgress = 0.02f,
                pendingReconfigurationNeeded = false,
                alerts = it.alerts.filterNot { a -> a.id in distAlertIds || a.id.startsWith("hot-attach-ready-") },
                statusBanner = if (isFailover) {
                    "Re-allocating model shards across ${healthyNodes.size} active device(s)…"
                } else {
                    "Computing layer split across ${healthyNodes.size} device(s)…"
                }
            )
        }

        val measuredMap = healthyNodes.filter { it.measuredLayerExecMs > 0.05 }.associate { it.nodeId to it.measuredLayerExecMs }
        val rawPlan = ShardPlanner.computePlan(
            nodes = liveCaps,
            model = model,
            requestedContextTokens = current.settings.maxContextTokens,
            isFailoverMode = isFailover,
            maxDevices = current.clusterConfig.maxDevices,
            measuredLayerExecMsByNode = measuredMap
        )
        val baseAssignments = overrideAssignments?.takeIf { it.isNotEmpty() } ?: rawPlan.assignments
        val realBackbonePath = partitioner.resolveRealLlamaBackbonePath(model)
        val useRealDistributedLlama = realBackbonePath != null && NativeInferenceBridge.isNativeLoaded

        // Pre-flight feasibility gate (for MoE models, allow PP+EP sharding even if whole-layer PP cannot split evenly)
        val epPreflightManifest = if (model.isMoeModel && model.expertCount >= 4 && liveCaps.isNotEmpty()) {
            EpPlacementPlanner.computeManifest(
                model = model,
                shardPlan = rawPlan,
                devices = liveCaps,
                mode = if (liveCaps.size > 1) EpExecutionMode.ADAPTIVE else EpExecutionMode.LOCAL_ONLY
            )
        } else null
        val feasibleUnderPpOrEp = rawPlan.feasible || (epPreflightManifest != null && epPreflightManifest.fitsInClusterRam)
        val capById = liveCaps.associateBy { it.nodeId }
        val overrideExceedsRam = overrideAssignments != null && overrideAssignments.any { a ->
            val cap = capById[a.nodeId] ?: return@any false
            val safeCap = ShardPlanner.safePhysicalRamBudgetBytes(cap.role, cap.availableRamBytes)
            a.estimatedRamBytes > safeCap
        }
        if (useRealDistributedLlama && (!feasibleUnderPpOrEp || overrideExceedsRam)) {
            val reqBytes = baseAssignments.sumOf { it.estimatedRamBytes }
            val usableBytes = liveCaps.sumOf { cap ->
                ShardPlanner.safePhysicalRamBudgetBytes(cap.role, cap.availableRamBytes)
            }
            val breakdown = liveCaps.joinToString(", ") {
                "${it.deviceName}: ${ShardPlanner.formatGb(it.availableRamBytes)} free"
            }
            val msg = epPreflightManifest?.takeIf { !it.fitsInClusterRam }?.constraintReport
                ?: ("${model.modelName} needs ~${ShardPlanner.formatGb(reqBytes)} across the cluster, " +
                    "but your ${liveCaps.size} phone(s) currently have ~${ShardPlanner.formatGb(usableBytes)} safe RAM " +
                    "($breakdown). Connect another phone, close background apps, or select a smaller model.")
            deviceRegistry.updateAllNodes { node ->
                if (node.isOnline) node.copy(connectionState = NodeConnectionState.AUTHENTICATED, transferProgress = 0f) else node
            }
            _state.update { s ->
                val alert = ClusterAlert(
                    id = "oom-preflight",
                    severity = AlertSeverity.CRITICAL,
                    title = "Insufficient Cluster RAM for ${model.modelName}",
                    message = msg
                )
                s.copy(
                    stage = ClusterStage.PAIRING,
                    distributionProgress = 0f,
                    shardPlan = rawPlan,
                    nodes = deviceRegistry.getNodes(),
                    alerts = s.alerts.filterNot { it.id in distAlertIds } + alert,
                    statusBanner = "Insufficient RAM for ${model.modelName}"
                )
            }
            return false
        }

        if (useRealDistributedLlama && realBackbonePath != null) {
            // ---- REAL DISTRIBUTED ggml-rpc + mTLS 1.3 PATH ----
            val rpcAssignments = baseAssignments.map { a ->
                if (a.role == DeviceRole.WORKER) {
                    a.copy(transferBytes = 0L, expectedSha256 = "ggml-rpc")
                } else {
                    a
                }
            }
            val plan = rawPlan.copy(assignments = rpcAssignments)

            deviceRegistry.updateAllNodes { node ->
                val a = rpcAssignments.find { it.nodeId == node.nodeId }
                if (a != null) {
                    node.copy(
                        participationMode = NodeParticipationMode.ACTIVE,
                        shardAssignment = a,
                        connectionState = NodeConnectionState.RECEIVING_SHARD,
                        transferProgress = 0f,
                        shardVerifiedSha256 = false
                    )
                } else if (node.role == DeviceRole.WORKER && node.isOnline) {
                    node.copy(
                        participationMode = NodeParticipationMode.IDLE_STANDBY,
                        shardAssignment = null,
                        transferProgress = 0f,
                        shardVerifiedSha256 = false,
                        connectionState = NodeConnectionState.AUTHENTICATED
                    )
                } else {
                    node
                }
            }

            _state.update { state ->
                state.copy(
                    shardPlan = plan,
                    settings = state.settings.copy(maxContextTokens = plan.recommendedContextTokens),
                    nodes = deviceRegistry.getNodes(),
                    statusBanner = "Preparing encrypted ggml-rpc tunnels for ${model.modelName}…"
                )
            }

            val workerAssignments = rpcAssignments
                .filter { it.role == DeviceRole.WORKER }
                .sortedBy { it.startLayer }
            val epoch = planEpochSeq.getAndIncrement()

            val rpcReadyList = coroutineScope {
                workerAssignments.map { assign ->
                    async {
                        val link = workerLinks[assign.nodeId] ?: return@async null
                        val ok = provisionWorkerShard(
                            clusterId = current.clusterId,
                            model = model,
                            modelFile = null,
                            assignment = assign,
                            link = link,
                            identity = identity,
                            planEpoch = epoch
                        )
                        if (!ok || link.rpcTlsPort <= 0) return@async null
                        val proxy = TlsRpcTunnel.PrimaryRpcTlsProxy(
                            tlsIdentity = identity,
                            workerHost = link.host,
                            workerRpcTlsPort = link.rpcTlsPort,
                            workerCertFingerprint = link.certFingerprint
                        )
                        proxy.start(scope)
                        link.rpcProxy = proxy
                        Triple(assign, proxy.localEndpoint, assign.layerCount.toFloat())
                    }
                }.awaitAll()
            }

            var activeRpcPlan = plan
            var activeRpcAssignments = rpcAssignments
            var activeWorkerAssignments = workerAssignments
            var activeRpcTriples = rpcReadyList.filterNotNull()

            if (workerAssignments.isNotEmpty() && rpcReadyList.any { it == null }) {
                val readyIds = activeRpcTriples.map { it.first.nodeId }.toSet()
                val failedAssignments = workerAssignments.filterNot { it.nodeId in readyIds }
                for (fa in failedAssignments) {
                    workerLinks[fa.nodeId]?.let { fl ->
                        runCatching { fl.rpcProxy?.close() }
                        fl.rpcProxy = null
                        runCatching { fl.sendControl(ControlMessage.ClusterNotice("DISTRIBUTION_ABORTED", "RPC setup failed — excluded from this run")) }
                    }
                    updateNodeState(fa.nodeId) { it.copy(connectionState = NodeConnectionState.AUTHENTICATED, transferProgress = 0f, shardAssignment = null) }
                }

                // Partial-cluster fallback when >=1 worker succeeded and surviving nodes still fit the model
                val survivingCaps = liveCaps.filter { c -> c.role == DeviceRole.PRIMARY || c.nodeId in readyIds }
                val fallbackPlan = if (activeRpcTriples.isNotEmpty()) {
                    ShardPlanner.computePlan(
                        nodes = survivingCaps,
                        model = model,
                        requestedContextTokens = current.settings.maxContextTokens,
                        isFailoverMode = true,
                        maxDevices = current.clusterConfig.maxDevices,
                        measuredLayerExecMsByNode = measuredMap
                    )
                } else null

                if (fallbackPlan != null && fallbackPlan.feasible) {
                    activeRpcAssignments = fallbackPlan.assignments.map { a ->
                        if (a.role == DeviceRole.WORKER) a.copy(transferBytes = 0L, expectedSha256 = "ggml-rpc") else a
                    }
                    activeRpcPlan = fallbackPlan.copy(assignments = activeRpcAssignments)
                    activeWorkerAssignments = activeRpcAssignments.filter { it.role == DeviceRole.WORKER }.sortedBy { it.startLayer }
                    val proxyByNodeId = activeRpcTriples.associateBy { it.first.nodeId }
                    activeRpcTriples = activeWorkerAssignments.mapNotNull { wa ->
                        val prev = proxyByNodeId[wa.nodeId] ?: return@mapNotNull null
                        Triple(wa, prev.second, wa.layerCount.coerceAtLeast(1).toFloat())
                    }
                    _state.update { s ->
                        s.copy(
                            shardPlan = activeRpcPlan,
                            settings = s.settings.copy(maxContextTokens = activeRpcPlan.recommendedContextTokens),
                            statusBanner = "Continuing on ${activeRpcAssignments.size} healthy device(s)…"
                        )
                    }
                } else {
                    for (link in workerLinks.values) {
                        runCatching { link.rpcProxy?.close() }
                        link.rpcProxy = null
                    }
                    val errMsg = "One or more workers failed to initialize encrypted ggml-rpc server"
                    for (link in workerLinks.values) {
                        runCatching { link.sendControl(ControlMessage.ClusterNotice("DISTRIBUTION_ABORTED", errMsg)) }
                    }
                    deviceRegistry.updateAllNodes { node ->
                        if (node.isOnline) node.copy(connectionState = NodeConnectionState.AUTHENTICATED, transferProgress = 0f) else node
                    }
                    _state.update {
                        val alert = ClusterAlert(
                            id = "dist-load-failed",
                            severity = AlertSeverity.CRITICAL,
                            title = "Worker RPC Setup Failed",
                            message = errMsg
                        )
                        it.copy(
                            stage = ClusterStage.PAIRING,
                            distributionProgress = 0f,
                            nodes = deviceRegistry.getNodes(),
                            alerts = it.alerts.filterNot { a -> a.id in distAlertIds } + alert,
                            statusBanner = "Worker RPC setup failed"
                        )
                    }
                    return false
                }
            }

            val rpcEndpoints = activeRpcTriples.map { it.second }.toTypedArray()
            val tensorSplit = activeRpcTriples.map { it.third }.toFloatArray()
            val remoteLayerCount = activeRpcTriples.sumOf { it.first.layerCount }

            val primaryAssign = activeRpcAssignments.firstOrNull { it.role == DeviceRole.PRIMARY }
            val lowRamMode = if (rpcEndpoints.isNotEmpty()) {
                false
            } else if (primaryAssign != null) {
                primaryLiveRam < (primaryAssign.estimatedRamBytes + 700_000_000L)
            } else {
                true
            }
            val effectiveCtx = activeRpcPlan.recommendedContextTokens.coerceIn(512, model.contextLength.coerceAtLeast(512))
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

            _state.update {
                it.copy(
                    distributionProgress = 0.05f,
                    statusBanner = "Distributing ${model.modelName} layers across ${1 + rpcEndpoints.size} device(s)…"
                )
            }

            // Expert Parallelism (EP): extend existing PP with distributed MoE experts for MoE models only.
            var epModeVal = 0
            var epManifestJson = ""
            if (model.isMoeModel && model.expertCount >= 4) {
                val capByNode = liveCaps.associateBy { it.nodeId }
                val orderedEpCaps = buildList {
                    liveCaps.firstOrNull { it.role == DeviceRole.PRIMARY }?.let { add(it) }
                    for ((assign, _, _) in activeRpcTriples) {
                        capByNode[assign.nodeId]?.let { add(it) }
                    }
                }
                if (orderedEpCaps.isNotEmpty()) {
                    val epMode = if (orderedEpCaps.size > 1) EpExecutionMode.ADAPTIVE else EpExecutionMode.LOCAL_ONLY
                    val epManifest = EpPlacementPlanner.computeManifest(
                        model = model,
                        shardPlan = activeRpcPlan,
                        devices = orderedEpCaps,
                        mode = epMode
                    )
                    if (!epManifest.fitsInClusterRam) {
                        for (link in workerLinks.values) {
                            runCatching { link.rpcProxy?.close() }
                            link.rpcProxy = null
                        }
                        activeEpDeviceOrder = emptyList()
                        _state.update {
                            val alert = ClusterAlert(
                                id = "ep-ram-insufficient",
                                severity = AlertSeverity.CRITICAL,
                                title = "Insufficient Cluster RAM for MoE Model",
                                message = epManifest.constraintReport
                            )
                            it.copy(
                                stage = ClusterStage.PAIRING,
                                distributionProgress = 0f,
                                nodes = deviceRegistry.getNodes(),
                                alerts = it.alerts.filterNot { a -> a.id in distAlertIds || a.id == "ep-ram-insufficient" } + alert,
                                statusBanner = "Model exceeds safe per-device RAM for EP"
                            )
                        }
                        return false
                    }
                    epModeVal = epManifest.mode.nativeValue
                    epManifestJson = epManifest.toNativeJson()
                    activeEpDeviceOrder = epManifest.deviceOrder
                    android.util.Log.i("EdgeMeshCluster", "EP enabled (${epManifest.mode}): ${epManifest.constraintReport}")
                }
            } else {
                activeEpDeviceOrder = emptyList()
            }

            val llamaLoaded = NativeInferenceBridge.loadRealLlamaModelDistributed(
                modelPath = realBackbonePath,
                nCtx = effectiveCtx,
                nThreads = threads,
                rpcEndpoints = rpcEndpoints,
                remoteLayerCount = remoteLayerCount,
                tensorSplit = tensorSplit,
                useQ8KvCache = true,
                lowRamMode = lowRamMode,
                progressCallback = { p ->
                    val clamped = p.coerceIn(0f, 1f)
                    val pct = (clamped * 100).toInt()
                    _state.update { s ->
                        s.copy(
                            distributionProgress = clamped,
                            statusBanner = "Distributing ${model.modelName} ($pct%)…"
                        )
                    }
                    for (assign in activeWorkerAssignments) {
                        updateNodeState(assign.nodeId) { it.copy(transferProgress = clamped) }
                    }
                    !distributionCancelled
                },
                epMode = epModeVal,
                epManifestJson = epManifestJson
            )
            if (llamaLoaded) {
                NativeInferenceBridge.resetRealLlamaKvCache()
            } else {
                activeEpDeviceOrder = emptyList()
            }
            hasActiveLlamaBackbone = llamaLoaded
            val loadErr = if (!llamaLoaded) NativeInferenceBridge.getLastRealLlamaError() else ""

            if (!llamaLoaded) {
                for (link in workerLinks.values) {
                    runCatching { link.rpcProxy?.close() }
                    link.rpcProxy = null
                }
                val wasCancelled = distributionCancelled
                val errMsg = when {
                    wasCancelled -> "Model distribution cancelled by user"
                    loadErr.isNotBlank() -> loadErr
                    else -> "Insufficient cluster RAM or connection dropped while distributing ${model.modelName}"
                }
                for (link in workerLinks.values) {
                    runCatching { link.sendControl(ControlMessage.ClusterNotice("DISTRIBUTION_ABORTED", errMsg)) }
                }
                deviceRegistry.updateAllNodes { node ->
                    if (node.isOnline) {
                        node.copy(
                            transferProgress = 0f,
                            shardVerifiedSha256 = false,
                            connectionState = NodeConnectionState.AUTHENTICATED
                        )
                    } else node
                }
                _state.update { s ->
                    val updatedAlerts = if (wasCancelled) {
                        s.alerts.filterNot { it.id in distAlertIds }
                    } else {
                        val alertTitle = when {
                            errMsg.contains("RPC", ignoreCase = true) ||
                                errMsg.contains("disconnect", ignoreCase = true) ||
                                errMsg.contains("connection", ignoreCase = true) ->
                                "Worker Connection Interrupted"
                            errMsg.contains("RAM", ignoreCase = true) ||
                                errMsg.contains("memory", ignoreCase = true) ->
                                "Insufficient Cluster RAM"
                            else -> "Model Load Failed"
                        }
                        val alert = ClusterAlert(
                            id = "dist-load-failed",
                            severity = AlertSeverity.CRITICAL,
                            title = alertTitle,
                            message = errMsg
                        )
                        s.alerts.filterNot { it.id in distAlertIds } + alert
                    }
                    s.copy(
                        stage = ClusterStage.PAIRING,
                        distributionProgress = 0f,
                        nodes = deviceRegistry.getNodes(),
                        alerts = updatedAlerts,
                        statusBanner = if (wasCancelled) "Distribution cancelled" else "Load failed for ${model.modelName}"
                    )
                }
                return false
            }

            updateNodeState(primaryNodeId) {
                it.copy(
                    shardAssignment = primaryAssign,
                    transferProgress = 1f,
                    shardVerifiedSha256 = true,
                    connectionState = NodeConnectionState.READY
                )
            }
            for (assign in activeWorkerAssignments) {
                updateNodeState(assign.nodeId) {
                    it.copy(
                        shardAssignment = assign,
                        transferProgress = 1f,
                        shardVerifiedSha256 = true,
                        connectionState = NodeConnectionState.READY
                    )
                }
            }

            if (isFailover || activeRpcAssignments.size >= savedTopologyAssignments.size) {
                savedTopologyAssignments = activeRpcAssignments
            }
            conversationTokens.clear()

            _state.update { s ->
                s.copy(
                    stage = ClusterStage.READY,
                    distributionProgress = 1f,
                    shardPlan = activeRpcPlan,
                    nodes = deviceRegistry.getNodes(),
                    health = s.health.copy(
                        activeNodeCount = activeRpcAssignments.size,
                        peakNodeEstimatedRamBytes = activeRpcPlan.peakEstimatedRamBytes,
                        kvCachedTokens = 0,
                        kvMaxTokens = effectiveCtx
                    ),
                    statusBanner = if (isFailover) {
                        "Failover complete! ${activeRpcAssignments.size}-node distributed cluster ready"
                    } else {
                        "Cluster ready (${activeRpcAssignments.size} device(s), ${model.layerCount} layers distributed via mTLS ggml-rpc)"
                    }
                )
            }
            persistCoordinatorProgress()
            return true
        }

        // ---- DEMO / SYNTHETIC TESTBED PATH (when no real >20 MB GGUF file is downloaded) ----
        val modelFile = partitioner.ensureModelFileMaterialized(model)
        if (!modelFile.exists()) return false
        val verifiedAssignments = partitioner.attachShardChecksums(modelFile, baseAssignments)
        val plan = rawPlan.copy(assignments = verifiedAssignments)

        deviceRegistry.updateAllNodes { node ->
            val a = verifiedAssignments.find { it.nodeId == node.nodeId }
            if (a != null) {
                node.copy(
                    participationMode = NodeParticipationMode.ACTIVE,
                    shardAssignment = a,
                    connectionState = NodeConnectionState.RECEIVING_SHARD,
                    transferProgress = 0f,
                    shardVerifiedSha256 = false
                )
            } else if (node.role == DeviceRole.WORKER && node.isOnline) {
                node.copy(
                    participationMode = NodeParticipationMode.IDLE_STANDBY,
                    shardAssignment = null,
                    transferProgress = 0f,
                    shardVerifiedSha256 = false,
                    connectionState = NodeConnectionState.AUTHENTICATED
                )
            } else {
                node
            }
        }

        _state.update { state ->
            state.copy(
                shardPlan = plan,
                settings = state.settings.copy(maxContextTokens = plan.recommendedContextTokens),
                nodes = deviceRegistry.getNodes()
            )
        }

        val primaryAssignment = verifiedAssignments.first { it.role == DeviceRole.PRIMARY }
        val primaryShardFile = partitioner.materializePrimaryShard(modelFile, primaryAssignment).getOrElse { err ->
            _state.update {
                it.copy(
                    stage = ClusterStage.ERROR,
                    statusBanner = "Primary shard preparation failed: ${err.message}"
                )
            }
            return false
        }

        primaryNativeHandle = NativeInferenceBridge.loadShardMmap(
            shardPath = primaryShardFile.absolutePath,
            startLayer = primaryAssignment.startLayer,
            endLayer = primaryAssignment.endLayer,
            hiddenDim = model.embeddingLength,
            maxContextTokens = plan.recommendedContextTokens
        )

        updateNodeState(primaryNodeId) {
            it.copy(
                transferProgress = 1f,
                shardVerifiedSha256 = primaryNativeHandle > 0L,
                connectionState = if (primaryNativeHandle > 0L) NodeConnectionState.READY else NodeConnectionState.FAILED
            )
        }

        val workerAssignments = verifiedAssignments.filter { it.role == DeviceRole.WORKER }
        val epoch = planEpochSeq.getAndIncrement()
        val results = coroutineScope {
            workerAssignments.map { assignment ->
                async {
                    val link = workerLinks[assignment.nodeId] ?: return@async false
                    provisionWorkerShard(
                        clusterId = current.clusterId,
                        model = model,
                        modelFile = modelFile,
                        assignment = assignment,
                        link = link,
                        identity = identity,
                        planEpoch = epoch
                    )
                }
            }.awaitAll()
        }

        val allOk = primaryNativeHandle > 0L && results.all { it }
        if (allOk && (isFailover || verifiedAssignments.size >= savedTopologyAssignments.size)) {
            savedTopologyAssignments = verifiedAssignments
        }
        conversationTokens.clear()

        _state.update { s ->
            s.copy(
                stage = if (allOk) ClusterStage.READY else ClusterStage.ERROR,
                health = s.health.copy(
                    activeNodeCount = verifiedAssignments.size,
                    peakNodeEstimatedRamBytes = plan.peakEstimatedRamBytes,
                    kvCachedTokens = 0,
                    kvMaxTokens = plan.recommendedContextTokens
                ),
                statusBanner = if (allOk) {
                    if (isFailover) {
                        "Failover complete! ${verifiedAssignments.size}-node cluster verified & ready to resume"
                    } else {
                        "Cluster ready (${verifiedAssignments.size} devices, ${model.layerCount} layers SHA-256 verified)"
                    }
                } else {
                    "One or more model shards failed SHA-256 verification"
                }
            )
        }
        if (allOk) persistCoordinatorProgress()
        return allOk
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            NativeInferenceBridge.unloadRealLlamaModel()
            hasActiveLlamaBackbone = false
            val h = primaryNativeHandle
            primaryNativeHandle = -1L
            if (h > 0L) NativeInferenceBridge.unloadShard(h)
            for (link in workerLinks.values) {
                runCatching { link.rpcProxy?.close() }
                link.rpcProxy = null
            }
            val modelName = _state.value.selectedModel?.modelName ?: "model"
            val detail = when (t) {
                is OutOfMemoryError -> "Out of memory while preparing $modelName. Connect another phone or choose a smaller model."
                else -> "Distribution aborted: ${t.message ?: t.javaClass.simpleName}"
            }
            for (link in workerLinks.values) {
                runCatching { link.sendControl(ControlMessage.ClusterNotice("DISTRIBUTION_ABORTED", detail)) }
            }
            deviceRegistry.updateAllNodes { node ->
                if (node.isOnline) node.copy(connectionState = NodeConnectionState.AUTHENTICATED, transferProgress = 0f) else node
            }
            _state.update { s ->
                val alert = ClusterAlert(
                    id = "dist-error",
                    severity = AlertSeverity.CRITICAL,
                    title = "Model Distribution Failed",
                    message = detail
                )
                s.copy(
                    stage = ClusterStage.PAIRING,
                    distributionProgress = 0f,
                    nodes = deviceRegistry.getNodes(),
                    alerts = s.alerts.filterNot { it.id in setOf("oom-preflight", "dist-load-failed", "dist-error") } + alert,
                    statusBanner = "Model distribution failed"
                )
            }
            return false
        }
    }

    /**
     * Distributed Inference Loop (FR-08, FR-09, FR-10, system_design.md §3 & §5 Phase 2):
     * 1. Tokenizes delta prompt (reusing prior multi-turn KV-cache without recomputing history)
     * 2. Executes Chunked Prefill Pipelining across Primary -> Worker 1 -> Worker 2 -> Primary
     * 3. Runs autoregressive decode loop over TLS 1.3 Port B (8 KB FP16 or 4 KB INT8 hops)
     * 4. Streams decoded tokens + live TPS & hop latency metrics to Compose Chat UI
     */
    fun sendPrompt(prompt: String) {
        val current = _state.value
        val stagedAttachments = current.pendingAttachments
        val cleanPrompt = prompt.trim().ifBlank {
            if (stagedAttachments.isNotEmpty()) "Analyze and summarize the attached file(s)." else ""
        }
        if (cleanPrompt.isEmpty() || current.isGenerating) return
        val model = current.selectedModel ?: return
        if (!hasActiveLlamaBackbone && primaryNativeHandle <= 0L) return

        val userMsg = ChatMessage(
            id = UUID.randomUUID().toString(),
            isUser = true,
            text = cleanPrompt,
            timestampMs = System.currentTimeMillis(),
            attachments = stagedAttachments,
            modelNameUsed = model.modelName
        )
        val assistantMsgId = UUID.randomUUID().toString()
        val assistantPlaceholder = ChatMessage(
            id = assistantMsgId,
            isUser = false,
            text = "",
            timestampMs = System.currentTimeMillis(),
            isStreaming = true,
            participatingNodes = current.nodes.count { it.connectionState == NodeConnectionState.READY || it.connectionState == NodeConnectionState.PROCESSING }.coerceAtLeast(1),
            modelNameUsed = model.modelName
        )

        _state.update {
            it.copy(
                stage = ClusterStage.INFERRING,
                isGenerating = true,
                pendingAttachments = emptyList(),
                messages = it.messages + userMsg + assistantPlaceholder
            )
        }

        inferenceJob = scope.launch {
            val tokenizer = EdgeMeshTokenizer(model.embeddingLength)
            val settings = _state.value.settings
            val precision = settings.activationPrecision
            val useInt8 = precision == ActivationPrecision.INT8

            try {
                val activeOrderedNodes = _state.value.nodes
                    .filter { it.isActiveParticipant && it.shardAssignment != null }
                    .sortedBy { it.shardAssignment?.startLayer ?: Int.MAX_VALUE }
                val orderedWorkers = activeOrderedNodes
                    .filter { it.role == DeviceRole.WORKER }
                    .mapNotNull { workerLinks[it.nodeId] }

                if (hasActiveLlamaBackbone && NativeInferenceBridge.isNativeLoaded) {
                    // ---- REAL llama.cpp GGUF Inference (distributed via ggml-rpc over mTLS 1.3 or single-device) ----
                    val orderedWorkerIds = orderedWorkers.map { it.nodeId }.toSet()
                    setActiveWorkersConnectionState(orderedWorkerIds, NodeConnectionState.PROCESSING)
                    broadcastInferenceStatusToWorkers(
                        workers = orderedWorkers,
                        status = ControlMessage.InferenceStatusSync(
                            isGenerating = true,
                            phase = "PREFILL",
                            modelName = model.modelName,
                            turnTokensGenerated = 0,
                            totalTokensProcessed = primaryTokensProcessed,
                            currentTps = 0.0,
                            avgStepMs = 0.0,
                            kvCachedTokens = _state.value.health.kvCachedTokens,
                            kvMaxTokens = settings.maxContextTokens,
                            activeNodes = activeOrderedNodes.size
                        )
                    )

                    val historyMessages = _state.value.messages.filter { msg ->
                        msg.id != assistantMsgId &&
                            (msg.text.isNotBlank() || msg.attachments.isNotEmpty()) &&
                            !msg.text.startsWith("[Generation paused:")
                    }
                    val roleList = mutableListOf<String>()
                    val contentList = mutableListOf<String>()
                    if (model.systemPromptPersona.isNotBlank()) {
                        roleList += "system"
                        contentList += model.systemPromptPersona
                    }
                    for (msg in historyMessages) {
                        roleList += if (msg.isUser) "user" else "assistant"
                        if (msg.isUser && msg.attachments.isNotEmpty()) {
                            val attBlocks = msg.attachments.joinToString("\n\n") { it.extractedContext }
                            contentList += "$attBlocks\n\nUser request: ${msg.text}"
                        } else if (!msg.isUser) {
                            contentList += msg.rawKvContent.ifBlank { msg.text }
                        } else {
                            contentList += msg.text
                        }
                    }
                    val roles = roleList.toTypedArray()
                    val contents = contentList.toTypedArray()

                    val rawBuilder = StringBuilder()
                    var firstTokenAtNs = 0L
                    var lastUiEmitNs = 0L
                    var lastWorkerSyncNs = 0L

                    val llamaStats = NativeInferenceBridge.generateRealLlamaStream(
                        roles = roles,
                        contents = contents,
                        temperature = settings.temperature,
                        topP = settings.topP,
                        maxNewTokens = settings.maxNewTokens
                    ) { piece, genCount, kvUsed ->
                        if (!isActive) return@generateRealLlamaStream false
                        val nowNs = System.nanoTime()
                        if (firstTokenAtNs == 0L) firstTokenAtNs = nowNs

                        rawBuilder.append(piece)
                        primaryTokensProcessed++

                        val decodeElapsedSec = ((nowNs - firstTokenAtNs) / 1e9).coerceAtLeast(0.005)
                        val tps = genCount / decodeElapsedSec

                        // Coalesce UI state updates to ~16 Hz (60 ms) so Compose LazyColumn scrolling never stalls!
                        if (genCount == 1 || (nowNs - lastUiEmitNs) >= 60_000_000L) {
                            lastUiEmitNs = nowNs
                            val cleanedText = stripThinkTags(rawBuilder.toString())

                            val liveNodeCount = _state.value.nodes.count {
                                it.connectionState == NodeConnectionState.READY || it.connectionState == NodeConnectionState.PROCESSING
                            }.coerceAtLeast(1)

                            val sample = PerformanceSample(
                                timestampMs = System.currentTimeMillis(),
                                tokensPerSecond = tps,
                                hopLatencyMs = 0.0,
                                computeLatencyMs = (1000.0 / tps.coerceAtLeast(0.5))
                            )

                            _state.update { s ->
                                s.copy(
                                    messages = s.messages.map { m ->
                                        if (m.id == assistantMsgId) {
                                            m.copy(
                                                text = cleanedText,
                                                isStreaming = true,
                                                tokensGenerated = genCount,
                                                tokensPerSecond = tps,
                                                avgHopLatencyMs = 0.0,
                                                participatingNodes = liveNodeCount
                                            )
                                        } else m
                                    },
                                    perfHistory = if (genCount % 4 == 0) (s.perfHistory + sample).takeLast(48) else s.perfHistory,
                                    health = s.health.copy(
                                        currentTps = tps,
                                        lastHopLatencyMs = 0.0,
                                        kvCachedTokens = kvUsed,
                                        kvMaxTokens = settings.maxContextTokens,
                                        thermalCooldownMs = thermalCooldownMs
                                    )
                                )
                            }
                        }

                        // Stream live generation progress (~4 Hz) asynchronously to connected Workers
                        if (orderedWorkers.isNotEmpty() && (genCount == 1 || (nowNs - lastWorkerSyncNs) >= 250_000_000L)) {
                            lastWorkerSyncNs = nowNs
                            val liveNodeCount = _state.value.nodes.count {
                                it.connectionState == NodeConnectionState.READY || it.connectionState == NodeConnectionState.PROCESSING
                            }.coerceAtLeast(1)
                            broadcastInferenceStatusToWorkers(
                                workers = orderedWorkers,
                                status = ControlMessage.InferenceStatusSync(
                                    isGenerating = true,
                                    phase = "DECODING",
                                    modelName = model.modelName,
                                    turnTokensGenerated = genCount,
                                    totalTokensProcessed = primaryTokensProcessed,
                                    currentTps = tps,
                                    avgStepMs = (1000.0 / tps.coerceAtLeast(0.1)),
                                    kvCachedTokens = kvUsed,
                                    kvMaxTokens = settings.maxContextTokens,
                                    activeNodes = liveNodeCount
                                )
                            )
                        }
                        true
                    }

                    val nativeErr = if (llamaStats.success) "" else NativeInferenceBridge.getLastRealLlamaError()
                    val isRpcFailure = !llamaStats.success && nativeErr.contains("RPC_WORKER_FAILED", ignoreCase = true)

                    val rawFullText = rawBuilder.toString()
                    val finalText = stripThinkTags(rawFullText).trim()
                    val rawKvSnapshot = if (rawFullText != finalText && (rawFullText.length - finalText.length) <= 600) {
                        rawFullText
                    } else {
                        ""
                    }
                    val totalDecodeSec = if (firstTokenAtNs > 0L) {
                        ((System.nanoTime() - firstTokenAtNs) / 1e9).coerceAtLeast(0.01)
                    } else 0.01
                    val finalTps = llamaStats.generatedTokens / totalDecodeSec
                    val prefillSec = (llamaStats.ttftMs / 1000.0).coerceAtLeast(0.005)
                    val prefillTps = (llamaStats.promptTokens - llamaStats.kvCacheHitTokens).coerceAtLeast(1) / prefillSec

                    val finalParticipatingNodes = _state.value.nodes.count {
                        it.connectionState == NodeConnectionState.READY || it.connectionState == NodeConnectionState.PROCESSING
                    }.coerceAtLeast(1)

                    setActiveWorkersConnectionState(orderedWorkerIds, NodeConnectionState.READY)
                    broadcastInferenceStatusToWorkers(
                        workers = orderedWorkers,
                        status = ControlMessage.InferenceStatusSync(
                            isGenerating = false,
                            phase = "IDLE",
                            modelName = model.modelName,
                            turnTokensGenerated = llamaStats.generatedTokens,
                            totalTokensProcessed = primaryTokensProcessed,
                            currentTps = finalTps,
                            avgStepMs = if (finalTps > 0.0) (1000.0 / finalTps) else 0.0,
                            kvCachedTokens = llamaStats.promptTokens + llamaStats.generatedTokens,
                            kvMaxTokens = settings.maxContextTokens,
                            activeNodes = finalParticipatingNodes
                        )
                    )

                    updateChatMessage(assistantMsgId) {
                        it.copy(
                            text = when {
                                isRpcFailure && finalText.isNotBlank() ->
                                    "$finalText\n\n[Generation paused: remote worker RPC link lost]"
                                isRpcFailure -> "[Generation paused: remote worker RPC link lost]"
                                else -> finalText.ifBlank {
                                    if (llamaStats.success) "(Empty response)" else "[Model error: ${nativeErr.ifBlank { "unknown" }}]"
                                }
                            },
                            isStreaming = false,
                            tokensGenerated = llamaStats.generatedTokens,
                            tokensPerSecond = finalTps,
                            ttftMs = llamaStats.ttftMs,
                            avgHopLatencyMs = 0.0,
                            participatingNodes = finalParticipatingNodes,
                            kvCacheHitTokens = llamaStats.kvCacheHitTokens,
                            rawKvContent = rawKvSnapshot
                        )
                    }

                    _state.update {
                        it.copy(
                            stage = if (llamaStats.success) ClusterStage.READY else ClusterStage.ERROR,
                            isGenerating = false,
                            activePipelineHopIndex = -1,
                            statusBanner = if (isRpcFailure) {
                                "Worker RPC link failed — paused prompt for cluster recovery"
                            } else it.statusBanner,
                            health = it.health.copy(
                                currentTps = finalTps,
                                prefillTps = prefillTps,
                                kvCachedTokens = llamaStats.promptTokens + llamaStats.generatedTokens
                            )
                        )
                    }
                    interruptedPrompt = if (isRpcFailure) cleanPrompt else null
                    persistCoordinatorProgress()
                    reconcileDeferredTopologyIfNeeded()
                    return@launch
                }

                val kvBeforeTurn = conversationTokens.size
                val deltaTokens = tokenizer.tokenize(cleanPrompt)
                val historyTurns = _state.value.messages.count { it.isUser }

                // ---- Phase A: Chunked Prefill Pipelining (micro-batching chunks of 64 tokens) ----
                val prefillStartNs = System.nanoTime()
                val chunkSize = settings.prefillChunkSize.coerceIn(16, 128)
                var pos = kvBeforeTurn
                var offset = 0
                var hopLatencySumMs = 0.0
                var hopMeasurements = 0

                while (offset < deltaTokens.size) {
                    val end = minOf(offset + chunkSize, deltaTokens.size)
                    val chunk = deltaTokens.copyOfRange(offset, end)
                    // Pipeline chunk through Primary -> Worker 1 -> Worker 2 (capped at 4 tokens per native pass for fast mobile demo responsiveness)
                    val effectiveChunkLen = chunk.size.coerceAtMost(4)
                    val embedded = tokenizer.embedTokens(
                        chunk.copyOf(effectiveChunkLen),
                        startSeqPos = pos,
                        precision = precision
                    )
                    val (finalHidden, hopMs) = executePipelineRing(
                        inputActivation = embedded,
                        seqPos = pos,
                        chunkLen = effectiveChunkLen,
                        hiddenDim = model.embeddingLength,
                        precision = precision,
                        isPrefillChunk = true,
                        orderedWorkers = orderedWorkers
                    )
                    if (finalHidden.isEmpty()) throw IllegalStateException("Pipeline hop interrupted during prefill")
                    hopLatencySumMs += hopMs
                    hopMeasurements++
                    pos += chunk.size
                    offset = end
                }
                conversationTokens.addAll(deltaTokens.toList())
                val prefillElapsedSec = ((System.nanoTime() - prefillStartNs) / 1e9).coerceAtLeast(0.001)
                val prefillTps = deltaTokens.size / prefillElapsedSec
                val ttftMs = (System.nanoTime() - prefillStartNs) / 1_000_000.0

                // ---- Phase B: Autoregressive Token Decode Loop across Star-Ring ----
                val tokenPlan = tokenizer.buildResponseTokenPlan(
                    prompt = cleanPrompt,
                    historyTurns = historyTurns,
                    model = model,
                    activeNodes = activeOrderedNodes,
                    kvCachedBeforeTurn = kvBeforeTurn,
                    temperature = settings.temperature,
                    topP = settings.topP
                ).take(settings.maxNewTokens)

                val decodeStartNs = System.nanoTime()
                val sb = StringBuilder()
                var lastTokenId = deltaTokens.lastOrNull() ?: 1
                var generated = 0

                for (tokText in tokenPlan) {
                    if (!isActive) break

                    // Thermal throttling inter-token cooldown (FR-13 / system_design.md §6)
                    val cooldown = thermalCooldownMs
                    if (cooldown > 0L) delay(cooldown)

                    val stepStartNs = System.nanoTime()
                    val singleEmbed = tokenizer.embedTokens(
                        tokenIds = intArrayOf(lastTokenId),
                        startSeqPos = pos,
                        precision = precision
                    )

                    val (finalHidden, hopMs) = executePipelineRing(
                        inputActivation = singleEmbed,
                        seqPos = pos,
                        chunkLen = 1,
                        hiddenDim = model.embeddingLength,
                        precision = precision,
                        isPrefillChunk = false,
                        orderedWorkers = orderedWorkers
                    )

                    lastTokenId = tokenizer.sampleNextTokenEnergy(
                        finalActivationBytes = finalHidden,
                        precision = precision,
                        temperature = settings.temperature,
                        topP = settings.topP,
                        stepIndex = generated
                    )
                    conversationTokens.add(lastTokenId)
                    primaryTokensProcessed++
                    pos++
                    generated++
                    sb.append(tokText)

                    hopLatencySumMs += hopMs
                    hopMeasurements++

                    val decodeSec = ((System.nanoTime() - decodeStartNs) / 1e9).coerceAtLeast(0.001)
                    val currentTps = generated / decodeSec
                    val stepMs = (System.nanoTime() - stepStartNs) / 1_000_000.0
                    val avgHop = if (hopMeasurements > 0) hopLatencySumMs / hopMeasurements else 0.0

                    updateChatMessage(assistantMsgId) {
                        it.copy(
                            text = sb.toString(),
                            isStreaming = true,
                            tokensGenerated = generated,
                            tokensPerSecond = currentTps,
                            ttftMs = ttftMs,
                            avgHopLatencyMs = avgHop,
                            participatingNodes = activeOrderedNodes.size,
                            kvCacheHitTokens = kvBeforeTurn
                        )
                    }

                    _state.update { s ->
                        val sample = PerformanceSample(
                            timestampMs = System.currentTimeMillis(),
                            tokensPerSecond = currentTps,
                            hopLatencyMs = hopMs,
                            computeLatencyMs = (stepMs - hopMs).coerceAtLeast(0.1)
                        )
                        s.copy(
                            perfHistory = (s.perfHistory + sample).takeLast(48),
                            health = s.health.copy(
                                currentTps = currentTps,
                                prefillTps = prefillTps,
                                lastHopLatencyMs = hopMs,
                                kvCachedTokens = conversationTokens.size,
                                thermalCooldownMs = cooldown
                            )
                        )
                    }
                }

                // Finalize streamed message
                updateChatMessage(assistantMsgId) { it.copy(isStreaming = false) }
                _state.update {
                    it.copy(
                        stage = ClusterStage.READY,
                        isGenerating = false,
                        activePipelineHopIndex = -1
                    )
                }
                interruptedPrompt = null
                reconcileDeferredTopologyIfNeeded()
            } catch (e: Exception) {
                interruptedPrompt = cleanPrompt
                val workerIds = workerLinks.keys.toSet()
                setActiveWorkersConnectionState(workerIds, NodeConnectionState.READY)
                broadcastInferenceStatusToWorkers(
                    workers = workerLinks.values.toList(),
                    status = ControlMessage.InferenceStatusSync(
                        isGenerating = false,
                        phase = "IDLE",
                        modelName = model.modelName,
                        totalTokensProcessed = primaryTokensProcessed,
                        currentTps = _state.value.health.currentTps,
                        kvCachedTokens = _state.value.health.kvCachedTokens,
                        kvMaxTokens = settings.maxContextTokens
                    )
                )
                updateChatMessage(assistantMsgId) {
                    val partial = it.text.ifBlank { "" }
                    it.copy(
                        text = if (partial.isNotBlank()) "$partial\n\n[Generation paused: ${e.message}]" else "[Generation paused: ${e.message}]",
                        isStreaming = false
                    )
                }
                _state.update {
                    it.copy(
                        stage = ClusterStage.READY,
                        isGenerating = false,
                        activePipelineHopIndex = -1
                    )
                }
            }
        }
    }

    private suspend fun executePipelineRing(
        inputActivation: ByteArray,
        seqPos: Int,
        chunkLen: Int,
        hiddenDim: Int,
        precision: ActivationPrecision,
        isPrefillChunk: Boolean,
        orderedWorkers: List<WorkerLink>
    ): Pair<ByteArray, Double> {
        val useInt8 = precision == ActivationPrecision.INT8
        val nowNs = System.nanoTime()
        val shouldEmitHopUi = (nowNs - lastHopUiUpdateNs) >= 140_000_000L
        if (shouldEmitHopUi) {
            lastHopUiUpdateNs = nowNs
            _state.update { it.copy(activePipelineHopIndex = 0) }
        }

        // Hop 0: Primary native transformer layers [0..L1]
        var activation = NativeInferenceBridge.forwardLayers(
            handle = primaryNativeHandle,
            inputActivation = inputActivation,
            seqPos = seqPos,
            chunkLen = chunkLen,
            useInt8 = useInt8
        )

        var totalHopMs = 0.0
        for ((idx, worker) in orderedWorkers.withIndex()) {
            if (shouldEmitHopUi) {
                _state.update { it.copy(activePipelineHopIndex = idx + 1) }
            }
            val client = worker.tensorClient
                ?: throw IllegalStateException("Worker ${worker.deviceName} tensor socket unavailable")
            val res = client.forwardHop(
                requestId = requestIdSeq.getAndIncrement(),
                seqPos = seqPos,
                chunkLen = chunkLen,
                hiddenDim = hiddenDim,
                precision = precision,
                isPrefillChunk = isPrefillChunk,
                activationBytes = activation
            )
            activation = res.outputActivation
            totalHopMs += res.roundTripMs
        }

        return activation to totalHopMs
    }

    /**
     * 500 ms Watchdog Loop (system_design.md §2A.6 & §6):
     * - Polls Primary local telemetry & pings every Worker every 500 ms
     * - Detects 3 consecutive missed heartbeats (1.5 s) -> triggers disconnection recovery (FR-14/15)
     * - Evaluates thermal throttling & low battery (< 15%) across ALL nodes (FR-13)
     */
    private fun startWatchdogLoop() {
        watchdogJob?.cancel()
        watchdogJob = scope.launch {
            while (isActive) {
                val snapState = _state.value
                val isBusy = snapState.isGenerating || snapState.stage in setOf(
                    ClusterStage.DISTRIBUTING_MODEL,
                    ClusterStage.VERIFYING_SHARDS,
                    ClusterStage.RECOVERING_FAILOVER
                )
                delay(if (isBusy) 1_500L else 5_000L)
                val now = System.currentTimeMillis()
                val seq = heartbeatSeq.getAndIncrement()

                // 1. Sample Primary local telemetry
                val primaryTel = profiler.sampleLiveTelemetry(
                    nodeId = primaryNodeId,
                    nativeHandle = primaryNativeHandle,
                    rttLatencyMs = 0.0,
                    tokensProcessed = primaryTokensProcessed
                )
                updateWorkerTelemetry(primaryNodeId, primaryTel)

                // 2. Ping every Worker concurrently with bounded write timeout so 1 stalled peer cannot block others
                val isDistributingNow = snapState.stage in setOf(
                    ClusterStage.DISTRIBUTING_MODEL,
                    ClusterStage.VERIFYING_SHARDS,
                    ClusterStage.RECOVERING_FAILOVER
                )
                for ((nodeId, link) in workerLinks.entries.toList()) {
                    val rpcActive = isDistributingNow && link.rpcProxy?.hasRecentActivity(20_000L) == true
                    if (rpcActive) {
                        link.lastPongAtMs = now
                        link.missedHeartbeats = 0
                    }
                    val elapsedSincePong = now - link.lastPongAtMs
                    if (!rpcActive && elapsedSincePong > 25_000L && link.missedHeartbeats >= 5) {
                        handleWorkerDisconnected(nodeId, link, "Missed heartbeats (awaiting auto-reconnect)")
                        continue
                    }
                    launch {
                        val writeTimeoutMs = if (isDistributingNow) 12_000L else 5_000L
                        val failThreshold = if (isDistributingNow) 4 else 2
                        val sentOk = try {
                            if (!rpcActive) {
                                link.missedHeartbeats++
                            }
                            withTimeoutOrNull(writeTimeoutMs) {
                                link.sendControl(
                                    ControlMessage.HeartbeatPing(
                                        sequence = seq,
                                        sentAtMs = now,
                                        thermalCooldownMs = thermalCooldownMs,
                                        isGenerating = _state.value.isGenerating,
                                        kvCachedTokens = _state.value.health.kvCachedTokens,
                                        kvMaxTokens = _state.value.settings.maxContextTokens
                                    )
                                )
                                true
                            } == true
                        } catch (_: Exception) {
                            false
                        }
                        if (sentOk) {
                            link.consecutiveWriteFailures = 0
                        } else if (!rpcActive) {
                            link.consecutiveWriteFailures++
                            if (link.consecutiveWriteFailures >= failThreshold) {
                                handleWorkerDisconnected(nodeId, link, "Heartbeat write failed or timed out (awaiting auto-reconnect)")
                            }
                        }
                    }
                }

                // 3. Evaluate thermal throttling & low battery across cluster (FR-13)
                evaluateThermalAndBatteryHealth()

                // 4. Self-heal any ACTIVE AUTHENTICATED worker waiting for shard provisioning once READY (and not mid-generation)
                if (_state.value.stage == ClusterStage.READY && !_state.value.isGenerating) {
                    val id = tlsIdentity
                    if (id != null) {
                        val waitingWorkers = _state.value.nodes.filter {
                            it.role == DeviceRole.WORKER &&
                                it.participationMode == NodeParticipationMode.ACTIVE &&
                                it.connectionState == NodeConnectionState.AUTHENTICATED &&
                                it.nodeId !in deferredHotAttachNodeIds
                        }
                        for (wNode in waitingWorkers) {
                            val link = workerLinks[wNode.nodeId] ?: continue
                            if (provisioningNodes.add(wNode.nodeId)) {
                                scope.launch {
                                    try {
                                        hotAttachWorkerToReadyCluster(wNode.nodeId, link, id)
                                    } finally {
                                        provisioningNodes.remove(wNode.nodeId)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fun dismissAlert(alertId: String) {
        dismissedAlertIds.add(alertId)
        _state.update { s ->
            s.copy(alerts = s.alerts.filterNot { it.id == alertId })
        }
    }

    fun cancelDistribution() {
        distributionCancelled = true
        NativeInferenceBridge.abortRealLlama()
        _state.update { it.copy(statusBanner = "Cancelling distribution…") }
    }

    private fun evaluateThermalAndBatteryHealth() {
        val nodes = _state.value.nodes.filter { it.connectionState != NodeConnectionState.DISCONNECTED }
        val onlineIds = nodes.mapTo(HashSet()) { it.nodeId }
        activeThermalLevels.keys.retainAll(onlineIds)
        activeLowBatteryNodes.retainAll(onlineIds)

        val newAlerts = mutableListOf<ClusterAlert>()
        var requiredCooldown = 0L
        val criticalThermalNodes = mutableListOf<Pair<ClusterNodeState, Float>>()
        val warningThermalNodes = mutableListOf<Pair<ClusterNodeState, Float>>()
        val lowBatteryNodes = mutableListOf<ClusterNodeState>()

        for (node in nodes) {
            val tel = node.telemetry ?: continue
            // Thermal Throttling Check with hysteresis (+2.0°C release band) and 2.5°C charging discount
            val effectiveTempC = if (tel.isCharging) tel.batteryTempCelsius - 2.5f else tel.batteryTempCelsius
            val prevLevel = activeThermalLevels[node.nodeId]

            val nextLevel = when (prevLevel) {
                AlertSeverity.CRITICAL -> when {
                    effectiveTempC >= 43.5f -> AlertSeverity.CRITICAL
                    effectiveTempC >= 41.0f -> AlertSeverity.WARNING
                    else -> null
                }
                AlertSeverity.WARNING -> when {
                    effectiveTempC >= 45.5f || (tel.thermalStatus == ThermalLevel.CRITICAL && effectiveTempC >= 43.0f) -> AlertSeverity.CRITICAL
                    effectiveTempC >= 41.0f -> AlertSeverity.WARNING
                    else -> null
                }
                else -> when {
                    effectiveTempC >= 45.5f ||
                        (tel.thermalStatus == ThermalLevel.CRITICAL && effectiveTempC >= 43.0f) ||
                        (tel.thermalStatus == ThermalLevel.SEVERE && effectiveTempC >= 44.0f) -> AlertSeverity.CRITICAL
                    effectiveTempC >= 43.0f ||
                        (tel.thermalStatus == ThermalLevel.MODERATE && effectiveTempC >= 42.0f) -> AlertSeverity.WARNING
                    else -> null
                }
            }

            if (nextLevel != prevLevel) {
                // Escalation or resolution resets dismissal so real new hazards surface
                dismissedAlertIds.remove("thermal-${node.nodeId}")
                dismissedAlertIds.remove("thermal-cluster")
                if (nextLevel == null) {
                    activeThermalLevels.remove(node.nodeId)
                } else {
                    activeThermalLevels[node.nodeId] = nextLevel
                }
            }

            when (nextLevel) {
                AlertSeverity.CRITICAL -> {
                    requiredCooldown = maxOf(requiredCooldown, 50L)
                    criticalThermalNodes += node to tel.batteryTempCelsius
                }
                AlertSeverity.WARNING -> {
                    requiredCooldown = maxOf(requiredCooldown, 15L)
                    warningThermalNodes += node to tel.batteryTempCelsius
                }
                else -> Unit
            }

            // Low Battery Check with hysteresis (trigger <12% unplugged, clear >=15% or charging)
            val wasLowBat = node.nodeId in activeLowBatteryNodes
            val isLowBat = if (tel.isCharging) {
                false
            } else if (wasLowBat) {
                tel.batteryPercent < 15
            } else {
                tel.batteryPercent < 12
            }
            if (isLowBat != wasLowBat) {
                dismissedAlertIds.remove("battery-${node.nodeId}")
                dismissedAlertIds.remove("battery-cluster")
                if (isLowBat) activeLowBatteryNodes.add(node.nodeId) else activeLowBatteryNodes.remove(node.nodeId)
            }
            if (isLowBat) {
                lowBatteryNodes += node
            }
        }

        // Consolidate multi-device thermal alerts into 1 banner targeting the hottest node
        val allHot = (criticalThermalNodes + warningThermalNodes).sortedByDescending { it.second }
        if (allHot.size >= 2) {
            val (hottest, hottestTemp) = allHot.first()
            val sev = if (criticalThermalNodes.isNotEmpty()) AlertSeverity.CRITICAL else AlertSeverity.WARNING
            val names = allHot.joinToString(", ") { "${it.first.deviceName} (${"%.0f".format(it.second)}°C)" }
            newAlerts += ClusterAlert(
                id = "thermal-cluster",
                severity = sev,
                title = "${allHot.size} Phones Running Warm",
                message = "$names. Adaptive cooldown active (${requiredCooldown}ms).",
                affectedNodeId = hottest.nodeId,
                actionLabel = "Shift 2 Layers Off ${hottest.deviceName}",
                actionType = AlertActionType.REBALANCE_THERMAL
            )
        } else if (allHot.size == 1) {
            val (node, temp) = allHot.first()
            val isCrit = criticalThermalNodes.isNotEmpty()
            val tel = node.telemetry
            newAlerts += ClusterAlert(
                id = "thermal-${node.nodeId}",
                severity = if (isCrit) AlertSeverity.CRITICAL else AlertSeverity.WARNING,
                title = if (isCrit) "High Temperature on ${node.deviceName}" else "Moderate Heat on ${node.deviceName}",
                message = if (isCrit) {
                    "${"%.1f".format(temp)}°C (${tel?.thermalStatus ?: "HOT"}). Inter-token cooldown active (50ms)."
                } else {
                    "${"%.1f".format(temp)}°C. Light adaptive throttling engaged (15ms)."
                },
                affectedNodeId = node.nodeId,
                actionLabel = if (nodes.size >= 2) (if (isCrit) "Shift 2 Layers Off" else "Rebalance") else null,
                actionType = if (nodes.size >= 2) AlertActionType.REBALANCE_THERMAL else AlertActionType.NONE
            )
        }

        // Consolidate multi-device low-battery alerts into 1 banner
        if (lowBatteryNodes.size >= 2) {
            val lowest = lowBatteryNodes.minByOrNull { it.telemetry?.batteryPercent ?: 100 }!!
            val summary = lowBatteryNodes.joinToString(", ") { "${it.deviceName} (${it.telemetry?.batteryPercent ?: 0}%)" }
            newAlerts += ClusterAlert(
                id = "battery-cluster",
                severity = AlertSeverity.WARNING,
                title = "Low Battery on ${lowBatteryNodes.size} Phones",
                message = "$summary. Plug in chargers or offload a worker.",
                affectedNodeId = lowest.nodeId,
                actionLabel = if (lowest.role == DeviceRole.WORKER && nodes.size >= 2) "Offload ${lowest.deviceName}" else null,
                actionType = if (lowest.role == DeviceRole.WORKER && nodes.size >= 2) AlertActionType.OFFLOAD_LOW_BATTERY_NODE else AlertActionType.NONE
            )
        } else if (lowBatteryNodes.size == 1) {
            val node = lowBatteryNodes.first()
            val pct = node.telemetry?.batteryPercent ?: 0
            newAlerts += ClusterAlert(
                id = "battery-${node.nodeId}",
                severity = AlertSeverity.WARNING,
                title = "Low Battery ($pct%) on ${node.deviceName}",
                message = "Plug in charger or offload ${node.shardAssignment?.layerLabel ?: "its shard"}.",
                affectedNodeId = node.nodeId,
                actionLabel = if (node.role == DeviceRole.WORKER && nodes.size >= 2) "Offload Node" else null,
                actionType = if (node.role == DeviceRole.WORKER && nodes.size >= 2) AlertActionType.OFFLOAD_LOW_BATTERY_NODE else AlertActionType.NONE
            )
        }

        thermalCooldownMs = requiredCooldown
        NativeInferenceBridge.setRealLlamaThermalCooldown(requiredCooldown)

        _state.update { s ->
            // Preserve disconnect, distribution failure, and hot-attach notices until resolved/dismissed
            val persistentFaultAlerts = s.alerts.filter {
                it.id.startsWith("disconnect-") ||
                    it.id.startsWith("hot-attach-ready-") ||
                    it.id in setOf("oom-preflight", "dist-load-failed", "dist-error")
            }
            val merged = (persistentFaultAlerts + newAlerts).filterNot { it.id in dismissedAlertIds }
            s.copy(
                alerts = merged,
                health = s.health.copy(thermalCooldownMs = requiredCooldown)
            )
        }
    }

    private fun handleWorkerDisconnected(nodeId: String, expectedLink: WorkerLink?, reason: String) {
        val link = if (expectedLink != null) {
            if (!workerLinks.remove(nodeId, expectedLink)) return
            expectedLink
        } else {
            workerLinks.remove(nodeId) ?: return
        }
        link.closeAll()

        val priorNode = deviceRegistry.getNode(nodeId)
        val wasIdleStandby = priorNode?.participationMode == NodeParticipationMode.IDLE_STANDBY

        // Abort active inference when a participating worker drops during either distributed RPC or synthetic ring mode.
        if (!wasIdleStandby && _state.value.isGenerating) {
            if (hasActiveLlamaBackbone) {
                NativeInferenceBridge.abortRealLlama()
            }
            inferenceJob?.cancel()
            _state.update { it.copy(isGenerating = false) }
        }

        val affectedName = link.deviceName
        deferredHotAttachNodeIds.remove(nodeId)
        dismissedAlertIds.remove("disconnect-$nodeId")
        deviceRegistry.markDisconnected(nodeId, missedHeartbeats = 6)

        if (wasIdleStandby) {
            _state.update { s ->
                s.copy(
                    nodes = deviceRegistry.getNodes(),
                    statusBanner = "$affectedName (Idle Standby) disconnected — active inference ring unaffected"
                )
            }
            return
        }

        val standbyCandidates = deviceRegistry.getIdleStandbyNodes()
        val survivingOnline = deviceRegistry.getOnlineNodes().size
        val actionText = if (standbyCandidates.isNotEmpty()) {
            "Promote Standby & Redistribute ($survivingOnline Nodes)"
        } else {
            "Redistribute ($survivingOnline Nodes)"
        }
        val alert = ClusterAlert(
            id = "disconnect-$nodeId",
            severity = AlertSeverity.WARNING,
            title = "$affectedName Disconnected",
            message = "$reason. Auto-reconnect active in background${if (standbyCandidates.isNotEmpty()) " (${standbyCandidates.size} standby phone ready)" else ""}, or tap to redistribute.",
            affectedNodeId = nodeId,
            actionLabel = actionText,
            actionType = AlertActionType.RECOVER_DISCONNECTED_NODE
        )

        _state.update { s ->
            val latestNodes = deviceRegistry.getNodes()
            s.copy(
                nodes = latestNodes,
                isGenerating = if (s.selectedModel?.isDemoSynthetic == true) false else s.isGenerating,
                activePipelineHopIndex = -1,
                alerts = s.alerts.filterNot { it.id == alert.id } + alert,
                health = s.health.copy(
                    activeNodeCount = latestNodes.count { it.isActiveParticipant },
                    connectedCount = latestNodes.count { it.isOnline },
                    disconnectedCount = latestNodes.count { !it.isOnline }
                ),
                statusBanner = "$affectedName interrupted — waiting for auto-reconnect or failover…"
            )
        }
    }

    /**
     * Executes an actionable recovery button from a ClusterAlert (FR-13, FR-14, FR-15).
     */
    fun handleAlertAction(alert: ClusterAlert) {
        scope.launch {
            when (alert.actionType) {
                AlertActionType.RECOVER_DISCONNECTED_NODE -> {
                    // Promote best available IDLE_STANDBY node if one is standing by
                    val standby = deviceRegistry.getIdleStandbyNodes()
                        .maxByOrNull { it.capability.capabilityScore }
                    if (standby != null) {
                        deviceRegistry.setParticipationMode(standby.nodeId, NodeParticipationMode.ACTIVE)
                    }
                    deviceRegistry.removeDisconnectedNodes()
                    _state.update { s ->
                        s.copy(
                            nodes = deviceRegistry.getNodes(),
                            alerts = s.alerts.filterNot { it.id == alert.id }
                        )
                    }
                    val ok = distributeAndInitializeCluster(isFailover = true)
                    val resumePrompt = interruptedPrompt
                    if (ok && !resumePrompt.isNullOrBlank()) {
                        interruptedPrompt = null
                        sendPrompt(resumePrompt)
                    }
                }

                AlertActionType.OFFLOAD_LOW_BATTERY_NODE -> {
                    val targetId = alert.affectedNodeId ?: return@launch
                    val link = workerLinks.remove(targetId)
                    runCatching {
                        link?.sendControl(ControlMessage.ClusterNotice("SHUTDOWN", "Gracefully offloaded due to low battery"))
                    }
                    link?.closeAll()
                    deviceRegistry.removeNode(targetId)
                    // Promote standby if available
                    deviceRegistry.getIdleStandbyNodes()
                        .maxByOrNull { it.capability.capabilityScore }
                        ?.let { deviceRegistry.setParticipationMode(it.nodeId, NodeParticipationMode.ACTIVE) }
                    _state.update { s ->
                        s.copy(
                            nodes = deviceRegistry.getNodes(),
                            alerts = s.alerts.filterNot { it.affectedNodeId == targetId }
                        )
                    }
                    distributeAndInitializeCluster(isFailover = true)
                }

                AlertActionType.REBALANCE_THERMAL -> {
                    val targetId = alert.affectedNodeId ?: return@launch
                    val model = _state.value.selectedModel ?: return@launch
                    val curPlan = _state.value.shardPlan ?: return@launch
                    val liveCaps = _state.value.nodes.filter { it.isOnline }.map { node ->
                        val avail = node.telemetry?.availableRamBytes?.takeIf { it > 0L } ?: node.capability.availableRamBytes
                        node.capability.copy(availableRamBytes = avail)
                    }
                    val shifted = ShardPlanner.planThermalLayerShift(
                        currentAssignments = curPlan.assignments,
                        overheatingNodeId = targetId,
                        model = model,
                        layersToOffload = 2,
                        nodeCapabilities = liveCaps
                    )
                    if (shifted == curPlan.assignments) {
                        _state.update { s ->
                            s.copy(
                                alerts = s.alerts.filterNot { it.id == alert.id },
                                statusBanner = "Adjacent phones lack safe RAM headroom to absorb layers — cooldown remains active"
                            )
                        }
                        return@launch
                    }
                    _state.update { s ->
                        s.copy(
                            shardPlan = curPlan.copy(assignments = shifted),
                            alerts = s.alerts.filterNot { it.id == alert.id },
                            statusBanner = "Shifted transformer layers off overheating device"
                        )
                    }
                    distributeAndInitializeCluster(isFailover = true, overrideAssignments = shifted)
                }

                AlertActionType.ACTIVATE_IDLE_NODE -> {
                    val targetId = alert.affectedNodeId ?: return@launch
                    _state.update { s -> s.copy(alerts = s.alerts.filterNot { it.id == alert.id }) }
                    setWorkerParticipationMode(
                        nodeId = targetId,
                        mode = NodeParticipationMode.ACTIVE,
                        disableAutoSelect = true
                    )
                }

                AlertActionType.APPLY_RECOMMENDED_CLUSTER -> {
                    _state.update { s -> s.copy(alerts = s.alerts.filterNot { it.id == alert.id }) }
                    if (alert.id.startsWith("hot-attach-ready-")) {
                        deferredHotAttachNodeIds.clear()
                        distributeAndInitializeCluster(isFailover = false)
                    } else {
                        applyRecommendedClusterSelection()
                    }
                }

                else -> Unit
            }
        }
    }

    /**
     * Lets users test fault tolerance (FR-14 / FR-15) live in the Loopback Testbed or detach a worker cleanly.
     */
    fun simulateOrForceDisconnectWorker(nodeId: String) {
        scope.launch {
            synchronized(localTestbedWorkers) {
                localTestbedWorkers.find { it.nodeId == nodeId }?.disconnect()
            }
            handleWorkerDisconnected(nodeId, null, "Simulated worker dropout")
        }
    }

    /**
     * Explicitly disconnects a Worker smartphone from the cluster and cleans up its TLS 1.3 links.
     */
    fun disconnectWorkerNode(nodeId: String) {
        if (nodeId == primaryNodeId) return
        scope.launch {
            synchronized(localTestbedWorkers) {
                val testWorker = localTestbedWorkers.find { it.nodeId == nodeId }
                if (testWorker != null) {
                    testWorker.destroy()
                    localTestbedWorkers.remove(testWorker)
                }
            }
            val link = workerLinks.remove(nodeId)
            val wasActive = deviceRegistry.getNode(nodeId)?.isActiveParticipant == true
            runCatching {
                link?.sendControl(ControlMessage.ClusterNotice("DISCONNECT_BY_PRIMARY", "Disconnected by Primary cluster manager"))
            }
            link?.closeAll()
            deviceRegistry.markDisconnected(nodeId, missedHeartbeats = 0)
            refreshPreviewPlanAndRecommendation()

            if (wasActive && _state.value.stage == ClusterStage.READY && !_state.value.isGenerating) {
                savedTopologyAssignments = emptyList()
                distributeAndInitializeCluster(isFailover = true)
            } else if (wasActive && _state.value.isGenerating) {
                _state.update { it.copy(pendingReconfigurationNeeded = true) }
            }
        }
    }

    /**
     * Initiates active peer scanning across 5 GHz Wi-Fi Direct and local NSD (`_edgemesh._tcp.`).
     */
    fun scanForDevices() {
        wifiManager.startPeerDiscovery(timeoutMs = 15_000L)
        _userNotices.tryEmit("Scanning 5 GHz Wi-Fi Direct & local EdgeMesh peers…")
    }

    /**
     * Connects to a discovered Wi-Fi Direct smartphone or prompts pairing for LAN NSD nodes.
     */
    fun connectDiscoveredPeer(peerIdOrAddress: String) {
        val peer = deviceRegistry.getDiscoveredPeers().firstOrNull {
            it.deviceId == peerIdOrAddress || it.address == peerIdOrAddress
        }
        val targetAddr = peer?.address ?: peerIdOrAddress
        if (targetAddr.contains(":")) {
            wifiManager.connectToWifiDirectPeer(targetAddr)
            _userNotices.tryEmit("Sent Wi-Fi Direct connection invite to ${peer?.deviceName ?: targetAddr}")
        } else {
            val pin = _state.value.pairingPayload?.pin.orEmpty()
            val host = _state.value.pairingPayload?.primaryHost.orEmpty()
            _userNotices.tryEmit("${peer?.deviceName ?: targetAddr} is reachable on LAN — scan QR or enter IP $host & PIN $pin on that phone")
        }
    }

    /**
     * Toggles a connected Worker between ACTIVE inference ring participation and IDLE_STANDBY.
     */
    fun setWorkerParticipationMode(
        nodeId: String,
        mode: NodeParticipationMode,
        disableAutoSelect: Boolean = true
    ) {
        if (nodeId == primaryNodeId) return
        scope.launch {
            val cur = _state.value
            if (mode == NodeParticipationMode.ACTIVE) {
                val activeCount = deviceRegistry.getActiveParticipantNodes().count { it.nodeId != nodeId }
                if (activeCount >= cur.clusterConfig.maxDevices) {
                    _userNotices.tryEmit("Maximum active device count (${cur.clusterConfig.maxDevices}) reached — increase Max Devices first")
                    return@launch
                }
            }
            if (disableAutoSelect && cur.clusterConfig.autoSelectOptimalDevices) {
                _state.update { it.copy(clusterConfig = it.clusterConfig.copy(autoSelectOptimalDevices = false)) }
            }
            deviceRegistry.setParticipationMode(nodeId, mode)
            if (mode == NodeParticipationMode.IDLE_STANDBY) {
                runCatching {
                    workerLinks[nodeId]?.sendControl(
                        ControlMessage.ClusterNotice("SET_IDLE", "Placed in Idle Standby by Primary cluster manager")
                    )
                }
            }

            savedTopologyAssignments = emptyList()
            refreshPreviewPlanAndRecommendation()

            if (_state.value.stage == ClusterStage.READY) {
                if (_state.value.isGenerating) {
                    _state.update {
                        it.copy(
                            pendingReconfigurationNeeded = true,
                            statusBanner = "Participation updated — shards will rebalance after current response finishes"
                        )
                    }
                } else {
                    distributeAndInitializeCluster(isFailover = false)
                }
            }
        }
    }

    /**
     * Updates configurable cluster limits (`maxDevices`, `configurableUpperBound`, `autoSelectOptimalDevices`)
     * and safely re-evaluates optimal active device selection between inference turns.
     */
    fun updateClusterConfig(transform: (ClusterConfig) -> ClusterConfig) {
        scope.launch {
            val updatedCfg = transform(_state.value.clusterConfig).let { cfg ->
                val safeUpper = maxOf(cfg.configurableUpperBound, cfg.maxDevices, ClusterConfig.DEFAULT_MAX_DEVICES)
                val safeMin = cfg.minDevices.coerceIn(1, safeUpper)
                val safeMax = cfg.maxDevices.coerceIn(safeMin, safeUpper)
                cfg.copy(
                    minDevices = safeMin,
                    maxDevices = safeMax,
                    configurableUpperBound = safeUpper
                )
            }
            _state.update {
                it.copy(
                    clusterConfig = updatedCfg,
                    health = it.health.copy(maxConfiguredDevices = updatedCfg.maxDevices)
                )
            }

            // Enforce new maxDevices / autoSelectOptimalDevices on currently connected workers
            val online = deviceRegistry.getOnlineNodes()
            val rec = ClusterBenchmarkAdvisor.evaluateCluster(
                onlineNodes = online,
                model = _state.value.selectedModel,
                config = updatedCfg,
                precision = _state.value.settings.activationPrecision,
                requestedContextTokens = _state.value.settings.maxContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )

            var changedTopology = false
            if (updatedCfg.autoSelectOptimalDevices) {
                val optSet = rec.optimalNodeIds.toSet()
                for (n in online) {
                    if (n.role == DeviceRole.WORKER) {
                        val desired = if (n.nodeId in optSet) NodeParticipationMode.ACTIVE else NodeParticipationMode.IDLE_STANDBY
                        if (n.participationMode != desired) {
                            deviceRegistry.setParticipationMode(n.nodeId, desired)
                            changedTopology = true
                            if (desired == NodeParticipationMode.IDLE_STANDBY) {
                                runCatching {
                                    workerLinks[n.nodeId]?.sendControl(
                                        ControlMessage.ClusterNotice("SET_IDLE", "Standing by (recommended cluster size: ${rec.recommendedClusterSize})")
                                    )
                                }
                            }
                        }
                    }
                }
            } else {
                // Even in manual mode, cap active participants at updatedCfg.maxDevices
                val activeWorkers = online.filter { it.role == DeviceRole.WORKER && it.isActiveParticipant }
                val allowedWorkers = (updatedCfg.maxDevices - 1).coerceAtLeast(0)
                if (activeWorkers.size > allowedWorkers) {
                    for (overflow in activeWorkers.drop(allowedWorkers)) {
                        deviceRegistry.setParticipationMode(overflow.nodeId, NodeParticipationMode.IDLE_STANDBY)
                        changedTopology = true
                        runCatching {
                            workerLinks[overflow.nodeId]?.sendControl(
                                ControlMessage.ClusterNotice("SET_IDLE", "Kept Idle (max active devices set to ${updatedCfg.maxDevices})")
                            )
                        }
                    }
                }
            }

            refreshPreviewPlanAndRecommendation()
            persistCoordinatorProgress()

            if (changedTopology && _state.value.stage == ClusterStage.READY) {
                savedTopologyAssignments = emptyList()
                if (_state.value.isGenerating) {
                    _state.update { it.copy(pendingReconfigurationNeeded = true) }
                } else {
                    distributeAndInitializeCluster(isFailover = false)
                }
            }
        }
    }

    fun applyRecommendedClusterSelection() {
        updateClusterConfig { it.copy(autoSelectOptimalDevices = true) }
    }

    private suspend fun reconcileDeferredTopologyIfNeeded() {
        if (!_state.value.pendingReconfigurationNeeded) return
        if (_state.value.isGenerating) return
        _state.update { it.copy(pendingReconfigurationNeeded = false) }
        if (_state.value.stage == ClusterStage.READY) {
            savedTopologyAssignments = emptyList()
            distributeAndInitializeCluster(isFailover = false)
        }
    }

    private fun refreshPreviewPlanAndRecommendation() {
        _state.update { s ->
            val latestNodes = deviceRegistry.getNodes()
            val online = latestNodes.filter { it.isOnline }
            val active = latestNodes.filter { it.isActiveParticipant }
            val rec = ClusterBenchmarkAdvisor.evaluateCluster(
                onlineNodes = online,
                model = s.selectedModel,
                config = s.clusterConfig,
                precision = s.settings.activationPrecision,
                requestedContextTokens = s.settings.maxContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )
            val measuredMap = active.filter { it.measuredLayerExecMs > 0.05 }.associate { it.nodeId to it.measuredLayerExecMs }
            val previewPlan = if (s.stage == ClusterStage.READY || s.stage == ClusterStage.INFERRING) {
                s.shardPlan
            } else {
                s.selectedModel?.takeIf { active.isNotEmpty() }?.let { m ->
                    val liveCaps = active.map { node ->
                        val avail = node.telemetry?.availableRamBytes?.takeIf { ram -> ram > 0L }
                            ?: node.capability.availableRamBytes
                        node.capability.copy(availableRamBytes = avail)
                    }
                    ShardPlanner.computePlan(
                        nodes = liveCaps,
                        model = m,
                        requestedContextTokens = s.settings.maxContextTokens,
                        maxDevices = s.clusterConfig.maxDevices,
                        measuredLayerExecMsByNode = measuredMap
                    )
                }
            }
            s.copy(
                nodes = latestNodes,
                shardPlan = previewPlan,
                sizingRecommendation = rec,
                health = s.health.copy(
                    activeNodeCount = active.size,
                    connectedCount = online.size,
                    idleNodeCount = latestNodes.count { it.isIdleStandby },
                    disconnectedCount = latestNodes.count { !it.isOnline },
                    recommendedClusterSize = rec.recommendedClusterSize,
                    maxConfiguredDevices = s.clusterConfig.maxDevices,
                    peakNodeEstimatedRamBytes = previewPlan?.peakEstimatedRamBytes ?: s.health.peakNodeEstimatedRamBytes
                )
            )
        }
    }

    fun ensureSessionActiveAndHealthy() {
        scope.launch {
            restoreSavedSessionIfNeeded()
        }
    }

    private fun persistCoordinatorProgress() {
        val cur = _state.value
        val id = tlsIdentity ?: return
        val ready = cur.stage == ClusterStage.READY || cur.stage == ClusterStage.INFERRING
        sessionStore?.updatePrimaryMessagesAndReady(
            messages = cur.messages,
            isReady = ready,
            modelPath = cur.selectedModel?.filePath.orEmpty(),
            pinnedPeers = id.exportPinnedPeers(),
            verifiedAssignments = savedTopologyAssignments.ifEmpty { cur.shardPlan?.assignments },
            clusterConfig = cur.clusterConfig
        )
    }

    fun clearConversationAndKvCache() {
        scope.launch {
            conversationTokens.clear()
            deferredHotAttachNodeIds.clear()
            NativeInferenceBridge.resetRealLlamaKvCache()
            if (primaryNativeHandle > 0L) {
                NativeInferenceBridge.resetKvCache(primaryNativeHandle)
            }
            for (link in workerLinks.values) {
                runCatching {
                    link.sendControl(ControlMessage.KvCacheCommand(ControlMessage.KvAction.RESET))
                }
            }
            _state.update {
                it.copy(
                    messages = emptyList(),
                    health = it.health.copy(kvCachedTokens = 0)
                )
            }
        }
    }

    fun onCriticalMemoryPressure() {
        scope.launch {
            val reduced = (_state.value.settings.maxContextTokens / 2).coerceAtLeast(512)
            if (hasActiveLlamaBackbone) {
                NativeInferenceBridge.shrinkRealLlamaKvCache(reduced)
            }
            if (primaryNativeHandle > 0L) {
                NativeInferenceBridge.shrinkKvCache(primaryNativeHandle, reduced)
            }
            for (link in workerLinks.values) {
                runCatching {
                    link.sendControl(ControlMessage.KvCacheCommand(ControlMessage.KvAction.SHRINK, reduced))
                }
            }
            _state.update {
                it.copy(
                    settings = it.settings.copy(maxContextTokens = reduced),
                    health = it.health.copy(kvMaxTokens = reduced),
                    statusBanner = "OS memory warning — shrank cluster KV-cache to $reduced tokens"
                )
            }
        }
    }

    suspend fun attachFileUri(uri: Uri): Result<ChatAttachment> {
        _state.update { it.copy(isProcessingAttachment = true) }
        return try {
            val res = attachmentProcessor.processUri(uri, _state.value.selectedModel)
            res.onSuccess { att ->
                _state.update { s ->
                    s.copy(
                        pendingAttachments = (s.pendingAttachments.filterNot { it.fileName == att.fileName } + att).takeLast(4)
                    )
                }
            }
            res
        } finally {
            _state.update { it.copy(isProcessingAttachment = false) }
        }
    }

    fun removePendingAttachment(attachmentId: String) {
        _state.update { s ->
            s.copy(pendingAttachments = s.pendingAttachments.filterNot { it.id == attachmentId })
        }
    }

    fun clearPendingAttachments() {
        _state.update { it.copy(pendingAttachments = emptyList()) }
    }

    fun selectModel(model: GgufModelMetadata) {
        val staleIds = setOf("oom-preflight", "dist-load-failed", "dist-error", "latency-guard")
        staleIds.forEach { dismissedAlertIds.remove(it) }
        _state.update { s ->
            val online = s.nodes.filter { it.isOnline }
            val rec = ClusterBenchmarkAdvisor.evaluateCluster(
                onlineNodes = online,
                model = model,
                config = s.clusterConfig,
                precision = s.settings.activationPrecision,
                requestedContextTokens = s.settings.maxContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )
            val active = s.nodes.filter { it.isActiveParticipant }.ifEmpty { online.take(1) }
            val measuredMap = active.filter { it.measuredLayerExecMs > 0.05 }.associate { it.nodeId to it.measuredLayerExecMs }
            val plan = if (active.isNotEmpty()) {
                val liveCaps = active.map { node ->
                    val liveAvail = node.telemetry?.availableRamBytes?.takeIf { ram -> ram > 0L }
                        ?: node.capability.availableRamBytes
                    node.capability.copy(availableRamBytes = liveAvail)
                }
                ShardPlanner.computePlan(
                    nodes = liveCaps,
                    model = model,
                    requestedContextTokens = s.settings.maxContextTokens,
                    maxDevices = s.clusterConfig.maxDevices,
                    measuredLayerExecMsByNode = measuredMap
                )
            } else null
            // Automatically drop any staged attachment incompatible with the newly selected model
            val compatiblePending = s.pendingAttachments.filter { it.category in model.supportedAttachments }
            s.copy(
                selectedModel = model,
                alerts = s.alerts.filterNot { it.id in staleIds },
                availableModels = if (s.availableModels.any { it.filePath == model.filePath }) {
                    s.availableModels.map { if (it.filePath == model.filePath) model else it }
                } else {
                    s.availableModels + model
                },
                shardPlan = plan,
                sizingRecommendation = rec,
                health = s.health.copy(recommendedClusterSize = rec.recommendedClusterSize),
                pendingAttachments = compatiblePending
            )
        }
    }

    /**
     * Switches the active AI model live and redistributes proportional layer shards across all
     * connected smartphones without dropping TLS 1.3 worker connections.
     */
    suspend fun switchModelLive(model: GgufModelMetadata): Boolean = withContext(Dispatchers.IO) {
        if (_state.value.isGenerating) {
            stopGenerationAndAwait()
        }
        savedTopologyAssignments = emptyList()
        selectModel(model)
        _state.update {
            it.copy(
                isSwitchingModel = true,
                statusBanner = "Switching cluster to ${model.modelName} (${model.layerCount} layers)…"
            )
        }
        try {
            distributeAndInitializeCluster(isFailover = false)
        } finally {
            _state.update { it.copy(isSwitchingModel = false) }
        }
    }

    fun downloadCatalogModel(
        model: GgufModelMetadata,
        bearerToken: String? = null,
        autoSwitchWhenDone: Boolean = false
    ) {
        _userNotices.tryEmit("Starting download: ${model.modelName} (${ShardPlanner.formatGb(model.downloadSizeBytes)})")
        downloadManager.startCatalogDownload(
            model = model,
            bearerToken = bearerToken,
            autoSwitchOnComplete = autoSwitchWhenDone,
            onCompleted = { downloadedMeta, shouldSwitch ->
                handleModelDownloadCompleted(downloadedMeta, shouldSwitch)
            },
            onFailed = { err ->
                _userNotices.tryEmit("${model.modelName}: $err")
            }
        )
    }

    fun downloadCustomModelUrl(
        url: String,
        customFileName: String? = null,
        bearerToken: String? = null
    ) {
        _userNotices.tryEmit("Connecting to download custom GGUF model…")
        downloadManager.startCustomUrlDownload(
            rawUrl = url,
            customFileName = customFileName,
            bearerToken = bearerToken,
            autoSwitchOnComplete = (_state.value.stage == ClusterStage.READY),
            onCompleted = { downloadedMeta, shouldSwitch ->
                handleModelDownloadCompleted(downloadedMeta, shouldSwitch)
            },
            onFailed = { err ->
                _userNotices.tryEmit("Custom download failed: $err")
            }
        )
    }

    fun pauseModelDownload(catalogId: String) {
        downloadManager.pauseDownload(catalogId)
        _userNotices.tryEmit("Download paused — partial file saved for resume")
    }

    fun cancelModelDownload(catalogId: String, filePath: String) {
        downloadManager.cancelDownload(catalogId, filePath)
        _userNotices.tryEmit("Download canceled")
    }

    fun deleteDownloadedModel(model: GgufModelMetadata) {
        scope.launch {
            val wasSelected = _state.value.selectedModel?.filePath == model.filePath
            if (wasSelected && _state.value.isGenerating) {
                stopGeneration()
            }
            val deleted = downloadManager.deleteDownloadedModel(model)
            refreshAvailableModels(reselectCatalogId = if (wasSelected) model.catalogId else null)
            if (deleted) {
                _userNotices.tryEmit("Deleted ${model.modelName} weights to free ${ShardPlanner.formatGb(model.fileSizeBytes)}")
            }
        }
    }

    suspend fun refreshAvailableModels(reselectCatalogId: String? = null) = withContext(Dispatchers.IO) {
        val refreshed = partitioner.listLocalModels()
        val freeBytes = partitioner.getFreeModelStorageBytes()
        _state.update { s ->
            val currentSel = s.selectedModel
            val updatedSel = when {
                reselectCatalogId != null -> refreshed.firstOrNull { it.catalogId == reselectCatalogId } ?: currentSel
                currentSel != null -> refreshed.firstOrNull {
                    it.filePath == currentSel.filePath ||
                        (currentSel.catalogId.isNotBlank() && it.catalogId == currentSel.catalogId)
                } ?: currentSel
                else -> refreshed.firstOrNull()
            }
            s.copy(
                availableModels = refreshed,
                selectedModel = updatedSel,
                freeModelStorageBytes = freeBytes
            )
        }
    }

    private suspend fun handleModelDownloadCompleted(downloadedMeta: GgufModelMetadata, shouldAutoSwitch: Boolean) {
        refreshAvailableModels(
            reselectCatalogId = if (_state.value.selectedModel?.catalogId == downloadedMeta.catalogId) downloadedMeta.catalogId else null
        )
        _userNotices.tryEmit("Downloaded & verified ${downloadedMeta.modelName} (${ShardPlanner.formatGb(downloadedMeta.fileSizeBytes)})")
        if (shouldAutoSwitch && (_state.value.stage == ClusterStage.READY || _state.value.stage == ClusterStage.INFERRING)) {
            switchModelLive(downloadedMeta)
        } else {
            selectModel(downloadedMeta)
        }
    }

    fun updateSettings(transform: (InferenceSettings) -> InferenceSettings) {
        _state.update { it.copy(settings = transform(it.settings)) }
    }

    private fun broadcastInferenceStatusToWorkers(
        workers: List<WorkerLink>,
        status: ControlMessage.InferenceStatusSync
    ) {
        if (workers.isEmpty()) return
        scope.launch {
            for (link in workers) {
                launch {
                    runCatching {
                        withTimeoutOrNull(1200L) {
                            link.sendControl(status)
                        }
                    }
                }
            }
        }
    }

    private fun setActiveWorkersConnectionState(workerIds: Set<String>, targetState: NodeConnectionState) {
        if (workerIds.isEmpty()) return
        for (id in workerIds) {
            updateNodeState(id) { node ->
                if (node.isOnline && node.isActiveParticipant &&
                    (node.connectionState == NodeConnectionState.READY || node.connectionState == NodeConnectionState.PROCESSING)
                ) {
                    node.copy(connectionState = targetState)
                } else {
                    node
                }
            }
        }
    }

    fun stopGeneration() {
        NativeInferenceBridge.abortRealLlama()
        inferenceJob?.cancel()
        val s = _state.value
        setActiveWorkersConnectionState(workerLinks.keys.toSet(), NodeConnectionState.READY)
        broadcastInferenceStatusToWorkers(
            workers = workerLinks.values.toList(),
            status = ControlMessage.InferenceStatusSync(
                isGenerating = false,
                phase = "IDLE",
                modelName = s.selectedModel?.modelName.orEmpty(),
                totalTokensProcessed = primaryTokensProcessed,
                currentTps = s.health.currentTps,
                kvCachedTokens = s.health.kvCachedTokens,
                kvMaxTokens = s.settings.maxContextTokens
            )
        )
        _state.update {
            it.copy(
                isGenerating = false,
                stage = ClusterStage.READY,
                activePipelineHopIndex = -1
            )
        }
    }

    private suspend fun stopGenerationAndAwait() {
        NativeInferenceBridge.abortRealLlama()
        inferenceJob?.cancelAndJoin()
        val s = _state.value
        setActiveWorkersConnectionState(workerLinks.keys.toSet(), NodeConnectionState.READY)
        broadcastInferenceStatusToWorkers(
            workers = workerLinks.values.toList(),
            status = ControlMessage.InferenceStatusSync(
                isGenerating = false,
                phase = "IDLE",
                modelName = s.selectedModel?.modelName.orEmpty(),
                totalTokensProcessed = primaryTokensProcessed,
                currentTps = s.health.currentTps,
                kvCachedTokens = s.health.kvCachedTokens,
                kvMaxTokens = s.settings.maxContextTokens
            )
        )
        _state.update {
            it.copy(
                isGenerating = false,
                stage = ClusterStage.READY,
                activePipelineHopIndex = -1
            )
        }
    }

    private fun stripThinkTags(raw: String): String {
        if (!raw.contains("<think>")) return raw
        var s = raw.replace(thinkBlockRegex, "")
        // If an unclosed <think> tag is still streaming at the very start, hide until </think>
        val openIdx = s.indexOf("<think>")
        if (openIdx >= 0 && !s.contains("</think>")) {
            s = s.substring(0, openIdx)
        }
        return s
    }

    private fun updateWorkerTelemetry(nodeId: String, snap: NodeTelemetrySnapshot) {
        val updated = deviceRegistry.updateTelemetry(nodeId, snap)
        if (updated == null) {
            _state.update { s ->
                s.copy(
                    nodes = s.nodes.map {
                        if (it.nodeId == nodeId) {
                            it.copy(telemetry = snap, lastHeartbeatMs = snap.timestampMs, missedHeartbeats = 0)
                        } else it
                    }
                )
            }
        }
    }

    private fun updateNodeState(nodeId: String, transform: (ClusterNodeState) -> ClusterNodeState) {
        val updated = deviceRegistry.updateNode(nodeId, transform)
        if (updated == null) {
            _state.update { s ->
                s.copy(nodes = s.nodes.map { if (it.nodeId == nodeId) transform(it) else it })
            }
        }
    }

    private fun updateChatMessage(msgId: String, transform: (ChatMessage) -> ChatMessage) {
        _state.update { s ->
            s.copy(messages = s.messages.map { if (it.id == msgId) transform(it) else it })
        }
    }

    fun shutdownCluster(clearSavedSession: Boolean = true) {
        shutdownClusterInternal(clearSavedSession)
    }

    private fun shutdownClusterInternal(clearSavedSession: Boolean) {
        if (clearSavedSession) {
            savedTopologyAssignments = emptyList()
            sessionStore?.clearActiveSession()
        }
        inferenceJob?.cancel()
        watchdogJob?.cancel()
        acceptJob?.cancel()
        unregisterPrimaryNetworkCallback()

        // Release native llama.cpp & RPC buffers before closing mTLS proxy tunnels cleanly.
        val h = primaryNativeHandle
        primaryNativeHandle = -1L
        hasActiveLlamaBackbone = false
        if (h > 0L) NativeInferenceBridge.unloadShard(h)
        NativeInferenceBridge.unloadRealLlamaModel()

        for (link in workerLinks.values) {
            link.closeAll()
        }
        workerLinks.clear()

        synchronized(localTestbedWorkers) {
            localTestbedWorkers.forEach { it.destroy() }
            localTestbedWorkers.clear()
        }

        runCatching { controlServer?.close() }
        controlServer = null
        wifiManager.shutdown()

        conversationTokens.clear()
        deviceRegistry.clear()
        _state.value = CoordinatorUiState()
    }

    private fun registerPrimaryNetworkCallback() {
        if (networkCallbackRegistered) return
        runCatching {
            val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
            val req = NetworkRequest.Builder()
                .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
                .build()
            cm.registerNetworkCallback(req, primaryNetworkCallback)
            networkCallbackRegistered = true
        }
    }

    private fun unregisterPrimaryNetworkCallback() {
        if (!networkCallbackRegistered) return
        runCatching {
            val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            cm?.unregisterNetworkCallback(primaryNetworkCallback)
        }
        networkCallbackRegistered = false
    }

    private fun refreshPrimaryBindIpOnNetworkChange() {
        val cur = _state.value
        if (cur.isLoopbackTestbed || cur.stage == ClusterStage.IDLE) return
        val bindInfo = NetworkInterfaceBinder.selectPrivateBindAddress(preferLoopback = false)
        if (bindInfo.isLoopback) return
        val freshIp = bindInfo.address.hostAddress ?: return
        _state.update { s ->
            val payload = s.pairingPayload ?: return@update s
            if (payload.primaryHost == freshIp) return@update s
            s.copy(
                pairingPayload = payload.copy(primaryHost = freshIp),
                health = s.health.copy(boundInterface = bindInfo.interfaceName),
                statusBanner = if (s.stage == ClusterStage.PAIRING) {
                    "Cluster ${s.clusterId} active on $freshIp — scan QR or enter PIN ${payload.pin} on Supporting phones (up to ${s.clusterConfig.maxDevices} devices)"
                } else s.statusBanner
            )
        }
    }

    fun destroy() {
        shutdownCluster()
        scope.cancel()
    }
}
