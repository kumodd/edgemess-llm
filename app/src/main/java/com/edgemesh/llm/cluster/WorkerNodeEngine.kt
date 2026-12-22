package com.edgemesh.llm.cluster

import android.app.ActivityManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.util.Log
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.network.ControlFraming
import com.edgemesh.llm.network.ControlMessage
import com.edgemesh.llm.network.ModelTransferChannel
import com.edgemesh.llm.network.NetworkInterfaceBinder
import com.edgemesh.llm.network.TensorWorkerServer
import com.edgemesh.llm.network.TlsRpcTunnel
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.EphemeralTlsIdentity
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.Spake2Handshake
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.net.InetAddress
import java.util.UUID
import java.util.concurrent.atomic.AtomicLong
import javax.net.ssl.SSLSocket

/**
 * Resilient Supporting Device (Worker Node) runtime (system_design.md §2B):
 * - Maintains persistent Worker nodeId & TLS 1.3 identity across backgrounding & restarts
 * - Automatic background reconnection supervisor with NSD host resolution fallback
 * - Instant (<15ms) local cached shard SHA-256 verification on reconnect without re-streaming
 * - Executes assigned transformer layers via native POSIX mmap & streams live telemetry
 */
class WorkerNodeEngine(
    private val context: Context,
    nodeId: String = "worker-${UUID.randomUUID().toString().take(6)}",
    private val displayNameOverride: String? = null,
    private val preferLoopback: Boolean = false,
    private val sessionStore: ClusterSessionStore? = null,
    private val wifiManager: WifiDirectClusterManager? = null
) {
    data class WorkerUiState(
        val nodeId: String = "",
        val deviceName: String = "",
        val connectionState: NodeConnectionState = NodeConnectionState.DISCOVERED,
        val isSessionActive: Boolean = false,
        val isAutoReconnecting: Boolean = false,
        val isStandbyReconnecting: Boolean = false,
        val reconnectAttempt: Int = 0,
        val maxReconnectAttempts: Int = MAX_RECONNECT_ATTEMPTS,
        val clusterId: String = "",
        val primaryHost: String = "",
        val assignedModelName: String = "",
        val assignment: ShardAssignment? = null,
        val transferProgress: Float = 0f,
        val verifiedSha256: String = "",
        val mmapBytes: Long = 0L,
        val kvCachedTokens: Int = 0,
        val kvMaxTokens: Int = 4096,
        val tokensProcessed: Long = 0L,
        val lastForwardMs: Double = 0.0,
        val isGenerating: Boolean = false,
        val inferencePhase: String = "",
        val currentTurnTokens: Int = 0,
        val clusterTps: Double = 0.0,
        val rpcBytesTransferred: Long = 0L,
        val activeRpcStreams: Int = 0,
        val workerRssBytes: Long = 0L,
        val capability: DeviceCapability? = null,
        val telemetry: NodeTelemetrySnapshot? = null,
        val tlsCipherSuite: String = "TLS_AES_256_GCM_SHA384",
        val certFingerprintShort: String = "",
        val statusMessage: String = "Ready to join an EdgeMesh cluster",
        val errorMessage: String? = null
    )

    val nodeId: String = sessionStore?.getOrCreateWorkerNodeId() ?: nodeId

    private val appContext = context.applicationContext
    private val profiler = CapabilityProfiler(appContext)
    private val exceptionHandler = CoroutineExceptionHandler { _, throwable ->
        Log.e("EdgeMeshWorker", "Handled background worker coroutine error", throwable)
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO + exceptionHandler)
    private val controlWriteMutex = Mutex()
    private val reconnectWakeSignal = Channel<Unit>(Channel.CONFLATED)

    private val _state = MutableStateFlow(WorkerUiState(nodeId = this.nodeId))
    val state: StateFlow<WorkerUiState> = _state.asStateFlow()

    private var tlsIdentity: EphemeralTlsIdentity? = null
    private var tensorServer: TensorWorkerServer? = null
    private var transferServer: ModelTransferChannel.ShardReceiverServer? = null
    private var rpcTlsIngress: TlsRpcTunnel.WorkerRpcTlsIngress? = null

    @Volatile
    private var controlSocket: SSLSocket? = null
    private var controlOut: DataOutputStream? = null
    private var supervisorJob: Job? = null
    private var networkCallbackRegistered: Boolean = false
    private val shardMutex = Mutex()

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            if (autoReconnectEnabled && controlSocket == null) {
                reconnectWakeSignal.trySend(Unit)
            }
        }
    }

    @Volatile
    private var autoReconnectEnabled: Boolean = false

    @Volatile
    private var hasEstablishedSession: Boolean = false

    @Volatile
    private var nativeHandle: Long = -1L

    @Volatile
    private var rpcServerHandle: Long = -1L

    @Volatile
    private var localRpcServerPort: Int = 0

    @Volatile
    private var pendingPlan: ControlMessage.ShardPlanAssign? = null

    @Volatile
    private var memoryPressureTrimmed: Boolean = false

    @Volatile
    private var rpcKvCachedTokens: Int = 0

    @Volatile
    private var rpcKvMaxTokens: Int = 4096

    @Volatile
    private var primaryGenerating: Boolean = false

    private val tokensProcessedCounter = AtomicLong(0L)

    /**
     * Automatically resumes a previously paired Worker session after app restart or service revival.
     */
    fun restoreSavedSessionIfNeeded(): Boolean {
        val saved = sessionStore?.read() ?: return false
        if (saved.activeRole != DeviceRole.WORKER) return false
        val ws = saved.workerSession ?: return false
        if (autoReconnectEnabled && supervisorJob?.isActive == true) return true

        val restoredIdentity = if (ws.privateKeyBase64.isNotBlank() && ws.certificateBase64.isNotBlank()) {
            runCatching {
                EphemeralTlsIdentity.restore(this.nodeId, ws.privateKeyBase64, ws.certificateBase64)
            }.getOrNull()?.takeUnless { it.isExpiringSoon() }
        } else null

        hasEstablishedSession = true
        connectToPrimary(
            payload = ws.pairingPayload,
            restoredIdentity = restoredIdentity
        )
        return true
    }

    /**
     * Immediately wakes any backoff timer when the user opens/reopens the app or Wi-Fi recovers.
     */
    fun nudgeReconnectIfNeeded() {
        if (!restoreSavedSessionIfNeeded()) return
        if (autoReconnectEnabled && controlSocket == null) {
            reconnectWakeSignal.trySend(Unit)
        }
    }

    /**
     * Profiles local hardware and advertises this phone over local DNS-SD so nearby Primary
     * clusters scanning for compatible inference nodes see its RAM, GFLOPS, and backend.
     */
    fun advertiseAvailableWorkerNode() {
        if (preferLoopback) return
        scope.launch {
            val bind = NetworkInterfaceBinder.selectPrivateBindAddress(false)
            val cap = runCatching {
                profiler.profileDevice(
                    nodeId = this@WorkerNodeEngine.nodeId,
                    role = DeviceRole.WORKER,
                    hostAddress = bind.address.hostAddress.orEmpty(),
                    benchmarkDurationMs = 80
                ).let { c ->
                    if (!displayNameOverride.isNullOrBlank()) c.copy(deviceName = displayNameOverride) else c
                }
            }.getOrNull() ?: return@launch

            _state.update {
                it.copy(
                    deviceName = cap.deviceName,
                    capability = it.capability ?: cap
                )
            }
            wifiManager?.advertiseWorkerNodePresence(
                nodeId = this@WorkerNodeEngine.nodeId,
                deviceName = cap.deviceName,
                availableRamBytes = cap.availableRamBytes,
                gflops = cap.benchmarkGflops,
                backend = cap.resolvedBackend
            )
        }
    }

    fun connectToPrimary(
        payload: PairingPayload,
        restoredIdentity: EphemeralTlsIdentity? = null,
        overrideCapabilityTransform: ((DeviceCapability) -> DeviceCapability)? = null
    ) {
        stopSupervisorInternal(clearSession = false)
        autoReconnectEnabled = true
        ensureNetworkCallbackRegistered()

        // Mark session active synchronously at t=0ms so UI never flashes disconnected state on cold open
        _state.update {
            it.copy(
                connectionState = if (nativeHandle > 0L) NodeConnectionState.READY else NodeConnectionState.HANDSHAKING,
                isSessionActive = true,
                isAutoReconnecting = false,
                reconnectAttempt = 0,
                clusterId = payload.clusterId,
                primaryHost = payload.primaryHost,
                statusMessage = "Connecting to ${payload.clusterId} (${payload.primaryHost})…",
                errorMessage = null
            )
        }

        supervisorJob = scope.launch {
            val identity = restoredIdentity ?: tlsIdentity ?: EphemeralTlsIdentity.generate(this@WorkerNodeEngine.nodeId)
            tlsIdentity = identity

            // Persist worker pairing session immediately so app close/reopen resumes seamlessly
            sessionStore?.saveWorkerSession(
                ClusterSessionStore.PersistedWorkerSession(
                    pairingPayload = payload,
                    privateKeyBase64 = identity.encodePrivateKeyBase64(),
                    certificateBase64 = identity.encodeCertificateBase64()
                )
            )

            _state.update {
                it.copy(certFingerprintShort = identity.shortFingerprint)
            }

            // Profile hardware once up front so reconnects are instantaneous (<50ms)
            val initialBind = NetworkInterfaceBinder.selectPrivateBindAddress(preferLoopback)
            val cachedCapability = runCatching {
                val raw = profiler.profileDevice(
                    nodeId = this@WorkerNodeEngine.nodeId,
                    role = DeviceRole.WORKER,
                    hostAddress = initialBind.address.hostAddress.orEmpty(),
                    benchmarkDurationMs = if (preferLoopback) 60 else 120
                ).let { cap ->
                    if (!displayNameOverride.isNullOrBlank()) cap.copy(deviceName = displayNameOverride) else cap
                }
                overrideCapabilityTransform?.invoke(raw) ?: raw
            }.getOrNull()

            if (cachedCapability != null) {
                _state.update {
                    it.copy(
                        deviceName = cachedCapability.deviceName,
                        capability = cachedCapability
                    )
                }
            }

            val listenAddr = if (preferLoopback) {
                InetAddress.getByName("127.0.0.1")
            } else {
                InetAddress.getByName("0.0.0.0")
            }

            var attempt = 0
            var lastTriedHost = payload.primaryHost
            val p2pWatchJob = wifiManager?.let { wm ->
                launch {
                    wm.networkState.collect { net ->
                        if (net.isGroupFormed && !net.isGroupOwner && net.groupOwnerIp.isNotBlank() && controlSocket == null) {
                            reconnectWakeSignal.trySend(Unit)
                        }
                    }
                }
            }
            try {
            while (isActive && autoReconnectEnabled) {
                while (reconnectWakeSignal.tryReceive().isSuccess) { /* clear stale wake */ }
                try {
                    if (!preferLoopback &&
                        payload.wifiDirectSsid.isNotBlank() &&
                        payload.wifiDirectPassphrase.isNotBlank() &&
                        (attempt == 0 || attempt == 1 || attempt % 4 == 0)
                    ) {
                        val onTargetP2pGroup = wifiManager?.networkState?.value?.let { st ->
                            st.isGroupFormed && st.groupSsid.equals(payload.wifiDirectSsid, ignoreCase = true)
                        } == true
                        val hasP2pIp = NetworkInterfaceBinder.findP2pLocalAddress() != null
                        val localLanIsLoopback = NetworkInterfaceBinder.selectPrivateBindAddress(false).isLoopback
                        if ((!onTargetP2pGroup || !hasP2pIp) &&
                            (localLanIsLoopback || payload.primaryHost.startsWith("192.168.49.") || attempt >= 1)
                        ) {
                            _state.update {
                                it.copy(statusMessage = "Joining Wi-Fi Direct group ${payload.wifiDirectSsid}…")
                            }
                            wifiManager?.joinPrimaryPrivateGroup(payload.wifiDirectSsid, payload.wifiDirectPassphrase)
                            withTimeoutOrNull(4500L) {
                                reconnectWakeSignal.receive()
                            }
                        }
                    }

                    val currentHost = resolveBestPrimaryHost(payload, attempt)
                    lastTriedHost = currentHost
                    if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(currentHost)) {
                        throw SecurityException("Rejected non-private Primary host $currentHost")
                    }

                    val shardDir = File(appContext.filesDir, "worker_shards/${this@WorkerNodeEngine.nodeId}").apply { mkdirs() }
                    val availRamForRpc = cachedCapability?.availableRamBytes ?: 3_000_000_000L

                    // Bind Port B, Port C & encrypted ggml-rpc tunnel on 0.0.0.0 (with RFC1918 + mTLS peer-cert check)
                    ensureWorkerDataServersRunning(identity, listenAddr, shardDir, availRamForRpc)

                    val tPort = checkNotNull(tensorServer).boundPort
                    val mPort = checkNotNull(transferServer).boundPort
                    val rPort = rpcTlsIngress?.boundPort ?: 0

                    if (attempt > 0) {
                        val inStandby = attempt >= MAX_RECONNECT_ATTEMPTS && hasEstablishedSession
                        _state.update {
                            it.copy(
                                isAutoReconnecting = true,
                                isStandbyReconnecting = inStandby,
                                reconnectAttempt = attempt,
                                primaryHost = currentHost,
                                statusMessage = if (inStandby) {
                                    "Standby reconnect to ${payload.clusterId} ($currentHost)… [attempt $attempt]"
                                } else {
                                    "Reconnecting to ${payload.clusterId} ($currentHost)… [attempt $attempt/$MAX_RECONNECT_ATTEMPTS]"
                                }
                            )
                        }
                    }

                    val socket = identity.createClientSocket(
                        host = currentHost,
                        port = payload.controlPort,
                        expectedPeerFingerprint = null, // Authenticated via SPAKE2 + TLS cert binding below
                        connectTimeoutMs = 4500
                    )
                    socket.tcpNoDelay = true
                    socket.keepAlive = true
                    socket.soTimeout = 55_000 // Tolerate heavy Wi-Fi weight streaming when heartbeats queue behind bulk TLS traffic
                    controlSocket = socket

                    val peerPrimaryFp = EphemeralTlsIdentity.extractPeerFingerprint(socket)
                    val cipher = socket.session.cipherSuite ?: "TLS_AES_256_GCM_SHA384"

                    // Exact local interface IP selected by the OS kernel route to Primary (never a dormant P2P IP!)
                    val routedLocalIp = socket.localAddress?.hostAddress
                        ?.takeIf { it.isNotBlank() && it != "0.0.0.0" && it != "::" }
                        ?: NetworkInterfaceBinder.selectPrivateBindAddress(preferLoopback).address.hostAddress.orEmpty()

                    val inp = DataInputStream(BufferedInputStream(socket.inputStream, 32 * 1024))
                    val out = DataOutputStream(BufferedOutputStream(socket.outputStream, 32 * 1024))
                    controlOut = out

                    val cap = (cachedCapability ?: profiler.profileDevice(
                        nodeId = this@WorkerNodeEngine.nodeId,
                        role = DeviceRole.WORKER,
                        hostAddress = routedLocalIp,
                        benchmarkDurationMs = 80
                    )).copy(hostAddress = routedLocalIp)

                    // SPAKE2 mutual authentication bound to both TLS 1.3 certificates
                    val spake = Spake2Handshake(
                        isPrimary = false,
                        clusterId = payload.clusterId,
                        pin = payload.pin,
                        localNodeId = this@WorkerNodeEngine.nodeId,
                        localCertFingerprintHex = identity.fingerprintSha256
                    )
                    sendControl(
                        ControlMessage.Spake2Hello(
                            nodeId = this@WorkerNodeEngine.nodeId,
                            deviceName = cap.deviceName,
                            workerPublicShareHex = spake.publicShareHex(),
                            workerCertFingerprint = identity.fingerprintSha256,
                            workerHost = routedLocalIp,
                            workerTensorPort = tPort,
                            workerTransferPort = mPort,
                            workerRpcTlsPort = rPort
                        )
                    )

                    val challenge = ControlFraming.readFrame(inp) as? ControlMessage.Spake2Challenge
                        ?: throw IllegalStateException("Expected SPAKE2 challenge from Primary")

                    if (!challenge.primaryCertFingerprint.equals(peerPrimaryFp, ignoreCase = true)) {
                        throw SecurityException("Primary certificate fingerprint mismatch during SPAKE2")
                    }

                    spake.finish(
                        peerNodeId = challenge.primaryNodeId,
                        peerPublicShareHex = challenge.primaryPublicShareHex,
                        peerCertFingerprintHex = peerPrimaryFp
                    )

                    if (!spake.verifyPeerConfirmation(challenge.primaryConfirmHex)) {
                        throw SecurityException("SPAKE2 authentication failed — incorrect PIN")
                    }

                    identity.pinPeerFingerprint(peerPrimaryFp)

                    // Persist latest verified Primary host & cert fingerprint
                    if (payload.certFingerprintSha256 != peerPrimaryFp || payload.primaryHost != currentHost) {
                        sessionStore?.saveWorkerSession(
                            ClusterSessionStore.PersistedWorkerSession(
                                pairingPayload = payload.copy(
                                    primaryHost = currentHost,
                                    certFingerprintSha256 = peerPrimaryFp
                                ),
                                privateKeyBase64 = identity.encodePrivateKeyBase64(),
                                certificateBase64 = identity.encodeCertificateBase64()
                            )
                        )
                    }

                    sendControl(
                        ControlMessage.Spake2Verify(
                            nodeId = this@WorkerNodeEngine.nodeId,
                            workerConfirmHex = spake.localConfirmationHex(),
                            capability = cap
                        )
                    )

                    val result = ControlFraming.readFrame(inp) as? ControlMessage.PairingResult
                        ?: throw IllegalStateException("Missing pairing confirmation")
                    if (!result.accepted) {
                        throw SecurityException(result.reason.ifBlank { "Cluster rejected pairing" })
                    }

                    // Connected & authenticated! Reset backoff counter
                    attempt = 0
                    hasEstablishedSession = true
                    val alreadyHasLoadedShard = nativeHandle > 0L
                    _state.update {
                        it.copy(
                            connectionState = if (alreadyHasLoadedShard) NodeConnectionState.READY else NodeConnectionState.AUTHENTICATED,
                            isSessionActive = true,
                            isAutoReconnecting = false,
                            isStandbyReconnecting = false,
                            reconnectAttempt = 0,
                            primaryHost = currentHost,
                            tlsCipherSuite = cipher,
                            errorMessage = null,
                            statusMessage = if (alreadyHasLoadedShard) {
                                "Reconnected seamlessly — ${it.assignment?.layerLabel ?: "Shard"} active in memory"
                            } else {
                                "Authenticated (TLS 1.3 + SPAKE2). Synchronizing model shard…"
                            }
                        )
                    }

                    while (isActive && autoReconnectEnabled && !socket.isClosed) {
                        val msg = ControlFraming.readFrame(inp)
                        handleControlMessage(msg, shardDir)
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (sec: SecurityException) {
                    // Permanent auth failure (wrong PIN / cluster full) -> stop auto-reconnect and notify user
                    Log.e("EdgeMeshWorker", "Permanent pairing error: ${sec.message}")
                    autoReconnectEnabled = false
                    sessionStore?.clearActiveSession()
                    _state.update {
                        it.copy(
                            connectionState = NodeConnectionState.DISCONNECTED,
                            isSessionActive = false,
                            isAutoReconnecting = false,
                            statusMessage = "Authentication rejected",
                            errorMessage = sec.message ?: "Authentication failed"
                        )
                    }
                    break
                } catch (e: Exception) {
                    Log.w("EdgeMeshWorker", "Transient connection interruption (attempt ${attempt + 1}/$MAX_RECONNECT_ATTEMPTS): ${e.message}")
                    rpcTlsIngress?.closeActiveClients()
                    runCatching { controlSocket?.close() }
                    controlSocket = null
                    controlOut = null

                    if (!autoReconnectEnabled || !isActive) break

                    attempt++
                    if (attempt >= MAX_RECONNECT_ATTEMPTS && !hasEstablishedSession) {
                        Log.e("EdgeMeshWorker", "Reached max initial reconnect attempts ($MAX_RECONNECT_ATTEMPTS); stopping")
                        autoReconnectEnabled = false
                        sessionStore?.clearActiveSession()
                        _state.update {
                            it.copy(
                                connectionState = NodeConnectionState.DISCONNECTED,
                                isSessionActive = false,
                                isAutoReconnecting = false,
                                isStandbyReconnecting = false,
                                reconnectAttempt = attempt,
                                statusMessage = "Connection stopped after $MAX_RECONNECT_ATTEMPTS attempts",
                                errorMessage = "Could not connect to ${payload.clusterId} ($lastTriedHost) after $MAX_RECONNECT_ATTEMPTS retries: ${e.message ?: "network unreachable"}. Verify both phones have Wi-Fi enabled and re-scan the Primary QR code."
                            )
                        }
                        break
                    }

                    wifiManager?.startPeerDiscovery()
                    val inStandby = attempt >= MAX_RECONNECT_ATTEMPTS && hasEstablishedSession
                    val backoffMs = if (inStandby) {
                        when (attempt - MAX_RECONNECT_ATTEMPTS) {
                            0 -> 10_000L
                            1 -> 20_000L
                            else -> 30_000L
                        }
                    } else {
                        when {
                            attempt <= 2 -> 1000L
                            attempt <= 5 -> 2000L
                            else -> 3500L
                        }
                    }
                    _state.update {
                        it.copy(
                            isSessionActive = true,
                            isAutoReconnecting = true,
                            isStandbyReconnecting = inStandby,
                            reconnectAttempt = attempt,
                            statusMessage = if (inStandby) {
                                "Standby — waiting for Primary (retrying in ${backoffMs / 1000}s)…"
                            } else {
                                "Connection interrupted — retrying ($attempt/$MAX_RECONNECT_ATTEMPTS) in ${backoffMs / 1000.0}s…"
                            }
                        )
                    }
                    withTimeoutOrNull(backoffMs) {
                        reconnectWakeSignal.receive()
                    }
                } finally {
                    rpcTlsIngress?.closeActiveClients()
                    runCatching { controlSocket?.close() }
                    controlSocket = null
                    controlOut = null
                }
            }
            } finally {
                p2pWatchJob?.cancel()
            }
        }
    }

    private fun resolveBestPrimaryHost(payload: PairingPayload, attempt: Int): String {
        val net = wifiManager?.networkState?.value
        val hasLoopbackOnly = NetworkInterfaceBinder.selectPrivateBindAddress(false).isLoopback
        if (net != null && net.isGroupFormed && !net.isGroupOwner && net.groupOwnerIp.isNotBlank()) {
            if (payload.primaryHost.startsWith("192.168.49.") || attempt >= 1 || hasLoopbackOnly) {
                return net.groupOwnerIp
            }
        }
        if (NetworkInterfaceBinder.findP2pLocalAddress() != null && payload.wifiDirectHost.isNotBlank()) {
            if (payload.primaryHost.startsWith("192.168.49.") || attempt >= 1) {
                return payload.wifiDirectHost
            }
        }
        if (attempt >= 2) {
            val nsdMatch = wifiManager?.discoveredPeers?.value?.firstOrNull { peer ->
                peer.source == WifiDirectClusterManager.PeerSource.LOCAL_NSD &&
                    peer.displayName.equals("EdgeMesh-${payload.clusterId}", ignoreCase = true)
            }
            if (!nsdMatch?.address.isNullOrBlank()) {
                return nsdMatch.address
            }
        }
        return payload.primaryHost
    }

    private fun ensureNetworkCallbackRegistered() {
        if (networkCallbackRegistered) return
        runCatching {
            val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
            val req = NetworkRequest.Builder()
                .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
                .build()
            cm.registerNetworkCallback(req, networkCallback)
            networkCallbackRegistered = true
        }
    }

    private fun unregisterNetworkCallback() {
        if (!networkCallbackRegistered) return
        runCatching {
            val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            cm?.unregisterNetworkCallback(networkCallback)
        }
        networkCallbackRegistered = false
    }

    private fun ensureWorkerDataServersRunning(
        identity: EphemeralTlsIdentity,
        bindAddress: java.net.InetAddress,
        shardDir: File,
        availableRamBytes: Long = 3_000_000_000L
    ) {
        ensureRpcWorkerRunning(identity, bindAddress, availableRamBytes)

        if (tensorServer == null) {
            val tServer = TensorWorkerServer(
                tlsIdentity = identity,
                bindAddress = bindAddress,
                port = 0,
                onForwardRequest = { packet ->
                    val handle = nativeHandle
                    require(handle > 0L) { "Worker shard not loaded in mmap yet" }
                    val out = NativeInferenceBridge.forwardLayers(
                        handle = handle,
                        inputActivation = packet.payload,
                        seqPos = packet.seqPos,
                        chunkLen = packet.chunkLen,
                        useInt8 = packet.precision == ActivationPrecision.INT8
                    )
                    val count = tokensProcessedCounter.addAndGet(packet.chunkLen.toLong())
                    val nativeTel = NativeInferenceBridge.getShardTelemetry(handle)
                    _state.update {
                        it.copy(
                            connectionState = NodeConnectionState.PROCESSING,
                            tokensProcessed = count,
                            kvCachedTokens = nativeTel.kvCachedTokens,
                            kvMaxTokens = nativeTel.kvMaxTokens,
                            lastForwardMs = nativeTel.lastForwardMs
                        )
                    }
                    out
                }
            )
            tServer.start(scope)
            tensorServer = tServer
        }

        if (transferServer == null) {
            val mServer = ModelTransferChannel.ShardReceiverServer(
                tlsIdentity = identity,
                bindAddress = bindAddress,
                port = 0,
                shardDirectory = shardDir,
                onProgress = { progress ->
                    _state.update {
                        it.copy(
                            connectionState = NodeConnectionState.RECEIVING_SHARD,
                            transferProgress = progress,
                            statusMessage = "Receiving GGUF shard (${(progress * 100).toInt()}%)…"
                        )
                    }
                },
                onShardVerified = { file, startLayer, endLayer, sha256 ->
                    onShardReceivedAndVerified(file, startLayer, endLayer, sha256, alreadyCached = false)
                }
            )
            mServer.start(scope)
            transferServer = mServer
        }
    }

    private fun ensureRpcWorkerRunning(
        identity: EphemeralTlsIdentity,
        bindAddress: java.net.InetAddress,
        availableRamBytes: Long
    ) {
        if (!NativeInferenceBridge.isNativeLoaded) return
        if (rpcServerHandle <= 0L) {
            val cacheDir = File(appContext.filesDir, "worker_rpc_cache/${this@WorkerNodeEngine.nodeId}").apply { mkdirs() }
            pruneRpcCacheDirectory(cacheDir)
            val nThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
            val safeLimit = ShardPlanner.safePhysicalRamBudgetBytes(
                role = DeviceRole.WORKER,
                availableRamBytes = availableRamBytes
            ).coerceAtLeast(256_000_000L)
            val (handle, boundPort) = NativeInferenceBridge.startRpcWorkerServer(
                bindHost = "127.0.0.1",
                port = 0,
                cacheDir = cacheDir.absolutePath,
                nThreads = nThreads,
                memLimitBytes = safeLimit
            )
            if (handle > 0L && boundPort > 0) {
                rpcServerHandle = handle
                localRpcServerPort = boundPort
                val ingress = TlsRpcTunnel.WorkerRpcTlsIngress(
                    tlsIdentity = identity,
                    bindAddress = bindAddress,
                    localRpcPort = boundPort
                )
                ingress.start(scope)
                rpcTlsIngress = ingress
            }
        } else if (rpcTlsIngress == null && localRpcServerPort > 0) {
            val ingress = TlsRpcTunnel.WorkerRpcTlsIngress(
                tlsIdentity = identity,
                bindAddress = bindAddress,
                localRpcPort = localRpcServerPort
            )
            ingress.start(scope)
            rpcTlsIngress = ingress
        }
    }

    private fun stopRpcWorker() {
        rpcTlsIngress?.stop()
        rpcTlsIngress = null
        val h = rpcServerHandle
        rpcServerHandle = -1L
        localRpcServerPort = 0
        if (h > 0L) {
            NativeInferenceBridge.stopRpcWorkerServer(h)
        }
    }

    private suspend fun handleControlMessage(msg: ControlMessage, shardDir: File) {
        when (msg) {
            is ControlMessage.ShardPlanAssign -> {
                pendingPlan = msg
                val a = msg.assignment

                // Real distributed ggml-rpc mode (weights streamed/cached directly via mTLS 1.3 RPC tunnel)
                if (a.transferBytes == 0L) {
                    val id = tlsIdentity
                    val listenAddr = if (preferLoopback) InetAddress.getByName("127.0.0.1") else InetAddress.getByName("0.0.0.0")
                    val cacheDir = File(appContext.filesDir, "worker_rpc_cache/${this@WorkerNodeEngine.nodeId}").apply { mkdirs() }
                    pruneRpcCacheDirectory(cacheDir)
                    // Evict any wedged half-open client blocking rpc_server_accept_loop and free old buffers before sampling RAM
                    rpcTlsIngress?.closeActiveClients()
                    delay(150L)
                    val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                    val memInfo = ActivityManager.MemoryInfo()
                    am?.getMemoryInfo(memInfo)
                    val selfRss = NativeInferenceBridge.getProcessRssBytes()
                    val reclaimableSelf = (selfRss - 180_000_000L).coerceAtLeast(0L)
                    val freshAvail = if (memInfo.availMem > 0L) {
                        (memInfo.availMem + reclaimableSelf).coerceAtMost(memInfo.totalMem.coerceAtLeast(memInfo.availMem))
                    } else {
                        _state.value.capability?.availableRamBytes ?: 3_000_000_000L
                    }
                    val baseSafeLimit = ShardPlanner.safePhysicalRamBudgetBytes(
                        role = DeviceRole.WORKER,
                        availableRamBytes = freshAvail
                    )
                    val maxWithOsMargin = (freshAvail - 420_000_000L).coerceAtLeast(256_000_000L)
                    val freshSafeLimit = (baseSafeLimit + 200_000_000L)
                        .coerceAtMost(maxWithOsMargin)
                        .coerceAtLeast(256_000_000L)
                    if (id != null && (rpcServerHandle <= 0L || rpcTlsIngress == null)) {
                        ensureRpcWorkerRunning(id, listenAddr, freshAvail)
                    } else if (rpcServerHandle > 0L) {
                        NativeInferenceBridge.updateRpcWorkerMemLimit(rpcServerHandle, freshSafeLimit)
                    }
                    rpcTlsIngress?.resetTransferStats()
                    rpcKvCachedTokens = 0
                    rpcKvMaxTokens = a.maxContextTokens
                    primaryGenerating = false
                    val currentRpcTlsPort = rpcTlsIngress?.boundPort ?: 0
                    val readyOk = !NativeInferenceBridge.isNativeLoaded || (rpcServerHandle > 0L && currentRpcTlsPort > 0)
                    val rssBytes = NativeInferenceBridge.getProcessRssBytes()
                    sendControl(
                        ControlMessage.ShardVerifiedAck(
                            nodeId = this.nodeId,
                            startLayer = a.startLayer,
                            endLayer = a.endLayer,
                            verified = readyOk,
                            actualSha256 = "ggml-rpc",
                            mmapBytes = rssBytes,
                            errorMessage = if (readyOk) "" else "Worker ggml-rpc server unavailable",
                            alreadyCachedOnWorker = true,
                            planEpoch = msg.planEpoch,
                            workerRpcTlsPort = currentRpcTlsPort
                        )
                    )
                    _state.update {
                        it.copy(
                            connectionState = if (readyOk) NodeConnectionState.READY else NodeConnectionState.FAILED,
                            isAutoReconnecting = false,
                            isGenerating = false,
                            inferencePhase = "IDLE",
                            currentTurnTokens = 0,
                            assignedModelName = msg.modelName,
                            assignment = a,
                            transferProgress = if (readyOk) 1f else 0f,
                            mmapBytes = rssBytes,
                            workerRssBytes = rssBytes,
                            rpcBytesTransferred = 0L,
                            kvCachedTokens = 0,
                            kvMaxTokens = a.maxContextTokens,
                            statusMessage = if (readyOk) {
                                "Ready — ${a.layerLabel} hosted via encrypted ggml-rpc"
                            } else {
                                "Failed to initialize ggml-rpc worker engine"
                            }
                        )
                    }
                    return
                }

                val safeNode = a.nodeId.replace(Regex("[^A-Za-z0-9_-]"), "_")
                val shaTag = a.expectedSha256.take(8).ifBlank { "raw" }
                val cachedShardFile = File(shardDir, "${safeNode}_L${a.startLayer}_L${a.endLayer}_$shaTag.shard")

                // Fast-path #1 (<1 ms): exact verified shard is ALREADY memory-mapped in RAM!
                val currentHandle = nativeHandle
                val curState = _state.value
                if (
                    currentHandle > 0L &&
                    a.expectedSha256.isNotBlank() &&
                    curState.verifiedSha256.equals(a.expectedSha256, ignoreCase = true) &&
                    curState.assignment?.startLayer == a.startLayer &&
                    curState.assignment.endLayer == a.endLayer
                ) {
                    val mmapBytes = NativeInferenceBridge.getShardTelemetry(currentHandle).mmapBytes
                    sendControl(
                        ControlMessage.ShardVerifiedAck(
                            nodeId = this.nodeId,
                            startLayer = a.startLayer,
                            endLayer = a.endLayer,
                            verified = true,
                            actualSha256 = curState.verifiedSha256,
                            mmapBytes = mmapBytes,
                            errorMessage = "",
                            alreadyCachedOnWorker = true,
                            planEpoch = msg.planEpoch
                        )
                    )
                    _state.update {
                        it.copy(
                            connectionState = NodeConnectionState.READY,
                            isAutoReconnecting = false,
                            assignedModelName = msg.modelName,
                            assignment = a,
                            transferProgress = 1f,
                            statusMessage = "Ready — L${a.startLayer}–L${a.endLayer} active in RAM & SHA-256 verified"
                        )
                    }
                    return
                }

                // Fast-path #2 (<10 ms via .sha256 sidecar): identical shard is already verified on local UFS flash!
                if (ModelTransferChannel.verifyCachedShardFast(cachedShardFile, a.transferBytes, a.expectedSha256)) {
                    Log.i("EdgeMeshWorker", "Reusing cached verified shard ${a.layerLabel} on reconnect!")
                    _state.update {
                        it.copy(
                            assignedModelName = msg.modelName,
                            assignment = a,
                            transferProgress = 1f
                        )
                    }
                    onShardReceivedAndVerified(
                        file = cachedShardFile,
                        startLayer = a.startLayer,
                        endLayer = a.endLayer,
                        sha256 = a.expectedSha256.lowercase(),
                        alreadyCached = true
                    )
                    return
                }

                // Cache miss: notify Primary immediately (<2 ms) so Port C streaming starts without waiting
                _state.update {
                    it.copy(
                        connectionState = NodeConnectionState.RECEIVING_SHARD,
                        assignedModelName = msg.modelName,
                        assignment = a,
                        transferProgress = 0f,
                        statusMessage = "Assigned ${a.layerLabel} (${a.layerCount} layers) — receiving weights…"
                    )
                }
                sendControl(
                    ControlMessage.ShardVerifiedAck(
                        nodeId = this.nodeId,
                        startLayer = a.startLayer,
                        endLayer = a.endLayer,
                        verified = false,
                        actualSha256 = "",
                        mmapBytes = 0L,
                        errorMessage = "CACHE_MISS",
                        alreadyCachedOnWorker = false,
                        planEpoch = msg.planEpoch
                    )
                )
            }

            is ControlMessage.InferenceStatusSync -> {
                primaryGenerating = msg.isGenerating
                if (msg.kvCachedTokens >= 0) rpcKvCachedTokens = msg.kvCachedTokens
                if (msg.kvMaxTokens > 0) rpcKvMaxTokens = msg.kvMaxTokens
                if (nativeHandle <= 0L && msg.totalTokensProcessed > tokensProcessedCounter.get()) {
                    tokensProcessedCounter.set(msg.totalTokensProcessed)
                }
                val rpcBytes = rpcTlsIngress?.totalBytesTransferred ?: 0L
                val rpcConns = rpcTlsIngress?.activeConnections ?: 0
                val rss = NativeInferenceBridge.getProcessRssBytes()

                _state.update { cur ->
                    val layerText = cur.assignment?.layerLabel ?: "Assigned Layers"
                    val nextConn = when {
                        msg.isGenerating -> NodeConnectionState.PROCESSING
                        cur.assignment != null -> NodeConnectionState.READY
                        else -> cur.connectionState
                    }
                    val nextStatus = when {
                        msg.isGenerating && msg.phase == "PREFILL" ->
                            "Prefilling prompt across $layerText…"
                        msg.isGenerating ->
                            "Generating on $layerText · ${msg.turnTokensGenerated} tok · ${"%.1f".format(msg.currentTps)} tok/s"
                        else ->
                            "Ready — $layerText (${msg.turnTokensGenerated} tok · ${"%.1f".format(msg.currentTps)} tok/s)"
                    }
                    cur.copy(
                        connectionState = nextConn,
                        isAutoReconnecting = false,
                        isGenerating = msg.isGenerating,
                        inferencePhase = msg.phase,
                        assignedModelName = msg.modelName.ifBlank { cur.assignedModelName },
                        currentTurnTokens = msg.turnTokensGenerated,
                        tokensProcessed = if (nativeHandle <= 0L) msg.totalTokensProcessed else cur.tokensProcessed,
                        clusterTps = msg.currentTps,
                        lastForwardMs = msg.avgStepMs,
                        kvCachedTokens = if (msg.kvCachedTokens >= 0) msg.kvCachedTokens else cur.kvCachedTokens,
                        kvMaxTokens = if (msg.kvMaxTokens > 0) msg.kvMaxTokens else cur.kvMaxTokens,
                        rpcBytesTransferred = rpcBytes,
                        activeRpcStreams = rpcConns,
                        workerRssBytes = rss,
                        statusMessage = nextStatus
                    )
                }
            }

            is ControlMessage.HeartbeatPing -> {
                if (msg.kvCachedTokens >= 0) rpcKvCachedTokens = msg.kvCachedTokens
                if (msg.kvMaxTokens > 0) rpcKvMaxTokens = msg.kvMaxTokens
                val hasAssignedLayers = _state.value.assignment != null
                primaryGenerating = msg.isGenerating && hasAssignedLayers

                val rpcBytes = rpcTlsIngress?.totalBytesTransferred ?: 0L
                val rpcConns = rpcTlsIngress?.activeConnections ?: 0
                val rpcActive = rpcTlsIngress?.hasRecentActivity(2000L) == true
                val rss = NativeInferenceBridge.getProcessRssBytes()
                val generatingNow = hasAssignedLayers &&
                    (msg.isGenerating || primaryGenerating || (rpcActive && _state.value.isGenerating))

                val rawSnap = profiler.sampleLiveTelemetry(
                    nodeId = this.nodeId,
                    nativeHandle = nativeHandle,
                    rttLatencyMs = 0.0,
                    tokensProcessed = tokensProcessedCounter.get(),
                    memoryPressureTrimmed = memoryPressureTrimmed
                )
                val effectiveKvUsed = if (nativeHandle > 0L) rawSnap.kvCachedTokens else rpcKvCachedTokens
                val effectiveKvMax = if (nativeHandle > 0L) rawSnap.kvMaxTokens else rpcKvMaxTokens
                val snap = rawSnap.copy(
                    kvCachedTokens = effectiveKvUsed,
                    kvMaxTokens = effectiveKvMax
                )

                _state.update { cur ->
                    val nextConn = when {
                        generatingNow -> NodeConnectionState.PROCESSING
                        cur.connectionState == NodeConnectionState.PROCESSING && cur.assignment != null -> NodeConnectionState.READY
                        cur.assignment == null && cur.connectionState == NodeConnectionState.PROCESSING -> NodeConnectionState.AUTHENTICATED
                        else -> cur.connectionState
                    }
                    cur.copy(
                        telemetry = snap,
                        isAutoReconnecting = false,
                        isGenerating = generatingNow,
                        kvCachedTokens = effectiveKvUsed,
                        kvMaxTokens = effectiveKvMax,
                        rpcBytesTransferred = rpcBytes,
                        activeRpcStreams = rpcConns,
                        workerRssBytes = rss,
                        connectionState = nextConn
                    )
                }
                sendControl(
                    ControlMessage.HeartbeatPong(
                        sequence = msg.sequence,
                        echoSentAtMs = msg.sentAtMs,
                        telemetry = snap
                    )
                )
            }

            is ControlMessage.KvCacheCommand -> {
                val h = nativeHandle
                if (h > 0L) {
                    when (msg.action) {
                        ControlMessage.KvAction.RESET -> NativeInferenceBridge.resetKvCache(h)
                        ControlMessage.KvAction.SHRINK -> NativeInferenceBridge.shrinkKvCache(h, msg.newMaxTokens)
                        ControlMessage.KvAction.EVICT_HALF -> {
                            val curMax = NativeInferenceBridge.getShardTelemetry(h).kvMaxTokens
                            NativeInferenceBridge.shrinkKvCache(h, (curMax / 2).coerceAtLeast(256))
                        }
                    }
                    val tel = NativeInferenceBridge.getShardTelemetry(h)
                    _state.update { it.copy(kvCachedTokens = tel.kvCachedTokens, kvMaxTokens = tel.kvMaxTokens) }
                } else {
                    when (msg.action) {
                        ControlMessage.KvAction.RESET -> {
                            rpcKvCachedTokens = 0
                            _state.update { it.copy(kvCachedTokens = 0, currentTurnTokens = 0) }
                        }
                        ControlMessage.KvAction.SHRINK -> {
                            rpcKvMaxTokens = msg.newMaxTokens
                            _state.update { it.copy(kvMaxTokens = msg.newMaxTokens) }
                        }
                        ControlMessage.KvAction.EVICT_HALF -> {
                            val reduced = (rpcKvMaxTokens / 2).coerceAtLeast(256)
                            rpcKvMaxTokens = reduced
                            _state.update { it.copy(kvMaxTokens = reduced) }
                        }
                    }
                }
            }

            is ControlMessage.ClusterNotice -> {
                when (msg.code) {
                    "SHUTDOWN", "DISCONNECT_BY_PRIMARY" -> {
                        primaryGenerating = false
                        _state.update { it.copy(isGenerating = false, inferencePhase = "", statusMessage = msg.detail) }
                        disconnect(clearSavedSession = true)
                    }
                    "SET_IDLE" -> {
                        val old = nativeHandle
                        nativeHandle = -1L
                        if (old > 0L) NativeInferenceBridge.unloadShard(old)
                        stopRpcWorker()
                        primaryGenerating = false
                        rpcKvCachedTokens = 0
                        _state.update {
                            it.copy(
                                connectionState = NodeConnectionState.AUTHENTICATED,
                                isGenerating = false,
                                inferencePhase = "",
                                assignedModelName = "",
                                assignment = null,
                                currentTurnTokens = 0,
                                clusterTps = 0.0,
                                lastForwardMs = 0.0,
                                mmapBytes = 0L,
                                rpcBytesTransferred = 0L,
                                activeRpcStreams = 0,
                                statusMessage = msg.detail.ifBlank { "Connected — Idle Standby (0 layers assigned)" }
                            )
                        }
                    }
                    "DISTRIBUTION_ABORTED" -> {
                        val old = nativeHandle
                        nativeHandle = -1L
                        if (old > 0L) NativeInferenceBridge.unloadShard(old)
                        primaryGenerating = false
                        _state.update {
                            it.copy(
                                connectionState = NodeConnectionState.AUTHENTICATED,
                                isGenerating = false,
                                inferencePhase = "",
                                assignment = null,
                                transferProgress = 0f,
                                statusMessage = msg.detail.ifBlank { "Distribution cancelled — ready for another model" }
                            )
                        }
                    }
                    else -> {
                        _state.update { it.copy(statusMessage = msg.detail) }
                    }
                }
            }

            else -> Unit
        }
    }

    private suspend fun onShardReceivedAndVerified(
        file: File,
        startLayer: Int,
        endLayer: Int,
        sha256: String,
        alreadyCached: Boolean
    ) = shardMutex.withLock {
        _state.update {
            it.copy(
                connectionState = NodeConnectionState.VERIFYING_SHARD,
                transferProgress = 1f,
                statusMessage = if (alreadyCached) {
                    "Verified cached shard L$startLayer–L$endLayer — mapping memory…"
                } else {
                    "SHA-256 verified! Memory-mapping shard via POSIX mmap…"
                }
            )
        }
        val old = nativeHandle
        if (old > 0L) {
            NativeInferenceBridge.unloadShard(old)
        }
        val plan = pendingPlan
        val hiddenDim = plan?.hiddenDim ?: 4096
        val maxCtx = plan?.assignment?.maxContextTokens ?: 4096

        val handle = NativeInferenceBridge.loadShardMmap(
            shardPath = file.absolutePath,
            startLayer = startLayer,
            endLayer = endLayer,
            hiddenDim = hiddenDim,
            maxContextTokens = maxCtx
        )
        nativeHandle = handle
        val loaded = handle > 0L
        val mmapBytes = if (loaded) NativeInferenceBridge.getShardTelemetry(handle).mmapBytes else 0L

        sendControl(
            ControlMessage.ShardVerifiedAck(
                nodeId = this.nodeId,
                startLayer = startLayer,
                endLayer = endLayer,
                verified = loaded,
                actualSha256 = sha256,
                mmapBytes = mmapBytes,
                errorMessage = if (loaded) "" else "POSIX mmap failed on worker",
                alreadyCachedOnWorker = alreadyCached,
                planEpoch = plan?.planEpoch ?: 0L
            )
        )

        _state.update {
            it.copy(
                connectionState = if (loaded) NodeConnectionState.READY else NodeConnectionState.FAILED,
                isAutoReconnecting = false,
                verifiedSha256 = sha256,
                mmapBytes = mmapBytes,
                kvMaxTokens = maxCtx,
                statusMessage = if (loaded) {
                    "Ready — L$startLayer–L$endLayer mmap'd & SHA-256 verified"
                } else {
                    "Failed to mmap model shard"
                }
            )
        }
    }

    fun onCriticalMemoryPressure() {
        val h = nativeHandle
        val reduced = if (h > 0L) {
            val current = NativeInferenceBridge.getShardTelemetry(h).kvMaxTokens
            val target = (current / 2).coerceAtLeast(256)
            NativeInferenceBridge.shrinkKvCache(h, target)
            target
        } else {
            val target = (rpcKvMaxTokens / 2).coerceAtLeast(256)
            rpcKvMaxTokens = target
            target
        }
        memoryPressureTrimmed = true
        _state.update {
            it.copy(
                kvMaxTokens = reduced,
                statusMessage = "OS memory pressure — KV-cache shrunk to $reduced tokens"
            )
        }
        scope.launch {
            runCatching {
                sendControl(
                    ControlMessage.ClusterNotice(
                        code = "MEMORY_PRESSURE",
                        detail = "Worker $nodeId low memory; targetKvMax=$reduced"
                    )
                )
            }
        }
    }

    private suspend fun sendControl(msg: ControlMessage) {
        controlWriteMutex.withLock {
            val out = controlOut ?: return
            ControlFraming.writeFrame(out, msg)
        }
    }

    fun disconnect(clearSavedSession: Boolean = true) {
        primaryGenerating = false
        rpcKvCachedTokens = 0
        stopSupervisorInternal(clearSession = clearSavedSession)
        _state.update {
            it.copy(
                connectionState = NodeConnectionState.DISCONNECTED,
                isSessionActive = false,
                isAutoReconnecting = false,
                isStandbyReconnecting = false,
                isGenerating = false,
                inferencePhase = "",
                statusMessage = "Disconnected"
            )
        }
    }

    private fun stopSupervisorInternal(clearSession: Boolean) {
        autoReconnectEnabled = false
        if (clearSession) {
            hasEstablishedSession = false
            unregisterNetworkCallback()
            sessionStore?.clearActiveSession()
            val h = nativeHandle
            nativeHandle = -1L
            if (h > 0L) NativeInferenceBridge.unloadShard(h)
        }
        supervisorJob?.cancel()
        supervisorJob = null
        runCatching { controlSocket?.close() }
        controlSocket = null
        controlOut = null
        if (clearSession) {
            tensorServer?.stop()
            tensorServer = null
            transferServer?.stop()
            transferServer = null
            stopRpcWorker()
        }
    }

    fun destroy() {
        unregisterNetworkCallback()
        stopSupervisorInternal(clearSession = false)
        tensorServer?.stop()
        tensorServer = null
        transferServer?.stop()
        transferServer = null
        stopRpcWorker()
        val h = nativeHandle
        nativeHandle = -1L
        if (h > 0L) NativeInferenceBridge.unloadShard(h)
        scope.cancel()
    }

    companion object {
        const val MAX_RECONNECT_ATTEMPTS = 25
        const val DEFAULT_RPC_CACHE_MAX_BYTES = 3_000_000_000L
        const val DEFAULT_RPC_CACHE_MIN_FREE_BYTES = 1_500_000_000L

        /**
         * Prunes stale `tmp_*` files and LRU-evicts oldest cached tensor files from [cacheDir]
         * so multi-day model switching never exhausts Worker device storage.
         */
        fun pruneRpcCacheDirectory(
            cacheDir: File,
            maxBytes: Long = DEFAULT_RPC_CACHE_MAX_BYTES,
            minFreeBytes: Long = DEFAULT_RPC_CACHE_MIN_FREE_BYTES,
            freeSpaceBytesProvider: () -> Long = { runCatching { cacheDir.usableSpace }.getOrDefault(Long.MAX_VALUE) }
        ): Long {
            if (!cacheDir.exists() || !cacheDir.isDirectory) return 0L
            val allFiles = cacheDir.listFiles { f -> f.isFile }?.toMutableList() ?: return 0L
            var freedBytes = 0L

            // Always remove abandoned temp files from interrupted transfers
            val iter = allFiles.iterator()
            while (iter.hasNext()) {
                val f = iter.next()
                if (f.name.startsWith("tmp_")) {
                    val len = f.length()
                    if (runCatching { f.delete() }.getOrDefault(false)) {
                        freedBytes += len
                    }
                    iter.remove()
                }
            }

            val freeNow = freeSpaceBytesProvider()
            val effectiveCap = when {
                freeNow < minFreeBytes -> 0L
                freeNow < Long.MAX_VALUE / 4 -> minOf(maxBytes, (freeNow / 4L).coerceAtLeast(256_000_000L))
                else -> maxBytes
            }

            var totalBytes = allFiles.sumOf { it.length() }
            if (totalBytes <= effectiveCap) return freedBytes

            // Evict oldest modified files first (LRU approximation across Android filesystems)
            val oldestFirst = allFiles.sortedBy { it.lastModified() }
            for (f in oldestFirst) {
                if (totalBytes <= effectiveCap) break
                val len = f.length()
                if (runCatching { f.delete() }.getOrDefault(false)) {
                    totalBytes -= len
                    freedBytes += len
                }
            }
            return freedBytes
        }
    }
}
