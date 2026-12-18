package com.edgemesh.llm.network

import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.p2p.WifiP2pConfig
import android.net.wifi.p2p.WifiP2pDevice
import android.net.wifi.p2p.WifiP2pManager
import android.os.Build
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.net.ServerSocket

/**
 * Manages private zero-internet wireless connectivity using Android WifiP2pManager (Wi-Fi Direct
 * preferring 5 GHz band) paired with bidirectional NetworkServiceDiscovery (NSD `_edgemesh._tcp.`)
 * for automatic compatible peer & cluster discovery, capability advertisement, and graceful timeout handling.
 */
class WifiDirectClusterManager(private val context: Context) {

    data class DiscoveredPeer(
        val id: String,
        val displayName: String,
        val address: String,
        val port: Int = 49152,
        val source: PeerSource,
        val statusLabel: String,
        val nodeIdHint: String = "",
        val isCompatibleEdgeMeshNode: Boolean = true,
        val advertisedRamBytes: Long = 0L,
        val advertisedGflops: Double = 0.0,
        val advertisedBackend: String = "llama.cpp ARM64 NEON"
    )

    enum class PeerSource {
        WIFI_DIRECT,
        LOCAL_NSD
    }

    data class NetworkState(
        val isWifiDirectSupported: Boolean = false,
        val isWifiP2pEnabled: Boolean = false,
        val isGroupFormed: Boolean = false,
        val isGroupOwner: Boolean = false,
        val groupOwnerIp: String = "",
        val groupSsid: String = "",
        val groupPassphrase: String = "",
        val localBindIp: String = "",
        val boundInterfaceName: String = "lo",
        val wifiBandLabel: String = "5 GHz",
        val wifiWarning: String? = null,
        val isDiscovering: Boolean = false,
        val lastScanError: String? = null,
        val statusMessage: String = "Idle"
    )

    private val appContext = context.applicationContext
    private val discoveryScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val wifiP2pManager: WifiP2pManager? =
        appContext.getSystemService(Context.WIFI_P2P_SERVICE) as? WifiP2pManager
    private var channel: WifiP2pManager.Channel? = null
    private val nsdManager: NsdManager? =
        appContext.getSystemService(Context.NSD_SERVICE) as? NsdManager

    private var receiverRegistered = false
    private var primaryRegistrationListener: NsdManager.RegistrationListener? = null
    private var workerNodeRegistrationListener: NsdManager.RegistrationListener? = null
    private var workerPresenceDummySocket: ServerSocket? = null
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private var discoveryTimeoutJob: Job? = null
    private val resolveLock = Any()
    private val resolveQueue = ArrayDeque<NsdServiceInfo>()
    private var isResolvingService = false

    private val _networkState = MutableStateFlow(NetworkState())
    val networkState: StateFlow<NetworkState> = _networkState.asStateFlow()

    private val _discoveredPeers = MutableStateFlow<List<DiscoveredPeer>>(emptyList())
    val discoveredPeers: StateFlow<List<DiscoveredPeer>> = _discoveredPeers.asStateFlow()

    private val p2pReceiver = object : BroadcastReceiver() {
        @SuppressLint("MissingPermission")
        override fun onReceive(ctx: Context, intent: Intent) {
            when (intent.action) {
                WifiP2pManager.WIFI_P2P_STATE_CHANGED_ACTION -> {
                    val state = intent.getIntExtra(WifiP2pManager.EXTRA_WIFI_STATE, -1)
                    val enabled = state == WifiP2pManager.WIFI_P2P_STATE_ENABLED
                    _networkState.update { it.copy(isWifiP2pEnabled = enabled) }
                }
                WifiP2pManager.WIFI_P2P_PEERS_CHANGED_ACTION -> {
                    val ch = channel ?: return
                    runCatching {
                        wifiP2pManager?.requestPeers(ch) { peerList ->
                            val mapped = peerList.deviceList.map { dev ->
                                val rawName = dev.deviceName.ifBlank { "Android Device" }
                                DiscoveredPeer(
                                    id = dev.deviceAddress,
                                    displayName = rawName,
                                    address = dev.deviceAddress,
                                    port = 0,
                                    source = PeerSource.WIFI_DIRECT,
                                    statusLabel = peerStatusToString(dev.status),
                                    nodeIdHint = "p2p-" + dev.deviceAddress.lowercase().replace(":", ""),
                                    isCompatibleEdgeMeshNode = dev.status == WifiP2pDevice.AVAILABLE ||
                                        dev.status == WifiP2pDevice.CONNECTED ||
                                        dev.status == WifiP2pDevice.INVITED
                                )
                            }
                            _discoveredPeers.update { existing ->
                                val nsdOnly = existing.filter { it.source == PeerSource.LOCAL_NSD }
                                (nsdOnly + mapped).distinctBy { it.id }
                            }
                        }
                    }
                }
                WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION -> {
                    val ch = channel ?: return
                    runCatching {
                        wifiP2pManager?.requestConnectionInfo(ch) { info ->
                            if (info != null && info.groupFormed) {
                                val ownerIp = info.groupOwnerAddress?.hostAddress.orEmpty()
                                _networkState.update {
                                    it.copy(
                                        isGroupFormed = true,
                                        isGroupOwner = info.isGroupOwner,
                                        groupOwnerIp = ownerIp,
                                        statusMessage = if (info.isGroupOwner) {
                                            "Wi-Fi Direct Group Owner active ($ownerIp)"
                                        } else {
                                            "Joined Wi-Fi Direct Group ($ownerIp)"
                                        }
                                    )
                                }
                                wifiP2pManager.requestGroupInfo(ch) { group ->
                                    if (group != null) {
                                        _networkState.update {
                                            it.copy(
                                                groupSsid = group.networkName.orEmpty(),
                                                groupPassphrase = group.passphrase.orEmpty()
                                            )
                                        }
                                    }
                                }
                            } else {
                                _networkState.update {
                                    it.copy(isGroupFormed = false, isGroupOwner = false)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fun initialize(preferLoopback: Boolean = false) {
        val bindInfo = NetworkInterfaceBinder.selectPrivateBindAddress(preferLoopback)
        val wifiQuality = NetworkInterfaceBinder.inspectWifiQuality(appContext)
        val supported = wifiP2pManager != null

        if (supported && channel == null) {
            channel = runCatching {
                wifiP2pManager?.initialize(appContext, appContext.mainLooper) {
                    channel = null
                    _networkState.update { it.copy(statusMessage = "Wi-Fi Direct channel resetting…") }
                    discoveryScope.launch {
                        delay(500L)
                        runCatching {
                            channel = wifiP2pManager?.initialize(appContext, appContext.mainLooper, null)
                            refreshGroupConnectionInfo()
                        }
                    }
                }
            }.getOrNull()
        }
        registerReceiverIfNeeded()

        _networkState.update {
            it.copy(
                isWifiDirectSupported = supported,
                localBindIp = bindInfo.address.hostAddress.orEmpty(),
                boundInterfaceName = bindInfo.interfaceName,
                wifiBandLabel = wifiQuality.bandLabel,
                wifiWarning = wifiQuality.warningMessage,
                lastScanError = null,
                statusMessage = if (preferLoopback) {
                    "Local Loopback Testbed (127.0.0.1)"
                } else {
                    "Private interface ${bindInfo.interfaceName} (${bindInfo.address.hostAddress})"
                }
            )
        }
    }

    @SuppressLint("MissingPermission")
    fun refreshGroupConnectionInfo() {
        val mgr = wifiP2pManager ?: return
        val ch = channel ?: return
        runCatching {
            mgr.requestConnectionInfo(ch) { info ->
                if (info != null && info.groupFormed) {
                    val ownerIp = info.groupOwnerAddress?.hostAddress.orEmpty()
                    val p2pIp = NetworkInterfaceBinder.findP2pLocalAddress()?.hostAddress.orEmpty()
                    _networkState.update { st ->
                        st.copy(
                            isGroupFormed = true,
                            isGroupOwner = info.isGroupOwner,
                            groupOwnerIp = ownerIp.ifBlank { st.groupOwnerIp },
                            localBindIp = if (p2pIp.isNotBlank() && (st.localBindIp.isBlank() || st.localBindIp == "127.0.0.1")) p2pIp else st.localBindIp,
                            boundInterfaceName = if (p2pIp.isNotBlank() && st.boundInterfaceName == "lo") "p2p0" else st.boundInterfaceName,
                            statusMessage = if (info.isGroupOwner) {
                                "Wi-Fi Direct Group Owner active (${ownerIp.ifBlank { st.groupOwnerIp }})"
                            } else {
                                "Joined Wi-Fi Direct Group (${ownerIp.ifBlank { st.groupOwnerIp }})"
                            }
                        )
                    }
                    mgr.requestGroupInfo(ch) { group ->
                        if (group != null) {
                            _networkState.update { st ->
                                st.copy(
                                    groupSsid = group.networkName.orEmpty().ifBlank { st.groupSsid },
                                    groupPassphrase = group.passphrase.orEmpty().ifBlank { st.groupPassphrase }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun createPrimaryPrivateGroup(clusterId: String, controlPort: Int) {
        val mgr = wifiP2pManager
        val ch = channel
        val ssid = "DIRECT-EM-${clusterId.takeLast(4)}"
        val passphrase = "EdgeMesh-${clusterId.takeLast(4)}"
        if (mgr != null && ch != null) {
            fun issueCreateGroup(prefer5Ghz: Boolean) {
                try {
                    val groupListener = object : WifiP2pManager.ActionListener {
                        override fun onSuccess() {
                            _networkState.update { st ->
                                st.copy(
                                    isGroupFormed = true,
                                    isGroupOwner = true,
                                    groupSsid = ssid,
                                    groupPassphrase = passphrase,
                                    groupOwnerIp = st.groupOwnerIp.ifBlank { "192.168.49.1" },
                                    boundInterfaceName = if (st.boundInterfaceName == "lo") "p2p0" else st.boundInterfaceName,
                                    statusMessage = "Wi-Fi Direct private group created ($ssid)"
                                )
                            }
                            refreshGroupConnectionInfo()
                            startPeerDiscovery(timeoutMs = 20_000L)
                            discoveryScope.launch {
                                delay(500L)
                                refreshGroupConnectionInfo()
                            }
                        }

                        override fun onFailure(reason: Int) {
                            if (prefer5Ghz && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                issueCreateGroup(prefer5Ghz = false)
                                return
                            }
                            refreshGroupConnectionInfo()
                            startPeerDiscovery(timeoutMs = 20_000L)
                            _networkState.update { st ->
                                val fallbackHost = st.groupOwnerIp.ifBlank { st.localBindIp }
                                st.copy(statusMessage = "Using local private interface ($fallbackHost)")
                            }
                        }
                    }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        val builder = WifiP2pConfig.Builder()
                            .setNetworkName(ssid)
                            .setPassphrase(passphrase)
                        if (prefer5Ghz) {
                            builder.setGroupOperatingBand(WifiP2pConfig.GROUP_OWNER_BAND_5GHZ)
                        }
                        mgr.createGroup(ch, builder.build(), groupListener)
                    } else {
                        // Android 9 (API 28) autonomous Wi-Fi Direct group creation
                        mgr.createGroup(ch, groupListener)
                    }
                } catch (_: SecurityException) {
                    _networkState.update {
                        it.copy(statusMessage = "Wi-Fi Direct permission pending — bound to ${it.localBindIp}")
                    }
                } catch (_: Exception) {
                    refreshGroupConnectionInfo()
                }
            }

            try {
                mgr.removeGroup(ch, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() = issueCreateGroup(prefer5Ghz = true)
                    override fun onFailure(reason: Int) = issueCreateGroup(prefer5Ghz = true)
                })
            } catch (_: SecurityException) {
                _networkState.update {
                    it.copy(statusMessage = "Wi-Fi Direct permission pending — bound to ${it.localBindIp}")
                }
            } catch (_: Exception) {
                issueCreateGroup(prefer5Ghz = true)
            }
        } else {
            startPeerDiscovery(timeoutMs = 20_000L)
        }
        registerPrimaryNsdService(clusterId, controlPort)
    }

    @SuppressLint("MissingPermission")
    fun joinPrimaryPrivateGroup(ssid: String, passphrase: String) {
        if (ssid.isBlank() || passphrase.isBlank()) return
        if (channel == null) {
            initialize(preferLoopback = false)
        }
        val mgr = wifiP2pManager ?: return
        val ch = channel ?: return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            refreshGroupConnectionInfo()
            return
        }
        fun issueJoin() {
            try {
                val config = WifiP2pConfig.Builder()
                    .setNetworkName(ssid)
                    .setPassphrase(passphrase)
                    .build()
                mgr.connect(ch, config, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() {
                        _networkState.update { st ->
                            st.copy(statusMessage = "Joining Wi-Fi Direct group $ssid…")
                        }
                        refreshGroupConnectionInfo()
                        discoveryScope.launch {
                            delay(1200L)
                            refreshGroupConnectionInfo()
                        }
                    }

                    override fun onFailure(reason: Int) {
                        _networkState.update { st ->
                            st.copy(statusMessage = "Wi-Fi Direct join retry ($reason) for $ssid…")
                        }
                    }
                })
            } catch (_: SecurityException) {
                _networkState.update {
                    it.copy(statusMessage = "Nearby Wi-Fi permission required to auto-join $ssid")
                }
            } catch (_: Exception) {
                refreshGroupConnectionInfo()
            }
        }

        val curNet = _networkState.value
        val staleOtherGroup = curNet.isGroupFormed &&
            curNet.groupSsid.isNotBlank() &&
            !curNet.groupSsid.equals(ssid, ignoreCase = true)
        if (staleOtherGroup) {
            runCatching {
                mgr.removeGroup(ch, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() = issueJoin()
                    override fun onFailure(reason: Int) = issueJoin()
                })
            }.onFailure { issueJoin() }
        } else {
            issueJoin()
        }
    }

    /**
     * Advertises a compatible EdgeMesh inference node over local DNS-SD (`EdgeMeshNode-<id>`)
     * with hardware capability TXT metadata so Primary clusters can discover available Worker phones.
     */
    fun advertiseWorkerNodePresence(
        nodeId: String,
        deviceName: String,
        availableRamBytes: Long,
        gflops: Double,
        backend: String,
        port: Int = 0
    ) {
        val mgr = nsdManager ?: return
        unregisterWorkerNodeNsd()

        val advertisePort = if (port > 0) {
            port
        } else {
            val dummy = runCatching { ServerSocket(0) }.getOrNull() ?: return
            workerPresenceDummySocket = dummy
            dummy.localPort
        }

        val cleanShortId = nodeId.replace(Regex("[^A-Za-z0-9]"), "").takeLast(8).ifBlank { "node" }
        val serviceInfo = NsdServiceInfo().apply {
            serviceName = "EdgeMeshNode-$cleanShortId"
            serviceType = SERVICE_TYPE
            setPort(advertisePort)
            runCatching {
                val safeNode = nodeId.take(36).ifBlank { "node" }
                val safeName = deviceName.take(40).ifBlank { "EdgeMesh Worker" }
                val safeBackend = backend.take(36).ifBlank { "llama.cpp CPU" }
                setAttribute("nodeId", safeNode)
                setAttribute("name", safeName)
                setAttribute("ramMb", (availableRamBytes / 1_048_576L).toString())
                setAttribute("gf", "%.1f".format(gflops))
                setAttribute("backend", safeBackend)
            }
        }
        val listener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(info: NsdServiceInfo) = Unit
            override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
            override fun onServiceUnregistered(info: NsdServiceInfo) = Unit
            override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
        }
        workerNodeRegistrationListener = listener
        runCatching {
            mgr.registerService(serviceInfo, NsdManager.PROTOCOL_DNS_SD, listener)
        }
    }

    @SuppressLint("MissingPermission")
    fun startPeerDiscovery(timeoutMs: Long = 15_000L) {
        _networkState.update {
            it.copy(
                isDiscovering = true,
                lastScanError = null,
                statusMessage = "Scanning 5 GHz Wi-Fi Direct & EdgeMesh NSD peers…"
            )
        }

        val mgr = wifiP2pManager
        val ch = channel
        if (mgr != null && ch != null) {
            try {
                mgr.discoverPeers(ch, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() {
                        _networkState.update {
                            it.copy(isDiscovering = true, statusMessage = "Scanning nearby EdgeMesh smartphones…")
                        }
                    }

                    override fun onFailure(reason: Int) {
                        val reasonText = when (reason) {
                            WifiP2pManager.P2P_UNSUPPORTED -> "Wi-Fi Direct unsupported on device"
                            WifiP2pManager.BUSY -> "Wi-Fi P2P radio busy (NSD active)"
                            else -> "P2P scan fallback to NSD ($reason)"
                        }
                        _networkState.update {
                            it.copy(statusMessage = reasonText)
                        }
                    }
                })
            } catch (se: SecurityException) {
                _networkState.update {
                    it.copy(
                        lastScanError = "Nearby Wi-Fi permission required for direct P2P scan",
                        statusMessage = "Local NSD discovery active (grant Nearby Wi-Fi for P2P)"
                    )
                }
            } catch (_: Exception) {
                _networkState.update { it.copy(statusMessage = "Local NSD discovery active") }
            }
        }
        startNsdDiscovery()

        discoveryTimeoutJob?.cancel()
        if (timeoutMs > 0L) {
            discoveryTimeoutJob = discoveryScope.launch {
                delay(timeoutMs)
                val foundCount = _discoveredPeers.value.size
                _networkState.update {
                    it.copy(
                        isDiscovering = false,
                        statusMessage = if (foundCount > 0) {
                            "Discovery active — $foundCount compatible peer(s) visible"
                        } else {
                            "Ready for Wi-Fi Direct / QR / PIN connection (${it.localBindIp})"
                        }
                    )
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun connectToWifiDirectPeer(deviceAddress: String) {
        if (deviceAddress.isBlank() || !deviceAddress.contains(":")) {
            _networkState.update {
                it.copy(statusMessage = "Peer $deviceAddress reachable on local LAN — scan QR or enter PIN on Worker")
            }
            return
        }
        val mgr = wifiP2pManager ?: return
        val ch = channel ?: return
        val config = WifiP2pConfig().apply {
            this.deviceAddress = deviceAddress
        }
        runCatching {
            mgr.connect(ch, config, object : WifiP2pManager.ActionListener {
                override fun onSuccess() {
                    _networkState.update { it.copy(statusMessage = "Wi-Fi Direct invitation sent to $deviceAddress…") }
                }

                override fun onFailure(reason: Int) {
                    _networkState.update {
                        it.copy(
                            lastScanError = "Direct P2P connect failed ($reason)",
                            statusMessage = "Direct P2P invite failed ($reason); pair via QR or 6-digit PIN"
                        )
                    }
                }
            })
        }.onFailure { err ->
            _networkState.update {
                it.copy(
                    lastScanError = err.message,
                    statusMessage = "P2P connect unavailable — pair via QR or PIN"
                )
            }
        }
    }

    private fun registerPrimaryNsdService(clusterId: String, port: Int) {
        val mgr = nsdManager ?: return
        unregisterPrimaryNsdService()
        val serviceInfo = NsdServiceInfo().apply {
            serviceName = "EdgeMesh-$clusterId"
            serviceType = SERVICE_TYPE
            setPort(port)
        }
        val listener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(info: NsdServiceInfo) = Unit
            override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
            override fun onServiceUnregistered(info: NsdServiceInfo) = Unit
            override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
        }
        primaryRegistrationListener = listener
        runCatching {
            mgr.registerService(serviceInfo, NsdManager.PROTOCOL_DNS_SD, listener)
        }
    }

    private fun startNsdDiscovery() {
        val mgr = nsdManager ?: return
        stopNsdDiscovery()
        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {
                _networkState.update { it.copy(isDiscovering = true) }
            }

            @Suppress("DEPRECATION")
            override fun onServiceFound(service: NsdServiceInfo) {
                val sName = service.serviceName.orEmpty()
                if (!sName.startsWith("EdgeMesh-") && !sName.startsWith("EdgeMeshNode-")) return
                enqueueNsdResolve(mgr, service)
            }

            override fun onServiceLost(service: NsdServiceInfo) {
                val lostName = service.serviceName
                _discoveredPeers.update { list ->
                    list.filterNot { it.id.startsWith("$lostName@") || it.displayName == lostName }
                }
            }

            override fun onDiscoveryStopped(serviceType: String) {
                _networkState.update { it.copy(isDiscovering = false) }
            }

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                _networkState.update { it.copy(isDiscovering = false) }
            }

            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) = Unit
        }
        discoveryListener = listener
        runCatching {
            mgr.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        }
    }

    private fun registerReceiverIfNeeded() {
        if (receiverRegistered) return
        val filter = IntentFilter().apply {
            addAction(WifiP2pManager.WIFI_P2P_STATE_CHANGED_ACTION)
            addAction(WifiP2pManager.WIFI_P2P_PEERS_CHANGED_ACTION)
            addAction(WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION)
            addAction(WifiP2pManager.WIFI_P2P_THIS_DEVICE_CHANGED_ACTION)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            appContext.registerReceiver(p2pReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            appContext.registerReceiver(p2pReceiver, filter)
        }
        receiverRegistered = true
    }

    private fun unregisterPrimaryNsdService() {
        val listener = primaryRegistrationListener ?: return
        primaryRegistrationListener = null
        runCatching { nsdManager?.unregisterService(listener) }
    }

    fun unregisterWorkerNodeNsd() {
        workerNodeRegistrationListener?.let { listener ->
            workerNodeRegistrationListener = null
            runCatching { nsdManager?.unregisterService(listener) }
        }
        workerPresenceDummySocket?.let { sock ->
            workerPresenceDummySocket = null
            runCatching { sock.close() }
        }
    }

    @Suppress("DEPRECATION")
    private fun enqueueNsdResolve(mgr: NsdManager, service: NsdServiceInfo) {
        synchronized(resolveLock) {
            resolveQueue.addLast(service)
            if (isResolvingService) return
            isResolvingService = true
        }
        resolveNextNsd(mgr)
    }

    @Suppress("DEPRECATION")
    private fun resolveNextNsd(mgr: NsdManager) {
        val next = synchronized(resolveLock) {
            if (resolveQueue.isEmpty()) {
                isResolvingService = false
                return
            }
            resolveQueue.removeFirst()
        }
        val started = runCatching {
            mgr.resolveService(next, object : NsdManager.ResolveListener {
                override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {
                    resolveNextNsd(mgr)
                }

                override fun onServiceResolved(info: NsdServiceInfo) {
                    try {
                        val host = info.host?.hostAddress ?: return
                        if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(host)) return

                        val isWorkerNode = info.serviceName.startsWith("EdgeMeshNode-")
                        val attrs = runCatching { info.attributes }.getOrNull().orEmpty()
                        fun attrStr(key: String): String =
                            attrs[key]?.let { String(it, Charsets.UTF_8) }.orEmpty()

                        val nodeIdAttr = attrStr("nodeId")
                        val friendlyName = attrStr("name").ifBlank { info.serviceName }
                        val ramMb = attrStr("ramMb").toLongOrNull() ?: 0L
                        val gflops = attrStr("gf").toDoubleOrNull() ?: 0.0
                        val backend = attrStr("backend").ifBlank { "llama.cpp ARM64 NEON" }

                        val peer = DiscoveredPeer(
                            id = "${info.serviceName}@$host",
                            displayName = friendlyName,
                            address = host,
                            port = info.port,
                            source = PeerSource.LOCAL_NSD,
                            statusLabel = if (isWorkerNode) "Compatible Worker Node" else "Private LAN Cluster",
                            nodeIdHint = nodeIdAttr.ifBlank {
                                if (isWorkerNode) info.serviceName.lowercase() else ""
                            },
                            isCompatibleEdgeMeshNode = true,
                            advertisedRamBytes = ramMb * 1_048_576L,
                            advertisedGflops = gflops,
                            advertisedBackend = backend
                        )
                        _discoveredPeers.update { list ->
                            (list.filterNot { it.id == peer.id } + peer)
                        }
                    } finally {
                        resolveNextNsd(mgr)
                    }
                }
            })
        }.isSuccess
        if (!started) {
            resolveNextNsd(mgr)
        }
    }

    private fun stopNsdDiscovery() {
        synchronized(resolveLock) {
            resolveQueue.clear()
            isResolvingService = false
        }
        val listener = discoveryListener ?: return
        discoveryListener = null
        runCatching { nsdManager?.stopServiceDiscovery(listener) }
    }

    @SuppressLint("MissingPermission")
    fun shutdown() {
        discoveryTimeoutJob?.cancel()
        unregisterPrimaryNsdService()
        unregisterWorkerNodeNsd()
        stopNsdDiscovery()
        channel?.let { ch ->
            runCatching { wifiP2pManager?.removeGroup(ch, null) }
        }
        if (receiverRegistered) {
            runCatching { appContext.unregisterReceiver(p2pReceiver) }
            receiverRegistered = false
        }
    }

    private fun peerStatusToString(status: Int): String = when (status) {
        WifiP2pDevice.AVAILABLE -> "Available"
        WifiP2pDevice.INVITED -> "Invited"
        WifiP2pDevice.CONNECTED -> "Connected"
        WifiP2pDevice.FAILED -> "Failed"
        else -> "Unavailable"
    }

    companion object {
        private const val SERVICE_TYPE = "_edgemesh._tcp."
    }
}
