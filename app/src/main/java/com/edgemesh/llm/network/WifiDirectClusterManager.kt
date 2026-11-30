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
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/**
 * Manages private zero-internet wireless connectivity using Android WifiP2pManager (Wi-Fi Direct
 * preferring 5 GHz band) paired with local NetworkServiceDiscovery (NSD _edgemesh._tcp) for FR-01 & FR-02.
 */
class WifiDirectClusterManager(private val context: Context) {

    data class DiscoveredPeer(
        val id: String,
        val displayName: String,
        val address: String,
        val port: Int = 49152,
        val source: PeerSource,
        val statusLabel: String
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
        val statusMessage: String = "Idle"
    )

    private val appContext = context.applicationContext
    private val wifiP2pManager: WifiP2pManager? =
        appContext.getSystemService(Context.WIFI_P2P_SERVICE) as? WifiP2pManager
    private var channel: WifiP2pManager.Channel? = null
    private val nsdManager: NsdManager? =
        appContext.getSystemService(Context.NSD_SERVICE) as? NsdManager

    private var receiverRegistered = false
    private var registrationListener: NsdManager.RegistrationListener? = null
    private var discoveryListener: NsdManager.DiscoveryListener? = null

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
                                DiscoveredPeer(
                                    id = dev.deviceAddress,
                                    displayName = dev.deviceName.ifBlank { "Android Device" },
                                    address = dev.deviceAddress,
                                    source = PeerSource.WIFI_DIRECT,
                                    statusLabel = peerStatusToString(dev.status)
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
            channel = wifiP2pManager?.initialize(appContext, appContext.mainLooper, null)
        }
        registerReceiverIfNeeded()

        _networkState.update {
            it.copy(
                isWifiDirectSupported = supported,
                localBindIp = bindInfo.address.hostAddress.orEmpty(),
                boundInterfaceName = bindInfo.interfaceName,
                wifiBandLabel = wifiQuality.bandLabel,
                wifiWarning = wifiQuality.warningMessage,
                statusMessage = if (preferLoopback) {
                    "Local Loopback Testbed (127.0.0.1)"
                } else {
                    "Private interface ${bindInfo.interfaceName} (${bindInfo.address.hostAddress})"
                }
            )
        }
    }

    @SuppressLint("MissingPermission")
    fun createPrimaryPrivateGroup(clusterId: String, controlPort: Int) {
        val mgr = wifiP2pManager
        val ch = channel
        if (mgr != null && ch != null) {
            try {
                val config = WifiP2pConfig.Builder()
                    .setNetworkName("DIRECT-EM-${clusterId.takeLast(4)}")
                    .setPassphrase("EdgeMesh-${clusterId.takeLast(4)}")
                    .setGroupOperatingBand(WifiP2pConfig.GROUP_OWNER_BAND_5GHZ)
                    .build()
                mgr.createGroup(ch, config, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() {
                        _networkState.update {
                            it.copy(
                                isGroupFormed = true,
                                isGroupOwner = true,
                                statusMessage = "5 GHz Wi-Fi Direct private group created"
                            )
                        }
                    }

                    override fun onFailure(reason: Int) {
                        // Fallback cleanly to active private Wi-Fi subnet / existing P2P group
                        _networkState.update {
                            it.copy(statusMessage = "Using private local LAN interface (${it.localBindIp})")
                        }
                    }
                })
            } catch (_: SecurityException) {
                _networkState.update {
                    it.copy(statusMessage = "Wi-Fi Direct permission pending — bound to ${it.localBindIp}")
                }
            } catch (_: Exception) {
                _networkState.update {
                    it.copy(statusMessage = "Using private local LAN interface (${it.localBindIp})")
                }
            }
        }
        registerNsdService(clusterId, controlPort)
    }

    @SuppressLint("MissingPermission")
    fun startPeerDiscovery() {
        val mgr = wifiP2pManager
        val ch = channel
        if (mgr != null && ch != null) {
            runCatching {
                mgr.discoverPeers(ch, object : WifiP2pManager.ActionListener {
                    override fun onSuccess() {
                        _networkState.update {
                            it.copy(isDiscovering = true, statusMessage = "Scanning nearby EdgeMesh devices…")
                        }
                    }

                    override fun onFailure(reason: Int) {
                        _networkState.update {
                            it.copy(statusMessage = "Local NSD discovery active")
                        }
                    }
                })
            }
        }
        startNsdDiscovery()
    }

    @SuppressLint("MissingPermission")
    fun connectToWifiDirectPeer(deviceAddress: String) {
        val mgr = wifiP2pManager ?: return
        val ch = channel ?: return
        val config = WifiP2pConfig().apply {
            this.deviceAddress = deviceAddress
        }
        runCatching {
            mgr.connect(ch, config, object : WifiP2pManager.ActionListener {
                override fun onSuccess() {
                    _networkState.update { it.copy(statusMessage = "Connecting to Wi-Fi Direct group…") }
                }

                override fun onFailure(reason: Int) {
                    _networkState.update { it.copy(statusMessage = "Direct P2P connect failed ($reason); use IP/QR pairing") }
                }
            })
        }
    }

    private fun registerNsdService(clusterId: String, port: Int) {
        val mgr = nsdManager ?: return
        unregisterNsdService()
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
        registrationListener = listener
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
                if (!service.serviceName.startsWith("EdgeMesh-")) return
                runCatching {
                    mgr.resolveService(service, object : NsdManager.ResolveListener {
                        override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = Unit
                        override fun onServiceResolved(info: NsdServiceInfo) {
                            val host = info.host?.hostAddress ?: return
                            if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(host)) return
                            val peer = DiscoveredPeer(
                                id = "${info.serviceName}@$host",
                                displayName = info.serviceName,
                                address = host,
                                port = info.port,
                                source = PeerSource.LOCAL_NSD,
                                statusLabel = "Private LAN Cluster"
                            )
                            _discoveredPeers.update { list ->
                                (list.filterNot { it.id == peer.id } + peer)
                            }
                        }
                    })
                }
            }

            override fun onServiceLost(service: NsdServiceInfo) {
                _discoveredPeers.update { list -> list.filterNot { it.displayName == service.serviceName } }
            }

            override fun onDiscoveryStopped(serviceType: String) {
                _networkState.update { it.copy(isDiscovering = false) }
            }

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) = Unit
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

    private fun unregisterNsdService() {
        val listener = registrationListener ?: return
        registrationListener = null
        runCatching { nsdManager?.unregisterService(listener) }
    }

    private fun stopNsdDiscovery() {
        val listener = discoveryListener ?: return
        discoveryListener = null
        runCatching { nsdManager?.stopServiceDiscovery(listener) }
    }

    @SuppressLint("MissingPermission")
    fun shutdown() {
        unregisterNsdService()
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
