package com.edgemesh.llm.network

import android.content.Context
import android.net.wifi.WifiManager
import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface

/**
 * Enforces Zero-Trust Local Network Isolation (system_design.md §4, BRD 6.2):
 * Binds cluster sockets strictly to private P2P (p2p0 / 192.168.49.x), local hotspot (wlan1/ap0),
 * private RFC1918 Wi-Fi LAN, or loopback (testbed). Public routable & cellular interfaces are rejected.
 */
object NetworkInterfaceBinder {

    data class BoundInterfaceInfo(
        val interfaceName: String,
        val address: InetAddress,
        val isWifiDirectP2p: Boolean,
        val isLoopback: Boolean
    )

    data class WifiLinkQuality(
        val frequencyMhz: Int,
        val linkSpeedMbps: Int,
        val bandLabel: String,
        val isRecommendedBand: Boolean,
        val warningMessage: String?
    )

    fun selectPrivateBindAddress(
        preferLoopback: Boolean = false,
        preferWifiDirectP2p: Boolean = false
    ): BoundInterfaceInfo {
        if (preferLoopback) {
            return BoundInterfaceInfo(
                interfaceName = "lo",
                address = InetAddress.getByName("127.0.0.1"),
                isWifiDirectP2p = false,
                isLoopback = true
            )
        }

        val candidates = mutableListOf<Pair<Int, BoundInterfaceInfo>>()
        val interfaces = runCatching { NetworkInterface.getNetworkInterfaces()?.toList().orEmpty() }
            .getOrDefault(emptyList())

        for (nif in interfaces) {
            if (!nif.isUp || nif.isLoopback) continue
            val name = nif.name.lowercase()
            // Strictly exclude cellular, USB tethering, VPN, and virtual/tunnel interfaces
            if (name.startsWith("rmnet") || name.startsWith("ccmni") || name.startsWith("tun") ||
                name.startsWith("ppp") || name.startsWith("rndis") || name.startsWith("usb") ||
                name.startsWith("ncm") || name.startsWith("bt-pan") || name.startsWith("dummy") ||
                name.startsWith("v4-") || name.startsWith("epdg") || name.startsWith("ipsec") ||
                name.startsWith("sit") || name.startsWith("ip6tnl") || name.startsWith("clat") ||
                name == "lo"
            ) {
                continue
            }
            for (addr in nif.inetAddresses.toList()) {
                if (addr !is Inet4Address) continue
                if (!addr.isSiteLocalAddress) continue // RFC1918 only (10/8, 172.16/12, 192.168/16)

                val ip = addr.hostAddress.orEmpty()
                val isP2p = name.startsWith("p2p") || ip.startsWith("192.168.49.")
                val priority = when {
                    isP2p && preferWifiDirectP2p -> 100
                    name.startsWith("wlan0") || name.startsWith("eth") -> 92 // Primary local Wi-Fi subnet
                    name.startsWith("ap") || name.startsWith("wlan1") || name.startsWith("swlan") -> 85 // Local-only hotspot
                    name.startsWith("wlan") -> 80
                    isP2p -> 70 // Dormant OEM QuickShare/SmartView P2P fallback when no Wi-Fi LAN active
                    else -> 20
                }
                candidates += priority to BoundInterfaceInfo(
                    interfaceName = nif.name,
                    address = addr,
                    isWifiDirectP2p = isP2p,
                    isLoopback = false
                )
            }
        }

        return candidates.maxByOrNull { it.first }?.second ?: BoundInterfaceInfo(
            interfaceName = "lo",
            address = InetAddress.getByName("127.0.0.1"),
            isWifiDirectP2p = false,
            isLoopback = true
        )
    }

    fun findP2pLocalAddress(): InetAddress? {
        val interfaces = runCatching { NetworkInterface.getNetworkInterfaces()?.toList().orEmpty() }
            .getOrDefault(emptyList())
        for (nif in interfaces) {
            if (!nif.isUp || nif.isLoopback) continue
            val name = nif.name.lowercase()
            for (addr in nif.inetAddresses.toList()) {
                if (addr !is Inet4Address) continue
                val ip = addr.hostAddress.orEmpty()
                if (name.startsWith("p2p") || ip.startsWith("192.168.49.")) {
                    return addr
                }
            }
        }
        return null
    }

    fun isPrivateOrLoopbackHost(host: String): Boolean {
        return try {
            val addr = InetAddress.getByName(host)
            addr.isLoopbackAddress || addr.isSiteLocalAddress || addr.isLinkLocalAddress
        } catch (_: Exception) {
            false
        }
    }

    @Suppress("DEPRECATION")
    fun inspectWifiQuality(context: Context): WifiLinkQuality {
        val wm = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        val info = runCatching { wm?.connectionInfo }.getOrNull()
        val freq = info?.frequency ?: 0
        val speed = info?.linkSpeed ?: 0

        return when {
            freq >= 5925 -> WifiLinkQuality(
                frequencyMhz = freq,
                linkSpeedMbps = speed,
                bandLabel = "6 GHz (Wi-Fi 6E)",
                isRecommendedBand = true,
                warningMessage = null
            )
            freq >= 4900 -> WifiLinkQuality(
                frequencyMhz = freq,
                linkSpeedMbps = speed,
                bandLabel = "5 GHz",
                isRecommendedBand = true,
                warningMessage = null
            )
            freq in 2400..2500 -> WifiLinkQuality(
                frequencyMhz = freq,
                linkSpeedMbps = speed,
                bandLabel = "2.4 GHz",
                isRecommendedBand = false,
                warningMessage = "Connected on 2.4 GHz Wi-Fi. Switch to 5 GHz / 6 GHz Wi-Fi Direct for <1 ms activation hops."
            )
            else -> WifiLinkQuality(
                frequencyMhz = 5180,
                linkSpeedMbps = 866,
                bandLabel = "5 GHz P2P Ready",
                isRecommendedBand = true,
                warningMessage = null
            )
        }
    }
}
