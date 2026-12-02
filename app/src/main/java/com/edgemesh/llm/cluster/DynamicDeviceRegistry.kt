package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.DiscoveredPeerNode
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.network.WifiDirectClusterManager
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.ConcurrentHashMap

/**
 * Thread-safe dynamic device registry replacing all fixed-size node arrays and 3-phone assumptions.
 *
 * Tracks discovered, connected (active inference vs. idle standby), and disconnected smartphones
 * using concurrent maps, deduplicating re-registrations and preserving measured performance metrics
 * across transient Wi-Fi Direct reconnections.
 */
class DynamicDeviceRegistry {

    data class RegistrySnapshot(
        val nodes: List<ClusterNodeState> = emptyList(),
        val discoveredPeers: List<DiscoveredPeerNode> = emptyList(),
        val totalDiscoveredCount: Int = 0,
        val connectedCount: Int = 0,
        val activeInferenceCount: Int = 0,
        val idleCount: Int = 0,
        val disconnectedCount: Int = 0
    )

    private val registeredNodes = ConcurrentHashMap<String, ClusterNodeState>()
    private val discoveredPeers = ConcurrentHashMap<String, DiscoveredPeerNode>()
    private val hostToNodeId = ConcurrentHashMap<String, String>()
    private val stateLock = Any()

    private val _snapshot = MutableStateFlow(RegistrySnapshot())
    val snapshot: StateFlow<RegistrySnapshot> = _snapshot.asStateFlow()

    /**
     * Registers a new node or updates an existing node without creating duplicate entries.
     * Reconnecting devices reclaim their existing registry slot, measured throughput, and layer timing.
     */
    fun registerOrUpdateNode(
        incoming: ClusterNodeState,
        preserveParticipationIfPresent: Boolean = true
    ): ClusterNodeState = synchronized(stateLock) {
        val cleanHost = incoming.hostAddress.trim()

        // Deduplicate if the same physical host + deviceName previously registered under a stale disconnected ID
        if (cleanHost.isNotBlank() && cleanHost != "127.0.0.1" && !registeredNodes.containsKey(incoming.nodeId)) {
            val existingIdAtHost = hostToNodeId[cleanHost]
            if (existingIdAtHost != null && existingIdAtHost != incoming.nodeId) {
                val old = registeredNodes[existingIdAtHost]
                if (old != null && !old.isOnline && old.deviceName.equals(incoming.deviceName, ignoreCase = true)) {
                    registeredNodes.remove(existingIdAtHost)
                }
            }
        }

        val existing = registeredNodes[incoming.nodeId]
        val merged = if (existing != null) {
            incoming.copy(
                participationMode = if (preserveParticipationIfPresent && incoming.role == DeviceRole.WORKER) {
                    existing.participationMode
                } else {
                    incoming.participationMode
                },
                networkThroughputMbps = if (incoming.networkThroughputMbps > 0.0) {
                    incoming.networkThroughputMbps
                } else {
                    existing.networkThroughputMbps
                },
                measuredLayerExecMs = if (incoming.measuredLayerExecMs > 0.0) {
                    incoming.measuredLayerExecMs
                } else {
                    existing.measuredLayerExecMs
                },
                shardAssignment = incoming.shardAssignment ?: existing.shardAssignment,
                telemetry = incoming.telemetry ?: existing.telemetry
            )
        } else {
            incoming
        }

        registeredNodes[merged.nodeId] = merged
        if (cleanHost.isNotBlank()) {
            hostToNodeId[cleanHost] = merged.nodeId
        }

        // Remove any matching pre-connection discovery entry now that the device is registered
        val matchingPeerKeys = discoveredPeers.entries
            .filter { (_, p) ->
                p.deviceId == merged.nodeId ||
                    (cleanHost.isNotBlank() && cleanHost != "127.0.0.1" && p.address == cleanHost) ||
                    p.deviceName.equals(merged.deviceName, ignoreCase = true)
            }
            .map { it.key }
        matchingPeerKeys.forEach { discoveredPeers.remove(it) }

        publishSnapshotLocked()
        merged
    }

    fun upsertDiscoveredPeer(peer: DiscoveredPeerNode): Unit = synchronized(stateLock) {
        // Skip if already registered as an online Primary/Worker node
        val alreadyRegistered = registeredNodes.values.any { n ->
            n.nodeId == peer.deviceId ||
                (peer.address.isNotBlank() && peer.address != "127.0.0.1" && n.hostAddress == peer.address) ||
                (n.isOnline && n.deviceName.equals(peer.deviceName, ignoreCase = true))
        }
        if (alreadyRegistered) return

        val existing = discoveredPeers[peer.deviceId]
            ?: discoveredPeers.values.firstOrNull {
                peer.address.isNotBlank() && it.address == peer.address
            }
        val key = existing?.deviceId ?: peer.deviceId
        val now = System.currentTimeMillis()
        discoveredPeers[key] = peer.copy(
            deviceId = key,
            discoveredAtMs = existing?.discoveredAtMs?.takeIf { it > 0L } ?: peer.discoveredAtMs.takeIf { it > 0L } ?: now,
            lastSeenMs = if (peer.lastSeenMs > 0L) peer.lastSeenMs else now
        )
        publishSnapshotLocked()
    }

    /**
     * Synchronizes raw Wi-Fi Direct P2P + NSD peer advertisements into the registry,
     * ignoring Primary's own cluster beacon and pruning expired unauthenticated discovery records.
     */
    fun syncFromNetworkDiscovery(
        rawPeers: List<WifiDirectClusterManager.DiscoveredPeer>,
        ownClusterId: String,
        ownDeviceName: String = "",
        staleTimeoutMs: Long = 60_000L
    ): Unit = synchronized(stateLock) {
        val now = System.currentTimeMillis()
        val ownBeaconName = "EdgeMesh-$ownClusterId"

        for (raw in rawPeers) {
            if (ownClusterId.isNotBlank() && raw.displayName.equals(ownBeaconName, ignoreCase = true)) {
                continue
            }
            if (ownDeviceName.isNotBlank() && raw.displayName.equals(ownDeviceName, ignoreCase = true) && raw.port == 0) {
                continue
            }
            val addr = raw.address.trim()
            val deterministicId = raw.nodeIdHint.ifBlank {
                "peer-" + addr.ifBlank { raw.displayName }.lowercase().replace(Regex("[^a-z0-9]"), "-")
            }
            val alreadyOnline = registeredNodes.values.any { n ->
                n.nodeId == deterministicId ||
                    (addr.isNotBlank() && addr != "127.0.0.1" && n.hostAddress == addr) ||
                    (n.isOnline && n.deviceName.equals(raw.displayName, ignoreCase = true))
            }
            if (alreadyOnline) continue

            val existing = discoveredPeers[deterministicId]
            discoveredPeers[deterministicId] = DiscoveredPeerNode(
                deviceId = deterministicId,
                deviceName = raw.displayName,
                address = addr,
                port = raw.port,
                sourceLabel = when (raw.source) {
                    WifiDirectClusterManager.PeerSource.WIFI_DIRECT -> "Wi-Fi Direct 5 GHz"
                    WifiDirectClusterManager.PeerSource.LOCAL_NSD -> "EdgeMesh NSD"
                },
                isCompatibleNode = raw.isCompatibleEdgeMeshNode,
                advertisedRamBytes = raw.advertisedRamBytes,
                advertisedGflops = raw.advertisedGflops,
                advertisedBackend = raw.advertisedBackend.ifBlank { "llama.cpp ARM64 NEON" },
                discoveredAtMs = existing?.discoveredAtMs ?: now,
                lastSeenMs = now,
                connectionStatus = raw.statusLabel
            )
        }

        // Prune stale discovered peers that disappeared beyond staleTimeoutMs
        val expiredKeys = discoveredPeers.entries
            .filter { (_, p) -> (now - p.lastSeenMs) > staleTimeoutMs }
            .map { it.key }
        expiredKeys.forEach { discoveredPeers.remove(it) }

        publishSnapshotLocked()
    }

    fun updateNode(nodeId: String, transform: (ClusterNodeState) -> ClusterNodeState): ClusterNodeState? =
        synchronized(stateLock) {
            val cur = registeredNodes[nodeId] ?: return null
            val updated = transform(cur)
            registeredNodes[nodeId] = updated
            if (updated.hostAddress.isNotBlank()) {
                hostToNodeId[updated.hostAddress] = nodeId
            }
            publishSnapshotLocked()
            updated
        }

    fun updateAllNodes(transform: (ClusterNodeState) -> ClusterNodeState): List<ClusterNodeState> =
        synchronized(stateLock) {
            for ((id, cur) in registeredNodes.entries) {
                registeredNodes[id] = transform(cur)
            }
            publishSnapshotLocked()
            _snapshot.value.nodes
        }

    fun updateTelemetry(nodeId: String, telemetry: NodeTelemetrySnapshot): ClusterNodeState? =
        synchronized(stateLock) {
            val cur = registeredNodes[nodeId] ?: return null
            val assignedLayers = cur.shardAssignment?.layerCount ?: 0
            val perLayerMs = if (telemetry.lastForwardLatencyMs > 0.05 && assignedLayers > 0) {
                val samplePerLayer = telemetry.lastForwardLatencyMs / assignedLayers.toDouble()
                if (cur.measuredLayerExecMs > 0.0) {
                    0.7 * cur.measuredLayerExecMs + 0.3 * samplePerLayer
                } else {
                    samplePerLayer
                }
            } else {
                cur.measuredLayerExecMs
            }

            // Keep capability's live availableRam, thermal, and battery fresh for dynamic layer sizing
            val refreshedCap = cur.capability.copy(
                availableRamBytes = if (telemetry.availableRamBytes > 0L) telemetry.availableRamBytes else cur.capability.availableRamBytes,
                batteryPercent = telemetry.batteryPercent,
                isCharging = telemetry.isCharging,
                batteryTempCelsius = telemetry.batteryTempCelsius,
                thermalStatus = telemetry.thermalStatus,
                thermalHeadroom = telemetry.thermalHeadroom
            )

            val updated = cur.copy(
                capability = refreshedCap,
                telemetry = telemetry,
                lastHeartbeatMs = telemetry.timestampMs,
                missedHeartbeats = 0,
                measuredLayerExecMs = perLayerMs
            )
            registeredNodes[nodeId] = updated
            publishSnapshotLocked()
            updated
        }

    fun recordMeasuredThroughput(nodeId: String, throughputMbps: Double): Unit = synchronized(stateLock) {
        if (throughputMbps <= 0.0) return
        val cur = registeredNodes[nodeId] ?: return
        val smoothed = if (cur.networkThroughputMbps > 0.0) {
            0.5 * cur.networkThroughputMbps + 0.5 * throughputMbps
        } else {
            throughputMbps
        }
        registeredNodes[nodeId] = cur.copy(networkThroughputMbps = smoothed)
        publishSnapshotLocked()
    }

    fun setParticipationMode(nodeId: String, mode: NodeParticipationMode): ClusterNodeState? =
        synchronized(stateLock) {
            val cur = registeredNodes[nodeId] ?: return null
            if (cur.role == DeviceRole.PRIMARY) return cur
            val updated = cur.copy(
                participationMode = mode,
                shardAssignment = if (mode == NodeParticipationMode.ACTIVE) cur.shardAssignment else null,
                shardVerifiedSha256 = if (mode == NodeParticipationMode.ACTIVE) cur.shardVerifiedSha256 else false
            )
            registeredNodes[nodeId] = updated
            publishSnapshotLocked()
            updated
        }

    fun markDisconnected(nodeId: String, missedHeartbeats: Int = 6): ClusterNodeState? =
        synchronized(stateLock) {
            val cur = registeredNodes[nodeId] ?: return null
            val updated = cur.copy(
                connectionState = NodeConnectionState.DISCONNECTED,
                missedHeartbeats = missedHeartbeats
            )
            registeredNodes[nodeId] = updated
            publishSnapshotLocked()
            updated
        }

    fun removeNode(nodeId: String): ClusterNodeState? = synchronized(stateLock) {
        val removed = registeredNodes.remove(nodeId)
        if (removed != null) {
            hostToNodeId.entries.removeIf { it.value == nodeId }
            publishSnapshotLocked()
        }
        removed
    }

    fun removeDisconnectedNodes(): Unit = synchronized(stateLock) {
        val ids = registeredNodes.values.filter { !it.isOnline }.map { it.nodeId }
        ids.forEach { id ->
            registeredNodes.remove(id)
            hostToNodeId.entries.removeIf { it.value == id }
        }
        publishSnapshotLocked()
    }

    fun getNode(nodeId: String): ClusterNodeState? = registeredNodes[nodeId]

    fun getNodes(): List<ClusterNodeState> = _snapshot.value.nodes

    fun getDiscoveredPeers(): List<DiscoveredPeerNode> = _snapshot.value.discoveredPeers

    fun getOnlineNodes(): List<ClusterNodeState> = _snapshot.value.nodes.filter { it.isOnline }

    fun getActiveParticipantNodes(): List<ClusterNodeState> =
        _snapshot.value.nodes.filter { it.isActiveParticipant }

    fun getIdleStandbyNodes(): List<ClusterNodeState> =
        _snapshot.value.nodes.filter { it.isIdleStandby }

    fun clear(): Unit = synchronized(stateLock) {
        registeredNodes.clear()
        discoveredPeers.clear()
        hostToNodeId.clear()
        _snapshot.value = RegistrySnapshot()
    }

    private fun publishSnapshotLocked() {
        val orderedNodes = registeredNodes.values.sortedWith(
            compareBy<ClusterNodeState> {
                when {
                    it.role == DeviceRole.PRIMARY -> 0
                    it.isActiveParticipant -> 1
                    it.isIdleStandby -> 2
                    else -> 3
                }
            }.thenBy { it.shardAssignment?.startLayer ?: Int.MAX_VALUE }
                .thenByDescending { it.capability.capabilityScore }
                .thenBy { it.nodeId }
        )

        val orderedPeers = discoveredPeers.values.sortedWith(
            compareByDescending<DiscoveredPeerNode> { it.isCompatibleNode }
                .thenByDescending { it.lastSeenMs }
                .thenBy { it.deviceName }
        )

        val connected = orderedNodes.count { it.isOnline }
        val active = orderedNodes.count { it.isActiveParticipant }
        val idle = orderedNodes.count { it.isIdleStandby }
        val disconnected = orderedNodes.count { !it.isOnline }
        val totalDiscovered = orderedNodes.size + orderedPeers.size

        _snapshot.value = RegistrySnapshot(
            nodes = orderedNodes,
            discoveredPeers = orderedPeers,
            totalDiscoveredCount = totalDiscovered,
            connectedCount = connected,
            activeInferenceCount = active,
            idleCount = idle,
            disconnectedCount = disconnected
        )
    }
}
