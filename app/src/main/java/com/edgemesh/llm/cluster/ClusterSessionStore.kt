package com.edgemesh.llm.cluster

import android.content.Context
import android.os.Build
import com.edgemesh.llm.model.ChatMessage
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.security.PairingPayload
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.UUID

/**
 * Persists active Primary & Worker cluster state, stable node IDs, TLS 1.3 identities,
 * pinned peer certificates, and chat history across Activity closes and OS process restarts.
 */
class ClusterSessionStore(context: Context) {

    @Serializable
    data class PersistedPrimarySession(
        val clusterId: String,
        val pin: String,
        val controlPort: Int = PairingPayload.DEFAULT_CONTROL_PORT,
        val isLoopbackTestbed: Boolean = false,
        val isDistributedReady: Boolean = false,
        val selectedModelPath: String = "",
        val privateKeyBase64: String = "",
        val certificateBase64: String = "",
        val pinnedWorkerFingerprints: List<String> = emptyList(),
        val lastVerifiedAssignments: List<ShardAssignment> = emptyList(),
        val messages: List<ChatMessage> = emptyList(),
        val clusterConfig: ClusterConfig = ClusterConfig()
    )

    @Serializable
    data class PersistedWorkerSession(
        val pairingPayload: PairingPayload,
        val privateKeyBase64: String = "",
        val certificateBase64: String = ""
    )

    @Serializable
    data class PersistedEnvelope(
        val stablePrimaryNodeId: String = "",
        val stableWorkerNodeId: String = "",
        val activeRole: DeviceRole = DeviceRole.UNASSIGNED,
        val primarySession: PersistedPrimarySession? = null,
        val workerSession: PersistedWorkerSession? = null
    )

    private val appContext = context.applicationContext
    private val storeFile = File(appContext.filesDir, "cluster_session_v1.json")
    private val lock = Any()
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    @Volatile
    private var cached: PersistedEnvelope = loadInternal()

    fun getOrCreatePrimaryNodeId(): String = synchronized(lock) {
        if (cached.stablePrimaryNodeId.isNotBlank()) return cached.stablePrimaryNodeId
        val slug = Build.MODEL.lowercase().replace(Regex("[^a-z0-9]"), "").take(8).ifBlank { "node" }
        val id = "primary-$slug-${UUID.randomUUID().toString().take(4)}"
        updateInternal { it.copy(stablePrimaryNodeId = id) }
        id
    }

    fun getOrCreateWorkerNodeId(): String = synchronized(lock) {
        if (cached.stableWorkerNodeId.isNotBlank()) return cached.stableWorkerNodeId
        val slug = Build.MODEL.lowercase().replace(Regex("[^a-z0-9]"), "").take(8).ifBlank { "node" }
        val id = "worker-$slug-${UUID.randomUUID().toString().take(4)}"
        updateInternal { it.copy(stableWorkerNodeId = id) }
        id
    }

    fun read(): PersistedEnvelope = cached

    fun savePrimarySession(session: PersistedPrimarySession) = synchronized(lock) {
        updateInternal {
            it.copy(
                activeRole = DeviceRole.PRIMARY,
                primarySession = session
            )
        }
    }

    fun updatePrimaryMessagesAndReady(
        messages: List<ChatMessage>,
        isReady: Boolean,
        modelPath: String,
        pinnedPeers: List<String>,
        verifiedAssignments: List<ShardAssignment>? = null,
        clusterConfig: ClusterConfig? = null
    ) = synchronized(lock) {
        val cur = cached.primarySession ?: return@synchronized
        updateInternal {
            it.copy(
                primarySession = cur.copy(
                    isDistributedReady = isReady,
                    selectedModelPath = modelPath.ifBlank { cur.selectedModelPath },
                    pinnedWorkerFingerprints = pinnedPeers,
                    lastVerifiedAssignments = verifiedAssignments?.takeIf { a -> a.isNotEmpty() } ?: cur.lastVerifiedAssignments,
                    messages = messages.filter { m -> !m.isStreaming }.takeLast(40),
                    clusterConfig = clusterConfig ?: cur.clusterConfig
                )
            )
        }
    }

    fun saveWorkerSession(session: PersistedWorkerSession) = synchronized(lock) {
        updateInternal {
            it.copy(
                activeRole = DeviceRole.WORKER,
                workerSession = session
            )
        }
    }

    fun clearActiveSession() = synchronized(lock) {
        updateInternal {
            it.copy(
                activeRole = DeviceRole.UNASSIGNED,
                primarySession = null,
                workerSession = null
            )
        }
    }

    private fun loadInternal(): PersistedEnvelope {
        if (!storeFile.exists()) return PersistedEnvelope()
        return runCatching {
            json.decodeFromString<PersistedEnvelope>(storeFile.readText(Charsets.UTF_8))
        }.getOrDefault(PersistedEnvelope())
    }

    private fun updateInternal(transform: (PersistedEnvelope) -> PersistedEnvelope) {
        val next = transform(cached)
        cached = next
        runCatching {
            val tmp = File(storeFile.parentFile, "${storeFile.name}.tmp")
            tmp.writeText(json.encodeToString(next), Charsets.UTF_8)
            tmp.renameTo(storeFile)
        }
    }
}
