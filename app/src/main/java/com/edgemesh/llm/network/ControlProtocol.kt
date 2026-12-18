package com.edgemesh.llm.network

import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.ShardAssignment
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException

/**
 * Port A — Control & Telemetry Channel Protocol (Star Topology over TLS 1.3).
 * Carries SPAKE2 pairing, capability reports, dynamic shard plans, 500 ms heartbeats,
 * KV-cache eviction commands, and fault-recovery notices.
 */
@Serializable
sealed class ControlMessage {

    @Serializable
    @SerialName("spake2_hello")
    data class Spake2Hello(
        val nodeId: String,
        val deviceName: String,
        val workerPublicShareHex: String,
        val workerCertFingerprint: String,
        val workerHost: String,
        val workerTensorPort: Int,
        val workerTransferPort: Int,
        val workerRpcTlsPort: Int = 0
    ) : ControlMessage()

    @Serializable
    @SerialName("spake2_challenge")
    data class Spake2Challenge(
        val clusterId: String,
        val primaryNodeId: String,
        val primaryPublicShareHex: String,
        val primaryCertFingerprint: String,
        val primaryConfirmHex: String
    ) : ControlMessage()

    @Serializable
    @SerialName("spake2_verify")
    data class Spake2Verify(
        val nodeId: String,
        val workerConfirmHex: String,
        val capability: DeviceCapability
    ) : ControlMessage()

    @Serializable
    @SerialName("pairing_result")
    data class PairingResult(
        val accepted: Boolean,
        val reason: String = "",
        val sessionIdHex: String = ""
    ) : ControlMessage()

    @Serializable
    @SerialName("shard_plan")
    data class ShardPlanAssign(
        val clusterId: String,
        val modelName: String,
        val hiddenDim: Int,
        val assignment: ShardAssignment,
        val transferHost: String,
        val transferPort: Int,
        val planEpoch: Long = 0L
    ) : ControlMessage()

    @Serializable
    @SerialName("shard_verify_ack")
    data class ShardVerifiedAck(
        val nodeId: String,
        val startLayer: Int,
        val endLayer: Int,
        val verified: Boolean,
        val actualSha256: String,
        val mmapBytes: Long,
        val errorMessage: String = "",
        val alreadyCachedOnWorker: Boolean = false,
        val planEpoch: Long = 0L,
        val workerRpcTlsPort: Int = 0
    ) : ControlMessage()

    @Serializable
    @SerialName("heartbeat_ping")
    data class HeartbeatPing(
        val sequence: Long,
        val sentAtMs: Long,
        val thermalCooldownMs: Long = 0L,
        val isGenerating: Boolean = false,
        val kvCachedTokens: Int = -1,
        val kvMaxTokens: Int = 0
    ) : ControlMessage()

    @Serializable
    @SerialName("inference_status")
    data class InferenceStatusSync(
        val isGenerating: Boolean,
        val phase: String = "",
        val modelName: String = "",
        val turnTokensGenerated: Int = 0,
        val totalTokensProcessed: Long = 0L,
        val currentTps: Double = 0.0,
        val avgStepMs: Double = 0.0,
        val kvCachedTokens: Int = 0,
        val kvMaxTokens: Int = 4096,
        val activeNodes: Int = 1
    ) : ControlMessage()

    @Serializable
    @SerialName("heartbeat_pong")
    data class HeartbeatPong(
        val sequence: Long,
        val echoSentAtMs: Long,
        val telemetry: NodeTelemetrySnapshot
    ) : ControlMessage()

    @Serializable
    @SerialName("kv_control")
    data class KvCacheCommand(
        val action: KvAction,
        val newMaxTokens: Int = 4096
    ) : ControlMessage()

    @Serializable
    enum class KvAction {
        RESET,
        SHRINK,
        EVICT_HALF
    }

    @Serializable
    @SerialName("cluster_notice")
    data class ClusterNotice(
        val code: String,
        val detail: String
    ) : ControlMessage()
}

object ControlFraming {
    private const val MAX_FRAME_BYTES = 4 * 1024 * 1024
    val json = Json {
        ignoreUnknownKeys = true
        classDiscriminator = "type"
    }

    fun writeFrame(out: DataOutputStream, message: ControlMessage) {
        val bytes = json.encodeToString(ControlMessage.serializer(), message).toByteArray(Charsets.UTF_8)
        out.writeInt(bytes.size)
        out.write(bytes)
        out.flush()
    }

    fun readFrame(input: DataInputStream): ControlMessage {
        val len = input.readInt()
        if (len <= 0 || len > MAX_FRAME_BYTES) {
            throw EOFException("Invalid control frame size: $len")
        }
        val buf = ByteArray(len)
        input.readFully(buf)
        return json.decodeFromString(ControlMessage.serializer(), buf.toString(Charsets.UTF_8))
    }
}
