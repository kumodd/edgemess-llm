package com.edgemesh.llm.model

import kotlinx.serialization.Serializable

@Serializable
enum class DeviceRole {
    UNASSIGNED,
    PRIMARY,
    WORKER
}

@Serializable
enum class NodeConnectionState {
    DISCOVERED,
    HANDSHAKING,
    AUTHENTICATED,
    RECEIVING_SHARD,
    VERIFYING_SHARD,
    READY,
    PROCESSING,
    THROTTLED,
    DISCONNECTED,
    FAILED
}

@Serializable
enum class ThermalLevel {
    NOMINAL,
    LIGHT,
    MODERATE,
    SEVERE,
    CRITICAL
}

@Serializable
enum class ActivationPrecision {
    FP16,
    INT8
}

@Serializable
enum class ClusterStage {
    IDLE,
    NETWORK_READY,
    PAIRING,
    PROFILING,
    DISTRIBUTING_MODEL,
    VERIFYING_SHARDS,
    READY,
    INFERRING,
    RECOVERING_FAILOVER,
    ERROR
}

@Serializable
data class DeviceCapability(
    val nodeId: String,
    val deviceName: String,
    val role: DeviceRole,
    val hostAddress: String,
    val totalRamBytes: Long,
    val availableRamBytes: Long,
    val freeStorageBytes: Long,
    val cpuCores: Int,
    val abi: String,
    val supportsVulkan: Boolean,
    val neonAccelerated: Boolean,
    val benchmarkGflops: Double,
    val batteryPercent: Int,
    val isCharging: Boolean,
    val batteryTempCelsius: Float,
    val thermalStatus: ThermalLevel,
    val thermalHeadroom: Float,
    val wifiFrequencyMhz: Int,
    val wifiLinkSpeedMbps: Int,
    val capabilityScore: Double
) {
    val isHighSpeedWifiBand: Boolean
        get() = wifiFrequencyMhz >= 4900

    val wifiBandLabel: String
        get() = when {
            wifiFrequencyMhz >= 5925 -> "6 GHz (Wi-Fi 6E)"
            wifiFrequencyMhz >= 4900 -> "5 GHz"
            wifiFrequencyMhz > 0 -> "2.4 GHz (Suboptimal)"
            else -> "Local P2P"
        }
}

@Serializable
enum class AttachmentCategory(val displayTitle: String, val formatsLabel: String) {
    DOCUMENT("Documents", "PDF, DOCX, TXT, MD"),
    STRUCTURED_DATA("Data & Tables", "CSV, TSV, JSON, YAML"),
    SOURCE_CODE("Source Code", "KT, PY, CPP, JS, SQL"),
    IMAGE("Images & Vision", "PNG, JPG, WEBP")
}

@Serializable
enum class ModelCapabilityTag(val label: String) {
    GENERAL_CHAT("General Chat"),
    CODING("Code Generation"),
    MATH_LATEX("Math & LaTeX"),
    DEEP_REASONING("Thinking Mode"),
    DOCUMENTS("PDF / DOCX / TXT"),
    DATA_ANALYSIS("CSV / JSON"),
    VISION_OCR("Vision & Images"),
    AUDIO_SPEECH("Native Audio"),
    AGENTIC_TOOLS("Agentic Tools"),
    MOE_SPARSE("Sparse MoE")
}

@Serializable
data class ChatAttachment(
    val id: String,
    val fileName: String,
    val mimeType: String,
    val category: AttachmentCategory,
    val fileSizeBytes: Long,
    val summaryLabel: String,
    val extractedContext: String,
    val localPreviewPath: String = ""
)

@Serializable
data class LayerRangeSpec(
    val layerIndex: Int,
    val startOffset: Long,
    val endOffset: Long,
    val byteSize: Long,
    val tensorCount: Int = 2
)

@Serializable
data class GgufModelMetadata(
    val filePath: String,
    val modelName: String,
    val architecture: String,
    val quantizationLabel: String,
    val fileSizeBytes: Long,
    val tensorDataOffset: Long,
    val layerCount: Int,
    val embeddingLength: Int,
    val contextLength: Int,
    val headCount: Int,
    val headCountKv: Int,
    val vocabSize: Int,
    val parameterEstimate: Long,
    val isDemoSynthetic: Boolean = false,
    val layerRanges: List<LayerRangeSpec> = emptyList(),
    val catalogId: String = "",
    val parameterDisplayOverride: String = "",
    val categoryGroup: String = "All",
    val familyLabel: String = "",
    val summaryDescription: String = "",
    val recommendedMinNodes: Int = 1,
    val estimatedWeightOverrideBytes: Long = 0L,
    val downloadUrl: String = "",
    val downloadSizeBytes: Long = 0L,
    val isDownloaded: Boolean = false,
    val capabilities: List<ModelCapabilityTag> = listOf(
        ModelCapabilityTag.GENERAL_CHAT,
        ModelCapabilityTag.CODING,
        ModelCapabilityTag.MATH_LATEX,
        ModelCapabilityTag.DOCUMENTS,
        ModelCapabilityTag.DATA_ANALYSIS
    ),
    val supportedAttachments: List<AttachmentCategory> = listOf(
        AttachmentCategory.DOCUMENT,
        AttachmentCategory.STRUCTURED_DATA,
        AttachmentCategory.SOURCE_CODE
    ),
    val systemPromptPersona: String = ""
) {
    val parameterLabel: String
        get() {
            if (parameterDisplayOverride.isNotBlank()) return parameterDisplayOverride
            val billions = parameterEstimate / 1_000_000_000.0
            return if (billions >= 1.0) String.format("%.1fB", billions) else "${parameterEstimate / 1_000_000}M"
        }

    val contextLabel: String
        get() = if (contextLength >= 1024) "${contextLength / 1024}K" else contextLength.toString()

    // Estimated resident RAM for distributed shard planning
    val estimatedTotalWeightsBytes: Long
        get() = when {
            estimatedWeightOverrideBytes > 0L -> estimatedWeightOverrideBytes
            isDemoSynthetic -> 5_400_000_000L
            else -> fileSizeBytes.coerceAtLeast(1L)
        }

    val supportsAnyAttachments: Boolean
        get() = supportedAttachments.isNotEmpty()

    val supportsVisionImages: Boolean
        get() = AttachmentCategory.IMAGE in supportedAttachments
}

@Serializable
data class ShardAssignment(
    val nodeId: String,
    val nodeName: String,
    val role: DeviceRole,
    val startLayer: Int,
    val endLayer: Int,
    val totalModelLayers: Int,
    val fileStartOffset: Long,
    val fileEndOffset: Long,
    val transferBytes: Long,
    val estimatedRamBytes: Long,
    val expectedSha256: String = "",
    val includesEmbeddingAndHead: Boolean = false,
    val maxContextTokens: Int = 4096
) {
    val layerCount: Int get() = (endLayer - startLayer + 1).coerceAtLeast(0)
    val layerLabel: String get() = "L$startLayer–L$endLayer"
}

@Serializable
data class NodeTelemetrySnapshot(
    val nodeId: String,
    val timestampMs: Long,
    val availableRamBytes: Long,
    val usedShardRamBytes: Long,
    val kvCacheBytes: Long,
    val kvCachedTokens: Int,
    val kvMaxTokens: Int,
    val batteryPercent: Int,
    val isCharging: Boolean,
    val batteryTempCelsius: Float,
    val thermalStatus: ThermalLevel,
    val thermalHeadroom: Float,
    val lastForwardLatencyMs: Double,
    val rttLatencyMs: Double,
    val tokensProcessed: Long,
    val memoryPressureTrimmed: Boolean = false
)

@Serializable
data class ClusterNodeState(
    val nodeId: String,
    val deviceName: String,
    val role: DeviceRole,
    val hostAddress: String,
    val controlPort: Int,
    val tensorPort: Int,
    val transferPort: Int,
    val connectionState: NodeConnectionState,
    val capability: DeviceCapability,
    val shardAssignment: ShardAssignment? = null,
    val telemetry: NodeTelemetrySnapshot? = null,
    val transferProgress: Float = 0f,
    val shardVerifiedSha256: Boolean = false,
    val lastHeartbeatMs: Long = 0L,
    val missedHeartbeats: Int = 0,
    val tlsCipherSuite: String = "TLS_AES_256_GCM_SHA384",
    val certFingerprintShort: String = ""
)

@Serializable
data class ChatMessage(
    val id: String,
    val isUser: Boolean,
    val text: String,
    val timestampMs: Long,
    val isStreaming: Boolean = false,
    val tokensGenerated: Int = 0,
    val tokensPerSecond: Double = 0.0,
    val ttftMs: Double = 0.0,
    val avgHopLatencyMs: Double = 0.0,
    val participatingNodes: Int = 1,
    val kvCacheHitTokens: Int = 0,
    val attachments: List<ChatAttachment> = emptyList(),
    val modelNameUsed: String = ""
)

@Serializable
data class InferenceSettings(
    val temperature: Float = 0.6f,
    val topP: Float = 0.92f,
    val maxNewTokens: Int = 512,
    val prefillChunkSize: Int = 64,
    val activationPrecision: ActivationPrecision = ActivationPrecision.FP16,
    val maxContextTokens: Int = 2048
)

@Serializable
data class ClusterAlert(
    val id: String,
    val severity: AlertSeverity,
    val title: String,
    val message: String,
    val affectedNodeId: String? = null,
    val actionLabel: String? = null,
    val actionType: AlertActionType = AlertActionType.NONE
)

@Serializable
enum class AlertSeverity {
    INFO,
    WARNING,
    CRITICAL
}

@Serializable
enum class AlertActionType {
    NONE,
    OFFLOAD_LOW_BATTERY_NODE,
    RECOVER_DISCONNECTED_NODE,
    RESUME_CONVERSATION,
    REBALANCE_THERMAL
}

@Serializable
data class PerformanceSample(
    val timestampMs: Long,
    val tokensPerSecond: Double,
    val hopLatencyMs: Double,
    val computeLatencyMs: Double
)

@Serializable
enum class DownloadStatus {
    NOT_DOWNLOADED,
    QUEUED,
    DOWNLOADING,
    PAUSED,
    VERIFYING,
    DOWNLOADED,
    FAILED
}

@Serializable
data class ModelDownloadProgress(
    val catalogId: String,
    val filePath: String,
    val modelName: String,
    val status: DownloadStatus = DownloadStatus.NOT_DOWNLOADED,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = 0L,
    val speedBytesPerSec: Long = 0L,
    val autoSwitchOnComplete: Boolean = false,
    val errorMessage: String? = null
) {
    val progressFraction: Float
        get() = if (totalBytes > 0L) (bytesDownloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
}

@Serializable
data class ClusterHealthSummary(
    val activeNodeCount: Int = 0,
    val totalClusterRamBytes: Long = 0L,
    val peakNodeEstimatedRamBytes: Long = 0L,
    val currentTps: Double = 0.0,
    val prefillTps: Double = 0.0,
    val lastHopLatencyMs: Double = 0.0,
    val kvCachedTokens: Int = 0,
    val kvMaxTokens: Int = 4096,
    val thermalCooldownMs: Long = 0L,
    val isOfflineVerified: Boolean = true,
    val tlsVersion: String = "TLS 1.3",
    val activeCipherSuite: String = "TLS_AES_256_GCM_SHA384",
    val boundInterface: String = "p2p0",
    val wifiBandLabel: String = "5 GHz"
)
