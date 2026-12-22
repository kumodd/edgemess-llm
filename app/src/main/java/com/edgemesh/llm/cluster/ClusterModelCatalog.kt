package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.AttachmentCategory
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ModelCapabilityTag
import java.io.File

/**
 * Curated offline + downloadable AI Model Catalog & Cluster Resource Compatibility Evaluator:
 * Includes all **Google Gemma 4** models (`E2B`, `E4B`, `12B`, `26B-A4B MoE`, `31B Dense`)
 * alongside **Qwen3** (`0.6B`, `1.7B`, `4B`, `8B`), **Qwen2.5-VL**, **DeepSeek-R1-0528**,
 * **Phi-4-Mini-Reasoning**, **Llama-3.2**, **Gemma-2**, and **SmolLM2**, each paired with
 * verified HTTPS `.gguf` download URLs and exact file sizes for on-demand downloading.
 */
object ClusterModelCatalog {

    const val REAL_WEIGHTS_MIN_BYTES = 20_000_000L

    enum class FitStatus {
        OPTIMAL,
        COMPATIBLE,
        CONSTRAINED
    }

    data class ModelClusterFit(
        val status: FitStatus,
        val badgeLabel: String,
        val detailMessage: String,
        val peakNodeRamBytes: Long,
        val totalModelRamBytes: Long,
        val availableClusterRamBytes: Long
    )

    data class DownloadPartSpec(
        val fileName: String,
        val downloadUrl: String,
        val sizeBytes: Long
    )

    data class CatalogSpec(
        val catalogId: String,
        val fileName: String,
        val altFileNames: List<String> = emptyList(),
        val downloadUrl: String,
        val downloadSizeBytes: Long,
        val displayName: String,
        val categoryGroup: String,
        val parameterDisplayOverride: String = "",
        val familyLabel: String,
        val architecture: String,
        val quantizationLabel: String,
        val layerCount: Int,
        val embeddingLength: Int,
        val contextLength: Int,
        val parameterEstimate: Long,
        val estimatedWeightBytes: Long,
        val recommendedMinNodes: Int,
        val summaryDescription: String,
        val capabilities: List<ModelCapabilityTag>,
        val supportedAttachments: List<AttachmentCategory>,
        val systemPromptPersona: String,
        val headCount: Int = 16,
        val headCountKv: Int = 4,
        val expertCount: Int = 0,
        val expertUsedCount: Int = 0,
        val hasSharedExpert: Boolean = false,
        val expertWeightFraction: Double = 0.0,
        val extraDownloadParts: List<DownloadPartSpec> = emptyList()
    )

    val FILTER_CATEGORIES = listOf("All", "Downloaded", "MoE (PP+EP)", "Qwen4", "Gemma 4", "Qwen3", "Vision", "Reasoning", "Fast Edge")

    private val ALL_MULTIMODAL_ATTACHMENTS = listOf(
        AttachmentCategory.IMAGE,
        AttachmentCategory.DOCUMENT,
        AttachmentCategory.STRUCTURED_DATA,
        AttachmentCategory.SOURCE_CODE
    )

    private val TEXT_AND_DOC_ATTACHMENTS = listOf(
        AttachmentCategory.DOCUMENT,
        AttachmentCategory.STRUCTURED_DATA,
        AttachmentCategory.SOURCE_CODE
    )

    val BUILTIN_CATALOG: List<CatalogSpec> = listOf(
        // ==================== MoE MODELS (HYBRID PP + EP) ====================
        CatalogSpec(
            catalogId = "granite-3.1-3b-a800m-moe",
            fileName = "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF/resolve/main/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
            downloadSizeBytes = 2_016_888_384L,
            displayName = "Granite-3.1-3B-A800M (MoE)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "3.3B / 0.8B Act",
            familyLabel = "IBM Granite 3.1 MoE • 40 Experts (Top-8) • Fast 2-Phone Test",
            architecture = "granitemoe",
            quantizationLabel = "Q4_K_M",
            layerCount = 32,
            embeddingLength = 1536,
            contextLength = 131072,
            parameterEstimate = 3_300_000_000L,
            estimatedWeightBytes = 2_016_888_384L,
            recommendedMinNodes = 2,
            summaryDescription = "Compact 40-expert MoE (8 active) ideal for testing hybrid Pipeline + Expert Parallelism immediately across 2 phones.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are IBM Granite 3.1 MoE running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 24,
            headCountKv = 8,
            expertCount = 40,
            expertUsedCount = 8,
            expertWeightFraction = 0.85
        ),
        CatalogSpec(
            catalogId = "olmoe-1b-7b-q2k",
            fileName = "OLMoE-1B-7B-0924-Instruct-Q2_K.gguf",
            downloadUrl = "https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0924-Instruct-Q2_K.gguf",
            downloadSizeBytes = 2_562_763_584L,
            displayName = "OLMoE-1B-7B (MoE Q2_K)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "7B / 1.3B Act",
            familyLabel = "AllenAI OLMoE • 64 Experts (Top-8) • 2-Phone PP+EP",
            architecture = "olmoe",
            quantizationLabel = "Q2_K",
            layerCount = 16,
            embeddingLength = 2048,
            contextLength = 4096,
            parameterEstimate = 6_920_000_000L,
            estimatedWeightBytes = 2_562_763_584L,
            recommendedMinNodes = 2,
            summaryDescription = "6.9B total / 1.3B active 64-expert MoE quantized to Q2_K (2.56 GB) for fast hybrid PP + EP benchmarking on 2 phones.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are AllenAI OLMoE-1B-7B running with hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 16,
            expertCount = 64,
            expertUsedCount = 8,
            expertWeightFraction = 0.88
        ),
        CatalogSpec(
            catalogId = "olmoe-1b-7b-q4km",
            fileName = "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf",
            downloadSizeBytes = 4_213_513_024L,
            displayName = "OLMoE-1B-7B (MoE Q4_K_M)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "7B / 1.3B Act",
            familyLabel = "AllenAI OLMoE • 64 Experts (Top-8) • High Quality",
            architecture = "olmoe",
            quantizationLabel = "Q4_K_M",
            layerCount = 16,
            embeddingLength = 2048,
            contextLength = 4096,
            parameterEstimate = 6_920_000_000L,
            estimatedWeightBytes = 4_213_513_024L,
            recommendedMinNodes = 2,
            summaryDescription = "Full Q4_K_M 64-expert MoE (4.21 GB) offering crisp quality across 2–3 phones with Expert Parallelism sharding.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are AllenAI OLMoE-1B-7B (Q4_K_M) running with hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 16,
            expertCount = 64,
            expertUsedCount = 8,
            expertWeightFraction = 0.88
        ),
        // ==================== QWEN4-35B-A3B (HYBRID PP + EP, 2-PART GGUF + LAZY PLE) ====================
        CatalogSpec(
            catalogId = "qwen4-35b-a3b-iq1s",
            fileName = "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            downloadSizeBytes = 21_272_334_624L,
            displayName = "Qwen4-35B-A3B (MoE IQ1_S)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "35B / 3B Act",
            familyLabel = "Alibaba Qwen4 (qwen4exp) • 256 Experts (Top-8) + Shared + PLE",
            architecture = "qwen4exp",
            quantizationLabel = "UD-IQ1_S",
            layerCount = 40,
            embeddingLength = 2048,
            contextLength = 1048576,
            parameterEstimate = 35_000_000_000L,
            estimatedWeightBytes = 9_819_185_248L,
            recommendedMinNodes = 4,
            summaryDescription = "Qwen4 35B/3B active hybrid Gated DeltaNet + QSA + HC + 256E MoE. 2-part auto-download (9.75 GB RAM trunk + 11.52 GB lazy-mapped PLE Engram shard).",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen4-35B-A3B (qwen4exp, 256-expert MoE) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 2,
            expertCount = 256,
            expertUsedCount = 8,
            hasSharedExpert = true,
            expertWeightFraction = 0.90,
            extraDownloadParts = listOf(
                DownloadPartSpec(
                    fileName = "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                    downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                    sizeBytes = 11_520_258_240L
                )
            )
        ),
        CatalogSpec(
            catalogId = "qwen4-35b-a3b-iq2xxs",
            fileName = "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            downloadSizeBytes = 23_396_782_368L,
            displayName = "Qwen4-35B-A3B (MoE IQ2_XXS)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "35B / 3B Act",
            familyLabel = "Alibaba Qwen4 (qwen4exp) • 256 Experts (Top-8) • 4-Phone Target",
            architecture = "qwen4exp",
            quantizationLabel = "UD-IQ2_XXS",
            layerCount = 40,
            embeddingLength = 2048,
            contextLength = 1048576,
            parameterEstimate = 35_000_000_000L,
            estimatedWeightBytes = 11_943_632_992L,
            recommendedMinNodes = 4,
            summaryDescription = "Qwen4 35B/3B active UD-IQ2_XXS (11.88 GB RAM trunk + 11.52 GB lazy PLE Engram shard). Auto-downloads both parts in 1 tap.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen4-35B-A3B (qwen4exp, IQ2_XXS, 256-expert MoE) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 2,
            expertCount = 256,
            expertUsedCount = 8,
            hasSharedExpert = true,
            expertWeightFraction = 0.90,
            extraDownloadParts = listOf(
                DownloadPartSpec(
                    fileName = "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                    downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                    sizeBytes = 11_520_258_240L
                )
            )
        ),
        CatalogSpec(
            catalogId = "qwen4-35b-a3b-q4km",
            fileName = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            downloadSizeBytes = 35_184_587_040L,
            displayName = "Qwen4-35B-A3B (MoE Q4_K_M)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "35B / 3B Act",
            familyLabel = "Alibaba Qwen4 (qwen4exp) • 256 Experts (Top-8) • High Precision",
            architecture = "qwen4exp",
            quantizationLabel = "UD-Q4_K_M",
            layerCount = 40,
            embeddingLength = 2048,
            contextLength = 1048576,
            parameterEstimate = 35_000_000_000L,
            estimatedWeightBytes = 23_731_437_664L,
            recommendedMinNodes = 8,
            summaryDescription = "Full UD-Q4_K_M Qwen4 35B/3B active (23.66 GB RAM trunk + 11.52 GB lazy PLE shard). Exceeds 4 × 8 GB phones (EP planner flags deficit cleanly).",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen4-35B-A3B (qwen4exp, Q4_K_M, 256-expert MoE) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 2,
            expertCount = 256,
            expertUsedCount = 8,
            hasSharedExpert = true,
            expertWeightFraction = 0.90,
            extraDownloadParts = listOf(
                DownloadPartSpec(
                    fileName = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    downloadUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    sizeBytes = 11_520_258_240L
                )
            )
        ),
        CatalogSpec(
            catalogId = "deepseek-v2-lite-16b-q2k",
            fileName = "DeepSeek-V2-Lite-Chat.Q2_K.gguf",
            downloadUrl = "https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF/resolve/main/DeepSeek-V2-Lite-Chat.Q2_K.gguf",
            downloadSizeBytes = 6_430_464_768L,
            displayName = "DeepSeek-V2-Lite-16B (MoE)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "16B / 2.4B Act",
            familyLabel = "DeepSeek-V2 MoE • 64 Experts (Top-6) + Shared Expert",
            architecture = "deepseek2",
            quantizationLabel = "Q2_K",
            layerCount = 27,
            embeddingLength = 2048,
            contextLength = 163840,
            parameterEstimate = 15_700_000_000L,
            estimatedWeightBytes = 6_430_464_768L,
            recommendedMinNodes = 3,
            summaryDescription = "15.7B total / 2.4B active DeepSeek MoE with shared expert and 64 routed experts (Top-6), 6.43 GB for 3+ phones.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are DeepSeek-V2-Lite-16B running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 16,
            expertCount = 64,
            expertUsedCount = 6,
            hasSharedExpert = true,
            expertWeightFraction = 0.88
        ),
        CatalogSpec(
            catalogId = "qwen3-30b-a3b-2507-iq1s",
            fileName = "Qwen3-30B-A3B-Instruct-2507-UD-IQ1_S.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-UD-IQ1_S.gguf",
            downloadSizeBytes = 9_045_725_600L,
            displayName = "Qwen3-30B-A3B (MoE IQ1_S)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "30.5B / 3.3B Act",
            familyLabel = "Alibaba Qwen3 MoE • 128 Experts (Top-8) • Ultra-Compact",
            architecture = "qwen3moe",
            quantizationLabel = "UD-IQ1_S",
            layerCount = 48,
            embeddingLength = 2048,
            contextLength = 262144,
            parameterEstimate = 30_500_000_000L,
            estimatedWeightBytes = 9_045_725_600L,
            recommendedMinNodes = 3,
            summaryDescription = "30.5B total / 3.3B active 128-expert Qwen3 MoE in ultra-compact UD-IQ1_S (9.05 GB) for 3–4 × 8 GB phones.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3-30B-A3B running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 32,
            headCountKv = 4,
            expertCount = 128,
            expertUsedCount = 8,
            expertWeightFraction = 0.90
        ),
        CatalogSpec(
            catalogId = "qwen3-30b-a3b-2507-iq2xxs",
            fileName = "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_XXS.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-UD-IQ2_XXS.gguf",
            downloadSizeBytes = 10_341_814_688L,
            displayName = "Qwen3-30B-A3B (MoE IQ2_XXS)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "30.5B / 3.3B Act",
            familyLabel = "Alibaba Qwen3 MoE • 128 Experts (Top-8) • 4-Phone Target",
            architecture = "qwen3moe",
            quantizationLabel = "UD-IQ2_XXS",
            layerCount = 48,
            embeddingLength = 2048,
            contextLength = 262144,
            parameterEstimate = 30_500_000_000L,
            estimatedWeightBytes = 10_341_814_688L,
            recommendedMinNodes = 4,
            summaryDescription = "30.5B total / 3.3B active 128-expert Qwen3 MoE in UD-IQ2_XXS (10.34 GB) — sweet spot for 4 × 8 GB phones under PP+EP.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3-30B-A3B (IQ2_XXS) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 32,
            headCountKv = 4,
            expertCount = 128,
            expertUsedCount = 8,
            expertWeightFraction = 0.90
        ),
        CatalogSpec(
            catalogId = "qwen35-35b-a3b-iq2xxs",
            fileName = "Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
            downloadSizeBytes = 10_656_955_008L,
            displayName = "Qwen3.5-35B-A3B (MoE IQ2_XXS)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "35B / 3B Act",
            familyLabel = "Alibaba Qwen3.5 MoE • 256 Experts (Top-8) + Shared Expert",
            architecture = "qwen35moe",
            quantizationLabel = "UD-IQ2_XXS",
            layerCount = 40,
            embeddingLength = 2048,
            contextLength = 262144,
            parameterEstimate = 35_000_000_000L,
            estimatedWeightBytes = 10_656_955_008L,
            recommendedMinNodes = 4,
            summaryDescription = "35B / 3B active 256-expert hybrid DeltaNet MoE (single-file 10.66 GB UD-IQ2_XXS) designed for 4 × 8 GB phones under PP+EP.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3.5-35B-A3B (256-expert MoE) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 2,
            expertCount = 256,
            expertUsedCount = 8,
            hasSharedExpert = true,
            expertWeightFraction = 0.90
        ),
        CatalogSpec(
            catalogId = "qwen35-35b-a3b-q4km",
            fileName = "Qwen3.5-35B-A3B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-Q4_K_M.gguf",
            downloadSizeBytes = 22_016_023_168L,
            displayName = "Qwen3.5-35B-A3B (MoE Q4_K_M)",
            categoryGroup = "MoE (PP+EP)",
            parameterDisplayOverride = "35B / 3B Act",
            familyLabel = "Alibaba Qwen3.5 MoE • 256 Experts (Top-8) • High Precision",
            architecture = "qwen35moe",
            quantizationLabel = "Q4_K_M",
            layerCount = 40,
            embeddingLength = 2048,
            contextLength = 262144,
            parameterEstimate = 35_000_000_000L,
            estimatedWeightBytes = 22_016_023_168L,
            recommendedMinNodes = 7,
            summaryDescription = "Full Q4_K_M 35B / 3B active 256-expert MoE (22.02 GB). Exceeds 4 × 8 GB phones (EP planner flags deficit cleanly); targets 7+ phones.",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3.5-35B-A3B (Q4_K_M, 256-expert MoE) running via hybrid Pipeline + Expert Parallelism on EdgeMesh.",
            headCount = 16,
            headCountKv = 2,
            expertCount = 256,
            expertUsedCount = 8,
            hasSharedExpert = true,
            expertWeightFraction = 0.90
        ),

        // ==================== GOOGLE GEMMA 4 COMPLETE LINEUP ====================
        CatalogSpec(
            catalogId = "gemma-4-e2b-it",
            fileName = "gemma-4-E2B-it-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
            downloadSizeBytes = 3_106_738_272L,
            displayName = "Gemma-4-E2B-IT",
            categoryGroup = "Gemma 4",
            parameterDisplayOverride = "2.3B PLE",
            familyLabel = "Google DeepMind Gemma 4 • Edge Multimodal + Thinking",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            layerCount = 26,
            embeddingLength = 2304,
            contextLength = 131072,
            parameterEstimate = 2_300_000_000L,
            estimatedWeightBytes = 3_106_738_272L,
            recommendedMinNodes = 2,
            summaryDescription = "On-device Per-Layer Embedding (PLE) edge model with native Vision, Audio, Thinking Mode, and 128K hybrid p-RoPE context.",
            capabilities = listOf(
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.AUDIO_SPEECH,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.AGENTIC_TOOLS
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Google Gemma 4 (E2B) running privately offline on an EdgeMesh smartphone cluster with multimodal Vision, Thinking Mode, Markdown tables, syntax-highlighted code, and LaTeX math."
        ),
        CatalogSpec(
            catalogId = "gemma-4-e4b-it",
            fileName = "gemma-4-E4B-it-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
            downloadSizeBytes = 4_977_171_584L,
            displayName = "Gemma-4-E4B-IT",
            categoryGroup = "Gemma 4",
            parameterDisplayOverride = "4.5B PLE",
            familyLabel = "Google DeepMind Gemma 4 • Pro Edge Multimodal + Agentic",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            layerCount = 34,
            embeddingLength = 3072,
            contextLength = 131072,
            parameterEstimate = 4_500_000_000L,
            estimatedWeightBytes = 4_977_171_584L,
            recommendedMinNodes = 3,
            summaryDescription = "4.5B effective PLE multimodal model (Vision + Audio + Thinking Mode + Function Calling) with 128K context across 2–3 phones.",
            capabilities = listOf(
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.AUDIO_SPEECH,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Google Gemma 4 (E4B) distributed across an offline EdgeMesh cluster. Deliver frontier STEM reasoning, clean Markdown formatting, syntax-highlighted code, and LaTeX math."
        ),
        CatalogSpec(
            catalogId = "gemma-4-12b-it",
            fileName = "gemma-4-12b-it-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/main/gemma-4-12b-it-Q4_K_M.gguf",
            downloadSizeBytes = 7_121_861_440L,
            displayName = "Gemma-4-12B-IT",
            categoryGroup = "Gemma 4",
            parameterDisplayOverride = "12B",
            familyLabel = "Google DeepMind Gemma 4 • Encoder-Free Unified Multimodal",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            layerCount = 46,
            embeddingLength = 3840,
            contextLength = 262144,
            parameterEstimate = 12_000_000_000L,
            estimatedWeightBytes = 7_121_861_440L,
            recommendedMinNodes = 4,
            summaryDescription = "Unified encoder-free 12B architecture projecting raw image & audio patches directly into the backbone with 256K p-RoPE context (3–5 phones ideal).",
            capabilities = listOf(
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.AUDIO_SPEECH,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Google Gemma 4 (12B Encoder-Free Multimodal) distributed across a 3-smartphone EdgeMesh cluster. Provide deeply structured technical answers, code, and LaTeX equations."
        ),
        CatalogSpec(
            catalogId = "gemma-4-26b-a4b-moe",
            fileName = "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            downloadSizeBytes = 16_947_541_728L,
            displayName = "Gemma-4-26B-A4B (MoE)",
            categoryGroup = "Gemma 4",
            parameterDisplayOverride = "26B / 3.8B Act",
            familyLabel = "Google DeepMind Gemma 4 • Mixture-of-Experts (3.8B Active)",
            architecture = "gemma4_moe",
            quantizationLabel = "UD-Q4_K_M",
            layerCount = 48,
            embeddingLength = 4096,
            contextLength = 262144,
            parameterEstimate = 25_200_000_000L,
            estimatedWeightBytes = 16_947_541_728L,
            recommendedMinNodes = 6,
            summaryDescription = "25.2B total / 3.8B active Mixture-of-Experts with mmap sparse expert routing, Vision, Thinking Mode, and 256K context (5–8 phones ideal).",
            capabilities = listOf(
                ModelCapabilityTag.MOE_SPARSE,
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Google Gemma 4 26B-A4B (Mixture-of-Experts, 3.8B active parameters) running on an offline EdgeMesh cluster. Provide crisp architectural insights, code, and LaTeX proofs.",
            expertCount = 128,
            expertUsedCount = 8,
            expertWeightFraction = 0.88
        ),
        CatalogSpec(
            catalogId = "gemma-4-31b-it",
            fileName = "gemma-4-31B-it-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/gemma-4-31B-it-Q4_K_M.gguf",
            downloadSizeBytes = 18_323_733_440L,
            displayName = "Gemma-4-31B-IT",
            categoryGroup = "Gemma 4",
            parameterDisplayOverride = "30.7B Dense",
            familyLabel = "Google DeepMind Gemma 4 • Flagship 60-Layer Dense",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            layerCount = 60,
            embeddingLength = 5376,
            contextLength = 262144,
            parameterEstimate = 30_700_000_000L,
            estimatedWeightBytes = 18_323_733_440L,
            recommendedMinNodes = 7,
            summaryDescription = "Flagship 60-layer dense Gemma 4 (5:1 local/global hybrid p-RoPE attention, d_model=5376, 256K ctx) pooled across 6–10 phones.",
            capabilities = listOf(
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Google Gemma 4 (31B Flagship Dense) partitioned across an EdgeMesh cluster. Deliver rigorous derivations, LaTeX equations, GFM tables, and production-grade code."
        ),

        // ==================== QWEN3 & MULTIMODAL VISION LINEUP ====================
        CatalogSpec(
            catalogId = "qwen3-0.6b-instruct",
            fileName = "Qwen3-0.6B-Q8_0.gguf",
            altFileNames = listOf("qwen3-0.6b.gguf"),
            downloadUrl = "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
            downloadSizeBytes = 639_446_688L,
            displayName = "Qwen3-0.6B-Instruct",
            categoryGroup = "Qwen3",
            familyLabel = "Alibaba Qwen3 • Fast Coding & Math",
            architecture = "qwen3",
            quantizationLabel = "Q8_0",
            layerCount = 28,
            embeddingLength = 1024,
            contextLength = 32768,
            parameterEstimate = 600_000_000L,
            estimatedWeightBytes = 639_446_688L,
            recommendedMinNodes = 1,
            summaryDescription = "Ultra-responsive native Q8_0 GGUF coding, Markdown tables, LaTeX math, and document analysis (17+ tok/s).",
            capabilities = listOf(
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3 running privately offline on an EdgeMesh smartphone cluster. Format code in fenced blocks, tables in Markdown, and equations in LaTeX."
        ),
        CatalogSpec(
            catalogId = "qwen3-1.7b-thinking",
            fileName = "Qwen3-1.7B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
            downloadSizeBytes = 1_107_409_472L,
            displayName = "Qwen3-1.7B-Thinking",
            categoryGroup = "Qwen3",
            familyLabel = "Alibaba Qwen3 • Hybrid Thinking & STEM",
            architecture = "qwen3",
            quantizationLabel = "Q4_K_M",
            layerCount = 28,
            embeddingLength = 2048,
            contextLength = 32768,
            parameterEstimate = 1_720_000_000L,
            estimatedWeightBytes = 1_107_409_472L,
            recommendedMinNodes = 1,
            summaryDescription = "Compact Qwen3 hybrid-thinking model delivering strong competitive coding, LaTeX math, and tool-calling on 1–3 phones.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3-1.7B running offline on EdgeMesh. Provide clear algorithmic explanations, fenced code blocks, and LaTeX math."
        ),
        CatalogSpec(
            catalogId = "qwen3-4b-instruct",
            fileName = "Qwen3-4B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            downloadSizeBytes = 2_497_280_256L,
            displayName = "Qwen3-4B-Instruct",
            categoryGroup = "Qwen3",
            familyLabel = "Alibaba Qwen3 • Balanced 128K Agentic Coder",
            architecture = "qwen3",
            quantizationLabel = "Q4_K_M",
            layerCount = 36,
            embeddingLength = 2560,
            contextLength = 131072,
            parameterEstimate = 4_020_000_000L,
            estimatedWeightBytes = 2_497_280_256L,
            recommendedMinNodes = 2,
            summaryDescription = "Sweet-spot 4B dense Qwen3 model rivaling prior 14B models on coding, STEM, and multi-document analysis across 2–3 phones.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3-4B distributed across an EdgeMesh smartphone cluster. Deliver clean code, Markdown tables, and precise LaTeX math."
        ),
        CatalogSpec(
            catalogId = "qwen3-8b-instruct",
            fileName = "Qwen3-8B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
            downloadSizeBytes = 5_027_783_488L,
            displayName = "Qwen3-8B-Instruct",
            categoryGroup = "Qwen3",
            familyLabel = "Alibaba Qwen3 • 3-Node Distributed Reasoning",
            architecture = "qwen3",
            quantizationLabel = "Q4_K_M",
            layerCount = 36,
            embeddingLength = 4096,
            contextLength = 131072,
            parameterEstimate = 8_190_000_000L,
            estimatedWeightBytes = 5_027_783_488L,
            recommendedMinNodes = 3,
            summaryDescription = "High-capacity 8.2B Qwen3 distributed smoothly across 3 smartphones (~1.85 GB/node) with 128K context.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.AGENTIC_TOOLS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Qwen3-8B distributed across a 3-node EdgeMesh cluster. Provide comprehensive code implementations and mathematical explanations."
        ),
        CatalogSpec(
            catalogId = "qwen2.5-vl-3b-vision",
            fileName = "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
            downloadSizeBytes = 1_929_901_056L,
            displayName = "Qwen2.5-VL-3B-Vision",
            categoryGroup = "Vision",
            familyLabel = "Qwen2.5-VL • Multimodal Vision + Document OCR",
            architecture = "qwen2vl",
            quantizationLabel = "Q4_K_M",
            layerCount = 36,
            embeddingLength = 2048,
            contextLength = 32768,
            parameterEstimate = 3_100_000_000L,
            estimatedWeightBytes = 1_929_901_056L,
            recommendedMinNodes = 2,
            summaryDescription = "Dedicated Vision-Language specialist for screenshots, diagrams, receipts (on-device OCR), PDFs, DOCX, and CSVs.",
            capabilities = listOf(
                ModelCapabilityTag.VISION_OCR,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX
            ),
            supportedAttachments = ALL_MULTIMODAL_ATTACHMENTS,
            systemPromptPersona = "You are Qwen2.5-VL-3B-Vision running offline on an EdgeMesh cluster with Multimodal Image OCR and document analysis enabled."
        ),

        // ==================== FRONTIER REASONING & COMPACT SPECIALISTS ====================
        CatalogSpec(
            catalogId = "deepseek-r1-0528-qwen3-8b",
            fileName = "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            downloadSizeBytes = 5_027_785_216L,
            displayName = "DeepSeek-R1-0528-8B",
            categoryGroup = "Reasoning",
            familyLabel = "DeepSeek-R1-0528 • Distilled Frontier Math & Code",
            architecture = "qwen3",
            quantizationLabel = "Q4_K_M",
            layerCount = 36,
            embeddingLength = 4096,
            contextLength = 131072,
            parameterEstimate = 8_190_000_000L,
            estimatedWeightBytes = 5_027_785_216L,
            recommendedMinNodes = 3,
            summaryDescription = "DeepSeek-R1-0528 reasoning distillation into Qwen3-8B; excels at Olympiad math, formal proofs, and system design across 3 phones.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are DeepSeek-R1-0528-8B running offline on EdgeMesh. Present clear logical steps, LaTeX equations, and verified code."
        ),
        CatalogSpec(
            catalogId = "deepseek-r1-distill-1.5b",
            fileName = "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            downloadSizeBytes = 1_117_320_800L,
            displayName = "DeepSeek-R1-Distill-1.5B",
            categoryGroup = "Reasoning",
            familyLabel = "DeepSeek-R1 • Fast Math & Algorithmic Proofs",
            architecture = "qwen2",
            quantizationLabel = "Q4_K_M",
            layerCount = 28,
            embeddingLength = 1536,
            contextLength = 32768,
            parameterEstimate = 1_540_000_000L,
            estimatedWeightBytes = 1_117_320_800L,
            recommendedMinNodes = 1,
            summaryDescription = "Lightweight chain-of-thought math and coding distiller fitting comfortably on 1–3 smartphones.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.DOCUMENTS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are DeepSeek-R1-Distill running offline on EdgeMesh. Provide step-by-step derivations and LaTeX math."
        ),
        CatalogSpec(
            catalogId = "phi-4-mini-reasoning-3.8b",
            fileName = "Phi-4-mini-reasoning-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/unsloth/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf",
            downloadSizeBytes = 2_491_875_232L,
            displayName = "Phi-4-Mini-Reasoning",
            categoryGroup = "Reasoning",
            parameterDisplayOverride = "3.8B",
            familyLabel = "Microsoft Phi-4 • Dense Logic & Symbolic Math",
            architecture = "phi3",
            quantizationLabel = "Q4_K_M",
            layerCount = 32,
            embeddingLength = 3072,
            contextLength = 131072,
            parameterEstimate = 3_840_000_000L,
            estimatedWeightBytes = 2_491_875_232L,
            recommendedMinNodes = 2,
            summaryDescription = "Synthetic-textbook trained 3.8B reasoning specialist for formal symbolic math, SQL/CSV queries, and structured code.",
            capabilities = listOf(
                ModelCapabilityTag.DEEP_REASONING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Microsoft Phi-4-Mini-Reasoning running offline on EdgeMesh. Deliver concise, mathematically rigorous answers."
        ),
        CatalogSpec(
            catalogId = "llama-3.2-3b-instruct",
            fileName = "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            downloadUrl = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            downloadSizeBytes = 2_019_377_696L,
            displayName = "Llama-3.2-3B-Instruct",
            categoryGroup = "Fast Edge",
            familyLabel = "Meta Llama 3.2 • Dialogue & Document Synthesis",
            architecture = "llama",
            quantizationLabel = "Q4_K_M",
            layerCount = 28,
            embeddingLength = 3072,
            contextLength = 131072,
            parameterEstimate = 3_210_000_000L,
            estimatedWeightBytes = 2_019_377_696L,
            recommendedMinNodes = 2,
            summaryDescription = "Balanced 128K conversational assistant optimized for PDF/DOCX summarization and tabular CSV insights.",
            capabilities = listOf(
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS,
                ModelCapabilityTag.CODING
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Meta Llama-3.2-3B-Instruct running privately offline on EdgeMesh."
        ),
        CatalogSpec(
            catalogId = "gemma-2-9b-instruct",
            fileName = "gemma-2-9b-it-Q4_K_M.gguf",
            altFileNames = listOf(ModelPartitioner.DEMO_MODEL_FILENAME),
            downloadUrl = "https://huggingface.co/bartowski/gemma-2-9b-it-GGUF/resolve/main/gemma-2-9b-it-Q4_K_M.gguf",
            downloadSizeBytes = 5_761_057_728L,
            displayName = "Gemma-2-9B-Instruct",
            categoryGroup = "Fast Edge",
            familyLabel = "Google Gemma 2 • 3-Node Distributed Baseline",
            architecture = "gemma2",
            quantizationLabel = "Q4_K_M",
            layerCount = 40,
            embeddingLength = 3584,
            contextLength = 8192,
            parameterEstimate = 9_240_000_000L,
            estimatedWeightBytes = 5_761_057_728L,
            recommendedMinNodes = 3,
            summaryDescription = "Classic 9.2B 40-layer distributed baseline (< 2.8 GB peak per smartphone across 3 connected devices).",
            capabilities = listOf(
                ModelCapabilityTag.CODING,
                ModelCapabilityTag.MATH_LATEX,
                ModelCapabilityTag.DOCUMENTS,
                ModelCapabilityTag.DATA_ANALYSIS,
                ModelCapabilityTag.GENERAL_CHAT
            ),
            supportedAttachments = TEXT_AND_DOC_ATTACHMENTS,
            systemPromptPersona = "You are Gemma-2-9B-Instruct distributed across an offline EdgeMesh smartphone cluster."
        ),
        CatalogSpec(
            catalogId = "smollm2-360m-fastedge",
            fileName = "smollm2-360m-instruct-q8_0.gguf",
            downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf",
            downloadSizeBytes = 386_404_992L,
            displayName = "SmolLM2-360M-FastEdge",
            categoryGroup = "Fast Edge",
            familyLabel = "HuggingFace SmolLM2 • Ultra-Light Text Only",
            architecture = "llama",
            quantizationLabel = "Q8_0",
            layerCount = 32,
            embeddingLength = 960,
            contextLength = 8192,
            parameterEstimate = 360_000_000L,
            estimatedWeightBytes = 386_404_992L,
            recommendedMinNodes = 1,
            summaryDescription = "Ultra-light 386 MB text-only conversational GGUF (~0.18 GB/node). Fast download; file & image attachments disabled.",
            capabilities = listOf(
                ModelCapabilityTag.GENERAL_CHAT,
                ModelCapabilityTag.CODING
            ),
            supportedAttachments = emptyList(),
            systemPromptPersona = "You are SmolLM2-360M running on EdgeMesh. Keep responses brief and direct."
        )
    )

    /**
     * Resolves an existing local real weights file (`> 20 MB`) if downloaded under either the canonical
     * filename or a known local alias (e.g. `qwen3-0.6b.gguf`).
     */
    fun resolveExistingModelFile(spec: CatalogSpec, modelsDir: File): File {
        val canonical = File(modelsDir, spec.fileName)
        if (canonical.exists() && canonical.length() > REAL_WEIGHTS_MIN_BYTES) {
            return canonical
        }
        for (alt in spec.altFileNames) {
            val altFile = File(modelsDir, alt)
            if (altFile.exists() && altFile.length() > REAL_WEIGHTS_MIN_BYTES) {
                return altFile
            }
        }
        return canonical
    }

    fun hasAllModelParts(spec: CatalogSpec, modelsDir: File): Boolean {
        val primary = resolveExistingModelFile(spec, modelsDir)
        if (!primary.exists() || primary.length() <= REAL_WEIGHTS_MIN_BYTES) {
            return false
        }
        return spec.extraDownloadParts.all { part ->
            val pf = File(modelsDir, part.fileName)
            pf.exists() && pf.length() > REAL_WEIGHTS_MIN_BYTES
        }
    }

    /**
     * Builds an instant in-memory `GgufModelMetadata` descriptor for a catalog entry without blocking on disk I/O.
     */
    fun toVirtualMetadata(spec: CatalogSpec, modelsDir: File): GgufModelMetadata {
        val f = resolveExistingModelFile(spec, modelsDir)
        val hasRealWeights = hasAllModelParts(spec, modelsDir)
        val totalOnDiskBytes = if (hasRealWeights) {
            f.length() + spec.extraDownloadParts.sumOf { File(modelsDir, it.fileName).length() }
        } else {
            spec.downloadSizeBytes
        }
        return GgufModelMetadata(
            filePath = f.absolutePath,
            modelName = spec.displayName,
            architecture = spec.architecture,
            quantizationLabel = spec.quantizationLabel,
            fileSizeBytes = if (hasRealWeights) f.length() else spec.estimatedWeightBytes,
            tensorDataOffset = 4096L,
            layerCount = spec.layerCount,
            embeddingLength = spec.embeddingLength,
            contextLength = spec.contextLength,
            headCount = spec.headCount,
            headCountKv = spec.headCountKv,
            vocabSize = 262144,
            parameterEstimate = spec.parameterEstimate,
            expertCount = spec.expertCount,
            expertUsedCount = spec.expertUsedCount,
            hasSharedExpert = spec.hasSharedExpert,
            totalExpertBytes = (spec.estimatedWeightBytes * spec.expertWeightFraction).toLong(),
            isDemoSynthetic = !hasRealWeights,
            catalogId = spec.catalogId,
            parameterDisplayOverride = spec.parameterDisplayOverride,
            categoryGroup = spec.categoryGroup,
            familyLabel = spec.familyLabel,
            summaryDescription = spec.summaryDescription,
            recommendedMinNodes = spec.recommendedMinNodes,
            estimatedWeightOverrideBytes = if (hasRealWeights) 0L else spec.estimatedWeightBytes,
            downloadUrl = spec.downloadUrl,
            downloadSizeBytes = totalOnDiskBytes,
            isDownloaded = hasRealWeights,
            capabilities = spec.capabilities,
            supportedAttachments = spec.supportedAttachments,
            systemPromptPersona = spec.systemPromptPersona
        )
    }

    fun matchesFilter(model: GgufModelMetadata, filterCategory: String): Boolean {
        return when (filterCategory) {
            "All" -> true
            "Downloaded" -> model.isDownloaded
            "MoE (PP+EP)" -> model.isMoeModel || ModelCapabilityTag.MOE_SPARSE in model.capabilities
            "Qwen4" -> model.architecture.contains("qwen4", ignoreCase = true) || model.modelName.contains("Qwen4", ignoreCase = true)
            "Vision" -> model.supportsVisionImages
            "Reasoning" -> ModelCapabilityTag.DEEP_REASONING in model.capabilities
            else -> model.categoryGroup.equals(filterCategory, ignoreCase = true)
        }
    }

    fun enrichMetadata(raw: GgufModelMetadata, fileName: String): GgufModelMetadata {
        val lowerName = fileName.lowercase()
        val matchedSpec = BUILTIN_CATALOG.firstOrNull { spec ->
            spec.fileName.equals(fileName, ignoreCase = true) ||
                spec.altFileNames.any { it.equals(fileName, ignoreCase = true) } ||
                lowerName.contains(spec.catalogId) ||
                (spec.catalogId == "qwen3-0.6b-instruct" && lowerName.contains("qwen3") && lowerName.contains("0.6b"))
        }

        val isRealOnDisk = !raw.isDemoSynthetic && raw.fileSizeBytes > REAL_WEIGHTS_MIN_BYTES

        if (matchedSpec != null) {
            return raw.copy(
                modelName = matchedSpec.displayName,
                quantizationLabel = if (!isRealOnDisk) matchedSpec.quantizationLabel else raw.quantizationLabel,
                parameterEstimate = if (!isRealOnDisk || raw.parameterEstimate < 100_000_000L) matchedSpec.parameterEstimate else raw.parameterEstimate,
                expertCount = if (!isRealOnDisk || raw.expertCount == 0) matchedSpec.expertCount else raw.expertCount,
                expertUsedCount = if (!isRealOnDisk || raw.expertUsedCount == 0) matchedSpec.expertUsedCount else raw.expertUsedCount,
                hasSharedExpert = if (!isRealOnDisk || raw.expertCount == 0) matchedSpec.hasSharedExpert else raw.hasSharedExpert,
                totalExpertBytes = if (!isRealOnDisk || raw.totalExpertBytes == 0L) (raw.fileSizeBytes * matchedSpec.expertWeightFraction).toLong() else raw.totalExpertBytes,
                catalogId = matchedSpec.catalogId,
                parameterDisplayOverride = matchedSpec.parameterDisplayOverride,
                categoryGroup = matchedSpec.categoryGroup,
                familyLabel = matchedSpec.familyLabel,
                summaryDescription = matchedSpec.summaryDescription,
                recommendedMinNodes = matchedSpec.recommendedMinNodes,
                estimatedWeightOverrideBytes = if (!isRealOnDisk) matchedSpec.estimatedWeightBytes else 0L,
                downloadUrl = matchedSpec.downloadUrl,
                downloadSizeBytes = if (isRealOnDisk) raw.fileSizeBytes else matchedSpec.downloadSizeBytes,
                isDownloaded = isRealOnDisk,
                capabilities = matchedSpec.capabilities,
                supportedAttachments = matchedSpec.supportedAttachments,
                systemPromptPersona = matchedSpec.systemPromptPersona
            )
        }

        val isGemma4 = lowerName.contains("gemma-4") || lowerName.contains("gemma4")
        val isVision = isGemma4 || listOf("vl", "vision", "llava", "minicpm-v", "moondream", "pixtral", "paligemma", "gemma-3").any {
            lowerName.contains(it) || raw.architecture.lowercase().contains(it)
        }
        val isReasoning = isGemma4 || listOf("r1", "qwq", "think", "math", "reason", "qwen3", "phi-4").any { lowerName.contains(it) }
        val isTinyTextOnly = raw.fileSizeBytes in 1L..280_000_000L && !isVision

        val caps = buildList {
            add(ModelCapabilityTag.GENERAL_CHAT)
            add(ModelCapabilityTag.CODING)
            add(ModelCapabilityTag.MATH_LATEX)
            if (isReasoning) add(ModelCapabilityTag.DEEP_REASONING)
            if (!isTinyTextOnly) {
                add(ModelCapabilityTag.DOCUMENTS)
                add(ModelCapabilityTag.DATA_ANALYSIS)
            }
            if (isVision) add(ModelCapabilityTag.VISION_OCR)
        }

        val supportedAtts = when {
            isTinyTextOnly -> emptyList()
            isVision -> ALL_MULTIMODAL_ATTACHMENTS
            else -> TEXT_AND_DOC_ATTACHMENTS
        }

        val minNodes = when {
            raw.estimatedTotalWeightsBytes >= 16_000_000_000L -> 7
            raw.estimatedTotalWeightsBytes >= 11_000_000_000L -> 5
            raw.estimatedTotalWeightsBytes >= 6_500_000_000L -> 4
            raw.estimatedTotalWeightsBytes >= 4_200_000_000L -> 3
            raw.estimatedTotalWeightsBytes >= 1_800_000_000L -> 2
            else -> 1
        }

        return raw.copy(
            catalogId = "custom-${fileName.lowercase()}",
            categoryGroup = if (isGemma4) "Gemma 4" else if (isVision) "Vision" else "All",
            familyLabel = "Imported ${raw.architecture.uppercase()} GGUF",
            summaryDescription = "Custom offline GGUF model (${ShardPlanner.formatGb(raw.estimatedTotalWeightsBytes)}) partitioned across EdgeMesh nodes.",
            recommendedMinNodes = minNodes,
            downloadSizeBytes = raw.fileSizeBytes,
            isDownloaded = isRealOnDisk,
            capabilities = caps,
            supportedAttachments = supportedAtts
        )
    }

    fun evaluateCompatibility(
        model: GgufModelMetadata,
        onlineNodes: List<DeviceCapability>,
        requestedContext: Int = 2048
    ): ModelClusterFit {
        if (onlineNodes.isEmpty()) {
            return ModelClusterFit(
                status = FitStatus.COMPATIBLE,
                badgeLabel = "${model.recommendedMinNodes}+ Node(s) Ideal",
                detailMessage = "Requires ~${ShardPlanner.formatGb(model.estimatedTotalWeightsBytes)} cluster RAM",
                peakNodeRamBytes = model.estimatedTotalWeightsBytes,
                totalModelRamBytes = model.estimatedTotalWeightsBytes,
                availableClusterRamBytes = 0L
            )
        }

        val plan = ShardPlanner.computePlan(
            nodes = onlineNodes,
            model = model,
            requestedContextTokens = requestedContext,
            maxDevices = maxOf(onlineNodes.size, 15)
        )
        val availClusterRam = onlineNodes.sumOf { it.availableRamBytes }
        val nodeCount = onlineNodes.size

        val peakRatio = plan.assignments.maxOfOrNull { a ->
            val node = onlineNodes.firstOrNull { it.nodeId == a.nodeId }
            val safeCap = if (node != null) {
                ShardPlanner.safePhysicalRamBudgetBytes(node.role, node.availableRamBytes).coerceAtLeast(1L)
            } else 1L
            a.estimatedRamBytes.toDouble() / safeCap.toDouble()
        } ?: 0.0
        val ctxReduced = plan.recommendedContextTokens < requestedContext.coerceIn(512, model.contextLength.coerceAtLeast(512))

        // For MoE models, evaluate fit using Expert Parallelism sharding rather than whole-layer PP alone.
        if (model.isMoeModel && model.expertCount >= 4) {
            val epManifest = EpPlacementPlanner.computeManifest(
                model = model,
                shardPlan = plan,
                devices = onlineNodes,
                mode = if (onlineNodes.size > 1) EpExecutionMode.ADAPTIVE else EpExecutionMode.LOCAL_ONLY
            )
            if (epManifest.fitsInClusterRam) {
                val epPeakBytes = epManifest.deviceBudgets.maxOfOrNull { it.totalPlannedBytes } ?: plan.peakEstimatedRamBytes
                val epPeakRatio = epManifest.deviceBudgets.maxOfOrNull {
                    it.totalPlannedBytes.toDouble() / it.safeRamBudgetBytes.coerceAtLeast(1L).toDouble()
                } ?: 0.0
                return if (epPeakRatio >= 0.90) {
                    ModelClusterFit(
                        status = FitStatus.COMPATIBLE,
                        badgeLabel = "PP+EP Tight • ${ShardPlanner.formatGb(epPeakBytes)}/node",
                        detailMessage = "Experts sharded across $nodeCount phone${if (nodeCount == 1) "" else "s"} with limited headroom",
                        peakNodeRamBytes = epPeakBytes,
                        totalModelRamBytes = model.estimatedTotalWeightsBytes,
                        availableClusterRamBytes = availClusterRam
                    )
                } else {
                    ModelClusterFit(
                        status = FitStatus.OPTIMAL,
                        badgeLabel = "PP+EP • ${ShardPlanner.formatGb(epPeakBytes)}/node",
                        detailMessage = "Experts sharded comfortably across $nodeCount phone${if (nodeCount == 1) "" else "s"}",
                        peakNodeRamBytes = epPeakBytes,
                        totalModelRamBytes = model.estimatedTotalWeightsBytes,
                        availableClusterRamBytes = availClusterRam
                    )
                }
            }
        }

        return when {
            !plan.feasible -> ModelClusterFit(
                status = FitStatus.CONSTRAINED,
                badgeLabel = "${ShardPlanner.formatGb(plan.peakEstimatedRamBytes)}/node • High RAM",
                detailMessage = "Connect ${maxOf(model.recommendedMinNodes, nodeCount + 1)}+ phones or pick a smaller model",
                peakNodeRamBytes = plan.peakEstimatedRamBytes,
                totalModelRamBytes = model.estimatedTotalWeightsBytes,
                availableClusterRamBytes = availClusterRam
            )
            peakRatio >= 0.90 || ctxReduced -> ModelClusterFit(
                status = FitStatus.COMPATIBLE,
                badgeLabel = if (ctxReduced) {
                    "Runs (${plan.recommendedContextTokens} ctx) • ${ShardPlanner.formatGb(plan.peakEstimatedRamBytes)}/node"
                } else {
                    "Tight fit • ${ShardPlanner.formatGb(plan.peakEstimatedRamBytes)}/node"
                },
                detailMessage = "Fits across $nodeCount phone${if (nodeCount == 1) "" else "s"} with limited headroom",
                peakNodeRamBytes = plan.peakEstimatedRamBytes,
                totalModelRamBytes = model.estimatedTotalWeightsBytes,
                availableClusterRamBytes = availClusterRam
            )
            else -> ModelClusterFit(
                status = FitStatus.OPTIMAL,
                badgeLabel = "Optimal • ${ShardPlanner.formatGb(plan.peakEstimatedRamBytes)}/node",
                detailMessage = "Fits comfortably across $nodeCount connected phone${if (nodeCount == 1) "" else "s"}",
                peakNodeRamBytes = plan.peakEstimatedRamBytes,
                totalModelRamBytes = model.estimatedTotalWeightsBytes,
                availableClusterRamBytes = availClusterRam
            )
        }
    }
}
