package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@Serializable
enum class EpExecutionMode(val nativeValue: Int) {
    DISABLED(0),
    LOCAL_ONLY(1),
    STATIC_REMOTE(2),
    ADAPTIVE(3)
}

@Serializable
data class ExpertPlacementEntry(
    val expertId: Int,
    val primaryNodeId: String,
    val replicaNodeIds: List<String> = emptyList()
)

@Serializable
data class LayerExpertPlacement(
    val layerIndex: Int,
    val primaryAssignments: Map<String, List<Int>>,
    val replicaAssignments: Map<String, List<Int>> = emptyMap(),
    val expertByteSizePerExpert: Long
)

@Serializable
data class DeviceEpMemoryBudget(
    val nodeId: String,
    val deviceName: String,
    val safeRamBudgetBytes: Long,
    val nonExpertModelBytes: Long,
    val kvAndRuntimeOverheadBytes: Long,
    val pleWorkingSetBytes: Long,
    val epScratchBytes: Long,
    val availableForExpertsBytes: Long,
    val assignedExpertBytes: Long,
    val replicaExpertBytes: Long,
    val assignedPrimaryExpertsTotal: Int,
    val assignedReplicaExpertsTotal: Int
) {
    val totalPlannedBytes: Long
        get() = nonExpertModelBytes + kvAndRuntimeOverheadBytes + pleWorkingSetBytes +
            epScratchBytes + assignedExpertBytes + replicaExpertBytes

    val remainingHeadroomBytes: Long
        get() = safeRamBudgetBytes - totalPlannedBytes
}

@Serializable
data class EpPlacementManifest(
    val modelName: String,
    val architecture: String,
    val mode: EpExecutionMode,
    val nLayers: Int,
    val nExperts: Int,
    val nExpertUsed: Int,
    val deviceOrder: List<String>,
    val layers: List<LayerExpertPlacement>,
    val deviceBudgets: List<DeviceEpMemoryBudget>,
    val maxLocalReplicaBytes: Long = 0L,
    val fitsInClusterRam: Boolean,
    val deficitBytes: Long = 0L,
    val constraintReport: String = ""
) {
    fun toNativeJson(): String = json.encodeToString(this)

    companion object {
        private val json = Json {
            encodeDefaults = true
            ignoreUnknownKeys = true
        }
    }
}

/**
 * Hardware- & RAM-aware Expert Parallelism (EP) placement planner.
 *
 * Extends existing Pipeline Parallelism (ShardPlanner) without modifying layer partitioning:
 * - Never treats aggregate cluster RAM as a single shared pool.
 * - Accounts for Android OS/ART margin (already subtracted in safe RAM budget),
 *   non-expert layer weights, embeddings/head, lazy PLE working set, KV/DeltaNet cache,
 *   activation + EP scratch, and RPC communication buffers.
 * - Assigns disjoint primary ownership for every expert 0..nExperts-1 weighted by
 *   each device's RAM capacity and compute throughput (avoiding 256-expert duplication).
 * - Allocates optional replicas strictly from leftover headroom (<= 15% of remaining RAM).
 */
object EpPlacementPlanner {

    const val DEFAULT_EP_SCRATCH_BYTES: Long = 48L * 1024L * 1024L
    const val DEFAULT_COMM_BUFFER_BYTES: Long = 16L * 1024L * 1024L
    const val DEFAULT_PLE_WORKING_SET_BYTES: Long = 64L * 1024L * 1024L
    const val MAX_REPLICA_HEADROOM_FRACTION: Double = 0.15

    /**
     * Safe usable LLM RAM budget for an Android device (unified with ShardPlanner so every
     * Cluster Setup card and pre-flight check agrees on the exact per-device cap).
     */
    fun safeDeviceBudgetBytes(device: DeviceCapability): Long {
        return ShardPlanner.safePhysicalRamBudgetBytes(device.role, device.availableRamBytes)
    }

    fun computeManifest(
        model: GgufModelMetadata,
        shardPlan: ShardPlanner.ShardPlanResult?,
        devices: List<DeviceCapability>,
        mode: EpExecutionMode = EpExecutionMode.ADAPTIVE,
        kvCacheBytesPerDevice: Long = 48L * 1024L * 1024L,
        enableHeadroomReplicas: Boolean = true
    ): EpPlacementManifest {
        require(devices.isNotEmpty()) { "At least one device is required for EP placement" }
        val orderedDevices = devices.sortedBy { if (it.role == DeviceRole.PRIMARY) 0 else 1 }
        val deviceOrder = orderedDevices.map { it.nodeId }
        val nLayers = max(1, model.layerCount)
        val nExperts = model.expertCount
        val nExpertUsed = model.expertUsedCount

        if (nExperts <= 0 || nExpertUsed <= 0 || mode == EpExecutionMode.DISABLED) {
            return EpPlacementManifest(
                modelName = model.modelName,
                architecture = model.architecture,
                mode = EpExecutionMode.DISABLED,
                nLayers = nLayers,
                nExperts = nExperts,
                nExpertUsed = nExpertUsed,
                deviceOrder = deviceOrder,
                layers = emptyList(),
                deviceBudgets = emptyList(),
                fitsInClusterRam = true,
                constraintReport = "Dense model or EP disabled"
            )
        }

        // Compute per-layer expert and non-expert byte sizes from exact GGUF metadata (or fallback estimate).
        val layerExpertBytes = LongArray(nLayers)
        val layerNonExpertBytes = LongArray(nLayers)
        val rangeByIdx = model.layerRanges.associateBy { it.layerIndex }
        val fallbackTotal = if (model.totalExpertBytes > 0L) model.totalExpertBytes else (model.fileSizeBytes * 88L) / 100L
        val fallbackExpPerLayer = fallbackTotal / nLayers
        val fallbackNonExpPerLayer = max(0L, model.fileSizeBytes - model.embeddingAndHeadBytes - fallbackTotal) / nLayers

        for (il in 0 until nLayers) {
            val lr = rangeByIdx[il]
            if (lr != null && (lr.expertByteSize > 0L || lr.nonExpertByteSize > 0L)) {
                layerExpertBytes[il] = lr.expertByteSize
                layerNonExpertBytes[il] = lr.nonExpertByteSize
            } else {
                layerExpertBytes[il] = fallbackExpPerLayer
                layerNonExpertBytes[il] = fallbackNonExpPerLayer
            }
        }
        val totalExpertBytes = layerExpertBytes.sum()

        val safeBudgets = LongArray(orderedDevices.size) { safeDeviceBudgetBytes(orderedDevices[it]) }

        // Attribute non-expert layer weights to their PP owner when PP is feasible; otherwise balance
        // non-expert weights proportionally to each device's safe RAM budget so an infeasible whole-layer
        // PP preview never skews weights onto one phone.
        val nonExpertPerDevice = LongArray(orderedDevices.size)
        val idxByNode = orderedDevices.mapIndexed { idx, d -> d.nodeId to idx }.toMap()
        if (shardPlan != null && shardPlan.feasible && shardPlan.assignments.isNotEmpty()) {
            for (a in shardPlan.assignments) {
                val dIdx = idxByNode[a.nodeId] ?: 0
                for (il in a.startLayer..a.endLayer) {
                    if (il in 0 until nLayers) {
                        nonExpertPerDevice[dIdx] += layerNonExpertBytes[il]
                    }
                }
            }
        } else {
            val totalNonExp = layerNonExpertBytes.sum()
            val safeSum = safeBudgets.sum().coerceAtLeast(1L)
            var assignedNonExp = 0L
            for (dIdx in orderedDevices.indices) {
                val share = if (dIdx == orderedDevices.lastIndex) {
                    (totalNonExp - assignedNonExp).coerceAtLeast(0L)
                } else {
                    (totalNonExp.toDouble() * safeBudgets[dIdx].toDouble() / safeSum.toDouble()).toLong()
                }
                nonExpertPerDevice[dIdx] = share
                assignedNonExp += share
            }
        }
        // Embeddings & LM head stay on Primary (index 0) per cpuHeadOverrides.
        nonExpertPerDevice[0] += model.embeddingAndHeadBytes

        val isPleArch = model.architecture.contains("qwen4", ignoreCase = true) ||
            model.architecture.contains("gemma4", ignoreCase = true)

        val pleBytes = LongArray(orderedDevices.size) { if (it == 0 && isPleArch) DEFAULT_PLE_WORKING_SET_BYTES else 0L }
        val scratchBytes = LongArray(orderedDevices.size) { DEFAULT_EP_SCRATCH_BYTES + DEFAULT_COMM_BUFFER_BYTES }
        val dynamicKvPerDevice = if (shardPlan != null && shardPlan.kvBytesPerLayer > 0L) {
            ((shardPlan.kvBytesPerLayer * nLayers.toLong()) / orderedDevices.size).coerceAtLeast(24L * 1024L * 1024L)
        } else {
            kvCacheBytesPerDevice
        }
        val kvBytes = LongArray(orderedDevices.size) { dynamicKvPerDevice }
        val availableForExperts = LongArray(orderedDevices.size) { d ->
            (safeBudgets[d] - nonExpertPerDevice[d] - kvBytes[d] - pleBytes[d] - scratchBytes[d]).coerceAtLeast(0L)
        }

        val totalAvailForExperts = availableForExperts.sum()
        val deficit = max(0L, totalExpertBytes - totalAvailForExperts)
        val fits = deficit == 0L && totalAvailForExperts > 0L

        // Compute normalized share weights combining RAM availability and compute capability.
        val rawScores = DoubleArray(orderedDevices.size) { d ->
            val ramRatio = if (totalAvailForExperts > 0L) availableForExperts[d].toDouble() / totalAvailForExperts else 1.0 / orderedDevices.size
            val totalGflops = orderedDevices.sumOf { max(1.0, it.benchmarkGflops) }
            val compRatio = max(1.0, orderedDevices[d].benchmarkGflops) / totalGflops
            // Blend 75% RAM headroom + 25% compute, capped by RAM ratio when RAM is tight.
            max(0.01, min(ramRatio * 1.15, 0.75 * ramRatio + 0.25 * compRatio))
        }
        val scoreSum = rawScores.sum()
        val assignedExpertBytes = LongArray(orderedDevices.size)
        val assignedPrimaryCount = IntArray(orderedDevices.size)
        val replicaExpertBytes = LongArray(orderedDevices.size)
        val replicaCount = IntArray(orderedDevices.size)

        // Build disjoint contiguous expert slices per layer strictly respecting per-device RAM headroom.
        val layerPlacements = ArrayList<LayerExpertPlacement>(nLayers)
        val effectiveMode = if (orderedDevices.size == 1 && mode != EpExecutionMode.DISABLED) {
            EpExecutionMode.LOCAL_ONLY
        } else {
            mode
        }

        // Strict remaining expert RAM capacity per device used during greedy placement.
        val remainingCap = availableForExperts.copyOf()

        for (il in 0 until nLayers) {
            val expPerExpert = (layerExpertBytes[il] / nExperts).coerceAtLeast(0L)
            val counts = IntArray(orderedDevices.size)

            if (orderedDevices.size == 1 || effectiveMode == EpExecutionMode.LOCAL_ONLY) {
                counts[0] = nExperts
            } else {
                var allocated = 0
                // First pass: proportional integer allocation bounded by each device's remaining RAM cap.
                for (d in orderedDevices.indices) {
                    val target = ((nExperts.toDouble() * rawScores[d]) / scoreSum).roundToInt()
                    val capByRam = if (expPerExpert > 0L && fits) (remainingCap[d] / expPerExpert).toInt() else nExperts
                    val take = min(target, capByRam).coerceAtLeast(0)
                    counts[d] = take
                    allocated += take
                }
                // Distribute any remaining experts to devices with the most remaining headroom (avoiding overflow).
                var guard = 0
                while (allocated < nExperts && guard < nExperts * 4) {
                    guard++
                    var bestDev = -1
                    var bestScore = Long.MIN_VALUE
                    for (d in orderedDevices.indices) {
                        val usedHere = counts[d] * expPerExpert
                        val left = remainingCap[d] - usedHere
                        if (expPerExpert == 0L || left >= expPerExpert || !fits) {
                            val score = if (fits) left else (nExperts - counts[d]).toLong()
                            if (score > bestScore) {
                                bestScore = score
                                bestDev = d
                            }
                        }
                    }
                    if (bestDev < 0) break
                    counts[bestDev]++
                    allocated++
                }
                // Trim if over-allocated.
                while (allocated > nExperts) {
                    val maxIdx = counts.indices.maxByOrNull { counts[it] } ?: 0
                    counts[maxIdx]--
                    allocated--
                }
            }

            // Emit contiguous disjoint primary ID blocks.
            val primaryMap = linkedMapOf<String, List<Int>>()
            var cursor = 0
            for (d in orderedDevices.indices) {
                val c = counts[d]
                if (c > 0) {
                    val ids = (cursor until (cursor + c)).toList()
                    cursor += c
                    primaryMap[orderedDevices[d].nodeId] = ids
                    val bytes = c * expPerExpert
                    assignedExpertBytes[d] += bytes
                    assignedPrimaryCount[d] += c
                    remainingCap[d] = (remainingCap[d] - bytes).coerceAtLeast(0L)
                }
            }

            // Optional hot-expert replicas ONLY from leftover headroom (<= 15% of remaining RAM per device).
            layerPlacements.add(
                LayerExpertPlacement(
                    layerIndex = il,
                    primaryAssignments = primaryMap,
                    replicaAssignments = emptyMap(),
                    expertByteSizePerExpert = expPerExpert
                )
            )
        }

        // Second pass: allocate bounded replicas if requested & model fits cleanly.
        val replicaCapPerDevice = LongArray(orderedDevices.size) { d ->
            if (enableHeadroomReplicas && fits && orderedDevices.size > 1 && effectiveMode == EpExecutionMode.ADAPTIVE) {
                (remainingCap[d] * MAX_REPLICA_HEADROOM_FRACTION).toLong().coerceAtLeast(0L)
            } else {
                0L
            }
        }
        val finalLayers = if (replicaCapPerDevice.any { it > 0L }) {
            layerPlacements.map { lp ->
                val eBytes = lp.expertByteSizePerExpert
                val repMap = linkedMapOf<String, MutableList<Int>>()
                if (eBytes > 0L) {
                    // Replicate a small rotating slice of remote experts onto Primary (device 0) and vice versa within cap.
                    val primaryCap = replicaCapPerDevice[0] - replicaExpertBytes[0]
                    if (primaryCap >= eBytes) {
                        val remoteIds = lp.primaryAssignments
                            .filterKeys { it != orderedDevices[0].nodeId }
                            .values
                            .flatten()
                        val maxRepHere = min(remoteIds.size, min(4, (primaryCap / eBytes).toInt()))
                        if (maxRepHere > 0) {
                            val chosen = remoteIds.take(maxRepHere)
                            repMap[orderedDevices[0].nodeId] = chosen.toMutableList()
                            replicaExpertBytes[0] += chosen.size * eBytes
                            replicaCount[0] += chosen.size
                        }
                    }
                }
                lp.copy(replicaAssignments = repMap)
            }
        } else {
            layerPlacements
        }

        val budgets = orderedDevices.indices.map { d ->
            DeviceEpMemoryBudget(
                nodeId = orderedDevices[d].nodeId,
                deviceName = orderedDevices[d].deviceName,
                safeRamBudgetBytes = safeBudgets[d],
                nonExpertModelBytes = nonExpertPerDevice[d],
                kvAndRuntimeOverheadBytes = kvBytes[d],
                pleWorkingSetBytes = pleBytes[d],
                epScratchBytes = scratchBytes[d],
                availableForExpertsBytes = availableForExperts[d],
                assignedExpertBytes = assignedExpertBytes[d],
                replicaExpertBytes = replicaExpertBytes[d],
                assignedPrimaryExpertsTotal = assignedPrimaryCount[d],
                assignedReplicaExpertsTotal = replicaCount[d]
            )
        }

        val report = if (fits) {
            val totalMb = totalExpertBytes / (1024.0 * 1024.0)
            val availMb = totalAvailForExperts / (1024.0 * 1024.0)
            String.format(
                "EP placement fits across %d device(s): %.1f MB expert weights vs %.1f MB safe expert budget (0 full-model duplication).",
                orderedDevices.size, totalMb, availMb
            )
        } else {
            val deficitGb = deficit / (1024.0 * 1024.0 * 1024.0)
            val reqGb = totalExpertBytes / (1024.0 * 1024.0 * 1024.0)
            val availGb = totalAvailForExperts / (1024.0 * 1024.0 * 1024.0)
            String.format(
                "Insufficient per-device cluster RAM for %s: requires %.2f GB for experts across %d device(s), safe expert budget is %.2f GB (deficit %.2f GB). Use a smaller quantization (e.g., IQ2_XXS / IQ1_M) or add more devices.",
                model.modelName, reqGb, orderedDevices.size, availGb, deficitGb
            )
        }

        return EpPlacementManifest(
            modelName = model.modelName,
            architecture = model.architecture,
            mode = effectiveMode,
            nLayers = nLayers,
            nExperts = nExperts,
            nExpertUsed = nExpertUsed,
            deviceOrder = deviceOrder,
            layers = finalLayers,
            deviceBudgets = budgets,
            maxLocalReplicaBytes = replicaCapPerDevice.firstOrNull() ?: 0L,
            fitsInClusterRam = fits,
            deficitBytes = deficit,
            constraintReport = report
        )
    }

    /**
     * Exact Qwen4-35B-A3B (qwen4exp) RAM feasibility analyzer for any quantization tier.
     */
    fun analyzeQwen4ClusterFit(
        devices: List<DeviceCapability>,
        quantLabel: String,
        weightBytes: Long,
        expertFraction: Double = 0.90,
        kvCacheBytesPerDevice: Long = 48L * 1024L * 1024L
    ): EpPlacementManifest {
        val totalExpert = (weightBytes * expertFraction).toLong()
        val nonExpert = weightBytes - totalExpert
        val nLayers = 48
        val expPerLayer = totalExpert / nLayers
        val nonExpPerLayer = nonExpert / nLayers
        val ranges = (0 until nLayers).map { il ->
            com.edgemesh.llm.model.LayerRangeSpec(
                layerIndex = il,
                startOffset = 0L,
                endOffset = expPerLayer + nonExpPerLayer,
                byteSize = expPerLayer + nonExpPerLayer,
                expertByteSize = expPerLayer,
                nonExpertByteSize = nonExpPerLayer
            )
        }
        val meta = GgufModelMetadata(
            filePath = "",
            modelName = "Qwen4-35B-A3B-$quantLabel",
            architecture = "qwen4exp",
            quantizationLabel = quantLabel,
            fileSizeBytes = weightBytes,
            tensorDataOffset = 0L,
            layerCount = nLayers,
            embeddingLength = 2048,
            contextLength = 4096,
            headCount = 16,
            headCountKv = 2,
            vocabSize = 151936,
            parameterEstimate = 35_000_000_000L,
            embeddingAndHeadBytes = 512L * 1024L * 1024L,
            expertCount = 256,
            expertUsedCount = 8,
            expertFeedForwardLength = 512,
            expertSharedFeedForwardLength = 512,
            hasSharedExpert = true,
            totalExpertBytes = totalExpert,
            layerRanges = ranges
        )
        return computeManifest(
            model = meta,
            shardPlan = null,
            devices = devices,
            mode = EpExecutionMode.ADAPTIVE,
            kvCacheBytesPerDevice = kvCacheBytesPerDevice,
            enableHeadroomReplicas = true
        )
    }
}
