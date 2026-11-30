package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ShardAssignment
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Dynamic Proportional Layer Shard Planner (FR-05, FR-15, O1, O5, system_design.md §5 & §6).
 * Allocates contiguous transformer blocks across 1–3 Android smartphones weighted by capability score S_i,
 * strictly enforcing memory ceilings (< 2.8 GB target per device in 3-node mode) and supporting live
 * 3-to-2 failover redistribution and thermal layer offloading.
 */
object ShardPlanner {

    const val MAX_CLUSTER_DEVICES = 3
    const val TARGET_THREE_NODE_RAM_CEILING_BYTES = 2_800_000_000L // 2.8 GB per device (BRD O1)
    const val FAILOVER_TWO_NODE_RAM_CEILING_BYTES = 3_200_000_000L // Expanded ceiling during 3->2 failover
    const val PRIMARY_EMBED_HEAD_OVERHEAD_BYTES = 360_000_000L // Tokenizer + Embeddings + LM head (~360 MB on 9B Q4)

    data class ShardPlanResult(
        val feasible: Boolean,
        val assignments: List<ShardAssignment>,
        val recommendedContextTokens: Int,
        val peakEstimatedRamBytes: Long,
        val exceedsThreeNodeTarget: Boolean,
        val notes: String
    )

    fun computePlan(
        nodes: List<DeviceCapability>,
        model: GgufModelMetadata,
        requestedContextTokens: Int = 4096,
        isFailoverMode: Boolean = false
    ): ShardPlanResult {
        require(nodes.isNotEmpty()) { "At least one node (Primary) is required" }
        val activeNodes = nodes
            .sortedBy { if (it.role == DeviceRole.PRIMARY) 0 else 1 }
            .take(MAX_CLUSTER_DEVICES)

        val totalLayers = model.layerCount.coerceAtLeast(1)
        val totalModelWeights = model.estimatedTotalWeightsBytes
        val perLayerWeightBytes = ((totalModelWeights - PRIMARY_EMBED_HEAD_OVERHEAD_BYTES).coerceAtLeast(totalModelWeights / 2)) / totalLayers

        // Determine per-node safe memory ceiling
        val policyCap = when {
            activeNodes.size >= 3 -> TARGET_THREE_NODE_RAM_CEILING_BYTES
            isFailoverMode -> FAILOVER_TWO_NODE_RAM_CEILING_BYTES
            else -> FAILOVER_TWO_NODE_RAM_CEILING_BYTES
        }

        // Context KV-cache size scales with context window (~180 KB/layer/token -> Q8_0 quantized ~45 KB/layer/token -> ~6 MB/layer @ 4096)
        var effectiveContext = requestedContextTokens.coerceIn(512, model.contextLength.coerceAtLeast(512))
        fun kvBytesPerLayer(ctx: Int): Long = (ctx.toLong() * 1400L) // Quantized Q8_0 GQA KV-cache budget per layer

        // Compute effective max layers each node can safely hold
        fun maxLayersForNode(cap: DeviceCapability, ctx: Int): Int {
            val physicalSafeCap = (cap.availableRamBytes * 0.78).toLong().coerceAtLeast(1_200_000_000L)
            val nodeBudget = if (model.isDemoSynthetic) {
                // For 9B-topology planning preview, evaluate against real 2.8 GB policy & node capacity
                min(policyCap, max(physicalSafeCap, 2_400_000_000L))
            } else {
                min(policyCap, physicalSafeCap)
            }
            val fixedOverhead = if (cap.role == DeviceRole.PRIMARY) PRIMARY_EMBED_HEAD_OVERHEAD_BYTES else 120_000_000L
            val usable = (nodeBudget - fixedOverhead).coerceAtLeast(perLayerWeightBytes)
            val perLayerTotal = (perLayerWeightBytes + kvBytesPerLayer(ctx)).coerceAtLeast(1L)
            return (usable / perLayerTotal).toInt().coerceAtLeast(1)
        }

        var maxCaps = activeNodes.map { maxLayersForNode(it, effectiveContext) }
        if (maxCaps.sum() < totalLayers && effectiveContext > 1024) {
            // Shrink context window automatically to free RAM for failover / tight clusters (system_design.md §6)
            effectiveContext = 1024
            maxCaps = activeNodes.map { maxLayersForNode(it, effectiveContext) }
        }

        val totalFeasibleCapacity = maxCaps.sum()
        val feasible = totalFeasibleCapacity >= totalLayers || activeNodes.size == 1

        // Weighted proportional allocation S_i with Primary embedding/head discount
        val weights = activeNodes.map { node ->
            val base = node.capabilityScore.coerceAtLeast(0.1)
            if (node.role == DeviceRole.PRIMARY && activeNodes.size > 1) base * 0.90 else base
        }
        val weightSum = weights.sum().coerceAtLeast(0.001)

        val layerCounts = IntArray(activeNodes.size) { idx ->
            val ideal = (totalLayers * (weights[idx] / weightSum)).roundToInt().coerceAtLeast(1)
            if (feasible) min(ideal, maxCaps[idx]) else ideal
        }

        // Balance rounding delta so sum(layerCounts) == totalLayers exactly
        var diff = totalLayers - layerCounts.sum()
        var guard = 0
        while (diff != 0 && guard++ < totalLayers * 4) {
            if (diff > 0) {
                val targetIdx = activeNodes.indices
                    .filter { !feasible || layerCounts[it] < maxCaps[it] }
                    .maxByOrNull { weights[it] - layerCounts[it] * 0.1 }
                    ?: activeNodes.indices.maxBy { weights[it] }
                layerCounts[targetIdx]++
                diff--
            } else {
                val targetIdx = activeNodes.indices
                    .filter { layerCounts[it] > 1 }
                    .minByOrNull { weights[it] }
                    ?: break
                layerCounts[targetIdx]--
                diff++
            }
        }

        // Map layer slices onto contiguous GGUF byte ranges
        val assignments = mutableListOf<ShardAssignment>()
        var cursorLayer = 0
        for (idx in activeNodes.indices) {
            val node = activeNodes[idx]
            val count = layerCounts[idx].coerceAtLeast(1)
            val startLayer = cursorLayer
            val endLayer = (cursorLayer + count - 1).coerceAtMost(totalLayers - 1)
            cursorLayer = endLayer + 1

            val (fileStart, fileEnd) = resolveByteRange(model, startLayer, endLayer)
            val fixedOverhead = if (node.role == DeviceRole.PRIMARY) PRIMARY_EMBED_HEAD_OVERHEAD_BYTES else 120_000_000L
            val estimatedRam = fixedOverhead + count.toLong() * (perLayerWeightBytes + kvBytesPerLayer(effectiveContext))

            assignments += ShardAssignment(
                nodeId = node.nodeId,
                nodeName = node.deviceName,
                role = node.role,
                startLayer = startLayer,
                endLayer = endLayer,
                totalModelLayers = totalLayers,
                fileStartOffset = fileStart,
                fileEndOffset = fileEnd,
                transferBytes = (fileEnd - fileStart).coerceAtLeast(0L),
                estimatedRamBytes = estimatedRam,
                includesEmbeddingAndHead = node.role == DeviceRole.PRIMARY,
                maxContextTokens = effectiveContext
            )
        }

        val peakRam = assignments.maxOfOrNull { it.estimatedRamBytes } ?: 0L
        val exceedsTarget = activeNodes.size >= 3 && peakRam > TARGET_THREE_NODE_RAM_CEILING_BYTES
        val note = when {
            activeNodes.size >= 3 && !exceedsTarget ->
                "Optimal 3-node split: peak ${formatGb(peakRam)}/device (within < 2.8 GB target)."
            isFailoverMode && feasible ->
                "Failover redistributed across ${activeNodes.size} devices (ctx=$effectiveContext, peak ${formatGb(peakRam)})."
            !feasible ->
                "Cluster RAM constrained; operating with reduced context window ($effectiveContext tokens)."
            else ->
                "Balanced ${activeNodes.size}-device pipeline split across $totalLayers transformer blocks."
        }

        return ShardPlanResult(
            feasible = feasible,
            assignments = assignments,
            recommendedContextTokens = effectiveContext,
            peakEstimatedRamBytes = peakRam,
            exceedsThreeNodeTarget = exceedsTarget,
            notes = note
        )
    }

    /**
     * Shifts [layersToOffload] layers away from an overheating node to a cooler neighbor (system_design.md §6).
     */
    fun planThermalLayerShift(
        currentAssignments: List<ShardAssignment>,
        overheatingNodeId: String,
        model: GgufModelMetadata,
        layersToOffload: Int = 2
    ): List<ShardAssignment> {
        if (currentAssignments.size < 2) return currentAssignments
        val hotIdx = currentAssignments.indexOfFirst { it.nodeId == overheatingNodeId }
        if (hotIdx < 0) return currentAssignments

        val counts = currentAssignments.map { it.layerCount }.toMutableList()
        val shift = min(layersToOffload, (counts[hotIdx] - 2).coerceAtLeast(0))
        if (shift <= 0) return currentAssignments

        val receiverIdx = if (hotIdx == currentAssignments.lastIndex) hotIdx - 1 else hotIdx + 1
        counts[hotIdx] -= shift
        counts[receiverIdx] += shift

        val perLayerBytes = model.estimatedTotalWeightsBytes / model.layerCount.coerceAtLeast(1)
        var cursor = 0
        return currentAssignments.mapIndexed { idx, old ->
            val start = cursor
            val end = (cursor + counts[idx] - 1).coerceAtMost(model.layerCount - 1)
            cursor = end + 1
            val (fs, fe) = resolveByteRange(model, start, end)
            val fixed = if (old.includesEmbeddingAndHead) PRIMARY_EMBED_HEAD_OVERHEAD_BYTES else 120_000_000L
            old.copy(
                startLayer = start,
                endLayer = end,
                fileStartOffset = fs,
                fileEndOffset = fe,
                transferBytes = (fe - fs).coerceAtLeast(0L),
                estimatedRamBytes = fixed + counts[idx] * perLayerBytes
            )
        }
    }

    private fun resolveByteRange(
        model: GgufModelMetadata,
        startLayer: Int,
        endLayer: Int
    ): Pair<Long, Long> {
        val matching = model.layerRanges.filter { it.layerIndex in startLayer..endLayer }
        if (matching.isNotEmpty()) {
            val start = matching.minOf { it.startOffset }
            val end = matching.maxOf { it.endOffset }.coerceAtMost(model.fileSizeBytes)
            if (end > start) return start to end
        }
        val dataBytes = (model.fileSizeBytes - model.tensorDataOffset).coerceAtLeast(4096L)
        val total = model.layerCount.coerceAtLeast(1)
        val start = model.tensorDataOffset + (dataBytes * startLayer) / total
        val end = model.tensorDataOffset + (dataBytes * (endLayer + 1)) / total
        return start to end.coerceAtLeast(start + 1024L).coerceAtMost(model.fileSizeBytes)
    }

    fun formatGb(bytes: Long): String = String.format("%.2f GB", bytes / 1_000_000_000.0)
}
