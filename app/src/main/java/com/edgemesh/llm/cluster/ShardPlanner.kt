package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.model.ThermalLevel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Dynamic Execution-Time & Memory-Balanced Layer Shard Planner.
 *
 * Allocates contiguous transformer blocks across `1..N` heterogeneous Android smartphones (`2–15+`
 * configurable, with no hardcoded 3-phone cap):
 * - Reserves explicit RAM per phone for Android OS, native runtime, KV-cache, activations, and
 *   Primary tokenizer/embedding/LM-head tensors.
 * - Balances layer counts by measured per-layer execution rate (`1 / measuredLayerExecMs`) when
 *   runtime telemetry is available, or calibrated GFLOPS/memory-bandwidth capability score, so
 *   per-device forward execution times stay balanced rather than assigning naive equal layer counts.
 * - Strictly caps each phone's layers at its safe RAM budget before redistributing remaining layers
 *   to higher-RAM peers.
 */
object ShardPlanner {

    const val TARGET_THREE_NODE_RAM_CEILING_BYTES = 2_800_000_000L // 2.8 GB target per device
    const val FAILOVER_TWO_NODE_RAM_CEILING_BYTES = 3_200_000_000L
    const val PRIMARY_EMBED_HEAD_OVERHEAD_BYTES = 360_000_000L // Tokenizer + Embeddings + LM head
    const val WORKER_RUNTIME_OVERHEAD_BYTES = 140_000_000L // Native runtime + activation scratch + TLS buffers
    const val OS_HEADROOM_RESERVE_BYTES = 650_000_000L // Minimum OS / background reserve on Primary
    const val WORKER_OS_HEADROOM_RESERVE_BYTES = 750_000_000L // OS + RPC reserve on Worker

    /**
     * Computes the physical RAM budget safely usable for model weights + KV cache + runtime
     * scratch on a single device after preserving OS headroom.
     */
    fun safePhysicalRamBudgetBytes(role: DeviceRole, availableRamBytes: Long): Long {
        val osReserve = if (role == DeviceRole.PRIMARY) {
            OS_HEADROOM_RESERVE_BYTES
        } else {
            WORKER_OS_HEADROOM_RESERVE_BYTES
        }
        val afterOs = (availableRamBytes - osReserve).coerceAtLeast(0L)
        val ratioCap = (availableRamBytes * 0.78).toLong().coerceAtLeast(0L)
        return min(afterOs, ratioCap)
    }

    data class ShardPlanResult(
        val feasible: Boolean,
        val assignments: List<ShardAssignment>,
        val recommendedContextTokens: Int,
        val peakEstimatedRamBytes: Long,
        val exceedsThreeNodeTarget: Boolean,
        val notes: String,
        val idleOverflowNodeIds: List<String> = emptyList(),
        val perLayerWeightBytes: Long = 0L,
        val kvBytesPerLayer: Long = 0L,
        val primaryFixedOverheadBytes: Long = 0L,
        val primaryEmbeddingAndHeadBytes: Long = 0L,
        val workerFixedOverheadBytes: Long = WORKER_RUNTIME_OVERHEAD_BYTES,
        val totalAllocatableLayers: Int = 0
    )

    fun computePlan(
        nodes: List<DeviceCapability>,
        model: GgufModelMetadata,
        requestedContextTokens: Int = 4096,
        isFailoverMode: Boolean = false,
        maxDevices: Int = ClusterConfig.DEFAULT_MAX_DEVICES,
        measuredLayerExecMsByNode: Map<String, Double> = emptyMap()
    ): ShardPlanResult {
        require(nodes.isNotEmpty()) { "At least one node (Primary) is required" }

        val totalLayers = model.layerCount.coerceAtLeast(1)
        val effectiveLimit = maxDevices.coerceAtLeast(1).coerceAtMost(totalLayers)

        // Primary always leads (holds embeddings + layer 0); workers ranked by compute-to-RAM capability
        val sortedCandidates = nodes
            .distinctBy { it.nodeId }
            .sortedWith(
                compareBy<DeviceCapability> { if (it.role == DeviceRole.PRIMARY) 0 else 1 }
                    .thenByDescending { it.capabilityScore }
                    .thenByDescending { it.availableRamBytes }
            )

        val activeNodes = sortedCandidates.take(effectiveLimit)
        val overflowIdleIds = sortedCandidates.drop(effectiveLimit).map { it.nodeId }

        val totalModelWeights = model.estimatedTotalWeightsBytes
        val primaryEmbedAndHead = if (model.embeddingAndHeadBytes > 0L) {
            model.embeddingAndHeadBytes.coerceAtMost(totalModelWeights / 2)
        } else {
            PRIMARY_EMBED_HEAD_OVERHEAD_BYTES.coerceAtMost(totalModelWeights / 2)
        }
        val primaryFixedOverhead = if (model.embeddingAndHeadBytes > 0L) {
            primaryEmbedAndHead + 200_000_000L
        } else {
            PRIMARY_EMBED_HEAD_OVERHEAD_BYTES
        }
        val hasExactParsedLayers = model.embeddingAndHeadBytes > 0L &&
            model.layerRanges.size == totalLayers &&
            model.layerRanges.all { it.byteSize > 0L }
        val perLayerWeightBytes = if (hasExactParsedLayers) {
            (model.layerRanges.sumOf { it.byteSize } / totalLayers).coerceAtLeast(1L)
        } else {
            ((totalModelWeights - primaryEmbedAndHead).coerceAtLeast(totalModelWeights / 2)) / totalLayers
        }

        // Per-node policy ceiling adapts smoothly with cluster size while respecting physical free RAM
        val policyCap = when {
            activeNodes.size >= 3 && !isFailoverMode -> max(
                TARGET_THREE_NODE_RAM_CEILING_BYTES,
                ((totalModelWeights / activeNodes.size) * 1.45).toLong()
            ).coerceAtMost(6_400_000_000L)
            else -> max(
                FAILOVER_TWO_NODE_RAM_CEILING_BYTES,
                ((totalModelWeights / activeNodes.size.coerceAtLeast(1)) * 1.40).toLong()
            ).coerceAtMost(8_000_000_000L)
        }

        var effectiveContext = requestedContextTokens.coerceIn(512, model.contextLength.coerceAtLeast(512))
        fun kvBytesPerLayer(ctx: Int): Long = computeKvBytesPerLayer(model, ctx)

        fun safeRamBudgetForNode(cap: DeviceCapability, enforcePolicyCap: Boolean): Long {
            val physicalSafeCap = safePhysicalRamBudgetBytes(cap.role, cap.availableRamBytes)
            return if (!enforcePolicyCap) {
                if (model.isDemoSynthetic) max(physicalSafeCap, 2_400_000_000L) else physicalSafeCap
            } else if (model.isDemoSynthetic) {
                min(policyCap, max(physicalSafeCap, 2_400_000_000L))
            } else {
                min(policyCap, physicalSafeCap)
            }
        }

        fun maxLayersForNode(cap: DeviceCapability, ctx: Int, enforcePolicyCap: Boolean): Int {
            val nodeBudget = safeRamBudgetForNode(cap, enforcePolicyCap)
            val fixedOverhead = if (cap.role == DeviceRole.PRIMARY) {
                primaryFixedOverhead
            } else {
                WORKER_RUNTIME_OVERHEAD_BYTES
            }
            val perLayerTotal = (perLayerWeightBytes + kvBytesPerLayer(ctx)).coerceAtLeast(1L)
            val usable = nodeBudget - fixedOverhead
            if (usable < perLayerTotal) return 0
            return (usable / perLayerTotal).toInt()
        }

        var maxCaps = activeNodes.map { maxLayersForNode(it, effectiveContext, enforcePolicyCap = true) }
        if (maxCaps.sum() < totalLayers || maxCaps.any { it < 1 }) {
            // Allow high-RAM workers in heterogeneous clusters to use their full safe physical RAM before shrinking ctx
            val physicalCaps = activeNodes.map { maxLayersForNode(it, effectiveContext, enforcePolicyCap = false) }
            if (physicalCaps.sum() > maxCaps.sum() || (maxCaps.any { it < 1 } && physicalCaps.all { it >= 1 })) {
                maxCaps = physicalCaps
            }
        }
        if ((maxCaps.sum() < totalLayers || maxCaps.any { it < 1 }) && effectiveContext > 1024) {
            // Shrink context window automatically to free KV-cache RAM for tight clusters
            effectiveContext = 1024
            maxCaps = activeNodes.map { maxLayersForNode(it, effectiveContext, enforcePolicyCap = false) }
        }

        val totalFeasibleCapacity = maxCaps.sum()
        val canOffloadAllLayersFromPrimary =
            activeNodes.size >= 2 &&
                activeNodes[0].role == DeviceRole.PRIMARY &&
                maxCaps[0] == 0 &&
                safeRamBudgetForNode(activeNodes[0], enforcePolicyCap = false) >= primaryFixedOverhead &&
                maxCaps.drop(1).all { it >= 1 } &&
                maxCaps.drop(1).sum() >= totalLayers
        val feasible = canOffloadAllLayersFromPrimary || (maxCaps.all { it >= 1 } && totalFeasibleCapacity >= totalLayers)

        // Compute execution-speed weights (layers/sec) so faster phones get proportionally more layers
        // and every phone finishes its forward pass in balanced wall-clock time!
        val speedWeights = activeNodes.map { node ->
            val measuredMs = measuredLayerExecMsByNode[node.nodeId] ?: 0.0
            val baseRate = if (measuredMs > 0.05) {
                // Empirical forward rate (layers/second) blended with capability score stability
                val empiricalLayersPerSec = (1000.0 / measuredMs).coerceIn(1.0, 2000.0)
                0.75 * empiricalLayersPerSec + 0.25 * estimateRelativeLayerSpeed(node)
            } else {
                estimateRelativeLayerSpeed(node)
            }
            // Discount Primary slightly when pooling multiple phones because Primary also runs Tokenize + Embed + LM Head
            if (node.role == DeviceRole.PRIMARY && activeNodes.size > 1) baseRate * 0.88 else baseRate
        }

        // Keep Primary at 0 repeating layers whenever workers have capacity and Primary cannot fit +1 layer
        // (both for feasible 0-layer offload and infeasible previews so we don't dump layers onto an over-cap Primary).
        val zeroLayerPrimary =
            canOffloadAllLayersFromPrimary ||
                (!feasible &&
                    activeNodes.size >= 2 &&
                    activeNodes[0].role == DeviceRole.PRIMARY &&
                    maxCaps[0] == 0 &&
                    maxCaps.drop(1).sum() > 0)

        // Water-filling proportional allocation strictly respecting maxCaps[idx] when feasible
        val layerCounts = if (zeroLayerPrimary) {
            val workerCaps = maxCaps.drop(1)
            val enforceWorkerCap = canOffloadAllLayersFromPrimary || workerCaps.sum() >= totalLayers
            val workerCounts = allocateLayersWaterFilling(
                totalLayers = totalLayers,
                weights = speedWeights.drop(1),
                maxCaps = workerCaps,
                enforceCap = enforceWorkerCap,
                ramTieBreaker = activeNodes.drop(1).map { it.availableRamBytes }
            )
            IntArray(activeNodes.size) { idx -> if (idx == 0) 0 else workerCounts[idx - 1] }
        } else {
            allocateLayersWaterFilling(
                totalLayers = totalLayers,
                weights = speedWeights,
                maxCaps = maxCaps,
                enforceCap = feasible,
                ramTieBreaker = activeNodes.map { it.availableRamBytes }
            )
        }

        // Map layer slices onto contiguous GGUF byte ranges (using exact per-layer GGUF sizes when available)
        val assignments = mutableListOf<ShardAssignment>()
        var cursorLayer = 0
        val kvPerLayer = kvBytesPerLayer(effectiveContext)
        for (idx in activeNodes.indices) {
            val node = activeNodes[idx]
            val fixedOverhead = if (node.role == DeviceRole.PRIMARY) {
                primaryFixedOverhead
            } else {
                WORKER_RUNTIME_OVERHEAD_BYTES
            }
            val count = if (zeroLayerPrimary && idx == 0) 0 else layerCounts[idx].coerceAtLeast(1)
            if (count == 0) {
                assignments += ShardAssignment(
                    nodeId = node.nodeId,
                    nodeName = node.deviceName,
                    role = node.role,
                    startLayer = 0,
                    endLayer = -1,
                    totalModelLayers = totalLayers,
                    fileStartOffset = 0L,
                    fileEndOffset = 0L,
                    transferBytes = 0L,
                    estimatedRamBytes = fixedOverhead,
                    includesEmbeddingAndHead = true,
                    maxContextTokens = effectiveContext
                )
                continue
            }
            val startLayer = cursorLayer
            val endLayer = (cursorLayer + count - 1).coerceAtMost(totalLayers - 1)
            cursorLayer = endLayer + 1

            val (fileStart, fileEnd) = resolveByteRange(model, startLayer, endLayer)
            val layerWeightSum = sumLayerWeights(model, startLayer, endLayer, perLayerWeightBytes)
            val estimatedRam = fixedOverhead + layerWeightSum + count.toLong() * kvPerLayer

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
        val anyExceedsSafeRam = assignments.indices.any { i ->
            assignments[i].estimatedRamBytes > (activeNodes[i].availableRamBytes - 350_000_000L).coerceAtLeast(512_000_000L)
        }
        val exceedsTarget = (activeNodes.size >= 3 && peakRam > TARGET_THREE_NODE_RAM_CEILING_BYTES && totalModelWeights <= 6_000_000_000L) ||
            anyExceedsSafeRam

        val note = when {
            isFailoverMode && feasible ->
                "Failover redistributed across ${activeNodes.size} devices (ctx=$effectiveContext, peak ${formatGb(peakRam)})."
            !feasible ->
                "Cluster RAM constrained across ${activeNodes.size} phone(s); connect more devices or use smaller quantization (ctx=$effectiveContext)."
            activeNodes.size >= 3 && !exceedsTarget ->
                "Optimal ${activeNodes.size}-phone execution-balanced split: peak ${formatGb(peakRam)}/device across $totalLayers layers."
            else ->
                "Balanced ${activeNodes.size}-device pipeline split across $totalLayers transformer blocks (peak ${formatGb(peakRam)}/device)."
        }

        val resolvedKvPerLayer = kvBytesPerLayer(effectiveContext)
        return ShardPlanResult(
            feasible = feasible,
            assignments = assignments,
            recommendedContextTokens = effectiveContext,
            peakEstimatedRamBytes = peakRam,
            exceedsThreeNodeTarget = exceedsTarget,
            notes = note,
            idleOverflowNodeIds = overflowIdleIds,
            perLayerWeightBytes = perLayerWeightBytes,
            kvBytesPerLayer = resolvedKvPerLayer,
            primaryFixedOverheadBytes = primaryFixedOverhead,
            primaryEmbeddingAndHeadBytes = primaryEmbedAndHead,
            workerFixedOverheadBytes = WORKER_RUNTIME_OVERHEAD_BYTES,
            totalAllocatableLayers = totalFeasibleCapacity
        )
    }

    /**
     * Estimates relative transformer layer execution throughput for a smartphone before runtime
     * forward-pass measurements are collected, combining GEMM GFLOPS, RAM headroom, Vulkan, and thermals.
     */
    fun estimateRelativeLayerSpeed(cap: DeviceCapability): Double {
        val gflopsTerm = cap.benchmarkGflops.coerceIn(2.0, 120.0)
        val coreFactor = (cap.cpuCores.coerceIn(2, 12) / 8.0).coerceIn(0.6, 1.25)
        val thermalFactor = when (cap.thermalStatus) {
            ThermalLevel.NOMINAL -> 1.0
            ThermalLevel.LIGHT -> 0.92
            ThermalLevel.MODERATE -> 0.72
            ThermalLevel.SEVERE -> 0.45
            ThermalLevel.CRITICAL -> 0.25
        }
        val ramComfort = (cap.availableRamBytes / 4_000_000_000.0).coerceIn(0.55, 1.35)
        return (gflopsTerm * 0.65 + cap.capabilityScore * 3.5 * 0.35) * coreFactor * thermalFactor * ramComfort
    }

    private fun allocateLayersWaterFilling(
        totalLayers: Int,
        weights: List<Double>,
        maxCaps: List<Int>,
        enforceCap: Boolean,
        ramTieBreaker: List<Long>
    ): IntArray {
        val n = weights.size
        if (n == 1) return intArrayOf(totalLayers)

        val effectiveCaps = IntArray(n) { i ->
            if (enforceCap) maxCaps[i].coerceAtLeast(1) else totalLayers
        }

        // Start every active node with 1 layer so every pipeline stage is non-empty
        val counts = IntArray(n) { 1 }
        var remaining = totalLayers - n
        if (remaining <= 0) return counts

        // Iteratively distribute layers proportionally among uncapped nodes
        val locked = BooleanArray(n) { counts[it] >= effectiveCaps[it] }
        var pass = 0
        while (remaining > 0 && pass++ < n + 4) {
            val activeIndices = (0 until n).filter { !locked[it] && counts[it] < effectiveCaps[it] }
            if (activeIndices.isEmpty()) break

            val wSum = activeIndices.sumOf { weights[it].coerceAtLeast(0.01) }.coerceAtLeast(0.01)
            // Desired total layers for unlocked nodes if remaining budget is shared proportionally
            var cappedAny = false
            val targetPool = remaining + activeIndices.sumOf { counts[it] }
            for (idx in activeIndices) {
                val share = (targetPool * (weights[idx].coerceAtLeast(0.01) / wSum)).roundToInt().coerceAtLeast(1)
                if (share >= effectiveCaps[idx]) {
                    remaining -= (effectiveCaps[idx] - counts[idx])
                    counts[idx] = effectiveCaps[idx]
                    locked[idx] = true
                    cappedAny = true
                }
            }
            if (!cappedAny) {
                // Direct proportional assignment for all remaining unlocked nodes
                var assignedDelta = 0
                for (idx in activeIndices) {
                    val idealTotal = (targetPool * (weights[idx].coerceAtLeast(0.01) / wSum)).roundToInt()
                        .coerceIn(1, effectiveCaps[idx])
                    val delta = idealTotal - counts[idx]
                    counts[idx] = idealTotal
                    assignedDelta += delta
                }
                remaining -= assignedDelta
                break
            }
        }

        // Fine-tune exact integer rounding so sum(counts) == totalLayers
        var guard = 0
        while (remaining != 0 && guard++ < totalLayers * 4) {
            if (remaining > 0) {
                val idx = (0 until n)
                    .filter { counts[it] < effectiveCaps[it] }
                    .maxByOrNull { (weights[it] / counts[it].coerceAtLeast(1)) + (ramTieBreaker[it] / 1e12) }
                    ?: (0 until n).maxBy { ramTieBreaker[it] }
                counts[idx]++
                remaining--
            } else {
                val idx = (0 until n)
                    .filter { counts[it] > 1 }
                    .minByOrNull { weights[it] / counts[it] }
                    ?: break
                counts[idx]--
                remaining++
            }
        }

        return counts
    }

    /**
     * Shifts up to [layersToOffload] layers away from an overheating node to a safe adjacent neighbor
     * in the `1..N` pipeline ring while keeping every shard strictly contiguous and respecting
     * safe per-device RAM + KV-cache limits when [nodeCapabilities] are provided.
     */
    fun planThermalLayerShift(
        currentAssignments: List<ShardAssignment>,
        overheatingNodeId: String,
        model: GgufModelMetadata,
        layersToOffload: Int = 2,
        nodeCapabilities: List<DeviceCapability> = emptyList()
    ): List<ShardAssignment> {
        if (currentAssignments.size < 2) return currentAssignments
        val hotIdx = currentAssignments.indexOfFirst { it.nodeId == overheatingNodeId }
        if (hotIdx < 0) return currentAssignments

        val baseCounts = currentAssignments.map { it.layerCount }
        val maxShift = min(layersToOffload, (baseCounts[hotIdx] - 2).coerceAtLeast(0))
        if (maxShift <= 0) return currentAssignments

        val totalLayers = model.layerCount.coerceAtLeast(1)
        val totalModelWeights = model.estimatedTotalWeightsBytes
        val primaryEmbedAndHead = if (model.embeddingAndHeadBytes > 0L) {
            model.embeddingAndHeadBytes.coerceAtMost(totalModelWeights / 2)
        } else {
            PRIMARY_EMBED_HEAD_OVERHEAD_BYTES.coerceAtMost(totalModelWeights / 2)
        }
        val primaryFixedOverhead = if (model.embeddingAndHeadBytes > 0L) {
            primaryEmbedAndHead + 200_000_000L
        } else {
            PRIMARY_EMBED_HEAD_OVERHEAD_BYTES
        }
        val perLayerFallback =
            ((totalModelWeights - primaryEmbedAndHead).coerceAtLeast(totalModelWeights / 2)) / totalLayers
        val capById = nodeCapabilities.associateBy { it.nodeId }

        fun buildCandidate(receiverIdx: Int, shift: Int): List<ShardAssignment> {
            val counts = baseCounts.toMutableList()
            counts[hotIdx] -= shift
            counts[receiverIdx] += shift
            var cursor = 0
            return currentAssignments.mapIndexed { idx, old ->
                val count = counts[idx]
                val fixed = if (old.includesEmbeddingAndHead) primaryFixedOverhead else WORKER_RUNTIME_OVERHEAD_BYTES
                if (count <= 0) {
                    old.copy(
                        startLayer = 0,
                        endLayer = -1,
                        fileStartOffset = 0L,
                        fileEndOffset = 0L,
                        transferBytes = 0L,
                        estimatedRamBytes = fixed
                    )
                } else {
                    val start = cursor
                    val end = (cursor + count - 1).coerceAtMost(totalLayers - 1)
                    cursor = end + 1
                    val (fs, fe) = resolveByteRange(model, start, end)
                    val kvPerLayer = computeKvBytesPerLayer(model, old.maxContextTokens.coerceAtLeast(512))
                    val weightSum = sumLayerWeights(model, start, end, perLayerFallback)
                    old.copy(
                        startLayer = start,
                        endLayer = end,
                        fileStartOffset = fs,
                        fileEndOffset = fe,
                        transferBytes = (fe - fs).coerceAtLeast(0L),
                        estimatedRamBytes = fixed + weightSum + count.toLong() * kvPerLayer
                    )
                }
            }
        }

        val leftIdx = (hotIdx - 1).takeIf { it >= 0 }
        val rightIdx = (hotIdx + 1).takeIf { it <= currentAssignments.lastIndex }
        val neighborOrder = listOfNotNull(leftIdx, rightIdx)
            .sortedBy { baseCounts[it] }

        for (candidateShift in maxShift downTo 1) {
            for (receiverIdx in neighborOrder) {
                val candidate = buildCandidate(receiverIdx, candidateShift)
                if (capById.isEmpty()) {
                    return candidate
                }
                val recvAssign = candidate[receiverIdx]
                val recvCap = capById[recvAssign.nodeId] ?: return candidate
                val safeBudget = safePhysicalRamBudgetBytes(recvCap.role, recvCap.availableRamBytes)
                if (recvAssign.estimatedRamBytes <= safeBudget) {
                    return candidate
                }
            }
        }
        return currentAssignments
    }

    private fun computeKvBytesPerLayer(model: GgufModelMetadata, ctx: Int): Long {
        val headDim = if (model.headDim > 0) model.headDim else (model.embeddingLength / model.headCount.coerceAtLeast(1)).coerceIn(64, 512)
        val kvHeads = model.headCountKv.coerceAtLeast(1)
        val effectiveWindow = if (model.slidingWindowSize > 0) {
            val swa = min(ctx, model.slidingWindowSize)
            if (model.architecture.contains("gemma", ignoreCase = true)) {
                (0.8 * swa + 0.2 * ctx).toLong()
            } else {
                swa.toLong()
            }
        } else {
            ctx.toLong()
        }
        // Q8_0 K+V (~1.0625 B/elem * 2)
        return ((effectiveWindow * kvHeads.toLong() * headDim.toLong() * 17L) / 8L).coerceAtLeast(ctx.toLong() * 512L)
    }

    private fun sumLayerWeights(
        model: GgufModelMetadata,
        startLayer: Int,
        endLayer: Int,
        fallbackPerLayerBytes: Long
    ): Long {
        val totalLayers = model.layerCount.coerceAtLeast(1)
        if (endLayer < startLayer) return 0L
        if (model.layerRanges.size == totalLayers && model.layerRanges.all { it.byteSize > 0L }) {
            val byIndex = model.layerRanges.associateBy { it.layerIndex }
            var sum = 0L
            var allFound = true
            for (l in startLayer..endLayer) {
                val spec = byIndex[l]
                if (spec == null) {
                    allFound = false
                    break
                }
                sum += spec.byteSize
            }
            if (allFound) {
                // If synthetic layerRanges span the entire file (including embeddings/head), scale out the
                // embedding+head portion so Primary does not double-count it.
                val totalWeights = model.estimatedTotalWeightsBytes
                val embedHead = if (model.embeddingAndHeadBytes > 0L) {
                    model.embeddingAndHeadBytes.coerceAtMost(totalWeights / 2)
                } else {
                    PRIMARY_EMBED_HEAD_OVERHEAD_BYTES.coerceAtMost(totalWeights / 2)
                }
                val expectedLayersTotal = (totalWeights - embedHead).coerceAtLeast(totalWeights / 2)
                val allRangesSum = model.layerRanges.sumOf { it.byteSize }
                return if (allRangesSum > expectedLayersTotal + (embedHead / 4L) && allRangesSum > 0L) {
                    (sum.toDouble() * (expectedLayersTotal.toDouble() / allRangesSum.toDouble())).toLong()
                } else {
                    sum
                }
            }
        }
        return (endLayer - startLayer + 1).toLong() * fallbackPerLayerBytes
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
