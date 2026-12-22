package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.ClusterSizingRecommendation
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ThermalLevel
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight benchmarking & analytical performance advisor for Dynamic Multi-Phone Inference.
 *
 * Evaluates per-device layer execution time, safe LPDDR memory headroom, per-hop Wi-Fi Direct
 * RTT latency, activation wire serialization time, and thermal throttling to recommend the
 * smallest cluster size that satisfies memory and latency targets — warning rather than blindly
 * adding extra hops when additional phones would slow down token generation.
 */
object ClusterBenchmarkAdvisor {

    data class SubsetBenchmarkEval(
        val nodeCount: Int,
        val nodes: List<ClusterNodeState>,
        val plan: ShardPlanner.ShardPlanResult,
        val computeLatencyMs: Double,
        val networkHopLatencyMs: Double,
        val memoryPagingPenaltyMs: Double,
        val totalTokenLatencyMs: Double,
        val predictedTokensPerSec: Double,
        val fitsSafeRam: Boolean
    )

    fun evaluateCluster(
        onlineNodes: List<ClusterNodeState>,
        model: GgufModelMetadata?,
        config: ClusterConfig = ClusterConfig(),
        precision: ActivationPrecision = ActivationPrecision.FP16,
        requestedContextTokens: Int = 2048,
        thermalCooldownMs: Long = 0L
    ): ClusterSizingRecommendation {
        if (onlineNodes.isEmpty()) {
            return ClusterSizingRecommendation(
                currentActiveCount = 0,
                connectedCompatibleCount = 0,
                recommendedClusterSize = config.minDevices,
                minimumRequiredDevicesForRam = config.minDevices,
                rationale = "Waiting for Primary node initialization."
            )
        }

        val primary = onlineNodes.firstOrNull { it.role == DeviceRole.PRIMARY } ?: onlineNodes.first()
        val workers = onlineNodes
            .filter { it.nodeId != primary.nodeId }
            .sortedByDescending { workerEfficiencyRank(it) }

        val orderedCandidates = listOf(primary) + workers
        val maxCandidateCount = if (model != null) {
            min(orderedCandidates.size, min(config.maxDevices.coerceAtLeast(1), model.layerCount.coerceAtLeast(1)))
        } else {
            min(orderedCandidates.size, config.maxDevices.coerceAtLeast(1))
        }

        if (model == null) {
            val recSize = orderedCandidates.size.coerceIn(1, min(config.recommendedTargetDevices, config.maxDevices))
            return ClusterSizingRecommendation(
                currentActiveCount = onlineNodes.count { it.isActiveParticipant },
                connectedCompatibleCount = orderedCandidates.size,
                recommendedClusterSize = max(recSize, if (orderedCandidates.size >= 2) 2 else 1),
                minimumRequiredDevicesForRam = 1,
                optimalNodeIds = orderedCandidates.take(recSize).map { it.nodeId },
                idleNodeIds = orderedCandidates.drop(recSize).map { it.nodeId },
                rationale = "Select a GGUF model to compute exact per-layer compute vs. hop-latency sizing."
            )
        }

        // If only Primary is connected so far, estimate ideal multi-phone target for this model
        if (orderedCandidates.size == 1) {
            val singleEval = evaluateSubset(listOf(primary), model, precision, requestedContextTokens, thermalCooldownMs)
            val safeSingleBudget = (primary.capability.availableRamBytes * 0.72).toLong().coerceAtLeast(1_500_000_000L)
            val idealPhonesForModel = ceil(
                (model.estimatedTotalWeightsBytes + ShardPlanner.PRIMARY_EMBED_HEAD_OVERHEAD_BYTES).toDouble() /
                    min(safeSingleBudget, ShardPlanner.TARGET_THREE_NODE_RAM_CEILING_BYTES).toDouble()
            ).toInt().coerceIn(1, config.maxDevices)

            val recommended = if (singleEval.fitsSafeRam && model.estimatedTotalWeightsBytes <= 1_800_000_000L) {
                1
            } else {
                max(config.minDevices, idealPhonesForModel).coerceAtMost(config.maxDevices)
            }

            return ClusterSizingRecommendation(
                currentActiveCount = 1,
                connectedCompatibleCount = 1,
                recommendedClusterSize = recommended,
                minimumRequiredDevicesForRam = idealPhonesForModel,
                optimalNodeIds = listOf(primary.nodeId),
                idleNodeIds = emptyList(),
                predictedTokenLatencyMs = singleEval.totalTokenLatencyMs,
                predictedTokensPerSec = singleEval.predictedTokensPerSec,
                singleNodeLatencyMs = singleEval.totalTokenLatencyMs,
                addingDeviceIncreasesLatency = false,
                latencyWarningMessage = null,
                rationale = if (recommended > 1) {
                    "Connect ${recommended - 1} more phone(s) (recommended $recommended devices) to fit ${ShardPlanner.formatGb(model.estimatedTotalWeightsBytes)} without flash paging."
                } else {
                    "Compact model fits cleanly in 1 device (${"%.1f".format(singleEval.predictedTokensPerSec)} tok/s est)."
                }
            )
        }

        // Evaluate all candidate subset sizes k = 1 .. maxCandidateCount
        val evals = (1..maxCandidateCount).map { k ->
            evaluateSubset(
                subset = orderedCandidates.take(k),
                model = model,
                precision = precision,
                requestedContextTokens = requestedContextTokens,
                thermalCooldownMs = thermalCooldownMs
            )
        }

        val ramFittingEvals = evals.filter { it.fitsSafeRam }
        val minRamDevices = ramFittingEvals.firstOrNull()?.nodeCount ?: maxCandidateCount

        // Among subsets that satisfy safe RAM (or the largest available subset if all are RAM-tight),
        // pick the SMALLEST cluster within 2.5% of the lowest predicted token latency!
        val candidatePool = if (ramFittingEvals.isNotEmpty()) {
            // Respect minDevices = 2 when >=2 phones are connected UNLESS 2nd phone severely degrades latency (>35%) on tiny models
            val multiPhonePool = ramFittingEvals.filter { it.nodeCount >= min(config.minDevices, maxCandidateCount) }
            val singleEval = evals.first()
            val bestTwoPlus = multiPhonePool.minByOrNull { it.totalTokenLatencyMs }
            if (singleEval.fitsSafeRam && bestTwoPlus != null && bestTwoPlus.totalTokenLatencyMs > singleEval.totalTokenLatencyMs * 1.35) {
                ramFittingEvals
            } else {
                multiPhonePool.ifEmpty { ramFittingEvals }
            }
        } else {
            listOf(evals.last())
        }

        val bestLatencyMs = candidatePool.minOf { it.totalTokenLatencyMs }
        val optimalEval = candidatePool.first { it.totalTokenLatencyMs <= bestLatencyMs * 1.025 }

        // Evaluate current active selection vs optimal recommendation
        val currentActiveNodes = onlineNodes.filter { it.isActiveParticipant }
            .sortedBy { if (it.role == DeviceRole.PRIMARY) 0 else 1 }
            .ifEmpty { listOf(primary) }
        val currentActiveEval = evaluateSubset(
            subset = currentActiveNodes.take(config.maxDevices.coerceAtLeast(1)),
            model = model,
            precision = precision,
            requestedContextTokens = requestedContextTokens,
            thermalCooldownMs = thermalCooldownMs
        )

        val optimalIds = optimalEval.nodes.map { it.nodeId }.toSet()
        val idleIds = orderedCandidates.filter { it.nodeId !in optimalIds }.map { it.nodeId }

        // Check whether adding connected devices beyond optimalEval significantly increases token generation latency (>15%)
        val fullConnectedEval = evals.last()
        val extraDevicesDegradeLatency = orderedCandidates.size > optimalEval.nodeCount &&
            fullConnectedEval.totalTokenLatencyMs > optimalEval.totalTokenLatencyMs * 1.15

        val currentSelectionDegradesLatency = currentActiveNodes.size > optimalEval.nodeCount &&
            currentActiveEval.totalTokenLatencyMs > optimalEval.totalTokenLatencyMs * 1.15

        val addingIncreasesLatency = extraDevicesDegradeLatency || currentSelectionDegradesLatency ||
            orderedCandidates.size > config.maxDevices

        val warningMsg = when {
            currentSelectionDegradesLatency -> {
                val deltaMs = currentActiveEval.totalTokenLatencyMs - optimalEval.totalTokenLatencyMs
                "Active cluster (${currentActiveNodes.size} phones) adds +${"%.1f".format(deltaMs)} ms/token network hop overhead vs. optimal ${optimalEval.nodeCount}-phone setup (${"%.1f".format(optimalEval.predictedTokensPerSec)} tok/s)."
            }
            extraDevicesDegradeLatency -> {
                val skippedNames = orderedCandidates.drop(optimalEval.nodeCount).take(2).joinToString(", ") { it.deviceName }
                val moreSuffix = if (orderedCandidates.size - optimalEval.nodeCount > 2) " +${orderedCandidates.size - optimalEval.nodeCount - 2} more" else ""
                val deltaMs = fullConnectedEval.totalTokenLatencyMs - optimalEval.totalTokenLatencyMs
                "Kept $skippedNames$moreSuffix in Idle Standby: adding hop(s) increases predicted latency by +${"%.1f".format(deltaMs)} ms/tok (${"%.0f".format(optimalEval.totalTokenLatencyMs)} → ${"%.0f".format(fullConnectedEval.totalTokenLatencyMs)} ms)."
            }
            orderedCandidates.size > config.maxDevices -> {
                "${orderedCandidates.size - config.maxDevices} connected device(s) kept in Idle Standby (configured max: ${config.maxDevices} active devices)."
            }
            else -> null
        }

        val activeDisplayEval = if (config.autoSelectOptimalDevices) optimalEval else currentActiveEval

        val rationale = buildString {
            append("Recommended ${optimalEval.nodeCount} of ${orderedCandidates.size} connected phone(s): ")
            append("${"%.1f".format(optimalEval.predictedTokensPerSec)} tok/s est ")
            append("(compute ${"%.1f".format(optimalEval.computeLatencyMs)} ms + ")
            append("${optimalEval.nodeCount - 1} hop(s) ${"%.1f".format(optimalEval.networkHopLatencyMs)} ms).")
        }

        return ClusterSizingRecommendation(
            currentActiveCount = currentActiveNodes.size,
            connectedCompatibleCount = orderedCandidates.size,
            recommendedClusterSize = optimalEval.nodeCount,
            minimumRequiredDevicesForRam = minRamDevices,
            optimalNodeIds = optimalEval.nodes.map { it.nodeId },
            idleNodeIds = idleIds,
            predictedTokenLatencyMs = activeDisplayEval.totalTokenLatencyMs,
            predictedTokensPerSec = activeDisplayEval.predictedTokensPerSec,
            singleNodeLatencyMs = evals.first().totalTokenLatencyMs,
            addingDeviceIncreasesLatency = addingIncreasesLatency,
            latencyWarningMessage = if (config.warnOnLatencyDegradation) warningMsg else null,
            rationale = rationale
        )
    }

    fun evaluateSubset(
        subset: List<ClusterNodeState>,
        model: GgufModelMetadata,
        precision: ActivationPrecision,
        requestedContextTokens: Int,
        thermalCooldownMs: Long = 0L
    ): SubsetBenchmarkEval {
        val measuredMap = subset
            .filter { it.measuredLayerExecMs > 0.05 }
            .associate { it.nodeId to it.measuredLayerExecMs }

        val plan = ShardPlanner.computePlan(
            nodes = subset.map { it.capability },
            model = model,
            requestedContextTokens = requestedContextTokens,
            maxDevices = subset.size,
            measuredLayerExecMsByNode = measuredMap
        )

        val nodeById = subset.associateBy { it.nodeId }
        var computeMs = 3.2 // Tokenize + Embeddings + RMSNorm + LM Head baseline on Primary
        var pagingPenaltyMs = 0.0
        var allFitSafeRam = plan.feasible

        for (assign in plan.assignments) {
            val node = nodeById[assign.nodeId] ?: continue
            val perLayerMs = estimateNodePerLayerMs(node, model)
            // Multi-phone L2/L3 cache & memory-controller concurrency advantage when shard is compact
            val cacheLocalityFactor = when {
                assign.estimatedRamBytes <= 1_400_000_000L -> 0.88
                assign.estimatedRamBytes <= 2_400_000_000L -> 0.94
                else -> 1.0
            }
            computeMs += assign.layerCount * perLayerMs * cacheLocalityFactor

            val safeCeiling = (node.capability.availableRamBytes - ShardPlanner.OS_HEADROOM_RESERVE_BYTES)
                .coerceAtLeast(350_000_000L)
            if (assign.estimatedRamBytes > safeCeiling) {
                allFitSafeRam = false
                val overflowBytes = (assign.estimatedRamBytes - safeCeiling).toDouble()
                // UFS flash demand-paging penalty during autoregressive decode (~1.1 GB/s random mmap read)
                pagingPenaltyMs += (overflowBytes / 1_100_000_000.0) * 1000.0
            }
        }

        // Network pipeline hop overhead across all Worker stages in the ring
        var hopMs = 0.0
        for (assign in plan.assignments) {
            if (assign.role == DeviceRole.WORKER) {
                val worker = nodeById[assign.nodeId] ?: continue
                hopMs += estimateWorkerHopOverheadMs(worker, model.embeddingLength, precision)
            }
        }

        val totalMs = (computeMs + hopMs + pagingPenaltyMs + thermalCooldownMs.toDouble()).coerceAtLeast(4.0)
        val tps = 1000.0 / totalMs

        return SubsetBenchmarkEval(
            nodeCount = subset.size,
            nodes = subset,
            plan = plan,
            computeLatencyMs = computeMs,
            networkHopLatencyMs = hopMs,
            memoryPagingPenaltyMs = pagingPenaltyMs,
            totalTokenLatencyMs = totalMs,
            predictedTokensPerSec = tps,
            fitsSafeRam = allFitSafeRam
        )
    }

    /**
     * Estimates single-token forward latency per transformer block (ms/layer) on [node],
     * preferring live native measurements when available and falling back to calibrated GFLOPS + bandwidth.
     */
    fun estimateNodePerLayerMs(node: ClusterNodeState, model: GgufModelMetadata): Double {
        if (node.measuredLayerExecMs > 0.05) {
            return node.measuredLayerExecMs
        }
        val cap = node.capability
        val bytesPerLayer = (model.estimatedTotalWeightsBytes.toDouble() / model.layerCount.coerceAtLeast(1))
            .coerceAtLeast(4_000_000.0)

        // Calibrated effective mobile LPDDR + ARM NEON Q4/Q8 throughput (GB/s)
        val gflops = cap.benchmarkGflops.coerceIn(2.0, 120.0)
        val vulkanBoost = if (cap.supportsVulkan) 1.12 else 1.0
        val thermalFactor = when (node.telemetry?.thermalStatus ?: cap.thermalStatus) {
            ThermalLevel.NOMINAL -> 1.0
            ThermalLevel.LIGHT -> 0.92
            ThermalLevel.MODERATE -> 0.74
            ThermalLevel.SEVERE -> 0.48
            ThermalLevel.CRITICAL -> 0.28
        }
        val effectiveMemBandwidthBytesPerSec = (6.0 + 0.55 * gflops) * 1e9 * vulkanBoost * thermalFactor
        return ((bytesPerLayer / effectiveMemBandwidthBytesPerSec) * 1000.0).coerceIn(0.25, 85.0)
    }

    /**
     * Estimates round-trip network + TLS 1.3 + activation wire serialization latency (ms) for 1 worker hop.
     */
    fun estimateWorkerHopOverheadMs(
        worker: ClusterNodeState,
        hiddenDim: Int,
        precision: ActivationPrecision
    ): Double {
        val measuredRtt = worker.effectiveNetworkLatencyMs
        val defaultRtt = when {
            worker.hostAddress == "127.0.0.1" -> 0.65
            worker.capability.isHighSpeedWifiBand -> 2.8
            worker.capability.wifiFrequencyMhz in 1..4899 -> 9.5
            else -> 3.2
        }
        val rttMs = if (measuredRtt > 0.05) measuredRtt else defaultRtt
        val bytesPerActivation = if (precision == ActivationPrecision.INT8) {
            hiddenDim.coerceAtLeast(512) + 4
        } else {
            hiddenDim.coerceAtLeast(512) * 2
        }
        val throughputBps = (worker.effectiveThroughputMbps.coerceAtLeast(10.0)) * 1_000_000.0
        // Activation goes into worker and transformed activation exits worker
        val wireMs = ((bytesPerActivation * 2.0 * 8.0) / throughputBps) * 1000.0
        val tlsFramingMs = 0.35
        return rttMs + wireMs + tlsFramingMs
    }

    private fun workerEfficiencyRank(node: ClusterNodeState): Double {
        val cap = node.capability
        val rttPenalty = 1.0 + 0.06 * (node.effectiveNetworkLatencyMs.takeIf { it > 0.0 } ?: 2.8)
        val ramBonus = (cap.availableRamBytes / 1_073_741_824.0).coerceIn(0.5, 16.0) * 0.4
        return (ShardPlanner.estimateRelativeLayerSpeed(cap) + ramBonus) / rttPenalty
    }
}
