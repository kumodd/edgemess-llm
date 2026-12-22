package com.edgemesh.llm.cluster

import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ThermalLevel

enum class ClusterFeasibilityStatus {
    SUFFICIENT,
    LIMITED,
    INSUFFICIENT
}

enum class DeviceFitStatus {
    COMFORTABLE,
    TIGHT,
    OVER_LIMIT,
    STANDBY,
    OFFLINE
}

data class ModelRamRequirements(
    val modelName: String,
    val parameterLabel: String,
    val quantizationLabel: String,
    val layerCount: Int,
    val requestedContextTokens: Int,
    val effectiveContextTokens: Int,
    val contextWasReduced: Boolean,
    val weightsBytes: Long,
    val embeddingAndHeadBytes: Long,
    val kvCacheBytes: Long,
    val inferenceOverheadBytes: Long,
    val totalRequiredBytes: Long
)

data class DeviceResourcePreview(
    val nodeId: String,
    val deviceName: String,
    val role: DeviceRole,
    val isOnline: Boolean,
    val isActive: Boolean,
    val isIdleStandby: Boolean,
    val totalRamBytes: Long,
    val usedRamBytes: Long,
    val availableRamBytes: Long,
    val safeBudgetBytes: Long,
    val assignedStartLayer: Int,
    val assignedEndLayer: Int,
    val assignedLayerCount: Int,
    val totalModelLayers: Int,
    val includesEmbeddingAndHead: Boolean,
    val estimatedWeightsBytes: Long,
    val estimatedKvBytes: Long,
    val estimatedOverheadBytes: Long,
    val estimatedAllocationBytes: Long,
    val utilizationOfSafeBudget: Float,
    val fitStatus: DeviceFitStatus,
    val statusDetail: String
)

data class ClusterResourceOverview(
    val onlineDeviceCount: Int,
    val activeDeviceCount: Int,
    val standbyDeviceCount: Int,
    val offlineDeviceCount: Int,
    val cumulativeTotalRamBytes: Long,
    val cumulativeUsedRamBytes: Long,
    val cumulativeAvailableRamBytes: Long,
    val activeSafeBudgetBytes: Long,
    val osReservedRamBytes: Long,
    val modelRequirements: ModelRamRequirements?,
    val plan: ShardPlanner.ShardPlanResult?,
    val devicePreviews: List<DeviceResourcePreview>,
    val allocatableLayerCapacity: Int,
    val status: ClusterFeasibilityStatus,
    val headline: String,
    val explanation: String,
    val bottleneckDeviceNames: List<String>
)

/**
 * Evaluates live cluster RAM pools, per-device memory limits, and exact layer allocation feasibility.
 * Never treats naive cumulative cluster RAM sums as runnable when an individual phone exceeds its safe cap.
 */
object ClusterResourceAnalyzer {

    fun analyze(
        nodes: List<ClusterNodeState>,
        model: GgufModelMetadata?,
        requestedContextTokens: Int,
        maxDevices: Int,
        modelCurrentlyLoaded: Boolean = false
    ): ClusterResourceOverview {
        val onlineNodes = nodes.filter { it.isOnline }
        val offlineNodes = nodes.filterNot { it.isOnline }
        val activeNodes = onlineNodes
            .filter { it.isActiveParticipant }
            .ifEmpty { onlineNodes.take(1) }
        val standbyNodes = onlineNodes.filter { it.isIdleStandby && it.nodeId !in activeNodes.mapTo(HashSet()) { a -> a.nodeId } }

        fun liveRamOf(node: ClusterNodeState): Pair<Long, Long> {
            val total = node.capability.totalRamBytes.coerceAtLeast(1L)
            val rawAvail = (node.telemetry?.availableRamBytes?.takeIf { it > 0L } ?: node.capability.availableRamBytes)
                .coerceIn(0L, total)
            val reclaimable = if (modelCurrentlyLoaded && node.telemetry != null) {
                (node.telemetry.usedShardRamBytes - 180_000_000L).coerceAtLeast(0L)
            } else {
                0L
            }
            val effectiveAvail = (rawAvail + reclaimable).coerceIn(0L, total)
            return total to effectiveAvail
        }

        val cumTotal = onlineNodes.sumOf { liveRamOf(it).first }
        val cumAvail = onlineNodes.sumOf { liveRamOf(it).second }
        val cumUsed = (cumTotal - cumAvail).coerceAtLeast(0L)

        val activeSafeBudget = activeNodes.sumOf { node ->
            val (_, avail) = liveRamOf(node)
            ShardPlanner.safePhysicalRamBudgetBytes(node.role, avail)
        }
        val osReserved = (cumAvail - activeSafeBudget).coerceAtLeast(0L)

        if (model == null) {
            val idlePreviews = (activeNodes + standbyNodes + offlineNodes).map { node ->
                val (total, avail) = liveRamOf(node)
                val safe = ShardPlanner.safePhysicalRamBudgetBytes(node.role, avail)
                DeviceResourcePreview(
                    nodeId = node.nodeId,
                    deviceName = node.deviceName,
                    role = node.role,
                    isOnline = node.isOnline,
                    isActive = node.isOnline && !node.isIdleStandby,
                    isIdleStandby = node.isIdleStandby,
                    totalRamBytes = total,
                    usedRamBytes = (total - avail).coerceAtLeast(0L),
                    availableRamBytes = avail,
                    safeBudgetBytes = safe,
                    assignedStartLayer = 0,
                    assignedEndLayer = -1,
                    assignedLayerCount = 0,
                    totalModelLayers = 0,
                    includesEmbeddingAndHead = false,
                    estimatedWeightsBytes = 0L,
                    estimatedKvBytes = 0L,
                    estimatedOverheadBytes = 0L,
                    estimatedAllocationBytes = 0L,
                    utilizationOfSafeBudget = 0f,
                    fitStatus = if (node.isOnline) DeviceFitStatus.COMFORTABLE else DeviceFitStatus.OFFLINE,
                    statusDetail = if (node.isOnline) "${ShardPlanner.formatGb(safe)} safe LLM budget" else "Offline"
                )
            }
            return ClusterResourceOverview(
                onlineDeviceCount = onlineNodes.size,
                activeDeviceCount = activeNodes.size,
                standbyDeviceCount = standbyNodes.size,
                offlineDeviceCount = offlineNodes.size,
                cumulativeTotalRamBytes = cumTotal,
                cumulativeUsedRamBytes = cumUsed,
                cumulativeAvailableRamBytes = cumAvail,
                activeSafeBudgetBytes = activeSafeBudget,
                osReservedRamBytes = osReserved,
                modelRequirements = null,
                plan = null,
                devicePreviews = idlePreviews,
                allocatableLayerCapacity = 0,
                status = ClusterFeasibilityStatus.LIMITED,
                headline = "No Model Selected",
                explanation = "Select or import a GGUF model below to inspect RAM requirements and per-phone layer feasibility.",
                bottleneckDeviceNames = emptyList()
            )
        }

        val effectiveCaps = activeNodes.map { node ->
            val (_, avail) = liveRamOf(node)
            node.capability.copy(availableRamBytes = avail)
        }
        val measuredMap = activeNodes
            .filter { it.measuredLayerExecMs > 0.05 }
            .associate { it.nodeId to it.measuredLayerExecMs }

        val plan = if (effectiveCaps.isNotEmpty()) {
            ShardPlanner.computePlan(
                nodes = effectiveCaps,
                model = model,
                requestedContextTokens = requestedContextTokens,
                maxDevices = maxDevices,
                measuredLayerExecMsByNode = measuredMap
            )
        } else null

        val reqCtxClamped = requestedContextTokens.coerceIn(512, model.contextLength.coerceAtLeast(512))
        val effectiveCtx = plan?.recommendedContextTokens ?: reqCtxClamped
        val totalLayers = model.layerCount.coerceAtLeast(1)

        val modelReqs = if (plan != null) {
            val weightsBytes = plan.primaryEmbeddingAndHeadBytes + totalLayers.toLong() * plan.perLayerWeightBytes
            val kvBytes = totalLayers.toLong() * plan.kvBytesPerLayer
            val totalReq = plan.assignments.sumOf { it.estimatedRamBytes }.coerceAtLeast(weightsBytes + kvBytes)
            val overhead = (totalReq - weightsBytes - kvBytes).coerceAtLeast(0L)
            ModelRamRequirements(
                modelName = model.modelName,
                parameterLabel = model.parameterLabel,
                quantizationLabel = model.quantizationLabel,
                layerCount = totalLayers,
                requestedContextTokens = reqCtxClamped,
                effectiveContextTokens = effectiveCtx,
                contextWasReduced = effectiveCtx < reqCtxClamped,
                weightsBytes = weightsBytes,
                embeddingAndHeadBytes = plan.primaryEmbeddingAndHeadBytes,
                kvCacheBytes = kvBytes,
                inferenceOverheadBytes = overhead,
                totalRequiredBytes = totalReq
            )
        } else {
            val fallbackTotal = model.estimatedTotalWeightsBytes + ShardPlanner.PRIMARY_EMBED_HEAD_OVERHEAD_BYTES
            ModelRamRequirements(
                modelName = model.modelName,
                parameterLabel = model.parameterLabel,
                quantizationLabel = model.quantizationLabel,
                layerCount = totalLayers,
                requestedContextTokens = reqCtxClamped,
                effectiveContextTokens = effectiveCtx,
                contextWasReduced = false,
                weightsBytes = model.estimatedTotalWeightsBytes,
                embeddingAndHeadBytes = ShardPlanner.PRIMARY_EMBED_HEAD_OVERHEAD_BYTES,
                kvCacheBytes = 0L,
                inferenceOverheadBytes = ShardPlanner.WORKER_RUNTIME_OVERHEAD_BYTES,
                totalRequiredBytes = fallbackTotal
            )
        }

        val assignByNode = plan?.assignments?.associateBy { it.nodeId }.orEmpty()
        val orderedNodes = buildList {
            activeNodes.sortedBy { assignByNode[it.nodeId]?.startLayer ?: if (it.role == DeviceRole.PRIMARY) -1 else Int.MAX_VALUE }
                .forEach { add(it) }
            standbyNodes.forEach { add(it) }
            offlineNodes.forEach { add(it) }
        }

        val bottlenecks = mutableListOf<String>()
        val previews = orderedNodes.map { node ->
            val (total, avail) = liveRamOf(node)
            val used = (total - avail).coerceAtLeast(0L)
            val physicalSafe = ShardPlanner.safePhysicalRamBudgetBytes(node.role, avail)
            val effectiveSafe = if (model.isDemoSynthetic) maxOf(physicalSafe, 2_400_000_000L) else physicalSafe
            val assign = assignByNode[node.nodeId]

            when {
                !node.isOnline -> DeviceResourcePreview(
                    nodeId = node.nodeId,
                    deviceName = node.deviceName,
                    role = node.role,
                    isOnline = false,
                    isActive = false,
                    isIdleStandby = false,
                    totalRamBytes = total,
                    usedRamBytes = used,
                    availableRamBytes = avail,
                    safeBudgetBytes = physicalSafe,
                    assignedStartLayer = 0,
                    assignedEndLayer = -1,
                    assignedLayerCount = 0,
                    totalModelLayers = totalLayers,
                    includesEmbeddingAndHead = false,
                    estimatedWeightsBytes = 0L,
                    estimatedKvBytes = 0L,
                    estimatedOverheadBytes = 0L,
                    estimatedAllocationBytes = 0L,
                    utilizationOfSafeBudget = 0f,
                    fitStatus = DeviceFitStatus.OFFLINE,
                    statusDetail = "Offline"
                )
                assign == null -> DeviceResourcePreview(
                    nodeId = node.nodeId,
                    deviceName = node.deviceName,
                    role = node.role,
                    isOnline = true,
                    isActive = false,
                    isIdleStandby = true,
                    totalRamBytes = total,
                    usedRamBytes = used,
                    availableRamBytes = avail,
                    safeBudgetBytes = physicalSafe,
                    assignedStartLayer = 0,
                    assignedEndLayer = -1,
                    assignedLayerCount = 0,
                    totalModelLayers = totalLayers,
                    includesEmbeddingAndHead = false,
                    estimatedWeightsBytes = 0L,
                    estimatedKvBytes = 0L,
                    estimatedOverheadBytes = 0L,
                    estimatedAllocationBytes = 0L,
                    utilizationOfSafeBudget = 0f,
                    fitStatus = DeviceFitStatus.STANDBY,
                    statusDetail = "Idle Standby (${ShardPlanner.formatGb(physicalSafe)} safe)"
                )
                else -> {
                    val estWeights = assign.layerCount.toLong() * (plan?.perLayerWeightBytes ?: 0L) +
                        if (assign.includesEmbeddingAndHead) (plan?.primaryEmbeddingAndHeadBytes ?: 0L) else 0L
                    val estKv = assign.layerCount.toLong() * (plan?.kvBytesPerLayer ?: 0L)
                    val estTotal = assign.estimatedRamBytes
                    val estOverhead = (estTotal - estWeights - estKv).coerceAtLeast(0L)
                    val util = if (effectiveSafe > 0L) {
                        (estTotal.toDouble() / effectiveSafe.toDouble()).toFloat()
                    } else {
                        2.0f
                    }
                    val primaryMinNeeded = if (node.role == DeviceRole.PRIMARY && plan != null) {
                        if (assign.layerCount == 0) {
                            plan.primaryFixedOverheadBytes
                        } else {
                            plan.primaryFixedOverheadBytes + plan.perLayerWeightBytes + plan.kvBytesPerLayer
                        }
                    } else 0L
                    val overLimit = estTotal > effectiveSafe ||
                        (node.role == DeviceRole.PRIMARY && primaryMinNeeded > effectiveSafe)
                    val fitStatus = when {
                        overLimit -> {
                            bottlenecks += node.deviceName
                            DeviceFitStatus.OVER_LIMIT
                        }
                        util >= 0.90f -> DeviceFitStatus.TIGHT
                        else -> DeviceFitStatus.COMFORTABLE
                    }
                    val detail = when (fitStatus) {
                        DeviceFitStatus.OVER_LIMIT -> {
                            val deficit = (estTotal - effectiveSafe).coerceAtLeast(primaryMinNeeded - effectiveSafe).coerceAtLeast(1L)
                            "Exceeds safe limit by ${ShardPlanner.formatGb(deficit)}"
                        }
                        DeviceFitStatus.TIGHT -> {
                            val spare = (effectiveSafe - estTotal).coerceAtLeast(0L)
                            "Tight (${(util * 100).toInt()}% used • ${ShardPlanner.formatGb(spare)} spare)"
                        }
                        else -> {
                            val spare = (effectiveSafe - estTotal).coerceAtLeast(0L)
                            "${ShardPlanner.formatGb(spare)} spare of ${ShardPlanner.formatGb(effectiveSafe)} safe"
                        }
                    }
                    DeviceResourcePreview(
                        nodeId = node.nodeId,
                        deviceName = node.deviceName,
                        role = node.role,
                        isOnline = true,
                        isActive = true,
                        isIdleStandby = false,
                        totalRamBytes = total,
                        usedRamBytes = used,
                        availableRamBytes = avail,
                        safeBudgetBytes = effectiveSafe,
                        assignedStartLayer = assign.startLayer,
                        assignedEndLayer = assign.endLayer,
                        assignedLayerCount = assign.layerCount,
                        totalModelLayers = totalLayers,
                        includesEmbeddingAndHead = assign.includesEmbeddingAndHead,
                        estimatedWeightsBytes = estWeights,
                        estimatedKvBytes = estKv,
                        estimatedOverheadBytes = estOverhead,
                        estimatedAllocationBytes = estTotal,
                        utilizationOfSafeBudget = util,
                        fitStatus = fitStatus,
                        statusDetail = detail
                    )
                }
            }
        }

        // EP-aware feasibility override for MoE models: when expert sharding fits within every
        // device's safe RAM budget, avoid falsely flagging whole-layer PP quantization slack as INSUFFICIENT.
        val epManifest = if (model.isMoeModel && model.expertCount >= 4 && effectiveCaps.isNotEmpty()) {
            val kvPerDev = if (plan != null && plan.kvBytesPerLayer > 0L) {
                ((plan.kvBytesPerLayer * totalLayers.toLong()) / effectiveCaps.size).coerceAtLeast(24L * 1024L * 1024L)
            } else {
                48L * 1024L * 1024L
            }
            EpPlacementPlanner.computeManifest(
                model = model,
                shardPlan = plan,
                devices = effectiveCaps,
                mode = if (effectiveCaps.size > 1) EpExecutionMode.ADAPTIVE else EpExecutionMode.LOCAL_ONLY,
                kvCacheBytesPerDevice = kvPerDev
            )
        } else null

        val useEpFeasibility = epManifest != null && epManifest.fitsInClusterRam
        val finalBottlenecks = if (useEpFeasibility) mutableListOf<String>() else bottlenecks
        val finalPreviews = if (useEpFeasibility && epManifest != null) {
            val epBudgetByNode = epManifest.deviceBudgets.associateBy { it.nodeId }
            previews.map { prev ->
                val b = epBudgetByNode[prev.nodeId] ?: return@map prev
                val epWeights = b.nonExpertModelBytes + b.assignedExpertBytes + b.replicaExpertBytes
                val epTotal = b.totalPlannedBytes
                val epUtil = if (b.safeRamBudgetBytes > 0L) {
                    (epTotal.toDouble() / b.safeRamBudgetBytes.toDouble()).toFloat()
                } else 2.0f
                val epFit = when {
                    epTotal > b.safeRamBudgetBytes -> {
                        finalBottlenecks += prev.deviceName
                        DeviceFitStatus.OVER_LIMIT
                    }
                    epUtil >= 0.90f -> DeviceFitStatus.TIGHT
                    else -> DeviceFitStatus.COMFORTABLE
                }
                val expPerL = b.assignedPrimaryExpertsTotal / epManifest.nLayers.coerceAtLeast(1)
                prev.copy(
                    estimatedWeightsBytes = epWeights,
                    estimatedKvBytes = b.kvAndRuntimeOverheadBytes,
                    estimatedOverheadBytes = b.pleWorkingSetBytes + b.epScratchBytes,
                    estimatedAllocationBytes = epTotal,
                    utilizationOfSafeBudget = epUtil,
                    fitStatus = epFit,
                    statusDetail = "PP+EP: $expPerL/${epManifest.nExperts} exp/L" +
                        if (b.assignedReplicaExpertsTotal > 0) " · +${b.assignedReplicaExpertsTotal} rep" else ""
                )
            }
        } else {
            previews
        }

        val allocatableLayers = if (useEpFeasibility) totalLayers else (plan?.totalAllocatableLayers ?: 0)
        val anyThermallyThrottled = activeNodes.any { node ->
            val tel = node.telemetry
            val th = tel?.thermalStatus ?: node.capability.thermalStatus
            val rawTemp = tel?.batteryTempCelsius ?: node.capability.batteryTempCelsius
            val isCharging = tel?.isCharging ?: node.capability.isCharging
            val effectiveTempC = if (isCharging) rawTemp - 2.5f else rawTemp
            effectiveTempC >= 43.0f ||
                ((th == ThermalLevel.SEVERE || th == ThermalLevel.CRITICAL) && effectiveTempC >= 42.5f)
        }
        val anyTight = finalPreviews.any { it.fitStatus == DeviceFitStatus.TIGHT }

        val status = when {
            useEpFeasibility && finalBottlenecks.isEmpty() ->
                if (modelReqs.contextWasReduced || anyTight || anyThermallyThrottled) {
                    ClusterFeasibilityStatus.LIMITED
                } else {
                    ClusterFeasibilityStatus.SUFFICIENT
                }
            plan == null || !plan.feasible || finalBottlenecks.isNotEmpty() || allocatableLayers < totalLayers ->
                ClusterFeasibilityStatus.INSUFFICIENT
            modelReqs.contextWasReduced || anyTight || anyThermallyThrottled ->
                ClusterFeasibilityStatus.LIMITED
            else -> ClusterFeasibilityStatus.SUFFICIENT
        }

        val bottleneckLabel = finalBottlenecks.distinct().joinToString(", ")
        val headline = when {
            useEpFeasibility && status == ClusterFeasibilityStatus.SUFFICIENT ->
                "Sufficient for PP + EP (${epManifest!!.nExperts} Experts Sharded)"
            useEpFeasibility && status == ClusterFeasibilityStatus.LIMITED ->
                "Limited Headroom — Runnable via PP + EP"
            status == ClusterFeasibilityStatus.SUFFICIENT -> "Sufficient Cluster Resources"
            status == ClusterFeasibilityStatus.LIMITED -> "Limited Headroom — Runnable with Constraints"
            else -> "Insufficient Resources for ${model.modelName}"
        }
        val explanation = when {
            useEpFeasibility && epManifest != null -> epManifest.constraintReport
            status == ClusterFeasibilityStatus.SUFFICIENT ->
                "All $totalLayers layers fit across ${activeNodes.size} phone(s) at ${effectiveCtx}-token context (~${ShardPlanner.formatGb(modelReqs.totalRequiredBytes)} total)."
            status == ClusterFeasibilityStatus.LIMITED -> buildString {
                val reasons = mutableListOf<String>()
                if (modelReqs.contextWasReduced) {
                    reasons += "context auto-capped to $effectiveCtx tokens (from $reqCtxClamped) to fit KV cache"
                }
                if (anyTight) {
                    val tightNames = finalPreviews.filter { it.fitStatus == DeviceFitStatus.TIGHT }.joinToString(", ") { it.deviceName }
                    reasons += "tight RAM (>90% of safe cap) on $tightNames"
                }
                if (anyThermallyThrottled) {
                    reasons += "thermal throttling detected"
                }
                append("Model can run ($totalLayers/$totalLayers layers), with ${reasons.joinToString("; ")}.")
            }
            epManifest != null && !epManifest.fitsInClusterRam -> epManifest.constraintReport
            else -> when {
                finalBottlenecks.isNotEmpty() && cumAvail >= modelReqs.totalRequiredBytes ->
                    "Even with ${ShardPlanner.formatGb(cumAvail)} combined free RAM, per-device limits prevent running: $bottleneckLabel exceed safe memory budget."
                finalBottlenecks.isNotEmpty() ->
                    "Cluster fits $allocatableLayers of $totalLayers layers safely. $bottleneckLabel exceed safe RAM cap—connect another phone, free RAM, or choose a smaller model."
                else ->
                    "Cluster can safely host $allocatableLayers of $totalLayers layers (${ShardPlanner.formatGb(activeSafeBudget)} safe vs ${ShardPlanner.formatGb(modelReqs.totalRequiredBytes)} needed). Add another phone or pick a smaller model."
            }
        }

        return ClusterResourceOverview(
            onlineDeviceCount = onlineNodes.size,
            activeDeviceCount = activeNodes.size,
            standbyDeviceCount = standbyNodes.size,
            offlineDeviceCount = offlineNodes.size,
            cumulativeTotalRamBytes = cumTotal,
            cumulativeUsedRamBytes = cumUsed,
            cumulativeAvailableRamBytes = cumAvail,
            activeSafeBudgetBytes = activeSafeBudget,
            osReservedRamBytes = osReserved,
            modelRequirements = modelReqs,
            plan = plan,
            devicePreviews = finalPreviews,
            allocatableLayerCapacity = allocatableLayers,
            status = status,
            headline = headline,
            explanation = explanation,
            bottleneckDeviceNames = finalBottlenecks.distinct()
        )
    }
}
