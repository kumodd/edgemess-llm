package com.edgemesh.llm

import com.edgemesh.llm.cluster.ClusterFeasibilityStatus
import com.edgemesh.llm.cluster.ClusterResourceAnalyzer
import com.edgemesh.llm.cluster.DeviceFitStatus
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.ThermalLevel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ClusterResourceAnalyzerTest {

    @Test
    fun `cumulative ram tracks live telemetry and dynamic join leave changes`() {
        val primary = makeNode(
            id = "p1",
            name = "Primary-8GB",
            role = DeviceRole.PRIMARY,
            totalRam = 8_000_000_000L,
            staleAvailRam = 4_000_000_000L,
            liveTelemetryAvailRam = 3_200_000_000L
        )
        val worker = makeNode(
            id = "w1",
            name = "Worker-6GB",
            role = DeviceRole.WORKER,
            totalRam = 6_000_000_000L,
            staleAvailRam = 2_800_000_000L,
            liveTelemetryAvailRam = 2_100_000_000L
        )
        val offlineWorker = makeNode(
            id = "w-off",
            name = "Offline-Phone",
            role = DeviceRole.WORKER,
            totalRam = 8_000_000_000L,
            staleAvailRam = 5_000_000_000L,
            connectionState = NodeConnectionState.DISCONNECTED
        )

        val model = makeModel(sizeBytes = 2_400_000_000L, layers = 32, embedBytes = 320_000_000L)

        // With 2 online + 1 offline phone: cumulative sums only online phones using live telemetry
        val twoPhoneOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(primary, worker, offlineWorker),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15
        )
        assertEquals(2, twoPhoneOverview.onlineDeviceCount)
        assertEquals(14_000_000_000L, twoPhoneOverview.cumulativeTotalRamBytes)
        assertEquals(5_300_000_000L, twoPhoneOverview.cumulativeAvailableRamBytes)
        assertEquals(8_700_000_000L, twoPhoneOverview.cumulativeUsedRamBytes)
        assertEquals(
            ShardPlanner.safePhysicalRamBudgetBytes(DeviceRole.PRIMARY, 3_200_000_000L) +
                ShardPlanner.safePhysicalRamBudgetBytes(DeviceRole.WORKER, 2_100_000_000L),
            twoPhoneOverview.activeSafeBudgetBytes
        )

        // When worker leaves (only Primary remains), cumulative RAM drops accordingly
        val singlePhoneOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(primary),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15
        )
        assertEquals(1, singlePhoneOverview.onlineDeviceCount)
        assertEquals(8_000_000_000L, singlePhoneOverview.cumulativeTotalRamBytes)
        assertEquals(3_200_000_000L, singlePhoneOverview.cumulativeAvailableRamBytes)
    }

    @Test
    fun `rejects cluster as insufficient when primary violates per-device limit despite large total free ram`() {
        // Total free RAM = 0.8 GB + 7.5 GB = 8.3 GB >> 3.0 GB model,
        // YET Primary has only 0.8 GB free (0.15 GB safe cap < 560 MB embed+overhead) -> MUST be INSUFFICIENT!
        val starvedPrimary = makeNode(
            id = "p-low",
            name = "Starved-Primary",
            role = DeviceRole.PRIMARY,
            totalRam = 6_000_000_000L,
            staleAvailRam = 800_000_000L
        )
        val hugeWorker = makeNode(
            id = "w-huge",
            name = "Flagship-Worker",
            role = DeviceRole.WORKER,
            totalRam = 12_000_000_000L,
            staleAvailRam = 7_500_000_000L
        )
        val model3b = makeModel(sizeBytes = 3_000_000_000L, layers = 36, embedBytes = 360_000_000L)

        val overview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(starvedPrimary, hugeWorker),
            model = model3b,
            requestedContextTokens = 2048,
            maxDevices = 15
        )

        assertTrue(overview.cumulativeAvailableRamBytes > model3b.fileSizeBytes * 2L)
        assertEquals(ClusterFeasibilityStatus.INSUFFICIENT, overview.status)
        assertTrue("Primary must be flagged as bottleneck", "Starved-Primary" in overview.bottleneckDeviceNames)
        val pPreview = overview.devicePreviews.first { it.nodeId == "p-low" }
        assertEquals(DeviceFitStatus.OVER_LIMIT, pPreview.fitStatus)
    }

    @Test
    fun `distinguishes sufficient limited and insufficient statuses and updates when third phone joins`() {
        val model12b = makeModel(
            sizeBytes = 6_600_000_000L,
            layers = 48,
            embedBytes = 650_000_000L,
            headCount = 16,
            headCountKv = 8,
            headDim = 256,
            slidingWindow = 1024
        )
        val primary8gb = makeNode("p", "CPH2401", DeviceRole.PRIMARY, 8_000_000_000L, 3_800_000_000L)
        val worker6gb = makeNode("w1", "SM-M356B", DeviceRole.WORKER, 6_000_000_000L, 2_300_000_000L)

        // 2 phones (3.8 GB + 2.3 GB free) cannot fit 6.6 GB 12B model -> INSUFFICIENT
        val twoPhones12b = ClusterResourceAnalyzer.analyze(
            nodes = listOf(primary8gb, worker6gb),
            model = model12b,
            requestedContextTokens = 2048,
            maxDevices = 15
        )
        assertEquals(ClusterFeasibilityStatus.INSUFFICIENT, twoPhones12b.status)

        // Join 3rd phone (SM-P613 with 4.8 GB free) -> combined capacity now fits all 48 layers -> NOT INSUFFICIENT
        val worker3 = makeNode("w2", "SM-P613", DeviceRole.WORKER, 8_000_000_000L, 4_800_000_000L)
        val threePhones12b = ClusterResourceAnalyzer.analyze(
            nodes = listOf(primary8gb, worker6gb, worker3),
            model = model12b,
            requestedContextTokens = 2048,
            maxDevices = 15
        )
        assertFalse(threePhones12b.status == ClusterFeasibilityStatus.INSUFFICIENT)
        assertEquals(48, threePhones12b.devicePreviews.filter { it.isActive }.sumOf { it.assignedLayerCount })

        // Verify LIMITED status when a cluster fits only with reduced context or tight (>82%) headroom
        val tightPrimary = makeNode("pt", "Tight-Primary", DeviceRole.PRIMARY, 6_000_000_000L, 2_200_000_000L)
        val tightWorker = makeNode("wt", "Tight-Worker", DeviceRole.WORKER, 6_000_000_000L, 2_000_000_000L)
        val tightModel = makeModel(sizeBytes = 2_000_000_000L, layers = 32, embedBytes = 250_000_000L, headCountKv = 8, headDim = 128)
        val limitedOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(tightPrimary, tightWorker),
            model = tightModel,
            requestedContextTokens = 4096,
            maxDevices = 15
        )
        assertEquals(ClusterFeasibilityStatus.LIMITED, limitedOverview.status)

        // Verify SUFFICIENT status on roomy 2-phone cluster with small 2.4B model
        val model2b = makeModel(sizeBytes = 1_600_000_000L, layers = 26, embedBytes = 240_000_000L)
        val roomyOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(primary8gb, worker3),
            model = model2b,
            requestedContextTokens = 2048,
            maxDevices = 15
        )
        assertEquals(ClusterFeasibilityStatus.SUFFICIENT, roomyOverview.status)
        val reqs = roomyOverview.modelRequirements
        assertNotNull(reqs)
        reqs!!
        assertEquals(reqs.totalRequiredBytes, reqs.weightsBytes + reqs.kvCacheBytes + reqs.inferenceOverheadBytes)
        assertTrue(reqs.kvCacheBytes > 0L)
        assertTrue(reqs.inferenceOverheadBytes > 0L)
        assertEquals(26, roomyOverview.devicePreviews.filter { it.isActive }.sumOf { it.assignedLayerCount })
    }

    @Test
    fun `modelCurrentlyLoaded adds back reclaimable shard ram to prevent false insufficient warnings`() {
        val model = makeModel(sizeBytes = 3_000_000_000L, layers = 32, embedBytes = 320_000_000L)
        val loadedPrimary = makeNode(
            id = "p-loaded",
            name = "Primary-Loaded",
            role = DeviceRole.PRIMARY,
            totalRam = 8_000_000_000L,
            staleAvailRam = 1_600_000_000L,
            liveTelemetryAvailRam = 1_600_000_000L
        ).let { n ->
            val assign = com.edgemesh.llm.model.ShardAssignment(
                nodeId = n.nodeId,
                nodeName = n.deviceName,
                role = n.role,
                startLayer = 0,
                endLayer = 15,
                totalModelLayers = 32,
                fileStartOffset = 0L,
                fileEndOffset = 0L,
                transferBytes = 0L,
                estimatedRamBytes = 1_800_000_000L
            )
            n.copy(
                shardAssignment = assign,
                telemetry = n.telemetry?.copy(usedShardRamBytes = 2_000_000_000L)
            )
        }
        val loadedWorker = makeNode(
            id = "w-loaded",
            name = "Worker-Loaded",
            role = DeviceRole.WORKER,
            totalRam = 8_000_000_000L,
            staleAvailRam = 1_700_000_000L,
            liveTelemetryAvailRam = 1_700_000_000L
        ).let { n ->
            val assign = com.edgemesh.llm.model.ShardAssignment(
                nodeId = n.nodeId,
                nodeName = n.deviceName,
                role = n.role,
                startLayer = 16,
                endLayer = 31,
                totalModelLayers = 32,
                fileStartOffset = 0L,
                fileEndOffset = 0L,
                transferBytes = 0L,
                estimatedRamBytes = 1_800_000_000L
            )
            n.copy(
                shardAssignment = assign,
                telemetry = n.telemetry?.copy(usedShardRamBytes = 1_900_000_000L)
            )
        }

        // Without reclaimable offset, both phones look starved (~1.6 GB free each)
        val rawOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(loadedPrimary, loadedWorker),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15,
            modelCurrentlyLoaded = false
        )
        assertEquals(ClusterFeasibilityStatus.INSUFFICIENT, rawOverview.status)

        // With modelCurrentlyLoaded = true, reclaimable RAM is credited back -> NOT INSUFFICIENT
        val reclaimedOverview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(loadedPrimary, loadedWorker),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15,
            modelCurrentlyLoaded = true
        )
        assertFalse(
            "Expected runnable cluster after crediting loaded model RSS, got ${reclaimedOverview.status}",
            reclaimedOverview.status == ClusterFeasibilityStatus.INSUFFICIENT
        )
    }

    @Test
    fun midDistributionRisingRssWithoutShardAssignmentKeepsClusterSufficient() {
        val model = makeModel(sizeBytes = 3_600_000_000L, layers = 32, embedBytes = 250_000_000L)
        // Simulate mid-distribution state: shardAssignment is still null while native RSS has grown
        // and MemAvailable has dropped proportionally on both phones.
        val distPrimary = makeNode(
            id = "p-dist",
            name = "Primary-Dist",
            role = DeviceRole.PRIMARY,
            totalRam = 8_000_000_000L,
            staleAvailRam = 1_600_000_000L,
            liveTelemetryAvailRam = 1_600_000_000L
        ).let { n ->
            n.copy(
                shardAssignment = null,
                telemetry = n.telemetry?.copy(usedShardRamBytes = 2_000_000_000L)
            )
        }
        val distWorker = makeNode(
            id = "w-dist",
            name = "Worker-Dist",
            role = DeviceRole.WORKER,
            totalRam = 8_000_000_000L,
            staleAvailRam = 1_700_000_000L,
            liveTelemetryAvailRam = 1_700_000_000L
        ).let { n ->
            n.copy(
                shardAssignment = null,
                telemetry = n.telemetry?.copy(usedShardRamBytes = 1_900_000_000L)
            )
        }

        val overview = ClusterResourceAnalyzer.analyze(
            nodes = listOf(distPrimary, distWorker),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15,
            modelCurrentlyLoaded = true
        )
        assertFalse(
            "Expected mid-distribution cluster to stay runnable without shardAssignment, got ${overview.status}",
            overview.status == ClusterFeasibilityStatus.INSUFFICIENT
        )
    }

    @Test
    fun cpuHeadOverrideRegexMatchesOutputAndOutputNormWeights() {
        val regex = Regex("^(output|output_norm|lm_head)(\\..*)?$")
        assertTrue(regex.matches("output.weight"))
        assertTrue(regex.matches("output.bias"))
        assertTrue(regex.matches("output_norm.weight"))
        assertTrue(regex.matches("lm_head.weight"))
        assertFalse(regex.matches("blk.0.attn_output.weight"))
        assertFalse(regex.matches("blk.0.ffn_gate_exps.weight"))
    }

    private fun makeNode(
        id: String,
        name: String,
        role: DeviceRole,
        totalRam: Long,
        staleAvailRam: Long,
        liveTelemetryAvailRam: Long? = null,
        connectionState: NodeConnectionState = NodeConnectionState.AUTHENTICATED,
        participationMode: NodeParticipationMode = NodeParticipationMode.ACTIVE
    ): ClusterNodeState {
        val cap = DeviceCapability(
            nodeId = id,
            deviceName = name,
            role = role,
            hostAddress = "192.168.49.10",
            totalRamBytes = totalRam,
            availableRamBytes = staleAvailRam,
            freeStorageBytes = 32_000_000_000L,
            cpuCores = 8,
            abi = "arm64-v8a",
            supportsVulkan = true,
            neonAccelerated = true,
            benchmarkGflops = 40.0,
            batteryPercent = 85,
            isCharging = false,
            batteryTempCelsius = 33.0f,
            thermalStatus = ThermalLevel.NOMINAL,
            thermalHeadroom = 0.9f,
            wifiFrequencyMhz = 5180,
            wifiLinkSpeedMbps = 866,
            capabilityScore = 80.0
        )
        val tel = liveTelemetryAvailRam?.let { avail ->
            NodeTelemetrySnapshot(
                nodeId = id,
                timestampMs = 1_000L,
                availableRamBytes = avail,
                usedShardRamBytes = 0L,
                kvCacheBytes = 0L,
                kvCachedTokens = 0,
                kvMaxTokens = 2048,
                batteryPercent = 85,
                isCharging = false,
                batteryTempCelsius = 33.0f,
                thermalStatus = ThermalLevel.NOMINAL,
                thermalHeadroom = 0.9f,
                lastForwardLatencyMs = 0.0,
                rttLatencyMs = 2.0,
                tokensProcessed = 0L
            )
        }
        return ClusterNodeState(
            nodeId = id,
            deviceName = name,
            role = role,
            hostAddress = "192.168.49.10",
            controlPort = 49152,
            tensorPort = 49153,
            transferPort = 49154,
            connectionState = connectionState,
            capability = cap,
            telemetry = tel,
            participationMode = participationMode
        )
    }

    private fun makeModel(
        sizeBytes: Long,
        layers: Int,
        embedBytes: Long,
        headCount: Int = 16,
        headCountKv: Int = 4,
        headDim: Int = 128,
        slidingWindow: Int = 0
    ) = GgufModelMetadata(
        filePath = "/tmp/test-$layers.gguf",
        modelName = "TestModel-${layers}L",
        architecture = "gemma4",
        quantizationLabel = "Q4_K_M",
        fileSizeBytes = sizeBytes,
        tensorDataOffset = 4096L,
        layerCount = layers,
        embeddingLength = 2560,
        contextLength = 8192,
        headCount = headCount,
        headCountKv = headCountKv,
        headDim = headDim,
        slidingWindowSize = slidingWindow,
        vocabSize = 256000,
        parameterEstimate = sizeBytes * 2L,
        embeddingAndHeadBytes = embedBytes,
        isDemoSynthetic = false
    )
}
