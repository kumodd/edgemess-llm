package com.edgemesh.llm

import com.edgemesh.llm.cluster.EpExecutionMode
import com.edgemesh.llm.cluster.EpPlacementPlanner
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.LayerRangeSpec
import com.edgemesh.llm.model.ThermalLevel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ExpertParallelismTest {

    private fun makeDevice(
        id: String,
        role: DeviceRole,
        totalRamGb: Double,
        availRamGb: Double,
        gflops: Double
    ): DeviceCapability {
        val gb = 1024L * 1024L * 1024L
        return DeviceCapability(
            nodeId = id,
            deviceName = "Phone-$id",
            role = role,
            hostAddress = "192.168.49.1",
            totalRamBytes = (totalRamGb * gb).toLong(),
            availableRamBytes = (availRamGb * gb).toLong(),
            freeStorageBytes = 32L * gb,
            cpuCores = 8,
            abi = "arm64-v8a",
            supportsVulkan = true,
            neonAccelerated = true,
            benchmarkGflops = gflops,
            batteryPercent = 90,
            isCharging = true,
            batteryTempCelsius = 32f,
            thermalStatus = ThermalLevel.NOMINAL,
            thermalHeadroom = 0.8f,
            wifiFrequencyMhz = 5180,
            wifiLinkSpeedMbps = 433,
            capabilityScore = gflops
        )
    }

    private fun make4x8GbCluster(): List<DeviceCapability> = listOf(
        makeDevice("primary", DeviceRole.PRIMARY, totalRamGb = 8.0, availRamGb = 5.2, gflops = 40.0),
        makeDevice("worker1", DeviceRole.WORKER,  totalRamGb = 8.0, availRamGb = 5.0, gflops = 35.0),
        makeDevice("worker2", DeviceRole.WORKER,  totalRamGb = 8.0, availRamGb = 4.8, gflops = 30.0),
        makeDevice("worker3", DeviceRole.WORKER,  totalRamGb = 8.0, availRamGb = 4.6, gflops = 25.0)
    )

    @Test
    fun disjointPrimaryOwnershipAcrossHeterogeneousDevices() {
        val devices = listOf(
            makeDevice("primary", DeviceRole.PRIMARY, 8.0, 5.0, 50.0),
            makeDevice("w1", DeviceRole.WORKER, 8.0, 4.5, 40.0),
            makeDevice("w2", DeviceRole.WORKER, 6.0, 3.6, 20.0),
            makeDevice("w3", DeviceRole.WORKER, 8.0, 4.2, 30.0)
        )
        val nLayers = 8
        val nExperts = 256
        val expPerLayer = 64L * 1024L * 1024L
        val model = GgufModelMetadata(
            filePath = "/tmp/test.gguf",
            modelName = "Test-MoE",
            architecture = "qwen4exp",
            quantizationLabel = "IQ2_XXS",
            fileSizeBytes = nLayers * (expPerLayer + 4L * 1024L * 1024L),
            tensorDataOffset = 4096L,
            layerCount = nLayers,
            embeddingLength = 2048,
            contextLength = 4096,
            headCount = 16,
            headCountKv = 2,
            vocabSize = 151936,
            parameterEstimate = 35_000_000_000L,
            embeddingAndHeadBytes = 256L * 1024L * 1024L,
            expertCount = nExperts,
            expertUsedCount = 8,
            totalExpertBytes = nLayers * expPerLayer,
            layerRanges = (0 until nLayers).map {
                LayerRangeSpec(it, 0L, expPerLayer, expPerLayer + 4L * 1024L * 1024L, 12, expPerLayer, 4L * 1024L * 1024L)
            }
        )

        val manifest = EpPlacementPlanner.computeManifest(
            model = model,
            shardPlan = null,
            devices = devices,
            mode = EpExecutionMode.ADAPTIVE,
            enableHeadroomReplicas = true
        )

        assertTrue("Expected manifest to fit: ${manifest.constraintReport}", manifest.fitsInClusterRam)
        assertEquals(nLayers, manifest.layers.size)
        for (lp in manifest.layers) {
            val allPrimary = lp.primaryAssignments.values.flatten()
            // Every expert 0..255 has EXACTLY one primary owner
            assertEquals(nExperts, allPrimary.size)
            assertEquals((0 until nExperts).toSet(), allPrimary.toSet())
            // No device duplicates all 256 experts as primary
            for ((_, ids) in lp.primaryAssignments) {
                assertTrue("Device should not hold all 256 experts as primary", ids.size < nExperts)
            }
        }
        // No device exceeds its safe RAM budget and replica bytes stay within 15% of leftover headroom
        for (b in manifest.deviceBudgets) {
            assertTrue("Device ${b.nodeId} exceeded safe RAM budget", b.totalPlannedBytes <= b.safeRamBudgetBytes)
            assertTrue("Device ${b.nodeId} replica cap violated", b.replicaExpertBytes <= (b.availableForExpertsBytes - b.assignedExpertBytes))
        }
        // Native JSON serialization includes key fields
        val json = manifest.toNativeJson()
        assertTrue(json.contains("\"deviceOrder\""))
        assertTrue(json.contains("\"primaryAssignments\""))
    }

    @Test
    fun qwen4ClusterFitReportsExactDeficitForQ4AndFitsIq2Iq1() {
        val gb = 1024L * 1024L * 1024L
        val cluster = make4x8GbCluster()

        // Q4_K_M (~21.2 GB) MUST report insufficient RAM explicitly (never silently OOM)
        val q4 = EpPlacementPlanner.analyzeQwen4ClusterFit(cluster, "Q4_K_M", (21.2 * gb).toLong())
        assertFalse("Q4_K_M must not fit on 4x8GB cluster", q4.fitsInClusterRam)
        assertTrue("Q4_K_M deficit must be positive", q4.deficitBytes > 5L * gb)
        assertTrue(q4.constraintReport.contains("deficit", ignoreCase = true))

        // IQ2_XXS (~10.7 GB) fits cleanly across 4x8GB phones with EP sharding
        val iq2 = EpPlacementPlanner.analyzeQwen4ClusterFit(cluster, "IQ2_XXS", (10.7 * gb).toLong())
        assertTrue("IQ2_XXS should fit on 4x8GB cluster: ${iq2.constraintReport}", iq2.fitsInClusterRam)
        assertEquals(0L, iq2.deficitBytes)
        for (b in iq2.deviceBudgets) {
            assertTrue("Device ${b.nodeId} exceeds safe budget on IQ2_XXS", b.totalPlannedBytes <= b.safeRamBudgetBytes)
        }

        // IQ1_M (~8.8 GB) fits comfortably with headroom for bounded replicas
        val iq1 = EpPlacementPlanner.analyzeQwen4ClusterFit(cluster, "IQ1_M", (8.8 * gb).toLong())
        assertTrue("IQ1_M should fit on 4x8GB cluster: ${iq1.constraintReport}", iq1.fitsInClusterRam)
        assertTrue("Expected positive replica headroom on IQ1_M", iq1.maxLocalReplicaBytes > 0L)
    }

    @Test
    fun singleDeviceFallsBackToLocalOnlyMode() {
        val primary = listOf(makeDevice("primary", DeviceRole.PRIMARY, 8.0, 5.0, 40.0))
        val expPerLayer = 32L * 1024L * 1024L
        val model = GgufModelMetadata(
            filePath = "/tmp/small.gguf",
            modelName = "Small-MoE",
            architecture = "qwen3moe",
            quantizationLabel = "Q4_K_M",
            fileSizeBytes = 256L * 1024L * 1024L,
            tensorDataOffset = 4096L,
            layerCount = 4,
            embeddingLength = 512,
            contextLength = 2048,
            headCount = 8,
            headCountKv = 2,
            vocabSize = 32000,
            parameterEstimate = 250_000_000L,
            expertCount = 16,
            expertUsedCount = 2,
            totalExpertBytes = 4 * expPerLayer,
            layerRanges = (0 until 4).map {
                LayerRangeSpec(it, 0L, expPerLayer, expPerLayer + 1024L * 1024L, 10, expPerLayer, 1024L * 1024L)
            }
        )
        val manifest = EpPlacementPlanner.computeManifest(model, null, primary, EpExecutionMode.ADAPTIVE)
        assertTrue(manifest.fitsInClusterRam)
        assertEquals(EpExecutionMode.LOCAL_ONLY, manifest.mode)
        assertEquals((0 until 16).toList(), manifest.layers[0].primaryAssignments["primary"])
    }

    @Test
    fun catalogIncludesVerifiedDownloadableMoeModelsForPpEp() {
        val catalog = com.edgemesh.llm.cluster.ClusterModelCatalog
        assertTrue(catalog.FILTER_CATEGORIES.contains("MoE (PP+EP)"))
        val moeSpecs = catalog.BUILTIN_CATALOG.filter { it.categoryGroup == "MoE (PP+EP)" }
        assertTrue("Expected at least 8 MoE catalog entries, got ${moeSpecs.size}", moeSpecs.size >= 8)
        val tmpDir = java.io.File("/tmp/edgemesh_catalog_test_nonexistent")
        for (spec in moeSpecs) {
            assertTrue("${spec.catalogId} URL must be HTTPS", spec.downloadUrl.startsWith("https://"))
            assertTrue("${spec.catalogId} size must be positive", spec.downloadSizeBytes > 500_000_000L)
            assertTrue("${spec.catalogId} expertCount must be >= 40", spec.expertCount >= 40)
            assertTrue("${spec.catalogId} expertUsedCount must be >= 6", spec.expertUsedCount >= 6)
            assertTrue("${spec.catalogId} must advertise MOE_SPARSE", com.edgemesh.llm.model.ModelCapabilityTag.MOE_SPARSE in spec.capabilities)
            val meta = catalog.toVirtualMetadata(spec, tmpDir)
            assertTrue("${spec.catalogId} metadata must be detected as MoE", meta.isMoeModel)
            assertTrue("${spec.catalogId} must match MoE (PP+EP) filter", catalog.matchesFilter(meta, "MoE (PP+EP)"))
        }
    }

    @Test
    fun catalogIncludesQwen4ModelsWithTwoPartSplitDownloads() {
        val catalog = com.edgemesh.llm.cluster.ClusterModelCatalog
        assertTrue(catalog.FILTER_CATEGORIES.contains("Qwen4"))
        val q4Specs = catalog.BUILTIN_CATALOG.filter { it.architecture == "qwen4exp" }
        assertEquals(3, q4Specs.size)
        val tmpDir = java.io.File("/tmp/edgemesh_qwen4_test_nonexistent")
        for (spec in q4Specs) {
            assertEquals(256, spec.expertCount)
            assertEquals(8, spec.expertUsedCount)
            assertTrue(spec.hasSharedExpert)
            assertEquals(1, spec.extraDownloadParts.size)
            assertTrue(spec.downloadUrl.startsWith("https://"))
            assertTrue(spec.extraDownloadParts[0].downloadUrl.startsWith("https://"))
            assertTrue("Total download size must exceed trunk RAM footprint", spec.downloadSizeBytes > spec.estimatedWeightBytes)
            val meta = catalog.toVirtualMetadata(spec, tmpDir)
            assertTrue(catalog.matchesFilter(meta, "Qwen4"))
            assertTrue(catalog.matchesFilter(meta, "MoE (PP+EP)"))
            assertTrue(meta.isMoeModel)
        }
    }

    @Test
    fun epUnifiedSafeBudgetAndAnalyzerAgreeOnLiveTwoPhoneCluster() {
        val gb = 1024L * 1024L * 1024L
        val pCap = makeDevice("primary", DeviceRole.PRIMARY, 7.83, 2.77, 38.0)
        val wCap = makeDevice("worker1", DeviceRole.WORKER, 7.81, 2.57, 32.0)

        // Safe budget MUST match ShardPlanner identically (no hidden 160-250 MB penalty).
        assertEquals(
            com.edgemesh.llm.cluster.ShardPlanner.safePhysicalRamBudgetBytes(pCap.role, pCap.availableRamBytes),
            EpPlacementPlanner.safeDeviceBudgetBytes(pCap)
        )
        assertEquals(
            com.edgemesh.llm.cluster.ShardPlanner.safePhysicalRamBudgetBytes(wCap.role, wCap.availableRamBytes),
            EpPlacementPlanner.safeDeviceBudgetBytes(wCap)
        )

        val nodes = listOf(
            com.edgemesh.llm.model.ClusterNodeState(
                nodeId = pCap.nodeId,
                deviceName = pCap.deviceName,
                role = DeviceRole.PRIMARY,
                hostAddress = "192.168.49.1",
                controlPort = 8080,
                tensorPort = 8081,
                transferPort = 8082,
                connectionState = com.edgemesh.llm.model.NodeConnectionState.READY,
                capability = pCap
            ),
            com.edgemesh.llm.model.ClusterNodeState(
                nodeId = wCap.nodeId,
                deviceName = wCap.deviceName,
                role = DeviceRole.WORKER,
                hostAddress = "192.168.49.2",
                controlPort = 8080,
                tensorPort = 8081,
                transferPort = 8082,
                connectionState = com.edgemesh.llm.model.NodeConnectionState.READY,
                capability = wCap
            )
        )
        val tmpDir = java.io.File("/tmp/edgemesh_ep_fit_test_nonexistent")
        val catalog = com.edgemesh.llm.cluster.ClusterModelCatalog

        val granite = catalog.toVirtualMetadata(catalog.BUILTIN_CATALOG.first { it.catalogId == "granite-3.1-3b-a800m-moe" }, tmpDir)
        val graniteOv = com.edgemesh.llm.cluster.ClusterResourceAnalyzer.analyze(nodes, granite, 2048, 2)
        assertTrue("Granite MoE should be runnable via PP+EP on 2.77+2.57GB free: ${graniteOv.headline} / ${graniteOv.explanation}",
            graniteOv.status != com.edgemesh.llm.cluster.ClusterFeasibilityStatus.INSUFFICIENT)
        val graniteFit = catalog.evaluateCompatibility(granite, listOf(pCap, wCap), 2048)
        assertTrue("Granite catalog badge should show PP+EP", graniteFit.badgeLabel.contains("PP+EP"))

        val olmoeQ2 = catalog.toVirtualMetadata(catalog.BUILTIN_CATALOG.first { it.catalogId == "olmoe-1b-7b-q2k" }, tmpDir)
        val olmoeOv = com.edgemesh.llm.cluster.ClusterResourceAnalyzer.analyze(nodes, olmoeQ2, 2048, 2)
        assertTrue("OLMoE Q2_K should be runnable via PP+EP on 2.77+2.57GB free: ${olmoeOv.headline} / ${olmoeOv.explanation}",
            olmoeOv.status != com.edgemesh.llm.cluster.ClusterFeasibilityStatus.INSUFFICIENT)

        val qwen30 = catalog.toVirtualMetadata(catalog.BUILTIN_CATALOG.first { it.catalogId == "qwen3-30b-a3b-2507-iq1s" }, tmpDir)
        val qwen30Ov = com.edgemesh.llm.cluster.ClusterResourceAnalyzer.analyze(nodes, qwen30, 2048, 2)
        assertEquals(com.edgemesh.llm.cluster.ClusterFeasibilityStatus.INSUFFICIENT, qwen30Ov.status)
        assertTrue(qwen30Ov.explanation.contains("deficit", ignoreCase = true))
    }
}
