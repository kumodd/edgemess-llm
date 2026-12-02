package com.edgemesh.llm

import com.edgemesh.llm.cluster.CapabilityProfiler
import com.edgemesh.llm.cluster.ClusterBenchmarkAdvisor
import com.edgemesh.llm.cluster.DynamicDeviceRegistry
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.DiscoveredPeerNode
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.LayerRangeSpec
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.network.ModelTransferChannel
import com.edgemesh.llm.network.TensorHopClient
import com.edgemesh.llm.network.TensorWorkerServer
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.EphemeralTlsIdentity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.nio.file.Files

class DynamicClusterScalingTest {

    private fun buildCapability(
        id: String,
        role: DeviceRole = DeviceRole.WORKER,
        availRamGb: Double = 4.5,
        totalRamGb: Double = 8.0,
        gflops: Double = 24.0,
        host: String = "192.168.49.10",
        vulkan: Boolean = true,
        thermal: ThermalLevel = ThermalLevel.NOMINAL,
        wifiFreqMhz: Int = 5180,
        wifiLinkMbps: Int = 866
    ): DeviceCapability {
        val availBytes = (availRamGb * 1_073_741_824.0).toLong()
        val totalBytes = (totalRamGb * 1_073_741_824.0).toLong()
        val score = CapabilityProfiler.computeCapabilityScore(
            gflops = gflops,
            availableRamBytes = availBytes,
            supportsVulkan = vulkan,
            thermalLevel = thermal,
            thermalHeadroom = 0.2f,
            batteryPercent = 85,
            isCharging = false
        )
        return DeviceCapability(
            nodeId = id,
            deviceName = "Phone-$id",
            role = role,
            hostAddress = host,
            totalRamBytes = totalBytes,
            availableRamBytes = availBytes,
            freeStorageBytes = 32_000_000_000L,
            cpuCores = 8,
            abi = "arm64-v8a",
            supportsVulkan = vulkan,
            neonAccelerated = true,
            benchmarkGflops = gflops,
            batteryPercent = 85,
            isCharging = false,
            batteryTempCelsius = 33.5f,
            thermalStatus = thermal,
            thermalHeadroom = 0.2f,
            wifiFrequencyMhz = wifiFreqMhz,
            wifiLinkSpeedMbps = wifiLinkMbps,
            capabilityScore = score
        )
    }

    private fun buildNodeState(
        id: String,
        role: DeviceRole = DeviceRole.WORKER,
        availRamGb: Double = 4.5,
        gflops: Double = 24.0,
        rttMs: Double = 2.6,
        throughputMbps: Double = 420.0,
        measuredLayerMs: Double = 0.0,
        host: String = "192.168.49.${10 + (id.hashCode() and 0x7F)}",
        mode: NodeParticipationMode = NodeParticipationMode.ACTIVE
    ): ClusterNodeState {
        val cap = buildCapability(
            id = id,
            role = role,
            availRamGb = availRamGb,
            totalRamGb = availRamGb * 2.0,
            gflops = gflops,
            host = host
        )
        val tel = NodeTelemetrySnapshot(
            nodeId = id,
            timestampMs = System.currentTimeMillis(),
            availableRamBytes = cap.availableRamBytes,
            usedShardRamBytes = 0L,
            kvCacheBytes = 0L,
            kvCachedTokens = 0,
            kvMaxTokens = 4096,
            batteryPercent = 85,
            isCharging = false,
            batteryTempCelsius = 33.5f,
            thermalStatus = ThermalLevel.NOMINAL,
            thermalHeadroom = 0.2f,
            lastForwardLatencyMs = 0.0,
            rttLatencyMs = if (role == DeviceRole.PRIMARY) 0.0 else rttMs,
            tokensProcessed = 0L
        )
        return ClusterNodeState(
            nodeId = id,
            deviceName = cap.deviceName,
            role = role,
            hostAddress = host,
            controlPort = 49152,
            tensorPort = 49153,
            transferPort = 49154,
            connectionState = NodeConnectionState.READY,
            capability = cap,
            telemetry = tel,
            lastHeartbeatMs = tel.timestampMs,
            participationMode = mode,
            networkThroughputMbps = throughputMbps,
            measuredLayerExecMs = measuredLayerMs
        )
    }

    private fun buildSyntheticModel(
        name: String = "Gemma-4-31B-Q4_K_M",
        layers: Int = 60,
        sizeGb: Double = 18.0
    ): GgufModelMetadata {
        val totalBytes = (sizeGb * 1_000_000_000.0).toLong()
        val perLayer = (totalBytes - 4096L) / layers
        val ranges = (0 until layers).map { i ->
            LayerRangeSpec(i, 4096L + i * perLayer, 4096L + (i + 1) * perLayer, perLayer, 2)
        }
        return GgufModelMetadata(
            filePath = "/tmp/${name.lowercase()}.gguf",
            modelName = name,
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            fileSizeBytes = totalBytes,
            tensorDataOffset = 4096L,
            layerCount = layers,
            embeddingLength = 4096,
            contextLength = 8192,
            headCount = 32,
            headCountKv = 8,
            vocabSize = 262144,
            parameterEstimate = 30_700_000_000L,
            isDemoSynthetic = false,
            layerRanges = ranges
        )
    }

    @Test
    fun shardPlannerScalesContiguouslyAcross2_3_4_5_6_8_10_12_15_And20Phones() {
        val model = buildSyntheticModel(name = "Gemma-4-31B", layers = 60, sizeGb = 18.0)
        val clusterSizes = listOf(2, 3, 4, 5, 6, 8, 10, 12, 15, 20)

        for (count in clusterSizes) {
            val nodes = buildList {
                add(buildCapability("primary", role = DeviceRole.PRIMARY, availRamGb = 6.0, gflops = 30.0))
                for (w in 1 until count) {
                    add(
                        buildCapability(
                            id = "worker-$w",
                            role = DeviceRole.WORKER,
                            availRamGb = 3.5 + (w % 4) * 1.2,
                            gflops = 16.0 + (w % 5) * 6.0
                        )
                    )
                }
            }

            val plan = ShardPlanner.computePlan(
                nodes = nodes,
                model = model,
                requestedContextTokens = 4096,
                maxDevices = maxOf(15, count)
            )

            assertEquals("Expected $count active shard assignments", count, plan.assignments.size)
            assertEquals("Layer coverage must start at 0 for N=$count", 0, plan.assignments.first().startLayer)
            assertEquals("Layer coverage must end at 59 for N=$count", 59, plan.assignments.last().endLayer)
            assertEquals("Total assigned layers must equal 60 for N=$count", 60, plan.assignments.sumOf { it.layerCount })

            for (i in 1 until plan.assignments.size) {
                assertEquals(
                    "Contiguous boundary broken at index $i for N=$count",
                    plan.assignments[i - 1].endLayer + 1,
                    plan.assignments[i].startLayer
                )
            }
        }
    }

    @Test
    fun heterogeneousHardwareRespectsSafeRamCeilingsAndMeasuredExecutionTime() {
        val model = buildSyntheticModel(name = "Gemma-4-12B", layers = 48, sizeGb = 7.2)
        val primary = buildCapability("primary", role = DeviceRole.PRIMARY, availRamGb = 5.5, gflops = 28.0)
        val flagship = buildCapability("worker-flagship", availRamGb = 7.5, gflops = 46.0)
        val midRange = buildCapability("worker-mid", availRamGb = 4.2, gflops = 22.0)
        val tightRam = buildCapability("worker-tight-2gb", availRamGb = 1.6, totalRamGb = 4.0, gflops = 20.0)

        // Empirical forward timing: flagship is 3x faster per layer than mid-range
        val measuredTiming = mapOf(
            "primary" to 2.2,
            "worker-flagship" to 1.1,
            "worker-mid" to 3.3,
            "worker-tight-2gb" to 3.0
        )

        val plan = ShardPlanner.computePlan(
            nodes = listOf(primary, flagship, midRange, tightRam),
            model = model,
            requestedContextTokens = 2048,
            maxDevices = 15,
            measuredLayerExecMsByNode = measuredTiming
        )

        assertTrue(plan.feasible)
        assertEquals(4, plan.assignments.size)

        val flagshipAssign = plan.assignments.first { it.nodeId == "worker-flagship" }
        val midAssign = plan.assignments.first { it.nodeId == "worker-mid" }
        val tightAssign = plan.assignments.first { it.nodeId == "worker-tight-2gb" }

        // Faster measured execution phone gets substantially more layers than slower mid-range phone
        assertTrue(
            "Flagship (${flagshipAssign.layerCount}L) should receive more layers than mid-range (${midAssign.layerCount}L)",
            flagshipAssign.layerCount > midAssign.layerCount
        )

        // Tight 1.6 GB available-RAM phone must NOT exceed its safe RAM budget
        assertTrue(
            "Tight RAM device assigned ${ShardPlanner.formatGb(tightAssign.estimatedRamBytes)} exceeding safe 1.6 GB ceiling",
            tightAssign.estimatedRamBytes < tightRam.availableRamBytes
        )
    }

    @Test
    fun dynamicRegistryHandlesSimultaneousDiscoveryPreventsDuplicatesAndTracksReconnections() = runBlocking {
        val registry = DynamicDeviceRegistry()
        registry.registerOrUpdateNode(buildNodeState("primary", role = DeviceRole.PRIMARY, host = "192.168.49.1"))

        // Simulate 12 simultaneous incoming peer discoveries + concurrent worker registrations
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val jobs = (1..12).map { idx ->
                scope.async {
                    registry.upsertDiscoveredPeer(
                        DiscoveredPeerNode(
                            deviceId = "worker-$idx",
                            deviceName = "Phone-worker-$idx",
                            address = "192.168.49.${10 + idx}",
                            advertisedRamBytes = 4_000_000_000L,
                            advertisedGflops = 25.0
                        )
                    )
                    if (idx <= 8) {
                        val state = buildNodeState(
                            id = "worker-$idx",
                            host = "192.168.49.${10 + idx}",
                            mode = if (idx <= 5) NodeParticipationMode.ACTIVE else NodeParticipationMode.IDLE_STANDBY
                        )
                        // Register twice concurrently to verify duplicate registration prevention
                        registry.registerOrUpdateNode(state)
                        registry.registerOrUpdateNode(state)
                    }
                }
            }
            jobs.awaitAll()
        } finally {
            scope.cancel()
        }

        val snap = registry.snapshot.value
        // 1 Primary + 8 registered workers = 9 registered nodes; 4 remaining discovered-only peers = 13 total discovered
        assertEquals(9, snap.nodes.size)
        assertEquals(4, snap.discoveredPeers.size)
        assertEquals(13, snap.totalDiscoveredCount)
        assertEquals(9, snap.connectedCount)
        assertEquals(6, snap.activeInferenceCount) // Primary + 5 ACTIVE workers
        assertEquals(3, snap.idleCount) // 3 IDLE_STANDBY workers
        assertEquals(0, snap.disconnectedCount)

        // Verify network NSD sync filters out Primary's own beacon
        registry.syncFromNetworkDiscovery(
            rawPeers = listOf(
                WifiDirectClusterManager.DiscoveredPeer(
                    id = "EdgeMesh-EM123@192.168.49.1",
                    displayName = "EdgeMesh-EM123",
                    address = "192.168.49.1",
                    source = WifiDirectClusterManager.PeerSource.LOCAL_NSD,
                    statusLabel = "Own Beacon"
                )
            ),
            ownClusterId = "EM123"
        )
        assertFalse(registry.getDiscoveredPeers().any { it.deviceName == "EdgeMesh-EM123" })

        // Record measured throughput, disconnect worker-2, then reconnect worker-2 and verify metrics persist
        registry.recordMeasuredThroughput("worker-2", 512.0)
        registry.markDisconnected("worker-2")
        assertEquals(1, registry.snapshot.value.disconnectedCount)
        assertEquals(8, registry.snapshot.value.connectedCount)

        registry.registerOrUpdateNode(
            buildNodeState("worker-2", host = "192.168.49.12", throughputMbps = 0.0)
        )
        val reconnected = registry.getNode("worker-2")
        assertNotNull(reconnected)
        assertEquals(NodeConnectionState.READY, reconnected!!.connectionState)
        assertEquals(466.0, reconnected.networkThroughputMbps, 0.1) // 0.5 * 420.0 + 0.5 * 512.0 EMA
        assertEquals(0, registry.snapshot.value.disconnectedCount)
    }

    @Test
    fun configurableMaximumCapsActiveDevicesAt15ByDefaultAndSupportsExpansionAbove15() {
        val model = buildSyntheticModel(name = "Gemma-4-31B", layers = 60, sizeGb = 18.0)
        val eighteenNodes = buildList {
            add(buildCapability("primary", role = DeviceRole.PRIMARY, availRamGb = 6.0, gflops = 32.0))
            for (i in 1..17) {
                add(buildCapability("worker-$i", availRamGb = 4.5, gflops = 24.0 + (i % 5)))
            }
        }

        // Default initial maxDevices = 15 -> 15 active shards, 3 idle overflow devices
        val planDefault15 = ShardPlanner.computePlan(
            nodes = eighteenNodes,
            model = model,
            maxDevices = ClusterConfig.DEFAULT_MAX_DEVICES
        )
        assertEquals(15, planDefault15.assignments.size)
        assertEquals(3, planDefault15.idleOverflowNodeIds.size)
        assertEquals(60, planDefault15.assignments.sumOf { it.layerCount })

        // Raise configurable maxDevices to 18 -> all 18 phones participate actively!
        val planExpanded18 = ShardPlanner.computePlan(
            nodes = eighteenNodes,
            model = model,
            maxDevices = 18
        )
        assertEquals(18, planExpanded18.assignments.size)
        assertTrue(planExpanded18.idleOverflowNodeIds.isEmpty())
        assertEquals(60, planExpanded18.assignments.sumOf { it.layerCount })
    }

    @Test
    fun benchmarkAdvisorRecommendsOptimalClusterAndWarnsWhenExtraPhonesIncreaseLatency() {
        // Scenario 1: Compact 3.2 GB model across 10 connected phones where 2-3 fast phones already fit RAM cleanly,
        // and extra phones have high 22ms RTT -> advisor must NOT assume 10 phones are faster!
        val smallModel = buildSyntheticModel(name = "Llama-3.2-3B-Q4", layers = 28, sizeGb = 2.0)
        val nodes10 = buildList {
            add(buildNodeState("primary", role = DeviceRole.PRIMARY, availRamGb = 6.0, gflops = 36.0, rttMs = 0.0))
            add(buildNodeState("w1-fast", availRamGb = 6.0, gflops = 38.0, rttMs = 2.0))
            for (i in 2..9) {
                add(buildNodeState("w$i-slow-link", availRamGb = 3.5, gflops = 14.0, rttMs = 24.0))
            }
        }

        val recSmall = ClusterBenchmarkAdvisor.evaluateCluster(
            onlineNodes = nodes10,
            model = smallModel,
            config = ClusterConfig(minDevices = 2, recommendedTargetDevices = 5, maxDevices = 15, autoSelectOptimalDevices = true)
        )

        assertTrue(
            "Recommended size (${recSmall.recommendedClusterSize}) must be much smaller than 10 slow-RTT phones",
            recSmall.recommendedClusterSize <= 3
        )
        assertTrue("Advisor must detect latency increase from adding high-RTT phones", recSmall.addingDeviceIncreasesLatency)
        assertNotNull("Advisor must produce a user-facing latency warning", recSmall.latencyWarningMessage)
        assertTrue(recSmall.idleNodeIds.size >= 7)

        // Scenario 2: Large 18 GB model across 8 phones with ~3.4 GB free RAM each -> needs >= 6 phones to avoid flash paging!
        val largeModel = buildSyntheticModel(name = "Gemma-4-31B-Q4", layers = 60, sizeGb = 18.0)
        val nodes8 = buildList {
            add(buildNodeState("primary", role = DeviceRole.PRIMARY, availRamGb = 3.6, gflops = 30.0, rttMs = 0.0))
            for (i in 1..7) {
                add(buildNodeState("w$i", availRamGb = 3.6, gflops = 30.0, rttMs = 2.4))
            }
        }
        val recLarge = ClusterBenchmarkAdvisor.evaluateCluster(
            onlineNodes = nodes8,
            model = largeModel,
            config = ClusterConfig(minDevices = 2, recommendedTargetDevices = 5, maxDevices = 15)
        )
        assertTrue(
            "Large 18 GB model should recommend >= 6 phones to avoid paging (got ${recLarge.recommendedClusterSize})",
            recLarge.recommendedClusterSize >= 6
        )
    }

    @Test
    fun nNodeFailoverAndThermalLayerShiftPreserveContiguousCoverageAcross8Phones() {
        val model = buildSyntheticModel(name = "Gemma-4-26B-MoE", layers = 48, sizeGb = 12.0)
        val eightNodes = buildList {
            add(buildCapability("primary", role = DeviceRole.PRIMARY, availRamGb = 5.0, gflops = 28.0))
            for (i in 1..7) {
                add(buildCapability("worker-$i", availRamGb = 4.5, gflops = 25.0))
            }
        }

        val plan8 = ShardPlanner.computePlan(eightNodes, model, maxDevices = 15)
        assertEquals(8, plan8.assignments.size)

        // Thermal shift on middle worker-4 in an 8-phone ring
        val beforeHot = plan8.assignments.first { it.nodeId == "worker-4" }.layerCount
        val shifted = ShardPlanner.planThermalLayerShift(plan8.assignments, "worker-4", model, layersToOffload = 2)
        assertEquals(beforeHot - 2, shifted.first { it.nodeId == "worker-4" }.layerCount)
        assertEquals(48, shifted.sumOf { it.layerCount })
        for (i in 1 until shifted.size) {
            assertEquals(shifted[i - 1].endLayer + 1, shifted[i].startLayer)
        }

        // Simulate 2 phones disconnecting mid-session -> 8-to-6 failover redistribution
        val surviving6 = eightNodes.filterNot { it.nodeId == "worker-3" || it.nodeId == "worker-6" }
        val failoverPlan = ShardPlanner.computePlan(surviving6, model, isFailoverMode = true, maxDevices = 15)
        assertTrue(failoverPlan.feasible)
        assertEquals(6, failoverPlan.assignments.size)
        assertEquals(0, failoverPlan.assignments.first().startLayer)
        assertEquals(47, failoverPlan.assignments.last().endLayer)
    }

    @Test
    fun fiveNodeRealTls13ParallelShardTransferAndPipelineRingExecution() = runBlocking {
        if (!NativeInferenceBridge.isNativeLoaded) {
            // Host JVM without Android arm64 .so still exercises Kotlin wire framing & SHA-256 transfer!
        }
        val tmpDir = Files.createTempDirectory("edgemesh_5node_test").toFile()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

        val primaryTls = EphemeralTlsIdentity.generate("primary-5n")
        val workerCount = 4 // 1 Primary + 4 Workers = 5-Phone Cluster (> old 3-device limit!)
        val workerIdentities = (1..workerCount).map { idx ->
            EphemeralTlsIdentity.generate("worker-$idx").also { wTls ->
                primaryTls.pinPeerFingerprint(wTls.fingerprintSha256)
                wTls.pinPeerFingerprint(primaryTls.fingerprintSha256)
            }
        }

        val modelFile = File(tmpDir, "demo_5node.gguf")
        assertTrue(NativeInferenceBridge.createDemoQuantizedGguf(modelFile.absolutePath))
        val parsed = NativeInferenceBridge.parseGgufFile(modelFile.absolutePath, isDemoSynthetic = true).getOrThrow()

        val capabilities = buildList {
            add(buildCapability("primary-5n", role = DeviceRole.PRIMARY, availRamGb = 5.0, gflops = 26.0, host = "127.0.0.1"))
            for (i in 1..workerCount) {
                add(buildCapability("worker-$i", role = DeviceRole.WORKER, availRamGb = 4.5, gflops = 22.0 + i * 2, host = "127.0.0.1"))
            }
        }

        val plan = ShardPlanner.computePlan(capabilities, parsed, maxDevices = 15)
        assertEquals("Must partition across all 5 phones", 5, plan.assignments.size)

        val workerHandles = LongArray(workerCount) { -1L }
        val shardServers = mutableListOf<ModelTransferChannel.ShardReceiverServer>()
        val tensorServers = mutableListOf<TensorWorkerServer>()
        val hopClients = mutableListOf<TensorHopClient>()

        try {
            for (i in 0 until workerCount) {
                val wTls = workerIdentities[i]
                val shardServer = ModelTransferChannel.ShardReceiverServer(
                    tlsIdentity = wTls,
                    bindAddress = InetAddress.getByName("127.0.0.1"),
                    port = 0,
                    shardDirectory = File(tmpDir, "w_${i + 1}_shards"),
                    onProgress = {},
                    onShardVerified = { file, start, end, _ ->
                        workerHandles[i] = NativeInferenceBridge.loadShardMmap(
                            shardPath = file.absolutePath,
                            startLayer = start,
                            endLayer = end,
                            hiddenDim = parsed.embeddingLength,
                            maxContextTokens = 2048
                        )
                    }
                )
                shardServer.start(scope)
                shardServers += shardServer

                val tensorServer = TensorWorkerServer(
                    tlsIdentity = wTls,
                    bindAddress = InetAddress.getByName("127.0.0.1"),
                    port = 0,
                    onForwardRequest = { pkt ->
                        NativeInferenceBridge.forwardLayers(
                            handle = workerHandles[i],
                            inputActivation = pkt.payload,
                            seqPos = pkt.seqPos,
                            chunkLen = pkt.chunkLen,
                            useInt8 = pkt.precision == ActivationPrecision.INT8
                        )
                    }
                )
                tensorServer.start(scope)
                tensorServers += tensorServer
            }

            // Stream all 4 Worker shards concurrently over TLS 1.3 Port C
            val workerAssignments = plan.assignments.filter { it.role == DeviceRole.WORKER }
            assertEquals(4, workerAssignments.size)

            val txResults = workerAssignments.mapIndexed { idx, assign ->
                scope.async {
                    val sha = ModelTransferChannel.computeRangeSha256(modelFile, assign.fileStartOffset, assign.transferBytes)
                    ModelTransferChannel.streamShardToWorker(
                        tlsIdentity = primaryTls,
                        sourceGgufFile = modelFile,
                        assignment = assign.copy(expectedSha256 = sha),
                        workerHost = "127.0.0.1",
                        workerTransferPort = shardServers[idx].boundPort,
                        workerCertFingerprint = workerIdentities[idx].fingerprintSha256,
                        onProgress = {}
                    )
                }
            }.awaitAll()

            txResults.forEachIndexed { idx, tx ->
                assertTrue("Worker ${idx + 1} TLS 1.3 shard transfer failed: ${tx.errorMessage}", tx.success)
                assertTrue("Measured throughput should be > 0 Mbps", tx.throughputMbps > 0.0)
                assertTrue("Worker ${idx + 1} mmap handle must be valid", workerHandles[idx] > 0L)
            }

            // Execute ordered 4-worker TLS 1.3 Port B pipeline ring forward pass
            for (i in 0 until workerCount) {
                hopClients += TensorHopClient(
                    tlsIdentity = primaryTls,
                    host = "127.0.0.1",
                    port = tensorServers[i].boundPort,
                    peerCertFingerprint = workerIdentities[i].fingerprintSha256
                )
            }

            var activation = NativeInferenceBridge.encodeFloatActivation(
                FloatArray(parsed.embeddingLength) { k -> ((k % 31) - 15) * 0.03f },
                useInt8 = false
            )
            for ((hopIdx, client) in hopClients.withIndex()) {
                val res = client.forwardHop(
                    requestId = hopIdx + 1,
                    seqPos = 0,
                    chunkLen = 1,
                    hiddenDim = parsed.embeddingLength,
                    precision = ActivationPrecision.FP16,
                    isPrefillChunk = false,
                    activationBytes = activation
                )
                assertEquals(parsed.embeddingLength * 2, res.outputActivation.size)
                activation = res.outputActivation
            }
        } finally {
            hopClients.forEach { it.close() }
            tensorServers.forEach { it.stop() }
            shardServers.forEach { it.stop() }
            workerHandles.forEach { if (it > 0L) NativeInferenceBridge.unloadShard(it) }
            scope.cancel()
            tmpDir.deleteRecursively()
        }
    }
}
