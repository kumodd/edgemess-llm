package com.edgemesh.llm

import com.edgemesh.llm.cluster.CapabilityProfiler
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.LayerRangeSpec
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.network.ModelTransferChannel
import com.edgemesh.llm.network.TensorHopClient
import com.edgemesh.llm.network.TensorWorkerServer
import com.edgemesh.llm.security.EphemeralTlsIdentity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.nio.file.Files
import kotlin.math.abs

class ShardPlannerAndPartitionTest {

    private fun fakeNode(
        id: String,
        role: DeviceRole,
        ramGb: Double,
        gflops: Double,
        thermal: ThermalLevel = ThermalLevel.NOMINAL
    ): DeviceCapability {
        val ramBytes = (ramGb * 1_073_741_824.0).toLong()
        val score = CapabilityProfiler.computeCapabilityScore(
            gflops = gflops,
            availableRamBytes = ramBytes,
            supportsVulkan = true,
            thermalLevel = thermal,
            thermalHeadroom = 0.2f,
            batteryPercent = 85,
            isCharging = false
        )
        return DeviceCapability(
            nodeId = id,
            deviceName = id,
            role = role,
            hostAddress = "192.168.49.1",
            totalRamBytes = ramBytes * 2,
            availableRamBytes = ramBytes,
            freeStorageBytes = 20_000_000_000L,
            cpuCores = 8,
            abi = "arm64-v8a",
            supportsVulkan = true,
            neonAccelerated = true,
            benchmarkGflops = gflops,
            batteryPercent = 85,
            isCharging = false,
            batteryTempCelsius = 33f,
            thermalStatus = thermal,
            thermalHeadroom = 0.2f,
            wifiFrequencyMhz = 5180,
            wifiLinkSpeedMbps = 866,
            capabilityScore = score
        )
    }

    private fun fake9BModel(): GgufModelMetadata {
        val layers = 40
        val totalBytes = 5_400_000_000L
        val perLayer = (totalBytes - 4096L) / layers
        val ranges = (0 until layers).map { i ->
            LayerRangeSpec(i, 4096L + i * perLayer, 4096L + (i + 1) * perLayer, perLayer, 2)
        }
        return GgufModelMetadata(
            filePath = "/tmp/gemma-2-9b-q4_k_m.gguf",
            modelName = "Gemma-2-9B-Q4_K_M",
            architecture = "gemma2",
            quantizationLabel = "Q4_K_M",
            fileSizeBytes = totalBytes,
            tensorDataOffset = 4096L,
            layerCount = layers,
            embeddingLength = 4096,
            contextLength = 4096,
            headCount = 32,
            headCountKv = 8,
            vocabSize = 32000,
            parameterEstimate = 9_000_000_000L,
            isDemoSynthetic = false,
            layerRanges = ranges
        )
    }

    @Test
    fun threeDeviceSplitMeetsUnder2Point8GbPerDeviceTargetAndCoversAll40Layers() {
        val nodes = listOf(
            fakeNode("primary", DeviceRole.PRIMARY, ramGb = 4.2, gflops = 24.0),
            fakeNode("worker-fast", DeviceRole.WORKER, ramGb = 4.5, gflops = 32.0),
            fakeNode("worker-mid", DeviceRole.WORKER, ramGb = 3.8, gflops = 16.0)
        )
        val model = fake9BModel()
        val plan = ShardPlanner.computePlan(nodes, model, requestedContextTokens = 4096)

        assertTrue(plan.feasible)
        assertEquals(3, plan.assignments.size)
        assertFalse("Peak RAM must stay <= 2.8 GB in 3-node config", plan.exceedsThreeNodeTarget)
        assertTrue(plan.peakEstimatedRamBytes <= ShardPlanner.TARGET_THREE_NODE_RAM_CEILING_BYTES)

        // Verify contiguous non-overlapping coverage 0..39
        assertEquals(0, plan.assignments.first().startLayer)
        assertEquals(39, plan.assignments.last().endLayer)
        for (i in 1 until plan.assignments.size) {
            assertEquals(plan.assignments[i - 1].endLayer + 1, plan.assignments[i].startLayer)
        }

        // Faster worker should receive more layers than slower worker (O5)
        val fastCount = plan.assignments.first { it.nodeId == "worker-fast" }.layerCount
        val slowCount = plan.assignments.first { it.nodeId == "worker-mid" }.layerCount
        assertTrue("Faster device ($fastCount) should get more layers than slower ($slowCount)", fastCount > slowCount)
    }

    @Test
    fun failoverThreeToTwoRedistributesAll40LayersCleanly() {
        val surviving = listOf(
            fakeNode("primary", DeviceRole.PRIMARY, ramGb = 5.0, gflops = 24.0),
            fakeNode("worker-1", DeviceRole.WORKER, ramGb = 5.0, gflops = 26.0)
        )
        val model = fake9BModel()
        val failoverPlan = ShardPlanner.computePlan(surviving, model, isFailoverMode = true)

        assertTrue(failoverPlan.feasible)
        assertEquals(2, failoverPlan.assignments.size)
        assertEquals(0, failoverPlan.assignments[0].startLayer)
        assertEquals(failoverPlan.assignments[0].endLayer + 1, failoverPlan.assignments[1].startLayer)
        assertEquals(39, failoverPlan.assignments[1].endLayer)
    }

    @Test
    fun thermalLayerShiftOffloadsLayersFromOverheatingNode() {
        val nodes = listOf(
            fakeNode("primary", DeviceRole.PRIMARY, ramGb = 4.5, gflops = 24.0),
            fakeNode("worker-hot", DeviceRole.WORKER, ramGb = 4.5, gflops = 24.0),
            fakeNode("worker-cool", DeviceRole.WORKER, ramGb = 4.5, gflops = 24.0)
        )
        val model = fake9BModel()
        val initial = ShardPlanner.computePlan(nodes, model).assignments
        val beforeHot = initial.first { it.nodeId == "worker-hot" }.layerCount

        val shifted = ShardPlanner.planThermalLayerShift(initial, "worker-hot", model, layersToOffload = 2)
        val afterHot = shifted.first { it.nodeId == "worker-hot" }.layerCount

        assertEquals(beforeHot - 2, afterHot)
        assertEquals(40, shifted.sumOf { it.layerCount })
        assertEquals(0, shifted.first().startLayer)
        assertEquals(39, shifted.last().endLayer)
    }

    @Test
    fun activationCompressionMatches8KbFp16And4KbInt8Targets() {
        val dModel = 4096
        val input = FloatArray(dModel) { i -> ((i % 97) - 48) * 0.02f }

        val fp16 = NativeInferenceBridge.encodeFloatActivation(input, useInt8 = false)
        assertEquals(8192, fp16.size) // Exact 8 KB per hop for d_model=4096
        val decodedFp16 = NativeInferenceBridge.decodeActivationToFloat(fp16, dModel, useInt8 = false)
        for (i in 0 until dModel) {
            assertTrue(abs(input[i] - decodedFp16[i]) < 0.01f)
        }

        val int8 = NativeInferenceBridge.encodeFloatActivation(input, useInt8 = true)
        assertEquals(4100, int8.size) // 4B scale + 4096B int8
        val decodedInt8 = NativeInferenceBridge.decodeActivationToFloat(int8, dModel, useInt8 = true)
        for (i in 0 until dModel) {
            assertTrue(abs(input[i] - decodedInt8[i]) < 0.03f)
        }
    }

    @Test
    fun endToEndTls13ShardTransferAndTensorPipelineHop() = runBlocking {
        val tmpDir = Files.createTempDirectory("edgemesh_test").toFile()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val primaryTls = EphemeralTlsIdentity.generate("primary-e2e")
        val workerTls = EphemeralTlsIdentity.generate("worker-e2e")
        primaryTls.pinPeerFingerprint(workerTls.fingerprintSha256)
        workerTls.pinPeerFingerprint(primaryTls.fingerprintSha256)

        val modelFile = File(tmpDir, "demo.gguf")
        assertTrue(NativeInferenceBridge.createDemoQuantizedGguf(modelFile.absolutePath))
        val parsed = NativeInferenceBridge.parseGgufFile(modelFile.absolutePath, isDemoSynthetic = true).getOrThrow()

        val plan = ShardPlanner.computePlan(
            listOf(
                fakeNode("primary-e2e", DeviceRole.PRIMARY, 4.5, 22.0),
                fakeNode("worker-e2e", DeviceRole.WORKER, 4.5, 22.0)
            ),
            parsed
        )
        val workerAssign = plan.assignments.first { it.role == DeviceRole.WORKER }
        val expectedSha = ModelTransferChannel.computeRangeSha256(
            modelFile,
            workerAssign.fileStartOffset,
            workerAssign.transferBytes
        )
        val signedAssign = workerAssign.copy(expectedSha256 = expectedSha)

        var workerHandle = -1L
        val shardServer = ModelTransferChannel.ShardReceiverServer(
            tlsIdentity = workerTls,
            bindAddress = InetAddress.getByName("127.0.0.1"),
            port = 0,
            shardDirectory = File(tmpDir, "worker_shards"),
            onProgress = {},
            onShardVerified = { file, start, end, sha ->
                assertEquals(expectedSha, sha)
                workerHandle = NativeInferenceBridge.loadShardMmap(
                    shardPath = file.absolutePath,
                    startLayer = start,
                    endLayer = end,
                    hiddenDim = 4096,
                    maxContextTokens = 2048
                )
            }
        )
        shardServer.start(scope)

        val tensorServer = TensorWorkerServer(
            tlsIdentity = workerTls,
            bindAddress = InetAddress.getByName("127.0.0.1"),
            port = 0,
            onForwardRequest = { pkt ->
                NativeInferenceBridge.forwardLayers(
                    handle = workerHandle,
                    inputActivation = pkt.payload,
                    seqPos = pkt.seqPos,
                    chunkLen = pkt.chunkLen,
                    useInt8 = pkt.precision == ActivationPrecision.INT8
                )
            }
        )
        tensorServer.start(scope)

        try {
            // 1. Stream model shard over TLS 1.3 Port C with SHA-256 verification
            val tx = ModelTransferChannel.streamShardToWorker(
                tlsIdentity = primaryTls,
                sourceGgufFile = modelFile,
                assignment = signedAssign,
                workerHost = "127.0.0.1",
                workerTransferPort = shardServer.boundPort,
                workerCertFingerprint = workerTls.fingerprintSha256,
                onProgress = {}
            )
            assertTrue("Shard transfer should succeed: ${tx.errorMessage}", tx.success)
            assertEquals(expectedSha, tx.actualSha256)
            assertTrue("Worker native handle should be loaded", workerHandle > 0L)

            // 2. Push 8 KB FP16 activation over TLS 1.3 Port B TensorHopClient
            val hopClient = TensorHopClient(
                tlsIdentity = primaryTls,
                host = "127.0.0.1",
                port = tensorServer.boundPort,
                peerCertFingerprint = workerTls.fingerprintSha256
            )
            val inputActivation = NativeInferenceBridge.encodeFloatActivation(FloatArray(4096) { 0.25f }, useInt8 = false)
            val hopRes = hopClient.forwardHop(
                requestId = 1,
                seqPos = 0,
                chunkLen = 1,
                hiddenDim = 4096,
                precision = ActivationPrecision.FP16,
                isPrefillChunk = false,
                activationBytes = inputActivation
            )
            assertEquals(8192, hopRes.outputActivation.size)
            assertEquals(1, NativeInferenceBridge.getShardTelemetry(workerHandle).kvCachedTokens)
            hopClient.close()
        } finally {
            if (workerHandle > 0L) NativeInferenceBridge.unloadShard(workerHandle)
            shardServer.stop()
            tensorServer.stop()
            scope.cancel()
            tmpDir.deleteRecursively()
        }
    }
}
