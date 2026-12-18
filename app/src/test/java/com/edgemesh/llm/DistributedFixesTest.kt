package com.edgemesh.llm

import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.cluster.WorkerNodeEngine
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.network.ControlFraming
import com.edgemesh.llm.network.ControlMessage
import com.edgemesh.llm.network.ModelTransferChannel
import com.edgemesh.llm.network.TlsRpcTunnel
import com.edgemesh.llm.security.EphemeralTlsIdentity
import com.edgemesh.llm.security.PairingPayload
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class DistributedFixesTest {

    @Test
    fun `tls rpc tunnel proxies bytes end-to-end when pinned and blocks unpinned peers`() {
        val primaryId = EphemeralTlsIdentity.generate("primary-node")
        val workerId = EphemeralTlsIdentity.generate("worker-node")
        val rogueId = EphemeralTlsIdentity.generate("rogue-node")

        primaryId.pinPeerFingerprint(workerId.fingerprintSha256)
        workerId.pinPeerFingerprint(primaryId.fingerprintSha256)

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val dummyRpcServer = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val serverEchoJob = scope.launch {
            while (true) {
                val sock = try {
                    dummyRpcServer.accept()
                } catch (_: Exception) {
                    break
                }
                launch {
                    sock.use { s ->
                        val buf = ByteArray(4096)
                        while (true) {
                            val n = s.getInputStream().read(buf)
                            if (n <= 0) break
                            s.getOutputStream().write(buf, 0, n)
                            s.getOutputStream().flush()
                        }
                    }
                }
            }
        }

        val ingress = TlsRpcTunnel.WorkerRpcTlsIngress(
            tlsIdentity = workerId,
            bindAddress = InetAddress.getByName("127.0.0.1"),
            localRpcPort = dummyRpcServer.localPort
        )
        val ingressPort = ingress.start(scope)
        val proxy = TlsRpcTunnel.PrimaryRpcTlsProxy(
            tlsIdentity = primaryId,
            workerHost = "127.0.0.1",
            workerRpcTlsPort = ingressPort,
            workerCertFingerprint = workerId.fingerprintSha256
        )
        proxy.start(scope)

        try {
            val payload = ByteArray(64 * 1024) { (it % 251).toByte() }
            val echoed = ByteArray(payload.size)
            Socket("127.0.0.1", proxy.localPort).use { client ->
                client.soTimeout = 5000
                client.getOutputStream().write(payload)
                client.getOutputStream().flush()

                var offset = 0
                val inp = client.getInputStream()
                while (offset < echoed.size) {
                    val r = inp.read(echoed, offset, echoed.size - offset)
                    if (r <= 0) break
                    offset += r
                }
                assertEquals(payload.size, offset)
            }
            assertArrayEquals(payload, echoed)
            assertTrue("Expected proxy byte count to reflect RPC stream", proxy.bytesProxied >= payload.size * 2L)

            val rogueRejected = CountDownLatch(1)
            scope.launch {
                val res = runCatching {
                    val tls = rogueId.createClientSocket(
                        host = "127.0.0.1",
                        port = ingressPort,
                        expectedPeerFingerprint = workerId.fingerprintSha256,
                        connectTimeoutMs = 3000
                    )
                    tls.use { s ->
                        s.soTimeout = 2000
                        s.getOutputStream().write(byteArrayOf(1, 2, 3))
                        s.getOutputStream().flush()
                        val b = s.getInputStream().read()
                        if (b < 0) rogueRejected.countDown()
                    }
                }
                if (res.isFailure) {
                    rogueRejected.countDown()
                }
            }
            assertTrue("Unpinned peer should fail mTLS or receive EOF", rogueRejected.await(5, TimeUnit.SECONDS))
        } finally {
            proxy.close()
            ingress.stop()
            serverEchoJob.cancel()
            runCatching { dummyRpcServer.close() }
            scope.cancel()
        }
    }

    @Test
    fun `ephemeral tls identity validity is extended and expiry helper works`() {
        val id = EphemeralTlsIdentity.generate("test-node")
        assertFalse("Fresh 30-day cert must not be expiring soon", id.isExpiringSoon())
        assertTrue(
            "31-day threshold must report expiring soon",
            id.isExpiringSoon(thresholdMs = 31L * 24L * 3600L * 1000L)
        )
    }

    @Test
    fun `shard planner accounts for swa kv savings and primary embedding overhead`() {
        val gemma12bLike = GgufModelMetadata(
            filePath = "/tmp/gemma-4-12b-q4_k_m.gguf",
            modelName = "Gemma-4-12B-Q4_K_M",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            fileSizeBytes = 7_500_000_000L,
            tensorDataOffset = 4096L,
            layerCount = 48,
            embeddingLength = 3840,
            contextLength = 8192,
            headCount = 16,
            headCountKv = 8,
            headDim = 256,
            slidingWindowSize = 1024,
            vocabSize = 262144,
            parameterEstimate = 12_000_000_000L,
            embeddingAndHeadBytes = 650_000_000L,
            isDemoSynthetic = false
        )
        val primary = cap("primary", availableRam = 3_200_000_000L, role = DeviceRole.PRIMARY)
        val worker = cap("worker-1", availableRam = 7_500_000_000L, role = DeviceRole.WORKER)

        val tightWorker = cap("worker-small", availableRam = 4_000_000_000L, role = DeviceRole.WORKER)
        val infeasiblePlan = ShardPlanner.computePlan(
            nodes = listOf(primary, tightWorker),
            model = gemma12bLike,
            requestedContextTokens = 4096
        )
        assertFalse("7.5 GB model cannot fit safely in 3.2 GB + 4.0 GB free RAM", infeasiblePlan.feasible)

        val plan = ShardPlanner.computePlan(
            nodes = listOf(primary, worker),
            model = gemma12bLike,
            requestedContextTokens = 4096
        )

        assertTrue(plan.feasible)
        val pAssign = plan.assignments.first { it.nodeId == "primary" }
        val wAssign = plan.assignments.first { it.nodeId == "worker-1" }
        assertTrue(wAssign.layerCount > pAssign.layerCount)
        assertTrue(pAssign.estimatedRamBytes < primary.availableRamBytes)
        assertTrue(wAssign.estimatedRamBytes < worker.availableRamBytes)

        val denseSame = gemma12bLike.copy(slidingWindowSize = 0)
        val denseTightPlan = ShardPlanner.computePlan(listOf(primary, worker), denseSame, requestedContextTokens = 4096)
        assertEquals("SWA should keep full 4096 ctx where dense KV overflows RAM", 4096, plan.recommendedContextTokens)
        assertTrue("Dense KV without SWA should shrink ctx below 4096 on tight pair", denseTightPlan.recommendedContextTokens < 4096)

        val roomyPrimary = cap("primary-r", availableRam = 4_500_000_000L, role = DeviceRole.PRIMARY)
        val roomyWorker = cap("worker-r", availableRam = 9_000_000_000L, role = DeviceRole.WORKER)
        val swaPlan = ShardPlanner.computePlan(listOf(roomyPrimary, roomyWorker), gemma12bLike, requestedContextTokens = 4096)
        val densePlan = ShardPlanner.computePlan(listOf(roomyPrimary, roomyWorker), denseSame, requestedContextTokens = 4096)
        assertEquals(4096, swaPlan.recommendedContextTokens)
        assertEquals(4096, densePlan.recommendedContextTokens)
        val swaTotalMem = swaPlan.assignments.sumOf { it.estimatedRamBytes }
        val denseTotalMem = densePlan.assignments.sumOf { it.estimatedRamBytes }
        assertTrue("SWA hybrid KV cache should consume strictly less RAM than dense KV at equal ctx=4096", swaTotalMem < denseTotalMem)
    }

    @Test
    fun `control protocol preserves workerRpcTlsPort and planEpoch fields`() {
        val hello = ControlMessage.Spake2Hello(
            nodeId = "worker-a",
            deviceName = "Pixel 9",
            workerPublicShareHex = "abcd",
            workerCertFingerprint = "0123",
            workerHost = "192.168.49.12",
            workerTensorPort = 48120,
            workerTransferPort = 48121,
            workerRpcTlsPort = 48122
        )
        val rawHello = ControlFraming.json.encodeToString(ControlMessage.serializer(), hello)
        val parsedHello = ControlFraming.json.decodeFromString(ControlMessage.serializer(), rawHello) as ControlMessage.Spake2Hello
        assertEquals(48122, parsedHello.workerRpcTlsPort)

        val ack = ControlMessage.ShardVerifiedAck(
            nodeId = "worker-a",
            startLayer = 10,
            endLayer = 30,
            verified = true,
            actualSha256 = "ggml-rpc",
            mmapBytes = 0L,
            planEpoch = 42L
        )
        val rawAck = ControlFraming.json.encodeToString(ControlMessage.serializer(), ack)
        val parsedAck = ControlFraming.json.decodeFromString(ControlMessage.serializer(), rawAck) as ControlMessage.ShardVerifiedAck
        assertEquals(42L, parsedAck.planEpoch)
    }

    @Test
    fun `computeRangeSha256 matches exact byte slice without truncation`() {
        val tempFile: File = Files.createTempFile("edgemesh-test-", ".bin").toFile()
        try {
            val data = ByteArray(6 * 1024 * 1024 + 137) { (it * 31).toByte() }
            tempFile.writeBytes(data)

            val fullSha = ModelTransferChannel.computeRangeSha256(tempFile, 0L, data.size.toLong())
            val fileSha = ModelTransferChannel.computeFileSha256(tempFile)
            assertEquals(fileSha, fullSha)
        } finally {
            tempFile.delete()
        }
    }

    @Test
    fun `pairing payload preserves wifi direct credentials and worker retry cap is 25`() {
        val fullPayload = PairingPayload(
            clusterId = "EM-908C",
            primaryHost = "192.168.49.1",
            pin = "245694",
            certFingerprintSha256 = "deadbeef",
            wifiDirectSsid = "DIRECT-EM-908C",
            wifiDirectPassphrase = "EdgeMesh-908C",
            wifiDirectHost = "192.168.49.1"
        )
        val parsed = PairingPayload.parseUri(fullPayload.toUriString()).getOrThrow()
        assertEquals("DIRECT-EM-908C", parsed.wifiDirectSsid)
        assertEquals("EdgeMesh-908C", parsed.wifiDirectPassphrase)
        assertEquals("192.168.49.1", parsed.wifiDirectHost)

        val legacyUri = "edgemesh://pair?v=1&c=EM-1234&h=192.168.1.10&cp=49152&tp=49153&mp=49154&p=111222&fp=cafe"
        val legacyParsed = PairingPayload.parseUri(legacyUri).getOrThrow()
        assertEquals("", legacyParsed.wifiDirectPassphrase)
        assertEquals("", legacyParsed.wifiDirectHost)

        assertEquals(25, WorkerNodeEngine.MAX_RECONNECT_ATTEMPTS)
    }

    @Test
    fun `two-phone 8gb and 6gb cluster rejects 12b model cleanly but accepts 4b model`() {
        val primary8gb = cap("cph2401", availableRam = 3_800_000_000L, role = DeviceRole.PRIMARY)
        val worker6gb = cap("sm-m356b", availableRam = 2_300_000_000L, role = DeviceRole.WORKER)

        val model12b = GgufModelMetadata(
            filePath = "/tmp/gemma-4-12b-it-Q4_K_M.gguf",
            modelName = "Gemma-4-12B-IT",
            architecture = "gemma4",
            quantizationLabel = "Q4_K_M",
            fileSizeBytes = 6_600_000_000L,
            tensorDataOffset = 4096L,
            layerCount = 48,
            embeddingLength = 3840,
            contextLength = 8192,
            headCount = 16,
            headCountKv = 8,
            headDim = 256,
            slidingWindowSize = 1024,
            vocabSize = 262144,
            parameterEstimate = 12_000_000_000L,
            embeddingAndHeadBytes = 650_000_000L,
            isDemoSynthetic = false
        )
        val plan12b = ShardPlanner.computePlan(
            nodes = listOf(primary8gb, worker6gb),
            model = model12b,
            requestedContextTokens = 2048
        )
        assertFalse("6.6 GB 12B model must not be marked feasible on 3.8 GB + 2.3 GB free RAM", plan12b.feasible)

        val model4b = model12b.copy(
            filePath = "/tmp/gemma-4-e4b-it-Q4_K_M.gguf",
            modelName = "Gemma-4-E4B-IT",
            fileSizeBytes = 2_500_000_000L,
            layerCount = 34,
            embeddingLength = 2560,
            parameterEstimate = 4_000_000_000L,
            embeddingAndHeadBytes = 320_000_000L
        )
        val plan4b = ShardPlanner.computePlan(
            nodes = listOf(primary8gb, worker6gb),
            model = model4b,
            requestedContextTokens = 2048
        )
        assertTrue("2.5 GB 4B Q4_K_M model should fit feasibly on 3.8 GB + 2.3 GB free RAM", plan4b.feasible)
    }

    @Test
    fun `shard verified ack preserves workerRpcTlsPort and defaults cleanly`() {
        val ack = ControlMessage.ShardVerifiedAck(
            nodeId = "worker-promo",
            startLayer = 8,
            endLayer = 24,
            verified = true,
            actualSha256 = "ggml-rpc",
            mmapBytes = 1024L,
            planEpoch = 9L,
            workerRpcTlsPort = 49888
        )
        val raw = ControlFraming.json.encodeToString(ControlMessage.serializer(), ack)
        val parsed = ControlFraming.json.decodeFromString(ControlMessage.serializer(), raw) as ControlMessage.ShardVerifiedAck
        assertEquals(49888, parsed.workerRpcTlsPort)

        val legacyRaw = """{"type":"shard_verify_ack","nodeId":"w1","startLayer":0,"endLayer":5,"verified":true,"actualSha256":"abc","mmapBytes":512}"""
        val legacyParsed = ControlFraming.json.decodeFromString(ControlMessage.serializer(), legacyRaw) as ControlMessage.ShardVerifiedAck
        assertEquals(0, legacyParsed.workerRpcTlsPort)
    }

    @Test
    fun `worker rpc tls ingress closeActiveClients evicts wedged client and accepts reconnect`() {
        val primaryId = EphemeralTlsIdentity.generate("primary-evict")
        val workerId = EphemeralTlsIdentity.generate("worker-evict")
        primaryId.pinPeerFingerprint(workerId.fingerprintSha256)
        workerId.pinPeerFingerprint(primaryId.fingerprintSha256)

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val dummyRpc = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val acceptLoop = scope.launch {
            while (true) {
                val sock = try {
                    dummyRpc.accept()
                } catch (_: Exception) {
                    break
                }
                launch {
                    sock.use { s ->
                        val buf = ByteArray(1024)
                        while (true) {
                            val n = s.getInputStream().read(buf)
                            if (n <= 0) break
                            s.getOutputStream().write(buf, 0, n)
                            s.getOutputStream().flush()
                        }
                    }
                }
            }
        }

        val ingress = TlsRpcTunnel.WorkerRpcTlsIngress(
            tlsIdentity = workerId,
            bindAddress = InetAddress.getByName("127.0.0.1"),
            localRpcPort = dummyRpc.localPort
        )
        val port = ingress.start(scope)

        try {
            // Open an idle/wedged TLS tunnel client
            val wedged = primaryId.createClientSocket("127.0.0.1", port, workerId.fingerprintSha256, 3000)
            Thread.sleep(150)

            // Evict active clients WITHOUT stopping ingress server socket
            ingress.closeActiveClients()
            wedged.soTimeout = 2000
            val eof = runCatching { wedged.getInputStream().read() }.getOrDefault(-1)
            assertTrue("Wedged client should see EOF or error after closeActiveClients()", eof < 0)
            runCatching { wedged.close() }

            // Ingress server socket must still accept a fresh reconnecting client
            val fresh = primaryId.createClientSocket("127.0.0.1", port, workerId.fingerprintSha256, 3000)
            fresh.use { s ->
                s.soTimeout = 3000
                val msg = byteArrayOf(11, 22, 33, 44)
                s.getOutputStream().write(msg)
                s.getOutputStream().flush()
                val reply = ByteArray(msg.size)
                var off = 0
                while (off < reply.size) {
                    val r = s.getInputStream().read(reply, off, reply.size - off)
                    if (r <= 0) break
                    off += r
                }
                assertArrayEquals(msg, reply)
            }
        } finally {
            ingress.stop()
            acceptLoop.cancel()
            runCatching { dummyRpc.close() }
            scope.cancel()
        }
    }

    @Test
    fun `tls client socket times out cleanly during blackhole handshake`() {
        val clientId = EphemeralTlsIdentity.generate("client-timeout")
        val blackholeServer = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val accepted = mutableListOf<Socket>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        scope.launch {
            runCatching {
                accepted += blackholeServer.accept()
            }
        }
        try {
            val startMs = System.currentTimeMillis()
            val result = runCatching {
                clientId.createClientSocket("127.0.0.1", blackholeServer.localPort, null, connectTimeoutMs = 1000)
            }
            val elapsedMs = System.currentTimeMillis() - startMs
            assertTrue("Blackhole TLS handshake must fail instead of hanging", result.isFailure)
            assertTrue("Expected timeout failure within ~8s, took ${elapsedMs}ms", elapsedMs < 9_000L)
        } finally {
            accepted.forEach { runCatching { it.close() } }
            runCatching { blackholeServer.close() }
            scope.cancel()
        }
    }

    @Test
    fun `control framing round-trips inference status sync and heartbeat ping`() {
        val sync = ControlMessage.InferenceStatusSync(
            isGenerating = true,
            phase = "DECODING",
            modelName = "Gemma-4-E4B-IT",
            turnTokensGenerated = 42,
            totalTokensProcessed = 128L,
            currentTps = 6.4,
            avgStepMs = 156.25,
            kvCachedTokens = 310,
            kvMaxTokens = 4096,
            activeNodes = 2
        )
        val ping = ControlMessage.HeartbeatPing(
            sequence = 7L,
            sentAtMs = 123456L,
            thermalCooldownMs = 25L,
            isGenerating = true,
            kvCachedTokens = 310,
            kvMaxTokens = 4096
        )

        val baos = ByteArrayOutputStream()
        val out = DataOutputStream(baos)
        ControlFraming.writeFrame(out, sync)
        ControlFraming.writeFrame(out, ping)

        val inp = DataInputStream(ByteArrayInputStream(baos.toByteArray()))
        val decodedSync = ControlFraming.readFrame(inp) as ControlMessage.InferenceStatusSync
        val decodedPing = ControlFraming.readFrame(inp) as ControlMessage.HeartbeatPing

        assertEquals(sync, decodedSync)
        assertEquals(ping, decodedPing)

        // Legacy HeartbeatPing JSON without new generation fields deserializes cleanly with defaults
        val legacyJson = """{"type":"heartbeat_ping","sequence":3,"sentAtMs":999,"thermalCooldownMs":0}"""
        val legacyBytes = legacyJson.toByteArray(Charsets.UTF_8)
        val legacyBaos = ByteArrayOutputStream()
        DataOutputStream(legacyBaos).apply {
            writeInt(legacyBytes.size)
            write(legacyBytes)
            flush()
        }
        val decodedLegacy = ControlFraming.readFrame(DataInputStream(ByteArrayInputStream(legacyBaos.toByteArray()))) as ControlMessage.HeartbeatPing
        assertEquals(3L, decodedLegacy.sequence)
        assertFalse(decodedLegacy.isGenerating)
        assertEquals(-1, decodedLegacy.kvCachedTokens)
        assertEquals(0, decodedLegacy.kvMaxTokens)
    }

    private fun cap(nodeId: String, availableRam: Long, role: DeviceRole) = DeviceCapability(
        nodeId = nodeId,
        deviceName = nodeId,
        role = role,
        hostAddress = "192.168.49.10",
        totalRamBytes = availableRam + 2_000_000_000L,
        availableRamBytes = availableRam,
        freeStorageBytes = 32_000_000_000L,
        cpuCores = 8,
        abi = "arm64-v8a",
        supportsVulkan = true,
        neonAccelerated = true,
        benchmarkGflops = 65.0,
        batteryPercent = 85,
        isCharging = false,
        batteryTempCelsius = 33.0f,
        thermalStatus = ThermalLevel.NOMINAL,
        thermalHeadroom = 0.9f,
        wifiFrequencyMhz = 5180,
        wifiLinkSpeedMbps = 866,
        capabilityScore = 100.0
    )
}
