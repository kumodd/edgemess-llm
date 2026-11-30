package com.edgemesh.llm

import com.edgemesh.llm.security.EphemeralTlsIdentity
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.QrCodeEncoder
import com.edgemesh.llm.security.Spake2Handshake
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetAddress
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLException

class Spake2AndTlsSecurityTest {

    @Test
    fun spake2HandshakeSucceedsWithMatchingPinAndCertPins() {
        val primaryId = EphemeralTlsIdentity.generate("primary-1")
        val workerId = EphemeralTlsIdentity.generate("worker-1")
        val clusterId = "EM-TEST01"
        val pin = "482915"

        val primarySpake = Spake2Handshake(
            isPrimary = true,
            clusterId = clusterId,
            pin = pin,
            localNodeId = "primary-1",
            localCertFingerprintHex = primaryId.fingerprintSha256
        )
        val workerSpake = Spake2Handshake(
            isPrimary = false,
            clusterId = clusterId,
            pin = pin,
            localNodeId = "worker-1",
            localCertFingerprintHex = workerId.fingerprintSha256
        )

        val primarySchedule = primarySpake.finish(
            peerNodeId = "worker-1",
            peerPublicShareHex = workerSpake.publicShareHex(),
            peerCertFingerprintHex = workerId.fingerprintSha256
        )
        val workerSchedule = workerSpake.finish(
            peerNodeId = "primary-1",
            peerPublicShareHex = primarySpake.publicShareHex(),
            peerCertFingerprintHex = primaryId.fingerprintSha256
        )

        assertArrayEquals(primarySchedule.sessionKey, workerSchedule.sessionKey)
        assertTrue(primarySpake.verifyPeerConfirmation(workerSpake.localConfirmationHex()))
        assertTrue(workerSpake.verifyPeerConfirmation(primarySpake.localConfirmationHex()))
    }

    @Test
    fun spake2RejectsWrongPinOrTamperedCertificateFingerprint() {
        val primaryId = EphemeralTlsIdentity.generate("primary-1")
        val workerId = EphemeralTlsIdentity.generate("worker-1")

        val primaryWrong = Spake2Handshake(true, "EM-SEC", "111222", "primary-1", primaryId.fingerprintSha256)
        val workerWrong = Spake2Handshake(false, "EM-SEC", "999888", "worker-1", workerId.fingerprintSha256)

        primaryWrong.finish("worker-1", workerWrong.publicShareHex(), workerId.fingerprintSha256)
        workerWrong.finish("primary-1", primaryWrong.publicShareHex(), primaryId.fingerprintSha256)

        assertFalse(primaryWrong.verifyPeerConfirmation(workerWrong.localConfirmationHex()))
        assertFalse(workerWrong.verifyPeerConfirmation(primaryWrong.localConfirmationHex()))

        // Same PIN but MITM substitutes worker cert fingerprint
        val p2 = Spake2Handshake(true, "EM-SEC", "123456", "primary-1", primaryId.fingerprintSha256)
        val w2 = Spake2Handshake(false, "EM-SEC", "123456", "worker-1", workerId.fingerprintSha256)
        p2.finish("worker-1", w2.publicShareHex(), "0".repeat(64))
        w2.finish("primary-1", p2.publicShareHex(), primaryId.fingerprintSha256)

        assertFalse(p2.verifyPeerConfirmation(w2.localConfirmationHex()))
    }

    @Test
    fun tls13MutualAuthAcceptsPinnedPeerAndRejectsUnauthorizedPeer() {
        val serverId = EphemeralTlsIdentity.generate("primary-tls")
        val authorizedClient = EphemeralTlsIdentity.generate("worker-auth")
        val rogueClient = EphemeralTlsIdentity.generate("worker-rogue")

        serverId.pinPeerFingerprint(authorizedClient.fingerprintSha256)
        val server = serverId.createServerSocket(
            port = 0,
            bindAddress = InetAddress.getByName("127.0.0.1"),
            requirePinnedPeer = true
        )
        val executor = Executors.newSingleThreadExecutor()

        try {
            val port = server.localPort

            // 1. Authorized pinned worker succeeds over TLS 1.3
            val acceptFuture = executor.submit<String> {
                val s = server.accept() as javax.net.ssl.SSLSocket
                s.startHandshake()
                val proto = s.session.protocol
                s.close()
                proto
            }
            val clientSock = authorizedClient.createClientSocket(
                host = "127.0.0.1",
                port = port,
                expectedPeerFingerprint = serverId.fingerprintSha256
            )
            assertEquals("TLSv1.3", clientSock.session.protocol)
            clientSock.close()
            assertEquals("TLSv1.3", acceptFuture.get(5, TimeUnit.SECONDS))

            // 2. Unauthorized rogue worker is rejected by server pin check
            val rejectFuture = executor.submit<Boolean> {
                try {
                    val s = server.accept() as javax.net.ssl.SSLSocket
                    s.startHandshake()
                    s.close()
                    false
                } catch (_: Exception) {
                    true
                }
            }
            try {
                val bad = rogueClient.createClientSocket(
                    host = "127.0.0.1",
                    port = port,
                    expectedPeerFingerprint = serverId.fingerprintSha256
                )
                // Force reading TLS alert from server
                bad.soTimeout = 2000
                bad.inputStream.read()
                bad.close()
            } catch (_: SSLException) {
                // Expected TLS alert
            } catch (_: Exception) {
                // Expected handshake abort
            }
            assertTrue("Unpinned peer must be rejected", rejectFuture.get(5, TimeUnit.SECONDS))
        } finally {
            server.close()
            executor.shutdownNow()
        }
    }

    @Test
    fun pairingPayloadRoundTripAndQrMatrixEncoding() {
        val payload = PairingPayload(
            clusterId = "EM-9A3F",
            primaryHost = "192.168.49.1",
            controlPort = 49152,
            tensorPort = 49153,
            transferPort = 49154,
            pin = "739201",
            certFingerprintSha256 = "ab".repeat(32),
            wifiDirectSsid = "DIRECT-EM-9A3F"
        )
        val uri = payload.toUriString()
        val parsed = PairingPayload.parseUri(uri).getOrThrow()
        assertEquals(payload, parsed)

        val qr = QrCodeEncoder.encode(uri)
        assertTrue(qr.size >= 21)
        assertEquals(qr.size * qr.size, qr.modules.size)
        // Top-left finder pattern center (3,3) is always dark
        assertTrue(qr.isDark(3, 3))

        // Verify persisted TLS 1.3 identity restoration preserves exact SHA-256 cert fingerprint
        val original = EphemeralTlsIdentity.generate("primary-persist")
        val restored = EphemeralTlsIdentity.restore(
            nodeId = "primary-persist",
            privateKeyBase64 = original.encodePrivateKeyBase64(),
            certificateBase64 = original.encodeCertificateBase64(),
            pinnedPeers = listOf("ab".repeat(32))
        )
        assertEquals(original.fingerprintSha256, restored.fingerprintSha256)
        assertTrue(restored.isPeerPinned("ab".repeat(32)))
    }
}
