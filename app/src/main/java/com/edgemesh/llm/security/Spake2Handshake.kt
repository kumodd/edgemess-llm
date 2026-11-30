package com.edgemesh.llm.security

import java.io.ByteArrayOutputStream
import java.math.BigInteger
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.security.SecureRandom
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * RFC 9382-inspired SPAKE2 Password-Authenticated Key Exchange over RFC 3526 2048-bit MODP Group 14.
 * Binds the 6-digit pairing PIN + clusterId + both peers' ephemeral TLS 1.3 X.509 cert fingerprints
 * into the cryptographic transcript so unauthorized devices cannot join the cluster (FR-03).
 */
class Spake2Handshake(
    private val isPrimary: Boolean,
    private val clusterId: String,
    private val pin: String,
    private val localNodeId: String,
    private val localCertFingerprintHex: String
) {
    data class KeySchedule(
        val sessionKey: ByteArray,
        val confirmPrimary: ByteArray,
        val confirmWorker: ByteArray
    ) {
        val sessionIdHex: String
            get() = sessionKey.take(8).joinToString("") { "%02x".format(it) }
    }

    private val scalar: BigInteger
    val publicShare: BigInteger
    private var derivedSchedule: KeySchedule? = null

    init {
        val random = SecureRandom()
        val w = derivePasswordScalar(pin, clusterId)
        scalar = randomScalar(random)
        val blind = if (isPrimary) M.modPow(w, P) else N.modPow(w, P)
        publicShare = G.modPow(scalar, P).multiply(blind).mod(P)
    }

    fun publicShareHex(): String = publicShare.toString(16)

    fun finish(
        peerNodeId: String,
        peerPublicShareHex: String,
        peerCertFingerprintHex: String
    ): KeySchedule {
        val peerShare = BigInteger(peerPublicShareHex, 16)
        require(peerShare > BigInteger.ONE && peerShare < P.subtract(BigInteger.ONE)) {
            "Invalid SPAKE2 peer share"
        }

        val w = derivePasswordScalar(pin, clusterId)
        val peerBlind = if (isPrimary) N.modPow(w, P) else M.modPow(w, P)
        val unblinded = peerShare.multiply(peerBlind.modInverse(P)).mod(P)
        val sharedPoint = unblinded.modPow(scalar, P)

        val primaryId = if (isPrimary) localNodeId else peerNodeId
        val workerId = if (isPrimary) peerNodeId else localNodeId
        val pA = if (isPrimary) publicShare else peerShare
        val pB = if (isPrimary) peerShare else publicShare
        val primaryFp = if (isPrimary) localCertFingerprintHex else peerCertFingerprintHex
        val workerFp = if (isPrimary) peerCertFingerprintHex else localCertFingerprintHex

        val transcript = buildTranscript(
            clusterId = clusterId,
            primaryId = primaryId,
            workerId = workerId,
            pA = pA,
            pB = pB,
            k = sharedPoint,
            w = w,
            primaryCertFp = primaryFp,
            workerCertFp = workerFp
        )

        val ttHash = sha256(transcript)
        val sessionKey = hkdfExpand(ttHash, "EdgeMesh-SPAKE2-SessionKey".toByteArray(), 32)
        val confirmKeyA = hkdfExpand(ttHash, "EdgeMesh-SPAKE2-ConfirmPrimary".toByteArray(), 32)
        val confirmKeyB = hkdfExpand(ttHash, "EdgeMesh-SPAKE2-ConfirmWorker".toByteArray(), 32)

        val confirmPrimary = hmacSha256(confirmKeyA, ttHash)
        val confirmWorker = hmacSha256(confirmKeyB, ttHash)

        return KeySchedule(sessionKey, confirmPrimary, confirmWorker).also {
            derivedSchedule = it
        }
    }

    fun verifyPeerConfirmation(peerConfirmationHex: String): Boolean {
        val schedule = derivedSchedule ?: return false
        val expected = if (isPrimary) schedule.confirmWorker else schedule.confirmPrimary
        val actual = hexToBytes(peerConfirmationHex) ?: return false
        return MessageDigest.isEqual(expected, actual)
    }

    fun localConfirmationHex(): String {
        val schedule = checkNotNull(derivedSchedule) { "Call finish() before localConfirmationHex()" }
        val mac = if (isPrimary) schedule.confirmPrimary else schedule.confirmWorker
        return bytesToHex(mac)
    }

    companion object {
        // RFC 3526 Group 14: 2048-bit safe prime P = 2Q + 1
        val P: BigInteger = BigInteger(
            "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1" +
                "29024E088A67CC74020BBEA63B139B22514A08798E3404DD" +
                "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245" +
                "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED" +
                "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D" +
                "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F" +
                "83655D23DCA3AD961C62F356208552BB9ED529077096966D" +
                "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B" +
                "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9" +
                "DE2BCBF6955817183995497CEA956AE515D2261898FA0510" +
                "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
            16
        )
        val Q: BigInteger = P.subtract(BigInteger.ONE).shiftRight(1)
        val G: BigInteger = BigInteger.valueOf(2L)

        // Independent prime-order subgroup generators derived via squaring SHA-256 digests mod P
        val M: BigInteger = deriveSubgroupGenerator("EdgeMesh-SPAKE2-Generator-M-v1")
        val N: BigInteger = deriveSubgroupGenerator("EdgeMesh-SPAKE2-Generator-N-v1")

        private fun deriveSubgroupGenerator(label: String): BigInteger {
            val digest = sha256(label.toByteArray())
            val raw = BigInteger(1, digest)
            return raw.modPow(BigInteger.valueOf(2L), P)
        }

        private fun derivePasswordScalar(pin: String, clusterId: String): BigInteger {
            // Iterated SHA-256 key stretching (offline safe & fast on mobile)
            var acc = sha256("$clusterId|$pin|EdgeMesh-SPAKE2".toByteArray())
            repeat(4096) {
                acc = sha256(acc)
            }
            val w = BigInteger(1, acc).mod(Q)
            return if (w == BigInteger.ZERO) BigInteger.ONE else w
        }

        private fun randomScalar(rng: SecureRandom): BigInteger {
            val bytes = ByteArray(32)
            rng.nextBytes(bytes)
            val s = BigInteger(1, bytes).mod(Q.subtract(BigInteger.TWO)).add(BigInteger.TWO)
            return s
        }

        private fun buildTranscript(
            clusterId: String,
            primaryId: String,
            workerId: String,
            pA: BigInteger,
            pB: BigInteger,
            k: BigInteger,
            w: BigInteger,
            primaryCertFp: String,
            workerCertFp: String
        ): ByteArray {
            val out = ByteArrayOutputStream()
            fun appendChunk(bytes: ByteArray) {
                out.write(ByteBuffer.allocate(4).putInt(bytes.size).array())
                out.write(bytes)
            }
            appendChunk(clusterId.toByteArray())
            appendChunk(primaryId.toByteArray())
            appendChunk(workerId.toByteArray())
            appendChunk(pA.toByteArray())
            appendChunk(pB.toByteArray())
            appendChunk(k.toByteArray())
            appendChunk(w.toByteArray())
            appendChunk(primaryCertFp.lowercase().toByteArray())
            appendChunk(workerCertFp.lowercase().toByteArray())
            return out.toByteArray()
        }

        fun sha256(data: ByteArray): ByteArray =
            MessageDigest.getInstance("SHA-256").digest(data)

        private fun hmacSha256(key: ByteArray, data: ByteArray): ByteArray {
            val mac = Mac.getInstance("HmacSHA256")
            mac.init(SecretKeySpec(key, "HmacSHA256"))
            return mac.doFinal(data)
        }

        private fun hkdfExpand(prk: ByteArray, info: ByteArray, length: Int): ByteArray {
            val input = ByteArray(info.size + 1)
            System.arraycopy(info, 0, input, 0, info.size)
            input[info.size] = 1
            return hmacSha256(prk, input).copyOf(length)
        }

        fun bytesToHex(bytes: ByteArray): String =
            bytes.joinToString("") { "%02x".format(it) }

        fun hexToBytes(hex: String): ByteArray? {
            if (hex.length % 2 != 0) return null
            return try {
                ByteArray(hex.length / 2) { i ->
                    hex.substring(i * 2, i * 2 + 2).toInt(16).toByte()
                }
            } catch (_: NumberFormatException) {
                null
            }
        }
    }
}
