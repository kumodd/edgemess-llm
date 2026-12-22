package com.edgemesh.llm.security

import com.edgemesh.llm.network.NetworkInterfaceBinder
import org.bouncycastle.asn1.x500.X500Name
import org.bouncycastle.asn1.x509.Extension
import org.bouncycastle.asn1.x509.KeyUsage
import org.bouncycastle.cert.jcajce.JcaX509v3CertificateBuilder
import org.bouncycastle.jce.provider.BouncyCastleProvider
import org.bouncycastle.operator.jcajce.JcaContentSignerBuilder
import java.io.ByteArrayInputStream
import java.math.BigInteger
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.security.KeyFactory
import java.security.KeyPairGenerator
import java.security.MessageDigest
import java.security.Principal
import java.security.PrivateKey
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.CertificateFactory
import java.security.cert.X509Certificate
import java.security.spec.ECGenParameterSpec
import java.security.spec.PKCS8EncodedKeySpec
import java.util.Base64
import java.util.Date
import java.util.concurrent.ConcurrentHashMap
import javax.net.ssl.KeyManager
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLEngine
import javax.net.ssl.SSLServerSocket
import javax.net.ssl.SSLSocket
import javax.net.ssl.TrustManager
import javax.net.ssl.X509ExtendedKeyManager
import javax.net.ssl.X509ExtendedTrustManager

/**
 * Generates ephemeral ECDSA P-256 self-signed X.509 certificates for each cluster session and
 * creates strict TLS 1.3 sockets pinned to SPAKE2-verified peer certificate fingerprints.
 *
 * Uses platform-native PrivateKey/X509Certificate conversion + X509ExtendedKeyManager and
 * X509ExtendedTrustManager for full compatibility with both Android Conscrypt/BoringSSL and JVM SunJSSE.
 */
class EphemeralTlsIdentity(
    val nodeId: String,
    val privateKey: PrivateKey,
    val certificate: X509Certificate,
    val fingerprintSha256: String
) {
    val shortFingerprint: String
        get() = fingerprintSha256.take(16).chunked(4).joinToString(":")

    private val pinnedPeerFingerprints = ConcurrentHashMap.newKeySet<String>()

    fun pinPeerFingerprint(fingerprintHex: String) {
        pinnedPeerFingerprints.add(fingerprintHex.lowercase())
    }

    fun isPeerPinned(fingerprintHex: String): Boolean =
        pinnedPeerFingerprints.contains(fingerprintHex.lowercase())

    fun pinnedCount(): Int = pinnedPeerFingerprints.size

    fun clearPins() {
        pinnedPeerFingerprints.clear()
    }

    fun isExpiringSoon(thresholdMs: Long = 3_600_000L): Boolean =
        certificate.notAfter.time - System.currentTimeMillis() <= thresholdMs

    fun exportPinnedPeers(): List<String> = pinnedPeerFingerprints.toList()

    fun encodePrivateKeyBase64(): String =
        Base64.getEncoder().encodeToString(privateKey.encoded)

    fun encodeCertificateBase64(): String =
        Base64.getEncoder().encodeToString(certificate.encoded)

    /**
     * Creates a TLS 1.3 SSLServerSocket bound strictly to [bindAddress] (e.g., p2p0 / 192.168.49.1 / 127.0.0.1).
     * When [requirePinnedPeer] is true (used on Tensor Port B & Model Transfer Port C), only peers whose
     * X.509 fingerprint was authenticated via SPAKE2 on Control Port A can complete the TLS handshake.
     */
    fun createServerSocket(
        port: Int,
        bindAddress: InetAddress,
        requirePinnedPeer: Boolean
    ): SSLServerSocket {
        val ctx = buildSslContext(requirePinnedPeer = requirePinnedPeer, expectedSinglePeerPin = null)
        val server = ctx.serverSocketFactory.createServerSocket() as SSLServerSocket
        server.reuseAddress = true
        server.enabledProtocols = selectSupportedTlsProtocols(server.supportedProtocols)
        server.needClientAuth = true
        server.bind(InetSocketAddress(bindAddress, port), 32)
        return server
    }

    /**
     * Creates a TLS 1.3 (or TLS 1.2 on Android 9 API 28) client SSLSocket connected to [host]:[port].
     * If [expectedPeerFingerprint] is non-null (from QR code or prior SPAKE2 pairing), the server certificate
     * is strictly verified against that SHA-256 fingerprint during the TLS handshake.
     */
    fun createClientSocket(
        host: String,
        port: Int,
        expectedPeerFingerprint: String? = null,
        connectTimeoutMs: Int = 5000,
        localBindAddress: InetAddress? = null
    ): SSLSocket {
        val ctx = buildSslContext(
            requirePinnedPeer = expectedPeerFingerprint != null,
            expectedSinglePeerPin = expectedPeerFingerprint?.lowercase()
        )
        val socket = ctx.socketFactory.createSocket() as SSLSocket
        socket.enabledProtocols = selectSupportedTlsProtocols(socket.supportedProtocols)
        socket.keepAlive = true
        val effectiveBind = localBindAddress
            ?: if (host.startsWith("192.168.49.")) NetworkInterfaceBinder.findP2pLocalAddress() else null
        if (effectiveBind != null) {
            socket.bind(InetSocketAddress(effectiveBind, 0))
        }
        val hsTimeout = connectTimeoutMs.coerceAtLeast(5000)
        socket.soTimeout = hsTimeout
        socket.connect(InetSocketAddress(host, port), connectTimeoutMs)
        socket.startHandshake()
        socket.soTimeout = 0
        return socket
    }

    /**
     * Prefers TLS 1.3 whenever supported (Android 10+ / API 29+ & JVM) while allowing TLS 1.2
     * mutual ECDSA authentication so Android 9 (API 28) smartphones interoperate seamlessly.
     */
    private fun selectSupportedTlsProtocols(supported: Array<String>): Array<String> {
        val modern = supported.filter { it == "TLSv1.3" || it == "TLSv1.2" }
        return if (modern.isNotEmpty()) modern.toTypedArray() else supported
    }

    private fun buildSslContext(
        requirePinnedPeer: Boolean,
        expectedSinglePeerPin: String?
    ): SSLContext {
        val keyManager = object : X509ExtendedKeyManager() {
            override fun getClientAliases(keyType: String?, issuers: Array<out Principal>?): Array<String> =
                arrayOf(ALIAS)

            override fun chooseClientAlias(
                keyTypes: Array<out String>?,
                issuers: Array<out Principal>?,
                socket: Socket?
            ): String? = if (keyTypes?.any { it.equals("EC", ignoreCase = true) } != false) ALIAS else ALIAS

            override fun chooseEngineClientAlias(
                keyTypes: Array<out String>?,
                issuers: Array<out Principal>?,
                engine: SSLEngine?
            ): String = ALIAS

            override fun getServerAliases(keyType: String?, issuers: Array<out Principal>?): Array<String> =
                arrayOf(ALIAS)

            override fun chooseServerAlias(
                keyType: String?,
                issuers: Array<out Principal>?,
                socket: Socket?
            ): String = ALIAS

            override fun chooseEngineServerAlias(
                keyType: String?,
                issuers: Array<out Principal>?,
                engine: SSLEngine?
            ): String = ALIAS

            override fun getCertificateChain(alias: String?): Array<X509Certificate>? =
                if (alias == ALIAS) arrayOf(certificate) else null

            override fun getPrivateKey(alias: String?): PrivateKey? =
                if (alias == ALIAS) privateKey else null
        }

        val trustManager = object : X509ExtendedTrustManager() {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                validateChain(chain)
            }

            override fun checkClientTrusted(
                chain: Array<out X509Certificate>?,
                authType: String?,
                socket: Socket?
            ) {
                validateChain(chain)
            }

            override fun checkClientTrusted(
                chain: Array<out X509Certificate>?,
                authType: String?,
                engine: SSLEngine?
            ) {
                validateChain(chain)
            }

            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                validateChain(chain)
            }

            override fun checkServerTrusted(
                chain: Array<out X509Certificate>?,
                authType: String?,
                socket: Socket?
            ) {
                validateChain(chain)
            }

            override fun checkServerTrusted(
                chain: Array<out X509Certificate>?,
                authType: String?,
                engine: SSLEngine?
            ) {
                validateChain(chain)
            }

            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()

            private fun validateChain(chain: Array<out X509Certificate>?) {
                val leaf = chain?.firstOrNull()
                    ?: throw CertificateException("Missing peer ephemeral X.509 certificate")
                leaf.checkValidity()
                val fp = certificateFingerprintSha256(leaf)
                if (expectedSinglePeerPin != null) {
                    if (fp != expectedSinglePeerPin) {
                        throw CertificateException(
                            "TLS peer certificate pin mismatch (expected=${expectedSinglePeerPin.take(12)}, got=${fp.take(12)})"
                        )
                    }
                    return
                }
                if (requirePinnedPeer && !pinnedPeerFingerprints.contains(fp)) {
                    throw CertificateException("Unauthorized peer certificate not pinned via SPAKE2: ${fp.take(12)}")
                }
            }
        }

        return SSLContext.getInstance("TLS").apply {
            init(arrayOf<KeyManager>(keyManager), arrayOf<TrustManager>(trustManager), SecureRandom())
        }
    }

    companion object {
        private const val ALIAS = "edgemesh"
        private val bcProvider = BouncyCastleProvider()

        fun generate(nodeId: String): EphemeralTlsIdentity {
            // Generate EC P-256 keypair & sign self-signed X.509v3 cert via BouncyCastle,
            // then re-hydrate both into platform-native KeyFactory / CertificateFactory instances
            // so Android Conscrypt (OpenSSLECPrivateKey) and JVM SunJSSE work natively in TLS 1.3.
            val kpg = KeyPairGenerator.getInstance("EC", bcProvider)
            kpg.initialize(ECGenParameterSpec("secp256r1"), SecureRandom())
            val bcKeyPair = kpg.generateKeyPair()

            val now = System.currentTimeMillis()
            val notBefore = Date(now - 60_000L)
            val notAfter = Date(now + 365L * 24L * 60L * 60L * 1000L)
            val serial = BigInteger(128, SecureRandom()).abs().add(BigInteger.ONE)
            val subject = X500Name("CN=EdgeMesh-$nodeId,O=EdgeMeshLocalCluster")

            val certBuilder = JcaX509v3CertificateBuilder(
                subject,
                serial,
                notBefore,
                notAfter,
                subject,
                bcKeyPair.public
            )
            certBuilder.addExtension(
                Extension.keyUsage,
                true,
                KeyUsage(KeyUsage.digitalSignature or KeyUsage.keyAgreement)
            )

            val signer = JcaContentSignerBuilder("SHA256withECDSA")
                .setProvider(bcProvider)
                .build(bcKeyPair.private)
            val holder = certBuilder.build(signer)

            val nativeCert = CertificateFactory.getInstance("X.509")
                .generateCertificate(ByteArrayInputStream(holder.encoded)) as X509Certificate
            val nativePrivateKey = KeyFactory.getInstance("EC")
                .generatePrivate(PKCS8EncodedKeySpec(bcKeyPair.private.encoded))

            val fp = certificateFingerprintSha256(nativeCert)
            return EphemeralTlsIdentity(
                nodeId = nodeId,
                privateKey = nativePrivateKey,
                certificate = nativeCert,
                fingerprintSha256 = fp
            )
        }

        fun certificateFingerprintSha256(cert: X509Certificate): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(cert.encoded)
            return digest.joinToString("") { "%02x".format(it) }
        }

        fun extractPeerFingerprint(socket: SSLSocket): String {
            val peerCert = socket.session.peerCertificates.firstOrNull() as? X509Certificate
                ?: throw CertificateException("Peer did not present X.509 certificate")
            return certificateFingerprintSha256(peerCert)
        }

        fun restore(
            nodeId: String,
            privateKeyBase64: String,
            certificateBase64: String,
            pinnedPeers: List<String> = emptyList()
        ): EphemeralTlsIdentity {
            val certBytes = Base64.getDecoder().decode(certificateBase64)
            val keyBytes = Base64.getDecoder().decode(privateKeyBase64)
            val nativeCert = CertificateFactory.getInstance("X.509")
                .generateCertificate(ByteArrayInputStream(certBytes)) as X509Certificate
            nativeCert.checkValidity()
            val nativeKey = KeyFactory.getInstance("EC")
                .generatePrivate(PKCS8EncodedKeySpec(keyBytes))
            val fp = certificateFingerprintSha256(nativeCert)
            return EphemeralTlsIdentity(nodeId, nativeKey, nativeCert, fp).also { id ->
                pinnedPeers.forEach { id.pinPeerFingerprint(it) }
            }
        }
    }
}
