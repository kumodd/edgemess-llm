package com.edgemesh.llm.security

import kotlinx.serialization.Serializable
import java.net.URLDecoder
import java.net.URLEncoder
import java.security.SecureRandom

/**
 * Out-of-band QR / 6-digit PIN pairing payload advertised by the Primary Device.
 */
@Serializable
data class PairingPayload(
    val clusterId: String,
    val primaryHost: String,
    val controlPort: Int = DEFAULT_CONTROL_PORT,
    val tensorPort: Int = DEFAULT_TENSOR_PORT,
    val transferPort: Int = DEFAULT_TRANSFER_PORT,
    val pin: String,
    val certFingerprintSha256: String,
    val wifiDirectSsid: String = "",
    val wifiDirectPassphrase: String = "",
    val wifiDirectHost: String = ""
) {
    fun toUriString(): String {
        fun enc(v: String) = URLEncoder.encode(v, "UTF-8")
        return buildString {
            append("edgemesh://pair?v=1")
            append("&c=").append(enc(clusterId))
            append("&h=").append(enc(primaryHost))
            append("&cp=").append(controlPort)
            append("&tp=").append(tensorPort)
            append("&mp=").append(transferPort)
            append("&p=").append(enc(pin))
            append("&fp=").append(enc(certFingerprintSha256))
            if (wifiDirectSsid.isNotBlank()) {
                append("&s=").append(enc(wifiDirectSsid))
            }
            if (wifiDirectPassphrase.isNotBlank()) {
                append("&wp=").append(enc(wifiDirectPassphrase))
            }
            if (wifiDirectHost.isNotBlank()) {
                append("&ph=").append(enc(wifiDirectHost))
            }
        }
    }

    companion object {
        const val DEFAULT_CONTROL_PORT = 49152
        const val DEFAULT_TENSOR_PORT = 49153
        const val DEFAULT_TRANSFER_PORT = 49154

        fun generatePin(): String {
            val num = SecureRandom().nextInt(1_000_000)
            return "%06d".format(num)
        }

        fun generateClusterId(): String {
            val bytes = ByteArray(4)
            SecureRandom().nextBytes(bytes)
            return "EM-" + bytes.joinToString("") { "%02X".format(it) }
        }

        fun parseUri(uri: String): Result<PairingPayload> {
            val trimmed = uri.trim()
            if (!trimmed.startsWith("edgemesh://pair?")) {
                return Result.failure(IllegalArgumentException("Invalid EdgeMesh pairing URI"))
            }
            val query = trimmed.substringAfter("?")
            val params = query.split("&").mapNotNull { kv ->
                val idx = kv.indexOf('=')
                if (idx <= 0) null
                else kv.substring(0, idx) to URLDecoder.decode(kv.substring(idx + 1), "UTF-8")
            }.toMap()

            val clusterId = params["c"] ?: return Result.failure(IllegalArgumentException("Missing clusterId"))
            val host = params["h"] ?: return Result.failure(IllegalArgumentException("Missing primaryHost"))
            val pin = params["p"] ?: return Result.failure(IllegalArgumentException("Missing pairing PIN"))
            val fp = params["fp"] ?: return Result.failure(IllegalArgumentException("Missing TLS cert pin"))

            return Result.success(
                PairingPayload(
                    clusterId = clusterId,
                    primaryHost = host,
                    controlPort = params["cp"]?.toIntOrNull() ?: DEFAULT_CONTROL_PORT,
                    tensorPort = params["tp"]?.toIntOrNull() ?: DEFAULT_TENSOR_PORT,
                    transferPort = params["mp"]?.toIntOrNull() ?: DEFAULT_TRANSFER_PORT,
                    pin = pin,
                    certFingerprintSha256 = fp,
                    wifiDirectSsid = params["s"].orEmpty(),
                    wifiDirectPassphrase = params["wp"].orEmpty(),
                    wifiDirectHost = params["ph"].orEmpty()
                )
            )
        }
    }
}
