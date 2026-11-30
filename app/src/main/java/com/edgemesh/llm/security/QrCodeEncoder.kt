package com.edgemesh.llm.security

import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.EncodeHintType
import com.google.zxing.RGBLuminanceSource
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeReader
import com.google.zxing.qrcode.QRCodeWriter
import com.google.zxing.qrcode.decoder.ErrorCorrectionLevel

/**
 * Standards-compliant ISO/IEC 18004 QR Code encoder & offline bitmap decoder (Error Correction Level M).
 * Powers zero-touch Primary -> Supporting Device pairing over TLS 1.3 + SPAKE2 completely offline.
 */
object QrCodeEncoder {

    data class QrMatrix(val size: Int, val modules: BooleanArray) {
        fun isDark(x: Int, y: Int): Boolean = modules[y * size + x]
    }

    fun encode(text: String): QrMatrix {
        val hints = mapOf(
            EncodeHintType.CHARACTER_SET to "UTF-8",
            EncodeHintType.ERROR_CORRECTION to ErrorCorrectionLevel.M,
            EncodeHintType.MARGIN to 0
        )
        val bitMatrix = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, 0, 0, hints)
        val w = bitMatrix.width
        val h = bitMatrix.height
        val size = maxOf(w, h)
        val modules = BooleanArray(size * size)
        for (y in 0 until h) {
            for (x in 0 until w) {
                modules[y * size + x] = bitMatrix.get(x, y)
            }
        }
        return QrMatrix(size, modules)
    }

    /**
     * Decodes a QR code string offline from ARGB pixel buffer (used for image-based QR scan & round-trip tests).
     */
    fun decodeFromArgbPixels(pixels: IntArray, width: Int, height: Int): String? {
        return runCatching {
            val source = RGBLuminanceSource(width, height, pixels)
            val bitmap = BinaryBitmap(HybridBinarizer(source))
            val hints = mapOf(
                DecodeHintType.CHARACTER_SET to "UTF-8",
                DecodeHintType.TRY_HARDER to true
            )
            QRCodeReader().decode(bitmap, hints).text
        }.getOrNull()
    }
}
