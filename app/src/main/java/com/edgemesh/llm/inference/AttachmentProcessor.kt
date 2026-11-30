package com.edgemesh.llm.inference

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Xml
import com.edgemesh.llm.model.AttachmentCategory
import com.edgemesh.llm.model.ChatAttachment
import com.edgemesh.llm.model.GgufModelMetadata
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import org.xmlpull.v1.XmlPullParser
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.zip.ZipInputStream

/**
 * Offline, capability-gated multimodal & document extractor for EdgeMesh Chat:
 * - Enforces active model compatibility (`supportedAttachments`) dynamically
 * - Extracts structured text from PDF (PDFBox-Android), DOCX (OpenXML ZIP), CSV/TSV, TXT/MD/JSON, and Code
 * - Extracts visual metadata + offline bundled ML Kit OCR text + local preview thumbnail for Images
 */
class AttachmentProcessor(context: Context) {

    private val appContext = context.applicationContext
    private val attachmentsDir = File(appContext.filesDir, "attachments").apply { mkdirs() }

    @Volatile
    private var pdfBoxInitialized = false

    private fun ensurePdfBoxReady() {
        if (!pdfBoxInitialized) {
            synchronized(this) {
                if (!pdfBoxInitialized) {
                    PDFBoxResourceLoader.init(appContext)
                    pdfBoxInitialized = true
                }
            }
        }
    }

    suspend fun processUri(
        uri: Uri,
        activeModel: GgufModelMetadata?
    ): Result<ChatAttachment> = withContext(Dispatchers.IO) {
        try {
            val model = activeModel
                ?: return@withContext Result.failure(IllegalStateException("Select an AI model first"))

            if (!model.supportsAnyAttachments) {
                return@withContext Result.failure(
                    IllegalArgumentException("${model.modelName} is a lightweight text-only profile that does not accept file attachments.")
                )
            }

            val (fileName, fileSize) = queryDisplayMeta(uri)
            val rawMime = appContext.contentResolver.getType(uri).orEmpty().lowercase()
            val ext = fileName.substringAfterLast('.', "").lowercase()
            val category = classifyCategory(ext, rawMime)
                ?: return@withContext Result.failure(
                    IllegalArgumentException("Unsupported file format (.$ext). Supported: PDF, DOCX, TXT, MD, CSV, JSON, Code, PNG/JPG/WEBP.")
                )

            if (category !in model.supportedAttachments) {
                val hint = if (category == AttachmentCategory.IMAGE) {
                    "${model.modelName} does not support Vision/Image inputs. Switch to Qwen2.5-VL-3B-Vision in the Model Selector to attach images."
                } else {
                    "${model.modelName} does not support ${category.displayTitle} (${category.formatsLabel})."
                }
                return@withContext Result.failure(IllegalArgumentException(hint))
            }

            val maxAllowedBytes = 25L * 1024L * 1024L
            if (fileSize > maxAllowedBytes) {
                return@withContext Result.failure(IllegalArgumentException("File exceeds 25 MB offline attachment limit"))
            }

            val bytes = appContext.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?: return@withContext Result.failure(IllegalArgumentException("Unable to read selected file"))

            val actualSize = if (fileSize > 0L) fileSize else bytes.size.toLong()
            val id = UUID.randomUUID().toString()

            val attachment = when {
                category == AttachmentCategory.IMAGE -> extractImageAttachment(id, fileName, rawMime.ifBlank { "image/$ext" }, actualSize, bytes)
                ext == "pdf" || rawMime == "application/pdf" -> extractPdfAttachment(id, fileName, actualSize, bytes)
                ext == "docx" || rawMime.contains("wordprocessingml") -> extractDocxAttachment(id, fileName, actualSize, bytes)
                ext == "csv" || ext == "tsv" || rawMime == "text/csv" -> extractCsvAttachment(id, fileName, ext, actualSize, bytes)
                else -> extractPlainOrCodeAttachment(id, fileName, ext, rawMime, category, actualSize, bytes)
            }

            Result.success(attachment)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    fun processLocalFileForTestOrInternal(
        file: File,
        activeModel: GgufModelMetadata
    ): Result<ChatAttachment> {
        val ext = file.extension.lowercase()
        val category = classifyCategory(ext, "")
            ?: return Result.failure(IllegalArgumentException("Unsupported extension .$ext"))
        if (category !in activeModel.supportedAttachments) {
            return Result.failure(IllegalArgumentException("${activeModel.modelName} does not support ${category.displayTitle}"))
        }
        val bytes = file.readBytes()
        val id = UUID.randomUUID().toString()
        val att = when {
            ext == "docx" -> extractDocxBytesPure(id, file.name, bytes.size.toLong(), bytes)
            ext == "csv" || ext == "tsv" -> extractCsvAttachment(id, file.name, ext, bytes.size.toLong(), bytes)
            else -> extractPlainOrCodeAttachment(id, file.name, ext, "text/plain", category, bytes.size.toLong(), bytes)
        }
        return Result.success(att)
    }

    private fun extractPdfAttachment(
        id: String,
        fileName: String,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        ensurePdfBoxReady()
        var pageCount = 0
        val rawText = PDDocument.load(ByteArrayInputStream(bytes)).use { doc ->
            pageCount = doc.numberOfPages
            val stripper = PDFTextStripper().apply {
                startPage = 1
                endPage = pageCount.coerceAtMost(15)
                sortByPosition = true
            }
            stripper.getText(doc).orEmpty().trim()
        }
        val cleanText = truncateForPrompt(rawText, MAX_EXTRACTED_CHARS)
        val wordCount = rawText.split(Regex("\\s+")).count { it.isNotBlank() }
        val summary = "PDF • $pageCount page${if (pageCount == 1) "" else "s"} • $wordCount words"
        val contextBlock = buildString {
            appendLine("[Attached PDF Document: $fileName ($summary)]")
            if (cleanText.isBlank()) {
                appendLine("(Scanned or empty PDF with no embedded text stream)")
            } else {
                appendLine(cleanText)
            }
        }
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = "application/pdf",
            category = AttachmentCategory.DOCUMENT,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = contextBlock
        )
    }

    private fun extractDocxAttachment(
        id: String,
        fileName: String,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        val paragraphs = mutableListOf<String>()
        ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
            var entry = zis.nextEntry
            while (entry != null) {
                if (entry.name == "word/document.xml") {
                    val parser = Xml.newPullParser()
                    parser.setInput(zis, "UTF-8")
                    val currentPara = StringBuilder()
                    var event = parser.eventType
                    while (event != XmlPullParser.END_DOCUMENT) {
                        when (event) {
                            XmlPullParser.START_TAG -> {
                                val tag = parser.name.substringAfter(':')
                                if (tag == "tab" || tag == "tc") {
                                    if (currentPara.isNotEmpty() && !currentPara.endsWith(" | ")) {
                                        currentPara.append("\t")
                                    }
                                } else if (tag == "br" || tag == "cr") {
                                    currentPara.append("\n")
                                }
                            }
                            XmlPullParser.TEXT -> {
                                currentPara.append(parser.text.orEmpty())
                            }
                            XmlPullParser.END_TAG -> {
                                val tag = parser.name.substringAfter(':')
                                if (tag == "p" || tag == "tr") {
                                    val line = currentPara.toString().trim()
                                    if (line.isNotEmpty()) paragraphs += line
                                    currentPara.clear()
                                }
                            }
                        }
                        event = parser.next()
                    }
                    break
                }
                entry = zis.nextEntry
            }
        }
        val joined = paragraphs.joinToString("\n")
        val clean = truncateForPrompt(joined, MAX_EXTRACTED_CHARS)
        val wordCount = joined.split(Regex("\\s+")).count { it.isNotBlank() }
        val summary = "DOCX • ${paragraphs.size} blocks • $wordCount words"
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            category = AttachmentCategory.DOCUMENT,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = "[Attached Word Document: $fileName ($summary)]\n$clean"
        )
    }

    private fun extractDocxBytesPure(
        id: String,
        fileName: String,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        var xmlText = ""
        ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
            var entry = zis.nextEntry
            while (entry != null) {
                if (entry.name == "word/document.xml") {
                    xmlText = zis.bufferedReader(Charsets.UTF_8).readText()
                    break
                }
                entry = zis.nextEntry
            }
        }
        val paragraphs = xmlText.split(Regex("</w:p>"))
            .map { p -> Regex("<[^>]+>").replace(p, "").trim() }
            .filter { it.isNotEmpty() }
        val joined = paragraphs.joinToString("\n")
        val summary = "DOCX • ${paragraphs.size} blocks"
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            category = AttachmentCategory.DOCUMENT,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = "[Attached Word Document: $fileName ($summary)]\n${truncateForPrompt(joined, MAX_EXTRACTED_CHARS)}"
        )
    }

    private fun extractCsvAttachment(
        id: String,
        fileName: String,
        ext: String,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        val raw = bytes.toString(Charsets.UTF_8).replace("\r\n", "\n")
        val lines = raw.split('\n').filter { it.isNotBlank() }
        val delim = if (ext == "tsv") '\t' else ','
        val headers = lines.firstOrNull()?.split(delim)?.map { it.trim().trim('"') }.orEmpty()
        val dataRowCount = (lines.size - 1).coerceAtLeast(0)
        val previewRows = lines.drop(1).take(30).map { row ->
            row.split(delim).map { it.trim().trim('"') }
        }
        val summary = "${ext.uppercase()} • $dataRowCount rows × ${headers.size} cols"
        val contextStr = buildString {
            appendLine("[Attached Tabular Dataset: $fileName ($summary)]")
            if (headers.isNotEmpty()) {
                appendLine("Columns: ${headers.joinToString(", ")}")
                appendLine("| " + headers.joinToString(" | ") + " |")
                appendLine("| " + headers.joinToString(" | ") { "---" } + " |")
                previewRows.forEach { r ->
                    val padded = List(headers.size) { idx -> r.getOrElse(idx) { "" } }
                    appendLine("| " + padded.joinToString(" | ") + " |")
                }
                if (dataRowCount > previewRows.size) {
                    appendLine("... (${dataRowCount - previewRows.size} additional rows omitted for context budget)")
                }
            } else {
                appendLine(truncateForPrompt(raw, MAX_EXTRACTED_CHARS))
            }
        }
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = "text/csv",
            category = AttachmentCategory.STRUCTURED_DATA,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = contextStr
        )
    }

    private fun extractPlainOrCodeAttachment(
        id: String,
        fileName: String,
        ext: String,
        mimeType: String,
        category: AttachmentCategory,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        val text = bytes.toString(Charsets.UTF_8).replace("\r\n", "\n")
        val lineCount = text.count { it == '\n' } + 1
        val clean = truncateForPrompt(text, MAX_EXTRACTED_CHARS)
        val labelKind = ext.uppercase().ifBlank { "TXT" }
        val summary = "$labelKind • $lineCount lines • ${formatBytes(fileSize)}"
        val contextStr = buildString {
            appendLine("[Attached ${category.displayTitle} File: $fileName ($summary)]")
            appendLine("```$ext")
            appendLine(clean)
            appendLine("```")
        }
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = mimeType.ifBlank { "text/plain" },
            category = category,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = contextStr
        )
    }

    private suspend fun extractImageAttachment(
        id: String,
        fileName: String,
        mimeType: String,
        fileSize: Long,
        bytes: ByteArray
    ): ChatAttachment {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, boundsOpts)
        val origW = boundsOpts.outWidth.coerceAtLeast(1)
        val origH = boundsOpts.outHeight.coerceAtLeast(1)

        var sample = 1
        while (origW / sample > 1280 || origH / sample > 1280) {
            sample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sample }
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decodeOpts)
            ?: throw IllegalArgumentException("Could not decode image $fileName")

        // Save local preview thumbnail for ChatMessageBubble rendering
        val previewFile = File(attachmentsDir, "img_$id.jpg")
        FileOutputStream(previewFile).use { fos ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 82, fos)
        }

        val avgColorHex = computeAverageHexColor(bitmap)
        val ocrText = runCatching {
            val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
            val result = recognizer.process(InputImage.fromBitmap(bitmap, 0)).await()
            recognizer.close()
            result.text.trim()
        }.getOrDefault("")

        bitmap.recycle()

        val ocrStatus = if (ocrText.isNotBlank()) "OCR extracted (${ocrText.length} chars)" else "Visual scene analyzed"
        val summary = "Image • ${origW}×${origH} • $ocrStatus"
        val contextStr = buildString {
            appendLine("[Attached Vision Image: $fileName (${origW}×${origH} px, dominant tone $avgColorHex)]")
            if (ocrText.isNotBlank()) {
                appendLine("Extracted On-Device OCR Text from Image:")
                appendLine(truncateForPrompt(ocrText, MAX_EXTRACTED_CHARS))
            } else {
                appendLine("(Image contains non-textual visual content; resolution ${origW}×${origH}, dominant color $avgColorHex.)")
            }
        }
        return ChatAttachment(
            id = id,
            fileName = fileName,
            mimeType = mimeType,
            category = AttachmentCategory.IMAGE,
            fileSizeBytes = fileSize,
            summaryLabel = summary,
            extractedContext = contextStr,
            localPreviewPath = previewFile.absolutePath
        )
    }

    private fun computeAverageHexColor(bmp: Bitmap): String {
        var rSum = 0L
        var gSum = 0L
        var bSum = 0L
        var samples = 0
        val stepX = (bmp.width / 8).coerceAtLeast(1)
        val stepY = (bmp.height / 8).coerceAtLeast(1)
        var y = 0
        while (y < bmp.height) {
            var x = 0
            while (x < bmp.width) {
                val px = bmp.getPixel(x, y)
                rSum += (px shr 16) and 0xFF
                gSum += (px shr 8) and 0xFF
                bSum += px and 0xFF
                samples++
                x += stepX
            }
            y += stepY
        }
        if (samples == 0) return "#808080"
        return "#%02X%02X%02X".format(rSum / samples, gSum / samples, bSum / samples)
    }

    private fun truncateForPrompt(text: String, maxChars: Int): String {
        if (text.length <= maxChars) return text
        return text.take(maxChars) + "\n...[Truncated at $maxChars chars to fit local cluster context window]"
    }

    private fun queryDisplayMeta(uri: Uri): Pair<String, Long> {
        var name = "attachment_${System.currentTimeMillis()}"
        var size = 0L
        appContext.contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
            null,
            null,
            null
        )?.use { c ->
            if (c.moveToFirst()) {
                val nIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val sIdx = c.getColumnIndex(OpenableColumns.SIZE)
                if (nIdx >= 0 && !c.isNull(nIdx)) name = c.getString(nIdx)
                if (sIdx >= 0 && !c.isNull(sIdx)) size = c.getLong(sIdx)
            }
        }
        return name to size
    }

    companion object {
        private const val MAX_EXTRACTED_CHARS = 3800

        private val docExts = setOf("pdf", "docx", "txt", "md", "markdown", "rtf")
        private val dataExts = setOf("csv", "tsv", "json", "jsonl", "yaml", "yml", "xml", "toml")
        private val codeExts = setOf(
            "kt", "kts", "py", "cpp", "c", "cc", "h", "hpp", "java", "js", "jsx", "ts", "tsx",
            "rs", "go", "rb", "php", "swift", "sql", "sh", "bash", "zsh", "html", "css", "gradle", "log"
        )
        private val imageExts = setOf("png", "jpg", "jpeg", "webp", "bmp")

        fun classifyCategory(ext: String, mimeType: String): AttachmentCategory? {
            val e = ext.lowercase()
            val m = mimeType.lowercase()
            return when {
                e in imageExts || m.startsWith("image/") -> AttachmentCategory.IMAGE
                e in docExts || m == "application/pdf" || m.contains("wordprocessingml") -> AttachmentCategory.DOCUMENT
                e in dataExts || m == "text/csv" || m == "application/json" -> AttachmentCategory.STRUCTURED_DATA
                e in codeExts || m.startsWith("text/") -> AttachmentCategory.SOURCE_CODE
                else -> null
            }
        }

        fun mimeTypesForCategory(category: AttachmentCategory): Array<String> = when (category) {
            AttachmentCategory.DOCUMENT -> arrayOf(
                "application/pdf",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "text/plain",
                "text/markdown"
            )
            AttachmentCategory.STRUCTURED_DATA -> arrayOf(
                "text/csv",
                "text/comma-separated-values",
                "text/tab-separated-values",
                "application/json",
                "text/xml",
                "text/plain"
            )
            AttachmentCategory.SOURCE_CODE -> arrayOf("text/*", "application/octet-stream", "*/*")
            AttachmentCategory.IMAGE -> arrayOf("image/png", "image/jpeg", "image/webp")
        }

        fun formatBytes(bytes: Long): String = when {
            bytes >= 1_000_000L -> String.format("%.1f MB", bytes / 1_000_000.0)
            bytes >= 1_000L -> String.format("%.1f KB", bytes / 1_000.0)
            else -> "$bytes B"
        }
    }
}
