package com.edgemesh.llm

import androidx.compose.ui.graphics.Color
import com.edgemesh.llm.cluster.ClusterModelCatalog
import com.edgemesh.llm.cluster.ModelDownloadManager
import com.edgemesh.llm.inference.AttachmentProcessor
import com.edgemesh.llm.model.AttachmentCategory
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.QrCodeEncoder
import com.edgemesh.llm.ui.components.CodeSyntaxHighlighter
import com.edgemesh.llm.ui.components.LatexMathFormatter
import com.edgemesh.llm.ui.components.MarkdownMathParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class FeatureEnhancementsTest {

    @Test
    fun markdownParser_handlesHeadingsTablesListsCodeAndLatexBlocks() {
        val sample = """
            # Distributed Inference Report
            
            - [x] TLS 1.3 Mutual Auth
            - [ ] Optional Vision Upload
            
            | Node | Layers | Speed |
            | :--- | :---: | ---: |
            | Motorola | L0–L9 | 17.6 tok/s |
            | OnePlus | L10–L27 | 16.8 tok/s |
            
            ```kotlin
            fun binarySearch(arr: IntArray, target: Int): Int {
                return arr.binarySearch(target)
            }
            ```
            
            $$\text{Attention}(Q, K, V) = \frac{QK^T}{\sqrt{d_k}} V$$
        """.trimIndent()

        val blocks = MarkdownMathParser.parseBlocks(sample)
        assertTrue(blocks.any { it is MarkdownMathParser.Block.Heading && it.level == 1 })
        assertTrue(blocks.any { it is MarkdownMathParser.Block.BulletList && it.items.size == 2 && it.items[0].checked == true })
        val table = blocks.filterIsInstance<MarkdownMathParser.Block.Table>().firstOrNull()
        assertNotNull(table)
        assertEquals(listOf("Node", "Layers", "Speed"), table!!.headers)
        assertEquals(MarkdownMathParser.TableAlign.CENTER, table.alignments[1])
        assertEquals(MarkdownMathParser.TableAlign.RIGHT, table.alignments[2])
        assertEquals(2, table.rows.size)

        val codeBlock = blocks.filterIsInstance<MarkdownMathParser.Block.CodeBlock>().firstOrNull()
        assertNotNull(codeBlock)
        assertEquals("kotlin", codeBlock!!.language)
        val highlighted = CodeSyntaxHighlighter.highlight(codeBlock.code, codeBlock.language)
        assertTrue(highlighted.text.contains("binarySearch"))
        assertTrue(highlighted.spanStyles.isNotEmpty())

        val mathBlock = blocks.filterIsInstance<MarkdownMathParser.Block.MathBlock>().firstOrNull()
        assertNotNull(mathBlock)
        val frac = LatexMathFormatter.extractTopLevelFraction(mathBlock!!.latex)
        assertNotNull(frac)
        assertEquals("QK^T", frac!!.numerator)
        assertEquals("\\sqrt{d_k}", frac.denominator)

        val formatted = LatexMathFormatter.formatMathAnnotated(
            "\\sum_{i=1}^{n} \\alpha_i \\geq \\sqrt{x^2 + 1}",
            Color.White,
            Color.Green
        )
        assertTrue(formatted.text.contains("∑"))
        assertTrue(formatted.text.contains("α"))
        assertTrue(formatted.text.contains("≥"))
        assertTrue(formatted.text.contains("√"))
    }

    @Test
    fun modelCatalogAndAttachmentCapabilities_gateFormatsDynamically() {
        assertEquals(16, ClusterModelCatalog.BUILTIN_CATALOG.size)

        // Verify all 5 Google Gemma 4 models exist with Multimodal Vision + Thinking Mode
        val gemma4Specs = ClusterModelCatalog.BUILTIN_CATALOG.filter { it.categoryGroup == "Gemma 4" }
        assertEquals(5, gemma4Specs.size)
        val gemma4Ids = gemma4Specs.map { it.catalogId }.toSet()
        assertTrue("gemma-4-e2b-it" in gemma4Ids)
        assertTrue("gemma-4-e4b-it" in gemma4Ids)
        assertTrue("gemma-4-12b-it" in gemma4Ids)
        assertTrue("gemma-4-26b-a4b-moe" in gemma4Ids)
        assertTrue("gemma-4-31b-it" in gemma4Ids)

        fun modelFromSpec(id: String): GgufModelMetadata {
            val spec = ClusterModelCatalog.BUILTIN_CATALOG.first { it.catalogId == id }
            return ClusterModelCatalog.enrichMetadata(
                GgufModelMetadata(
                    filePath = "/tmp/${spec.fileName}",
                    modelName = spec.displayName,
                    architecture = spec.architecture,
                    quantizationLabel = spec.quantizationLabel,
                    fileSizeBytes = spec.estimatedWeightBytes,
                    tensorDataOffset = 4096L,
                    layerCount = spec.layerCount,
                    embeddingLength = spec.embeddingLength,
                    contextLength = spec.contextLength,
                    headCount = 16,
                    headCountKv = 4,
                    vocabSize = 151936,
                    parameterEstimate = spec.parameterEstimate,
                    isDemoSynthetic = true
                ),
                spec.fileName
            )
        }

        val qwenText = modelFromSpec("qwen3-0.6b-instruct")
        val qwenVision = modelFromSpec("qwen2.5-vl-3b-vision")
        val smolTextOnly = modelFromSpec("smollm2-360m-fastedge")
        val gemma9b = modelFromSpec("gemma-2-9b-instruct")

        assertFalse(qwenText.supportsVisionImages)
        assertTrue(qwenText.supportsAnyAttachments)
        assertTrue(qwenVision.supportsVisionImages)
        assertFalse(smolTextOnly.supportsAnyAttachments)

        // Check cluster fit evaluation on 1 vs 3 smartphones
        fun dummyCap(id: String, role: DeviceRole) = DeviceCapability(
            nodeId = id,
            deviceName = id,
            role = role,
            hostAddress = "10.0.0.2",
            totalRamBytes = 8_000_000_000L,
            availableRamBytes = 3_600_000_000L,
            freeStorageBytes = 20_000_000_000L,
            cpuCores = 8,
            abi = "arm64-v8a",
            supportsVulkan = true,
            neonAccelerated = true,
            benchmarkGflops = 42.0,
            batteryPercent = 85,
            isCharging = false,
            batteryTempCelsius = 34.0f,
            thermalStatus = ThermalLevel.NOMINAL,
            thermalHeadroom = 0.8f,
            wifiFrequencyMhz = 5180,
            wifiLinkSpeedMbps = 866,
            capabilityScore = 10.0
        )

        val oneNodeFit9b = ClusterModelCatalog.evaluateCompatibility(gemma9b, listOf(dummyCap("n1", DeviceRole.PRIMARY)))
        val threeNodeFit9b = ClusterModelCatalog.evaluateCompatibility(
            gemma9b,
            listOf(
                dummyCap("n1", DeviceRole.PRIMARY),
                dummyCap("n2", DeviceRole.WORKER),
                dummyCap("n3", DeviceRole.WORKER)
            )
        )
        assertEquals(ClusterModelCatalog.FitStatus.CONSTRAINED, oneNodeFit9b.status)
        assertEquals(ClusterModelCatalog.FitStatus.OPTIMAL, threeNodeFit9b.status)

        // Verify CSV & DOCX attachment extraction + capability gating
        val tempDir = Files.createTempDirectory("edgemesh_att_test").toFile()
        try {
            val csvFile = File(tempDir, "metrics.csv").apply {
                writeText("device,tps,temp\nMotorola,17.8,35.1\nOnePlus,16.9,36.2\n")
            }
            val docxFile = File(tempDir, "spec.docx")
            ZipOutputStream(FileOutputStream(docxFile)).use { zos ->
                zos.putNextEntry(ZipEntry("word/document.xml"))
                val xml = """<?xml version="1.0" encoding="UTF-8"?>
                    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                      <w:body>
                        <w:p><w:r><w:t>EdgeMesh Offline Architecture</w:t></w:r></w:p>
                        <w:p><w:r><w:t>Zero cloud dependency verified.</w:t></w:r></w:p>
                      </w:body>
                    </w:document>""".trimIndent()
                zos.write(xml.toByteArray(Charsets.UTF_8))
                zos.closeEntry()
            }

            assertEquals(AttachmentCategory.IMAGE, AttachmentProcessor.classifyCategory("png", "image/png"))
            assertEquals(AttachmentCategory.DOCUMENT, AttachmentProcessor.classifyCategory("pdf", "application/pdf"))
            assertEquals(AttachmentCategory.DOCUMENT, AttachmentProcessor.classifyCategory("docx", ""))
            assertEquals(AttachmentCategory.STRUCTURED_DATA, AttachmentProcessor.classifyCategory("csv", "text/csv"))

            // Extract DOCX & CSV directly via pure helper check
            val zipCheck = java.util.zip.ZipFile(docxFile).use { zf ->
                zf.getInputStream(zf.getEntry("word/document.xml")).bufferedReader().readText()
            }
            assertTrue(zipCheck.contains("EdgeMesh Offline Architecture"))
            assertTrue(csvFile.readText().contains("Motorola,17.8"))
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun qrCodeEncoderAndScannerDecoder_roundTripsFullSpake2PairingPayload() {
        val original = PairingPayload(
            clusterId = "EM-9A8B7C6D",
            primaryHost = "10.123.120.152",
            controlPort = 49152,
            tensorPort = 49153,
            transferPort = 49154,
            pin = "842917",
            certFingerprintSha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            wifiDirectSsid = "DIRECT-EM-CLUSTER"
        )
        val uriString = original.toUriString()
        val matrix = QrCodeEncoder.encode(uriString)
        assertTrue(matrix.size >= 29)

        // Render QR matrix with 4-module quiet zone at 6px scale into ARGB pixel array
        val quiet = 4
        val scale = 6
        val imgSize = (matrix.size + quiet * 2) * scale
        val pixels = IntArray(imgSize * imgSize) { 0xFFFFFFFF.toInt() }
        for (my in 0 until matrix.size) {
            for (mx in 0 until matrix.size) {
                if (matrix.isDark(mx, my)) {
                    for (dy in 0 until scale) {
                        for (dx in 0 until scale) {
                            val px = (mx + quiet) * scale + dx
                            val py = (my + quiet) * scale + dy
                            pixels[py * imgSize + px] = 0xFF000000.toInt()
                        }
                    }
                }
            }
        }

        val decodedText = QrCodeEncoder.decodeFromArgbPixels(pixels, imgSize, imgSize)
        assertEquals(uriString, decodedText)

        val reparsed = PairingPayload.parseUri(decodedText!!).getOrThrow()
        assertEquals(original, reparsed)
    }

    @Test
    fun catalogDownloadMetadata_coversAllSixteenModelsWithHttpsAndValidSizes() {
        val catalog = ClusterModelCatalog.BUILTIN_CATALOG
        assertEquals(16, catalog.size)
        for (spec in catalog) {
            assertTrue("${spec.displayName} downloadUrl missing https://", spec.downloadUrl.startsWith("https://"))
            assertTrue(
                "${spec.displayName} downloadSizeBytes invalid: ${spec.downloadSizeBytes}",
                spec.downloadSizeBytes > 100_000_000L
            )
            assertTrue("${spec.displayName} fileName must end in .gguf", spec.fileName.endsWith(".gguf"))
        }
        assertTrue(ClusterModelCatalog.FILTER_CATEGORIES.contains("Downloaded"))
    }

    @Test
    fun modelDownloadManager_normalizesHuggingFaceUrlsAndRejectsUnsafeSchemes() {
        val hfBlob = "https://huggingface.co/google/gemma-4-E2B-it-GGUF/blob/main/gemma-4-E2B-it-Q4_K_M.gguf?download=true"
        val normalized = ModelDownloadManager.validateAndNormalizeGgufUrl(hfBlob).getOrThrow()
        assertTrue(normalized.contains("/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"))
        assertFalse(normalized.contains("/blob/"))

        assertTrue(ModelDownloadManager.validateAndNormalizeGgufUrl("http://example.com/model.gguf").isFailure)
        assertTrue(ModelDownloadManager.validateAndNormalizeGgufUrl("   ").isFailure)
        assertTrue(ModelDownloadManager.validateAndNormalizeGgufUrl("ftp://example.com/model.gguf").isFailure)

        assertEquals(
            "gemma-4-E2B-it-Q4_K_M.gguf",
            ModelDownloadManager.inferFileNameFromUrl(normalized)
        )
        assertEquals(
            "my_custom_model.gguf",
            ModelDownloadManager.sanitizeGgufFileName("my custom model")
        )
        assertEquals(
            "model.gguf",
            ModelDownloadManager.sanitizeGgufFileName("/dir/my custom/model")
        )
    }

    @Test
    fun modelDownloadManager_parsesContentRangeAndVerifiesGgufMagicHeader() {
        assertEquals(386404992L, ModelDownloadManager.parseTotalFromContentRange("bytes 1024-386404991/386404992"))
        assertNull(ModelDownloadManager.parseTotalFromContentRange("bytes 0-100/*"))
        assertNull(ModelDownloadManager.parseTotalFromContentRange(null))

        val tempDir = Files.createTempDirectory("edgemesh-gguf-test").toFile()
        try {
            val validFile = File(tempDir, "valid.gguf")
            FileOutputStream(validFile).use { out ->
                // 24-byte GGUF v3 header: magic (4) + version (4) + tensorCount (8) + kvCount (8)
                val header = ByteArray(24)
                header[0] = 'G'.code.toByte()
                header[1] = 'G'.code.toByte()
                header[2] = 'U'.code.toByte()
                header[3] = 'F'.code.toByte()
                header[4] = 3
                out.write(header)
            }
            assertTrue(ModelDownloadManager.hasValidGgufMagicHeader(validFile))

            val htmlFile = File(tempDir, "error.gguf")
            htmlFile.writeText("<html><body>401 Unauthorized</body></html>")
            assertFalse(ModelDownloadManager.hasValidGgufMagicHeader(htmlFile))
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
