package com.edgemesh.llm.cluster

import android.content.Context
import android.util.Log
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.DownloadStatus
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ModelDownloadProgress
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentHashMap

/**
 * Resumable HTTPS Model Downloader for `.gguf` open-weight files:
 * - Explicit user-initiated downloads ONLY (offline inference & P2P traffic remain 100% internet-free)
 * - Supports HTTP Range resumption via `.part` files, cross-host Hugging Face CDN redirects,
 *   storage space pre-flight checks, Pause/Resume/Cancel/Delete, and GGUF magic/header verification.
 */
class ModelDownloadManager(
    context: Context,
    private val partitioner: ModelPartitioner,
    private val scope: CoroutineScope
) {
    private val appContext = context.applicationContext

    private val _downloads = MutableStateFlow<Map<String, ModelDownloadProgress>>(emptyMap())
    val downloads: StateFlow<Map<String, ModelDownloadProgress>> = _downloads.asStateFlow()

    private val activeJobs = ConcurrentHashMap<String, Job>()
    private val pauseRequested = ConcurrentHashMap.newKeySet<String>()
    private val cancelRequested = ConcurrentHashMap.newKeySet<String>()

    init {
        restorePartialDownloads()
    }

    /**
     * Scans saved partial `.part` files at startup so interrupted downloads offer 1-tap **Resume**.
     */
    fun restorePartialDownloads() {
        val parts = partitioner.modelsDir.listFiles { f ->
            f.isFile && f.name.endsWith(".gguf.part", ignoreCase = true) && f.length() > 0L
        }.orEmpty()
        if (parts.isEmpty()) return

        val restored = mutableMapOf<String, ModelDownloadProgress>()
        for (part in parts) {
            val baseName = part.name.removeSuffix(".part")
            val spec = ClusterModelCatalog.BUILTIN_CATALOG.firstOrNull {
                it.fileName.equals(baseName, ignoreCase = true) ||
                    it.extraDownloadParts.any { ep -> ep.fileName.equals(baseName, ignoreCase = true) }
            }
            val key = spec?.catalogId ?: "custom-${baseName.lowercase()}"
            val destFile = File(partitioner.modelsDir, spec?.fileName ?: baseName)
            val existingAll = if (spec != null) {
                val allNames = listOf(spec.fileName) + spec.extraDownloadParts.map { it.fileName }
                allNames.sumOf { fn ->
                    val f = File(partitioner.modelsDir, fn)
                    val pf = File(partitioner.modelsDir, "$fn.part")
                    when {
                        f.exists() && f.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES -> f.length()
                        pf.exists() -> pf.length()
                        else -> 0L
                    }
                }
            } else {
                part.length()
            }
            restored[key] = ModelDownloadProgress(
                catalogId = key,
                filePath = destFile.absolutePath,
                modelName = spec?.displayName ?: baseName.removeSuffix(".gguf"),
                status = DownloadStatus.PAUSED,
                bytesDownloaded = existingAll,
                totalBytes = spec?.downloadSizeBytes ?: 0L,
                speedBytesPerSec = 0L
            )
        }
        _downloads.update { current -> restored + current }
    }

    fun startCatalogDownload(
        model: GgufModelMetadata,
        bearerToken: String? = null,
        autoSwitchOnComplete: Boolean = false,
        onCompleted: suspend (GgufModelMetadata, Boolean) -> Unit,
        onFailed: suspend (String) -> Unit
    ) {
        val key = model.catalogId.ifBlank { "custom-${File(model.filePath).name.lowercase()}" }
        val url = model.downloadUrl.trim()
        if (url.isBlank()) {
            scope.launch { onFailed("No download URL configured for ${model.modelName}. Use Import .gguf or Download URL.") }
            return
        }

        // Canonical target file (never overwrite unrelated names, match catalog fileName when known)
        val spec = ClusterModelCatalog.BUILTIN_CATALOG.firstOrNull { it.catalogId == model.catalogId }
        val targetFile = if (spec != null) {
            File(partitioner.modelsDir, spec.fileName)
        } else {
            File(model.filePath)
        }

        launchResumableDownload(
            key = key,
            modelName = model.modelName,
            rawUrl = url,
            destFile = targetFile,
            expectedTotalBytes = model.downloadSizeBytes.takeIf { it > 0L } ?: (spec?.downloadSizeBytes ?: 0L),
            extraParts = spec?.extraDownloadParts.orEmpty(),
            bearerToken = bearerToken,
            autoSwitchOnComplete = autoSwitchOnComplete,
            onCompleted = onCompleted,
            onFailed = onFailed
        )
    }

    fun startCustomUrlDownload(
        rawUrl: String,
        customFileName: String? = null,
        bearerToken: String? = null,
        autoSwitchOnComplete: Boolean = true,
        onCompleted: suspend (GgufModelMetadata, Boolean) -> Unit,
        onFailed: suspend (String) -> Unit
    ) {
        val normalizedRes = validateAndNormalizeGgufUrl(rawUrl)
        val normalizedUrl = normalizedRes.getOrElse { err ->
            scope.launch { onFailed(err.message ?: "Invalid download URL") }
            return
        }
        val inferredName = sanitizeGgufFileName(
            customFileName?.takeIf { it.isNotBlank() } ?: inferFileNameFromUrl(normalizedUrl)
        )
        val destFile = File(partitioner.modelsDir, inferredName)
        val key = ClusterModelCatalog.BUILTIN_CATALOG
            .firstOrNull { it.fileName.equals(inferredName, ignoreCase = true) }
            ?.catalogId ?: "custom-${inferredName.lowercase()}"
        val displayName = inferredName.removeSuffix(".gguf")

        launchResumableDownload(
            key = key,
            modelName = displayName,
            rawUrl = normalizedUrl,
            destFile = destFile,
            expectedTotalBytes = 0L,
            bearerToken = bearerToken,
            autoSwitchOnComplete = autoSwitchOnComplete,
            onCompleted = onCompleted,
            onFailed = onFailed
        )
    }

    private fun launchResumableDownload(
        key: String,
        modelName: String,
        rawUrl: String,
        destFile: File,
        expectedTotalBytes: Long,
        extraParts: List<ClusterModelCatalog.DownloadPartSpec> = emptyList(),
        bearerToken: String?,
        autoSwitchOnComplete: Boolean,
        onCompleted: suspend (GgufModelMetadata, Boolean) -> Unit,
        onFailed: suspend (String) -> Unit
    ) {
        val normalizedUrl = validateAndNormalizeGgufUrl(rawUrl).getOrElse { err ->
            scope.launch { onFailed(err.message ?: "Invalid HTTPS model URL") }
            return
        }

        if (activeJobs[key]?.isActive == true) {
            return
        }
        pauseRequested.remove(key)
        cancelRequested.remove(key)

        val primarySize = (expectedTotalBytes - extraParts.sumOf { it.sizeBytes }).coerceAtLeast(0L)
        val allParts = listOf(
            ClusterModelCatalog.DownloadPartSpec(
                fileName = destFile.name,
                downloadUrl = normalizedUrl,
                sizeBytes = primarySize
            )
        ) + extraParts
        val combinedExpectedBytes = if (extraParts.isNotEmpty()) {
            allParts.sumOf { it.sizeBytes }.coerceAtLeast(expectedTotalBytes)
        } else {
            expectedTotalBytes
        }

        val job = scope.launch(Dispatchers.IO) {
            val partFile = File(destFile.parentFile, "${destFile.name}.part")
            val existingAllBytes = allParts.sumOf { p ->
                val df = File(destFile.parentFile, p.fileName)
                val pf = File(destFile.parentFile, "${p.fileName}.part")
                when {
                    df.exists() && df.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES -> df.length()
                    pf.exists() -> pf.length()
                    else -> 0L
                }
            }
            updateDownloadState(
                key,
                ModelDownloadProgress(
                    catalogId = key,
                    filePath = destFile.absolutePath,
                    modelName = modelName,
                    status = DownloadStatus.DOWNLOADING,
                    bytesDownloaded = existingAllBytes,
                    totalBytes = combinedExpectedBytes,
                    autoSwitchOnComplete = autoSwitchOnComplete
                )
            )

            try {
                // Storage pre-flight check (keep at least 150 MB headroom on device)
                val freeBytes = partitioner.getFreeModelStorageBytes()
                val remainingEstimate = (combinedExpectedBytes - existingAllBytes).coerceAtLeast(0L)
                if (combinedExpectedBytes > 0L && freeBytes in 1L until (remainingEstimate + 150_000_000L)) {
                    throw IllegalStateException(
                        "Insufficient storage: needs ${ShardPlanner.formatGb(remainingEstimate)} free (+150 MB buffer), ${ShardPlanner.formatGb(freeBytes)} available."
                    )
                }

                var completedPartsBytes = 0L
                for ((idx, specPart) in allParts.withIndex()) {
                    val pUrl = validateAndNormalizeGgufUrl(specPart.downloadUrl).getOrThrow()
                    val pDest = File(destFile.parentFile, specPart.fileName)
                    val pPart = File(destFile.parentFile, "${specPart.fileName}.part")

                    if (pDest.exists() && pDest.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES && hasValidGgufMagicHeader(pDest)) {
                        completedPartsBytes += pDest.length()
                        continue
                    }

                    val pTotal = downloadToPartWithResume(
                        key = key,
                        modelName = if (allParts.size > 1) "$modelName (${idx + 1}/${allParts.size})" else modelName,
                        urlString = pUrl,
                        partFile = pPart,
                        destFile = destFile,
                        knownTotalBytes = specPart.sizeBytes,
                        progressOffsetBytes = completedPartsBytes,
                        combinedTotalBytes = combinedExpectedBytes,
                        bearerToken = bearerToken?.trim()?.takeIf { it.isNotBlank() },
                        autoSwitchOnComplete = autoSwitchOnComplete
                    )

                    updateDownloadState(
                        key,
                        ModelDownloadProgress(
                            catalogId = key,
                            filePath = destFile.absolutePath,
                            modelName = modelName,
                            status = DownloadStatus.VERIFYING,
                            bytesDownloaded = completedPartsBytes + pPart.length(),
                            totalBytes = combinedExpectedBytes.coerceAtLeast(completedPartsBytes + pTotal),
                            autoSwitchOnComplete = autoSwitchOnComplete
                        )
                    )

                    if (!hasValidGgufMagicHeader(pPart)) {
                        pPart.delete()
                        throw IllegalStateException("Downloaded file is not a valid GGUF binary (missing 'GGUF' magic header)")
                    }
                    if (pDest.exists()) {
                        pDest.delete()
                    }
                    if (!pPart.renameTo(pDest)) {
                        pPart.copyTo(pDest, overwrite = true)
                        pPart.delete()
                    }
                    completedPartsBytes += pDest.length()
                }
                partitioner.invalidateHeaderCache(destFile.absolutePath)

                val parsedMeta = NativeInferenceBridge.parseGgufFile(destFile.absolutePath, isDemoSynthetic = false)
                    .map { ClusterModelCatalog.enrichMetadata(it, destFile.name) }
                    .getOrElse { err ->
                        throw IllegalStateException("GGUF header verification failed: ${err.message}")
                    }

                updateDownloadState(
                    key,
                    ModelDownloadProgress(
                        catalogId = key,
                        filePath = destFile.absolutePath,
                        modelName = parsedMeta.modelName,
                        status = DownloadStatus.DOWNLOADED,
                        bytesDownloaded = completedPartsBytes,
                        totalBytes = completedPartsBytes,
                        autoSwitchOnComplete = autoSwitchOnComplete
                    )
                )
                onCompleted(parsedMeta, autoSwitchOnComplete)
            } catch (ce: CancellationException) {
                when {
                    cancelRequested.remove(key) -> {
                        for (p in allParts) {
                            File(destFile.parentFile, "${p.fileName}.part").delete()
                        }
                        _downloads.update { it - key }
                    }
                    pauseRequested.remove(key) -> {
                        val cur = _downloads.value[key]
                        val pausedBytes = allParts.sumOf { p ->
                            val df = File(destFile.parentFile, p.fileName)
                            val pf = File(destFile.parentFile, "${p.fileName}.part")
                            when {
                                df.exists() && df.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES -> df.length()
                                pf.exists() -> pf.length()
                                else -> 0L
                            }
                        }
                        updateDownloadState(
                            key,
                            (cur ?: ModelDownloadProgress(key, destFile.absolutePath, modelName)).copy(
                                status = DownloadStatus.PAUSED,
                                bytesDownloaded = pausedBytes,
                                speedBytesPerSec = 0L
                            )
                        )
                    }
                    else -> Unit
                }
                throw ce
            } catch (e: Exception) {
                Log.w("EdgeMeshDownload", "Download failed for $modelName: ${e.message}")
                val message = classifyDownloadError(e)
                val failedBytes = allParts.sumOf { p ->
                    val df = File(destFile.parentFile, p.fileName)
                    val pf = File(destFile.parentFile, "${p.fileName}.part")
                    when {
                        df.exists() && df.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES -> df.length()
                        pf.exists() -> pf.length()
                        else -> 0L
                    }
                }
                updateDownloadState(
                    key,
                    ModelDownloadProgress(
                        catalogId = key,
                        filePath = destFile.absolutePath,
                        modelName = modelName,
                        status = DownloadStatus.FAILED,
                        bytesDownloaded = failedBytes,
                        totalBytes = combinedExpectedBytes,
                        errorMessage = message
                    )
                )
                onFailed(message)
            } finally {
                activeJobs.remove(key)
            }
        }
        activeJobs[key] = job
    }

    private suspend fun downloadToPartWithResume(
        key: String,
        modelName: String,
        urlString: String,
        partFile: File,
        destFile: File,
        knownTotalBytes: Long,
        progressOffsetBytes: Long = 0L,
        combinedTotalBytes: Long = knownTotalBytes,
        bearerToken: String?,
        autoSwitchOnComplete: Boolean
    ): Long = withContext(Dispatchers.IO) {
        var resumeFrom = if (partFile.exists()) partFile.length() else 0L

        val (conn, responseCode) = openWithRedirects(
            initialUrl = urlString,
            resumeByteOffset = resumeFrom,
            bearerToken = bearerToken
        )

        if (responseCode == 416) {
            conn.disconnect()
            val cr = conn.getHeaderField("Content-Range")
            val remoteTotal = parseTotalFromContentRange(cr) ?: knownTotalBytes
            if (remoteTotal > 0L && resumeFrom >= remoteTotal) {
                return@withContext remoteTotal
            }
            partFile.delete()
            resumeFrom = 0L
            val (freshConn, freshCode) = openWithRedirects(
                initialUrl = urlString,
                resumeByteOffset = 0L,
                bearerToken = bearerToken
            )
            return@withContext streamBodyToFile(
                key, modelName, freshConn, freshCode, 0L, partFile, destFile, knownTotalBytes, progressOffsetBytes, combinedTotalBytes, autoSwitchOnComplete
            )
        }

        streamBodyToFile(
            key, modelName, conn, responseCode, resumeFrom, partFile, destFile, knownTotalBytes, progressOffsetBytes, combinedTotalBytes, autoSwitchOnComplete
        )
    }

    private suspend fun streamBodyToFile(
        key: String,
        modelName: String,
        conn: HttpURLConnection,
        responseCode: Int,
        requestedResumeOffset: Long,
        partFile: File,
        destFile: File,
        knownTotalBytes: Long,
        progressOffsetBytes: Long,
        combinedTotalBytes: Long,
        autoSwitchOnComplete: Boolean
    ): Long = withContext(Dispatchers.IO) {
        try {
            if (responseCode == 401 || responseCode == 403) {
                throw SecurityException("Access denied (HTTP $responseCode). Enter a Hugging Face access token if downloading a gated model.")
            }
            if (responseCode == 404) {
                throw IllegalStateException("Model file not found on remote server (HTTP 404)")
            }
            if (responseCode !in 200..299) {
                throw IllegalStateException("HTTP error $responseCode while downloading $modelName")
            }

            val appendMode = (responseCode == 206 && requestedResumeOffset > 0L)
            if (!appendMode && requestedResumeOffset > 0L) {
                partFile.delete()
            }
            val startBytes = if (appendMode) requestedResumeOffset else 0L
            val totalFromRange = parseTotalFromContentRange(conn.getHeaderField("Content-Range"))
            val contentLen = conn.contentLengthLong.takeIf { it > 0L } ?: 0L
            val totalBytes = when {
                totalFromRange != null && totalFromRange > 0L -> totalFromRange
                appendMode && contentLen > 0L -> startBytes + contentLen
                contentLen > 0L -> contentLen
                knownTotalBytes > 0L -> knownTotalBytes
                else -> 0L
            }

            // Re-check free space once real HTTP Content-Length is known
            val freeBytes = partitioner.getFreeModelStorageBytes()
            val neededRemaining = (totalBytes - startBytes).coerceAtLeast(0L)
            if (totalBytes > 0L && freeBytes in 1L until (neededRemaining + 120_000_000L)) {
                throw IllegalStateException(
                    "Insufficient device storage: needs ${ShardPlanner.formatGb(neededRemaining)} free, ${ShardPlanner.formatGb(freeBytes)} available."
                )
            }

            partFile.parentFile?.mkdirs()
            val buffer = ByteArray(128 * 1024)
            var downloaded = startBytes
            var windowBytes = 0L
            var windowStartNs = System.nanoTime()
            var lastEmitNs = windowStartNs

            conn.inputStream.use { inp ->
                FileOutputStream(partFile, appendMode).use { fos ->
                    while (true) {
                        coroutineContext.ensureActive()
                        val read = inp.read(buffer)
                        if (read <= 0) break
                        fos.write(buffer, 0, read)
                        downloaded += read
                        windowBytes += read

                        val nowNs = System.nanoTime()
                        val sinceLastEmitMs = (nowNs - lastEmitNs) / 1_000_000L
                        if (sinceLastEmitMs >= 250L) {
                            val dtSec = ((nowNs - windowStartNs) / 1e9).coerceAtLeast(0.05)
                            val speedBps = (windowBytes / dtSec).toLong()
                            lastEmitNs = nowNs
                            if (dtSec >= 2.0) {
                                windowStartNs = nowNs
                                windowBytes = 0L
                            }
                            updateDownloadState(
                                key,
                                ModelDownloadProgress(
                                    catalogId = key,
                                    filePath = destFile.absolutePath,
                                    modelName = modelName,
                                    status = DownloadStatus.DOWNLOADING,
                                    bytesDownloaded = progressOffsetBytes + downloaded,
                                    totalBytes = combinedTotalBytes.coerceAtLeast(progressOffsetBytes + totalBytes).coerceAtLeast(progressOffsetBytes + downloaded),
                                    speedBytesPerSec = speedBps,
                                    autoSwitchOnComplete = autoSwitchOnComplete
                                )
                            )
                        }
                    }
                    fos.fd.sync()
                }
            }
            downloaded
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Follows up to 8 HTTP(S) redirects explicitly so `Range` headers are preserved onto CDN hosts
     * while stripping Hugging Face Bearer tokens when crossing onto presigned cloud CDN origins.
     */
    private fun openWithRedirects(
        initialUrl: String,
        resumeByteOffset: Long,
        bearerToken: String?
    ): Pair<HttpURLConnection, Int> {
        var currentUrl = URL(initialUrl)
        val initialHost = currentUrl.host

        repeat(8) {
            if (!currentUrl.protocol.equals("https", ignoreCase = true)) {
                throw SecurityException("Only secure HTTPS model downloads are permitted")
            }
            val conn = (currentUrl.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 15_000
                readTimeout = 30_000
                requestMethod = "GET"
                setRequestProperty("User-Agent", "EdgeMeshLLM/1.0 Android")
                setRequestProperty("Accept-Encoding", "identity")
                if (resumeByteOffset > 0L) {
                    setRequestProperty("Range", "bytes=$resumeByteOffset-")
                }
                if (!bearerToken.isNullOrBlank() && currentUrl.host.equals(initialHost, ignoreCase = true)) {
                    setRequestProperty("Authorization", "Bearer $bearerToken")
                }
            }
            val code = conn.responseCode
            if (code in setOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IllegalStateException("Empty redirect Location (HTTP $code)")
                }
                currentUrl = URL(currentUrl, loc)
            } else {
                return conn to code
            }
        }
        throw IllegalStateException("Too many HTTP redirects while downloading model")
    }

    fun pauseDownload(catalogId: String) {
        val job = activeJobs[catalogId] ?: return
        pauseRequested.add(catalogId)
        job.cancel()
    }

    fun cancelDownload(catalogId: String, filePath: String) {
        val job = activeJobs[catalogId]
        val partFile = File("$filePath.part")
        val spec = ClusterModelCatalog.BUILTIN_CATALOG.firstOrNull { it.catalogId == catalogId }
        if (job != null && job.isActive) {
            cancelRequested.add(catalogId)
            job.cancel()
        } else {
            partFile.delete()
            spec?.extraDownloadParts?.forEach { ep ->
                File(partitioner.modelsDir, "${ep.fileName}.part").delete()
                File(partitioner.modelsDir, ep.fileName).delete()
            }
            _downloads.update { it - catalogId }
        }
    }

    fun deleteDownloadedModel(model: GgufModelMetadata): Boolean {
        val key = model.catalogId.ifBlank { "custom-${File(model.filePath).name.lowercase()}" }
        pauseRequested.remove(key)
        cancelRequested.add(key)
        activeJobs[key]?.cancel()

        val f = File(model.filePath)
        val part = File("${model.filePath}.part")
        part.delete()
        val spec = ClusterModelCatalog.BUILTIN_CATALOG.firstOrNull { it.catalogId == key }
        var deletedExtra = false
        spec?.extraDownloadParts?.forEach { ep ->
            File(partitioner.modelsDir, "${ep.fileName}.part").delete()
            val ef = File(partitioner.modelsDir, ep.fileName)
            if (ef.exists() && ef.delete()) deletedExtra = true
        }
        val deleted = if (f.exists() && f.length() > ClusterModelCatalog.REAL_WEIGHTS_MIN_BYTES) {
            f.delete()
        } else false
        partitioner.invalidateHeaderCache(f.absolutePath)
        _downloads.update { it - key }
        return deleted || deletedExtra
    }

    private fun updateDownloadState(key: String, progress: ModelDownloadProgress) {
        _downloads.update { current ->
            current + (key to progress)
        }
    }

    private fun classifyDownloadError(e: Exception): String {
        val msg = e.message.orEmpty()
        return when {
            e is java.net.UnknownHostException || e is java.net.ConnectException ->
                "No internet connection available. Connect to Wi-Fi to download model weights."
            e is java.net.SocketTimeoutException ->
                "Download timed out — tap Resume to continue from saved progress."
            msg.isNotBlank() -> msg
            else -> "Model download failed"
        }
    }

    companion object {
        fun validateAndNormalizeGgufUrl(rawUrl: String): Result<String> {
            val trimmed = rawUrl.trim()
            if (trimmed.isEmpty()) {
                return Result.failure(IllegalArgumentException("Enter a model download URL"))
            }
            if (!trimmed.startsWith("https://", ignoreCase = true)) {
                return Result.failure(IllegalArgumentException("Only HTTPS URLs (https://...) are allowed for secure weight downloads"))
            }
            val parsed = runCatching { URL(trimmed) }.getOrElse {
                return Result.failure(IllegalArgumentException("Malformed download URL"))
            }
            if (parsed.host.isNullOrBlank()) {
                return Result.failure(IllegalArgumentException("URL is missing host name"))
            }
            // Rewrite Hugging Face browser '/blob/<rev>/' links to direct binary '/resolve/<rev>/' endpoints
            val normalized = if (parsed.host.contains("huggingface.co", ignoreCase = true)) {
                Regex("^(https://huggingface\\.co/[^/]+/[^/]+)/blob/(.+)$", RegexOption.IGNORE_CASE)
                    .replace(trimmed) { m -> "${m.groupValues[1]}/resolve/${m.groupValues[2]}" }
            } else trimmed
            return Result.success(normalized)
        }

        fun inferFileNameFromUrl(url: String): String {
            val path = runCatching { URL(url).path }.getOrDefault("")
            val segment = path.substringAfterLast('/').substringBefore('?').trim()
            return if (segment.isNotBlank()) segment else "custom_model_${System.currentTimeMillis()}.gguf"
        }

        fun sanitizeGgufFileName(raw: String): String {
            val clean = raw.substringAfterLast('/').substringAfterLast('\\')
                .replace(Regex("[^A-Za-z0-9._-]"), "_")
                .trimStart('.')
                .ifBlank { "downloaded_model_${System.currentTimeMillis()}" }
            return if (clean.endsWith(".gguf", ignoreCase = true)) clean else "$clean.gguf"
        }

        fun parseTotalFromContentRange(header: String?): Long? {
            if (header.isNullOrBlank()) return null
            val slashIdx = header.lastIndexOf('/')
            if (slashIdx < 0) return null
            val totalPart = header.substring(slashIdx + 1).trim()
            return if (totalPart == "*") null else totalPart.toLongOrNull()
        }

        fun hasValidGgufMagicHeader(file: File): Boolean {
            if (!file.exists() || file.length() < 16L) return false
            return runCatching {
                RandomAccessFile(file, "r").use { raf ->
                    val magic = ByteArray(4)
                    raf.readFully(magic)
                    magic[0] == 'G'.code.toByte() &&
                        magic[1] == 'G'.code.toByte() &&
                        magic[2] == 'U'.code.toByte() &&
                        magic[3] == 'F'.code.toByte()
                }
            }.getOrDefault(false)
        }

        fun formatSpeed(bytesPerSec: Long): String = when {
            bytesPerSec >= 1_000_000L -> String.format("%.1f MB/s", bytesPerSec / 1_000_000.0)
            bytesPerSec >= 1_000L -> String.format("%.0f KB/s", bytesPerSec / 1_000.0)
            bytesPerSec > 0L -> "$bytesPerSec B/s"
            else -> "Starting…"
        }
    }
}
