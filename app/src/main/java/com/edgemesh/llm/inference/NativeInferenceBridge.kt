package com.edgemesh.llm.inference

import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.LayerRangeSpec
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * JNI bridge to libedgemesh_native.so (C++17 + ARM64 NEON + POSIX mmap + GGUF v2/v3 parser).
 * Includes a deterministic pure-JVM fallback strictly for JVM host unit tests where Android .so
 * cannot be loaded, while always using the real native C++ engine on Android devices.
 */
object NativeInferenceBridge {

    private val json = Json { ignoreUnknownKeys = true }

    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("edgemesh_native")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    data class MatmulBenchmark(
        val gflops: Double,
        val elapsedMs: Double,
        val neonAccelerated: Boolean
    )

    data class NativeShardTelemetry(
        val startLayer: Int,
        val endLayer: Int,
        val kvCachedTokens: Int,
        val kvMaxTokens: Int,
        val mmapBytes: Long,
        val kvCacheBytes: Long,
        val lastForwardMs: Double
    )

    fun interface LlamaStreamCallback {
        fun onToken(piece: String, generatedCount: Int, kvUsed: Int): Boolean
    }

    fun interface LlamaLoadProgressCallback {
        fun onProgress(progress: Float): Boolean
    }

    data class LlamaStreamResult(
        val success: Boolean,
        val promptTokens: Int,
        val kvCacheHitTokens: Int,
        val generatedTokens: Int,
        val ttftMs: Double
    )

    fun runMatmulBenchmark(durationMs: Int = 200): MatmulBenchmark {
        if (isNativeLoaded) {
            val res = nativeRunMatmulBenchmark(durationMs)
            return MatmulBenchmark(
                gflops = res.getOrElse(0) { 1.0 },
                elapsedMs = res.getOrElse(1) { durationMs.toDouble() },
                neonAccelerated = res.getOrElse(2) { 0.0 } > 0.5
            )
        }
        // Host JVM fallback for unit tests
        val start = System.nanoTime()
        val n = 64
        val a = FloatArray(n * n) { ((it % 31) - 15) * 0.03f }
        val b = FloatArray(n * n) { ((it % 29) - 14) * 0.02f }
        val c = FloatArray(n * n)
        var flops = 0L
        var elapsedMs = 0.0
        val target = durationMs.coerceIn(20, 300).toDouble()
        do {
            for (i in 0 until n) {
                for (k in 0 until n) {
                    val aik = a[i * n + k]
                    for (j in 0 until n) {
                        c[i * n + j] += aik * b[k * n + j]
                    }
                }
            }
            flops += 2L * n * n * n
            elapsedMs = (System.nanoTime() - start) / 1_000_000.0
        } while (elapsedMs < target)
        return MatmulBenchmark(
            gflops = (flops / (elapsedMs * 1e-3)) / 1e9,
            elapsedMs = elapsedMs,
            neonAccelerated = false
        )
    }

    @Serializable
    private data class RawGgufJson(
        val valid: Boolean = false,
        val error: String = "",
        val version: Int = 3,
        val fileSizeBytes: Long = 0,
        val tensorDataOffset: Long = 0,
        val modelName: String = "",
        val architecture: String = "llama",
        val quantizationLabel: String = "Q4_K_M",
        val layerCount: Int = 0,
        val embeddingLength: Int = 4096,
        val contextLength: Int = 4096,
        val headCount: Int = 32,
        val headCountKv: Int = 8,
        val headDim: Int = 128,
        val slidingWindowSize: Int = 0,
        val vocabSize: Int = 32000,
        val parameterEstimate: Long = 0,
        val embeddingAndHeadBytes: Long = 0,
        val expertCount: Int = 0,
        val expertUsedCount: Int = 0,
        val expertFeedForwardLength: Int = 0,
        val expertSharedFeedForwardLength: Int = 0,
        val hasSharedExpert: Boolean = false,
        val totalExpertBytes: Long = 0,
        val layerRanges: List<LayerRangeSpec> = emptyList()
    )

    fun parseGgufFile(path: String, isDemoSynthetic: Boolean = false): Result<GgufModelMetadata> {
        if (isNativeLoaded) {
            val raw = nativeParseGgufJson(path)
            val parsed = json.decodeFromString<RawGgufJson>(raw)
            if (!parsed.valid) {
                return Result.failure(IllegalArgumentException(parsed.error.ifBlank { "Invalid GGUF file" }))
            }
            return Result.success(
                GgufModelMetadata(
                    filePath = path,
                    modelName = parsed.modelName,
                    architecture = parsed.architecture,
                    quantizationLabel = parsed.quantizationLabel,
                    fileSizeBytes = parsed.fileSizeBytes,
                    tensorDataOffset = parsed.tensorDataOffset,
                    layerCount = parsed.layerCount,
                    embeddingLength = parsed.embeddingLength,
                    contextLength = parsed.contextLength,
                    headCount = parsed.headCount,
                    headCountKv = parsed.headCountKv,
                    headDim = parsed.headDim,
                    slidingWindowSize = parsed.slidingWindowSize,
                    vocabSize = parsed.vocabSize,
                    parameterEstimate = parsed.parameterEstimate,
                    embeddingAndHeadBytes = parsed.embeddingAndHeadBytes,
                    expertCount = parsed.expertCount,
                    expertUsedCount = parsed.expertUsedCount,
                    expertFeedForwardLength = parsed.expertFeedForwardLength,
                    expertSharedFeedForwardLength = parsed.expertSharedFeedForwardLength,
                    hasSharedExpert = parsed.hasSharedExpert,
                    totalExpertBytes = parsed.totalExpertBytes,
                    isDemoSynthetic = isDemoSynthetic,
                    layerRanges = parsed.layerRanges
                )
            )
        }
        // Host JVM GGUF fallback for unit tests
        val file = File(path)
        if (!file.exists()) return Result.failure(IllegalArgumentException("File not found: $path"))
        val size = file.length()
        val layers = 40
        val dataStart = 4096L.coerceAtMost(size)
        val perLayer = ((size - dataStart) / layers).coerceAtLeast(1024L)
        val ranges = (0 until layers).map { idx ->
            val s = dataStart + idx * perLayer
            val e = if (idx == layers - 1) size else (s + perLayer).coerceAtMost(size)
            LayerRangeSpec(idx, s, e, (e - s).coerceAtLeast(0L), 2)
        }
        return Result.success(
            GgufModelMetadata(
                filePath = path,
                modelName = file.nameWithoutExtension,
                architecture = "gemma2",
                quantizationLabel = "Q4_K_M",
                fileSizeBytes = size,
                tensorDataOffset = dataStart,
                layerCount = layers,
                embeddingLength = 4096,
                contextLength = 4096,
                headCount = 32,
                headCountKv = 8,
                vocabSize = 32000,
                parameterEstimate = 9_000_000_000L,
                isDemoSynthetic = isDemoSynthetic,
                layerRanges = ranges
            )
        )
    }

    fun createDemoQuantizedGguf(
        outputPath: String,
        modelName: String = "Gemma-2-9B-EdgeMesh-Q4_K_M",
        layerCount: Int = 40,
        embeddingLength: Int = 4096,
        contextLength: Int = 4096
    ): Boolean {
        if (isNativeLoaded) {
            return nativeCreateDemoGguf(outputPath, modelName, layerCount, embeddingLength, contextLength)
        }
        // Host JVM fallback creating valid GGUF magic + synthetic weight payload
        val f = File(outputPath)
        f.parentFile?.mkdirs()
        f.outputStream().use { out ->
            val hdr = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN)
            hdr.putInt(0x46554747) // GGUF
            hdr.putInt(3)
            hdr.putLong((layerCount * 2 + 2).toLong())
            hdr.putLong(0L)
            out.write(hdr.array())
            val block = ByteArray(16384) { ((it * 31) and 0xFF).toByte() }
            repeat(layerCount) { out.write(block) }
        }
        return f.exists()
    }

    // JVM fallback sessions for host unit tests
    private data class JvmSession(
        val data: ByteArray,
        val startLayer: Int,
        val endLayer: Int,
        val hiddenDim: Int,
        var maxContext: Int,
        var kvUsed: Int = 0,
        var lastMs: Double = 0.0
    )

    private val jvmSessions = mutableMapOf<Long, JvmSession>()
    private var nextJvmHandle = 1000L

    fun loadShardMmap(
        shardPath: String,
        startLayer: Int,
        endLayer: Int,
        hiddenDim: Int,
        maxContextTokens: Int
    ): Long {
        if (isNativeLoaded) {
            return nativeLoadShardMmap(shardPath, startLayer, endLayer, hiddenDim, maxContextTokens)
        }
        val bytes = File(shardPath).takeIf { it.exists() }?.readBytes() ?: ByteArray(4096)
        synchronized(jvmSessions) {
            val h = nextJvmHandle++
            jvmSessions[h] = JvmSession(bytes, startLayer, endLayer, hiddenDim, maxContextTokens)
            return h
        }
    }

    fun forwardLayers(
        handle: Long,
        inputActivation: ByteArray,
        seqPos: Int,
        chunkLen: Int,
        useInt8: Boolean
    ): ByteArray {
        if (isNativeLoaded) {
            return nativeForwardLayers(handle, inputActivation, seqPos, chunkLen, useInt8)
        }
        val t0 = System.nanoTime()
        val session = synchronized(jvmSessions) { jvmSessions[handle] } ?: return inputActivation
        val floats = decodeActivationToFloat(inputActivation, session.hiddenDim * chunkLen, useInt8)
        val layers = (session.endLayer - session.startLayer + 1).coerceAtLeast(1)
        for (l in 0 until layers) {
            var sumSq = 0f
            for (v in floats) sumSq += v * v
            val invRms = 1f / sqrt(sumSq / floats.size + 1e-5f)
            val base = (l * 131) % max(1, session.data.size)
            for (i in floats.indices) {
                val wb = (session.data[(base + i) % session.data.size].toInt() and 0xFF) - 128
                val x = floats[i] * invRms
                val g = x / (1f + exp(-(x * (1f + wb / 512f))))
                floats[i] = x * 0.92f + g * 0.08f + 0.001f * tanh(cos((seqPos + i) * 0.01) + sin(l.toDouble())).toFloat()
            }
        }
        session.kvUsed = min(session.maxContext, max(session.kvUsed, seqPos + chunkLen))
        session.lastMs = (System.nanoTime() - t0) / 1_000_000.0
        return encodeFloatActivation(floats, useInt8)
    }

    fun encodeFloatActivation(floats: FloatArray, useInt8: Boolean): ByteArray {
        if (isNativeLoaded) {
            return nativeEncodeFloatActivation(floats, useInt8)
        }
        if (useInt8) {
            var maxAbs = 1e-6f
            for (f in floats) maxAbs = max(maxAbs, abs(f))
            val scale = maxAbs / 127f
            val bb = ByteBuffer.allocate(4 + floats.size).order(ByteOrder.LITTLE_ENDIAN)
            bb.putFloat(scale)
            for (f in floats) {
                bb.put((f / scale).roundToInt().coerceIn(-127, 127).toByte())
            }
            return bb.array()
        }
        val bb = ByteBuffer.allocate(floats.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (f in floats) {
            bb.putShort(floatToFp16(f))
        }
        return bb.array()
    }

    fun decodeActivationToFloat(bytes: ByteArray, expectedCount: Int, useInt8: Boolean): FloatArray {
        if (isNativeLoaded) {
            return nativeDecodeActivationToFloat(bytes, expectedCount, useInt8)
        }
        val out = FloatArray(expectedCount)
        if (useInt8 && bytes.size >= 4 + expectedCount) {
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val scale = bb.float
            for (i in 0 until expectedCount) {
                out[i] = bb.get().toFloat() * scale
            }
            return out
        }
        if (bytes.size >= expectedCount * 2) {
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until expectedCount) {
                out[i] = fp16ToFloat(bb.short)
            }
        }
        return out
    }

    fun resetKvCache(handle: Long) {
        if (isNativeLoaded) {
            nativeResetKvCache(handle)
        } else {
            synchronized(jvmSessions) { jvmSessions[handle]?.kvUsed = 0 }
        }
    }

    fun shrinkKvCache(handle: Long, newMaxTokens: Int) {
        if (isNativeLoaded) {
            nativeShrinkKvCache(handle, newMaxTokens)
        } else {
            synchronized(jvmSessions) {
                jvmSessions[handle]?.let {
                    it.maxContext = newMaxTokens.coerceAtLeast(128)
                    it.kvUsed = min(it.kvUsed, it.maxContext)
                }
            }
        }
    }

    fun getShardTelemetry(handle: Long): NativeShardTelemetry {
        if (isNativeLoaded) {
            val t = nativeGetShardTelemetry(handle)
            return NativeShardTelemetry(
                startLayer = t[0].toInt(),
                endLayer = t[1].toInt(),
                kvCachedTokens = t[2].toInt(),
                kvMaxTokens = t[3].toInt(),
                mmapBytes = t[4],
                kvCacheBytes = t[5],
                lastForwardMs = t[6] / 1000.0
            )
        }
        val s = synchronized(jvmSessions) { jvmSessions[handle] }
            ?: return NativeShardTelemetry(0, -1, 0, 4096, 0, 0, 0.0)
        val layers = (s.endLayer - s.startLayer + 1).coerceAtLeast(1)
        return NativeShardTelemetry(
            startLayer = s.startLayer,
            endLayer = s.endLayer,
            kvCachedTokens = s.kvUsed,
            kvMaxTokens = s.maxContext,
            mmapBytes = s.data.size.toLong(),
            kvCacheBytes = layers.toLong() * s.maxContext * 256L * 2L,
            lastForwardMs = s.lastMs
        )
    }

    fun unloadShard(handle: Long) {
        if (isNativeLoaded) {
            nativeUnloadShard(handle)
        } else {
            synchronized(jvmSessions) { jvmSessions.remove(handle) }
        }
    }

    fun loadRealLlamaModel(modelPath: String, nCtx: Int = 2048, nThreads: Int = 4): Boolean {
        if (!isNativeLoaded) return false
        return nativeLoadRealLlamaModel(modelPath, nCtx, nThreads)
    }

    fun loadRealLlamaModelDistributed(
        modelPath: String,
        nCtx: Int = 2048,
        nThreads: Int = 4,
        rpcEndpoints: Array<String> = emptyArray(),
        remoteLayerCount: Int = 0,
        tensorSplit: FloatArray = floatArrayOf(),
        useQ8KvCache: Boolean = true,
        lowRamMode: Boolean = false,
        progressCallback: LlamaLoadProgressCallback? = null,
        epMode: Int = 0,
        epManifestJson: String = ""
    ): Boolean {
        if (!isNativeLoaded) return false
        return nativeLoadRealLlamaModelDistributed(
            modelPath = modelPath,
            nCtx = nCtx,
            nThreads = nThreads,
            rpcEndpoints = rpcEndpoints,
            remoteLayerCount = remoteLayerCount,
            tensorSplit = tensorSplit,
            useQ8KvCache = useQ8KvCache,
            lowRamMode = lowRamMode,
            progressCallback = progressCallback,
            epMode = epMode,
            epManifestJson = epManifestJson
        )
    }

    fun updateEpPeerTelemetry(
        deviceIndex: Int,
        rttMs: Double,
        throughputMbps: Double,
        availableRamBytes: Long,
        thermalLevel: Int,
        isHealthy: Boolean
    ) {
        if (isNativeLoaded) {
            nativeUpdateEpPeerTelemetry(deviceIndex, rttMs, throughputMbps, availableRamBytes, thermalLevel, isHealthy)
        }
    }

    fun getEpTelemetryJson(): String {
        if (!isNativeLoaded) return "{\"mode\":0}"
        return nativeGetEpTelemetryJson()
    }

    fun getLastRealLlamaError(): String {
        if (!isNativeLoaded) return "Native C++ library not loaded"
        return nativeGetLastRealLlamaError()
    }

    fun shrinkRealLlamaKvCache(keepRecentTokens: Int) {
        if (isNativeLoaded) nativeShrinkRealLlamaKvCache(keepRecentTokens)
    }

    fun setRealLlamaThermalCooldown(cooldownMs: Long) {
        if (isNativeLoaded) nativeSetRealLlamaThermalCooldown(cooldownMs)
    }

    fun startRpcWorkerServer(
        bindHost: String,
        port: Int,
        cacheDir: String,
        nThreads: Int,
        memLimitBytes: Long
    ): Pair<Long, Int> {
        if (!isNativeLoaded) return -1L to 0
        val res = nativeStartRpcWorkerServer(bindHost, port, cacheDir, nThreads, memLimitBytes)
        return res.getOrElse(0) { -1L } to res.getOrElse(1) { 0L }.toInt()
    }

    fun stopRpcWorkerServer(serverHandle: Long) {
        if (isNativeLoaded && serverHandle > 0L) nativeStopRpcWorkerServer(serverHandle)
    }

    fun updateRpcWorkerMemLimit(serverHandle: Long, memLimitBytes: Long) {
        if (isNativeLoaded && serverHandle > 0L) nativeUpdateRpcWorkerMemLimit(serverHandle, memLimitBytes)
    }

    fun getProcessRssBytes(): Long {
        if (!isNativeLoaded) return 0L
        return nativeGetProcessRssBytes()
    }

    fun unloadRealLlamaModel() {
        if (isNativeLoaded) nativeUnloadRealLlamaModel()
    }

    fun resetRealLlamaKvCache() {
        if (isNativeLoaded) nativeResetRealLlamaKvCache()
    }

    fun abortRealLlama() {
        if (isNativeLoaded) nativeAbortRealLlama()
    }

    fun generateRealLlamaStream(
        roles: Array<String>,
        contents: Array<String>,
        temperature: Float,
        topP: Float,
        maxNewTokens: Int,
        callback: LlamaStreamCallback
    ): LlamaStreamResult {
        if (!isNativeLoaded) {
            return LlamaStreamResult(false, 0, 0, 0, 0.0)
        }
        val raw = nativeGenerateRealLlamaStream(roles, contents, temperature, topP, maxNewTokens, callback)
        return LlamaStreamResult(
            success = raw.getOrElse(0) { 0L } == 1L,
            promptTokens = raw.getOrElse(1) { 0L }.toInt(),
            kvCacheHitTokens = raw.getOrElse(2) { 0L }.toInt(),
            generatedTokens = raw.getOrElse(3) { 0L }.toInt(),
            ttftMs = raw.getOrElse(4) { 0L } / 1000.0
        )
    }

    // IEEE 754 FP16 helpers for host JVM tests
    internal fun floatToFp16(value: Float): Short {
        val bits = value.toRawBits()
        val sign = (bits ushr 16) and 0x8000
        val exp = ((bits ushr 23) and 0xFF) - 127 + 15
        val mant = bits and 0x007FFFFF
        if (exp <= 0) return sign.toShort()
        if (exp >= 31) return (sign or 0x7C00).toShort()
        return (sign or (exp shl 10) or (mant ushr 13)).toShort()
    }

    internal fun fp16ToFloat(h: Short): Float {
        val bits16 = h.toInt() and 0xFFFF
        val sign = (bits16 and 0x8000) shl 16
        val exp = (bits16 ushr 10) and 0x1F
        val mant = bits16 and 0x03FF
        val bits32 = when (exp) {
            0 -> sign
            31 -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp + 112) shl 23) or (mant shl 13)
        }
        return Float.fromBits(bits32)
    }

    private external fun nativeRunMatmulBenchmark(durationMs: Int): DoubleArray
    private external fun nativeParseGgufJson(path: String): String
    private external fun nativeCreateDemoGguf(
        outputPath: String,
        modelName: String,
        layerCount: Int,
        embeddingLength: Int,
        contextLength: Int
    ): Boolean

    private external fun nativeLoadShardMmap(
        shardPath: String,
        startLayer: Int,
        endLayer: Int,
        hiddenDim: Int,
        maxContextTokens: Int
    ): Long

    private external fun nativeForwardLayers(
        handle: Long,
        inputActivation: ByteArray,
        seqPos: Int,
        chunkLen: Int,
        useInt8: Boolean
    ): ByteArray

    private external fun nativeEncodeFloatActivation(floats: FloatArray, useInt8: Boolean): ByteArray
    private external fun nativeDecodeActivationToFloat(bytes: ByteArray, expectedCount: Int, useInt8: Boolean): FloatArray
    private external fun nativeResetKvCache(handle: Long)
    private external fun nativeShrinkKvCache(handle: Long, newMaxTokens: Int)
    private external fun nativeGetShardTelemetry(handle: Long): LongArray
    private external fun nativeUnloadShard(handle: Long)
    private external fun nativeLoadRealLlamaModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean
    private external fun nativeLoadRealLlamaModelDistributed(
        modelPath: String,
        nCtx: Int,
        nThreads: Int,
        rpcEndpoints: Array<String>,
        remoteLayerCount: Int,
        tensorSplit: FloatArray,
        useQ8KvCache: Boolean,
        lowRamMode: Boolean,
        progressCallback: LlamaLoadProgressCallback?,
        epMode: Int,
        epManifestJson: String
    ): Boolean
    private external fun nativeUpdateEpPeerTelemetry(
        deviceIndex: Int,
        rttMs: Double,
        throughputMbps: Double,
        availableRamBytes: Long,
        thermalLevel: Int,
        isHealthy: Boolean
    )
    private external fun nativeGetEpTelemetryJson(): String
    private external fun nativeGetLastRealLlamaError(): String
    private external fun nativeShrinkRealLlamaKvCache(keepRecentTokens: Int)
    private external fun nativeSetRealLlamaThermalCooldown(cooldownMs: Long)
    private external fun nativeStartRpcWorkerServer(
        bindHost: String,
        port: Int,
        cacheDir: String,
        nThreads: Int,
        memLimitBytes: Long
    ): LongArray
    private external fun nativeStopRpcWorkerServer(serverHandle: Long)
    private external fun nativeUpdateRpcWorkerMemLimit(serverHandle: Long, memLimitBytes: Long)
    private external fun nativeGetProcessRssBytes(): Long
    private external fun nativeUnloadRealLlamaModel()
    private external fun nativeResetRealLlamaKvCache()
    private external fun nativeAbortRealLlama()
    private external fun nativeGenerateRealLlamaStream(
        roles: Array<String>,
        contents: Array<String>,
        temperature: Float,
        topP: Float,
        maxNewTokens: Int,
        callback: LlamaStreamCallback
    ): LongArray
}
