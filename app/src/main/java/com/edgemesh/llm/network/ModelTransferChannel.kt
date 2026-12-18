package com.edgemesh.llm.network

import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.security.EphemeralTlsIdentity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.InetAddress
import java.net.SocketException
import java.security.MessageDigest
import javax.net.ssl.SSLServerSocket
import javax.net.ssl.SSLSocket

/**
 * Port C — Chunked TLS 1.3 Model Shard Transfer Channel (system_design.md §4, FR-06, FR-07).
 * Streams contiguous GGUF byte ranges with per-chunk SHA-256 verification and automatic retries.
 */
object ModelTransferChannel {
    private const val TRANSFER_MAGIC = 0x454D5348 // "EMSH"
    private const val CHUNK_SIZE = 256 * 1024 // 256 KB verified chunks
    private const val STATUS_CHUNK_OK: Byte = 1
    private const val STATUS_CHUNK_RETRY: Byte = 2
    private const val STATUS_COMPLETE_OK: Byte = 3
    private const val STATUS_HASH_MISMATCH: Byte = 4
    private const val MAX_CHUNK_RETRIES = 3

    data class TransferResult(
        val success: Boolean,
        val bytesTransferred: Long,
        val actualSha256: String,
        val durationMs: Long = 0L,
        val throughputMbps: Double = 0.0,
        val errorMessage: String = ""
    )

    fun computeRangeSha256(file: File, startOffset: Long, length: Long): String {
        val digest = MessageDigest.getInstance("SHA-256")
        RandomAccessFile(file, "r").use { raf ->
            raf.seek(startOffset)
            val buf = ByteArray(128 * 1024)
            var remaining = length
            while (remaining > 0L) {
                val toRead = minOf(buf.size.toLong(), remaining).toInt()
                val read = raf.read(buf, 0, toRead)
                if (read <= 0) break
                digest.update(buf, 0, read)
                remaining -= read
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun computeFileSha256(file: File): String = computeRangeSha256(file, 0L, file.length())

    fun writeShardSidecar(shardFile: File, sha256: String) {
        runCatching {
            val sidecar = File(shardFile.parentFile, "${shardFile.name}.sha256")
            sidecar.writeText("${shardFile.length()}:${shardFile.lastModified()}:${sha256.lowercase()}", Charsets.UTF_8)
        }
    }

    /**
     * Verifies a cached worker `.shard` file in <2 ms via its `.sha256` sidecar stamp (or falls back
     * to computing full SHA-256 once and stamping the sidecar for instant future reconnects).
     */
    fun verifyCachedShardFast(shardFile: File, expectedBytes: Long, expectedSha256: String): Boolean {
        if (expectedSha256.isBlank() || !shardFile.exists() || shardFile.length() <= 0L) return false
        if (expectedBytes > 0L && shardFile.length() != expectedBytes) return false
        val targetSha = expectedSha256.lowercase()
        val sidecar = File(shardFile.parentFile, "${shardFile.name}.sha256")
        if (sidecar.exists()) {
            val stamp = runCatching { sidecar.readText(Charsets.UTF_8).trim() }.getOrDefault("")
            val expectedStamp = "${shardFile.length()}:${shardFile.lastModified()}:$targetSha"
            if (stamp == expectedStamp) return true
        }
        val computed = runCatching { computeFileSha256(shardFile) }.getOrDefault("")
        if (computed.equals(targetSha, ignoreCase = true)) {
            writeShardSidecar(shardFile, computed)
            return true
        }
        return false
    }

    /**
     * Primary-side sender streaming a GGUF byte range to a Worker's Port C receiver.
     */
    suspend fun streamShardToWorker(
        tlsIdentity: EphemeralTlsIdentity,
        sourceGgufFile: File,
        assignment: ShardAssignment,
        workerHost: String,
        workerTransferPort: Int,
        workerCertFingerprint: String,
        onProgress: (Float) -> Unit
    ): TransferResult = withContext(Dispatchers.IO) {
        var socket: SSLSocket? = null
        val startNs = System.nanoTime()
        try {
            val expectedSha = assignment.expectedSha256.ifBlank {
                computeRangeSha256(sourceGgufFile, assignment.fileStartOffset, assignment.transferBytes)
            }
            val connected = tlsIdentity.createClientSocket(
                host = workerHost,
                port = workerTransferPort,
                expectedPeerFingerprint = workerCertFingerprint,
                connectTimeoutMs = 6000
            )
            connected.soTimeout = 30_000
            socket = connected

            val out = DataOutputStream(BufferedOutputStream(connected.outputStream, 64 * 1024))
            val inp = DataInputStream(BufferedInputStream(connected.inputStream, 16 * 1024))

            // Write shard transfer header
            out.writeInt(TRANSFER_MAGIC)
            out.writeUTF(assignment.nodeId)
            out.writeInt(assignment.startLayer)
            out.writeInt(assignment.endLayer)
            out.writeLong(assignment.transferBytes)
            out.writeUTF(expectedSha)
            out.flush()

            var sent = 0L
            val chunkBuf = ByteArray(CHUNK_SIZE)
            RandomAccessFile(sourceGgufFile, "r").use { raf ->
                var offset = assignment.fileStartOffset
                var remaining = assignment.transferBytes
                while (remaining > 0L) {
                    val toRead = minOf(CHUNK_SIZE.toLong(), remaining).toInt()
                    raf.seek(offset)
                    raf.readFully(chunkBuf, 0, toRead)
                    val chunkHash = MessageDigest.getInstance("SHA-256").apply {
                        update(chunkBuf, 0, toRead)
                    }.digest()

                    var retries = 0
                    var chunkAcked = false
                    while (!chunkAcked && retries < MAX_CHUNK_RETRIES) {
                        out.writeInt(toRead)
                        out.write(chunkHash)
                        out.write(chunkBuf, 0, toRead)
                        out.flush()

                        val ack = inp.readByte()
                        if (ack == STATUS_CHUNK_OK) {
                            chunkAcked = true
                        } else {
                            retries++
                        }
                    }
                    if (!chunkAcked) {
                        return@withContext TransferResult(
                            success = false,
                            bytesTransferred = sent,
                            actualSha256 = "",
                            errorMessage = "Chunk verification failed after $MAX_CHUNK_RETRIES retries"
                        )
                    }
                    offset += toRead
                    remaining -= toRead
                    sent += toRead
                    onProgress((sent.toFloat() / assignment.transferBytes.coerceAtLeast(1L)).coerceIn(0f, 1f))
                }
            }

            val finalStatus = inp.readByte()
            val workerActualSha = inp.readUTF()
            val elapsedMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
            val mbps = (sent.toDouble() * 8.0) / (elapsedMs.toDouble() * 1_000.0)
            if (finalStatus == STATUS_COMPLETE_OK && workerActualSha.equals(expectedSha, ignoreCase = true)) {
                TransferResult(
                    success = true,
                    bytesTransferred = sent,
                    actualSha256 = workerActualSha,
                    durationMs = elapsedMs,
                    throughputMbps = mbps
                )
            } else {
                TransferResult(
                    success = false,
                    bytesTransferred = sent,
                    actualSha256 = workerActualSha,
                    durationMs = elapsedMs,
                    throughputMbps = mbps,
                    errorMessage = "Final SHA-256 mismatch (expected=${expectedSha.take(12)}, got=${workerActualSha.take(12)})"
                )
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (e: Exception) {
            TransferResult(
                success = false,
                bytesTransferred = 0L,
                actualSha256 = "",
                errorMessage = e.message ?: "Shard transfer connection failed"
            )
        } finally {
            runCatching { socket?.close() }
        }
    }

    /**
     * Worker-side Port C receiver that writes chunks to private storage, verifies per-chunk & full SHA-256,
     * and atomically promotes .part -> .shard before triggering native mmap().
     */
    class ShardReceiverServer(
        private val tlsIdentity: EphemeralTlsIdentity,
        private val bindAddress: InetAddress,
        private val port: Int,
        private val shardDirectory: File,
        private val onProgress: (Float) -> Unit,
        private val onShardVerified: suspend (file: File, startLayer: Int, endLayer: Int, sha256: String) -> Unit
    ) {
        private var serverSocket: SSLServerSocket? = null
        private var acceptJob: Job? = null

        val boundPort: Int
            get() = serverSocket?.localPort ?: port

        fun start(scope: CoroutineScope) {
            stop()
            shardDirectory.mkdirs()
            val server = tlsIdentity.createServerSocket(
                port = port,
                bindAddress = bindAddress,
                requirePinnedPeer = true
            )
            serverSocket = server
            acceptJob = scope.launch(Dispatchers.IO) {
                while (isActive && !server.isClosed) {
                    val client = try {
                        server.accept() as SSLSocket
                    } catch (_: SocketException) {
                        break
                    } catch (_: Exception) {
                        continue
                    }
                    launch(Dispatchers.IO) {
                        handleTransfer(client)
                    }
                }
            }
        }

        private suspend fun handleTransfer(socket: SSLSocket) {
            try {
                val peerIp = socket.inetAddress?.hostAddress.orEmpty()
                if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(peerIp)) {
                    throw SecurityException("Rejected non-private shard sender $peerIp")
                }
                socket.soTimeout = 30_000
                socket.startHandshake()
                val inp = DataInputStream(BufferedInputStream(socket.inputStream, 64 * 1024))
                val out = DataOutputStream(BufferedOutputStream(socket.outputStream, 16 * 1024))

                val magic = inp.readInt()
                require(magic == TRANSFER_MAGIC) { "Invalid shard transfer magic" }
                val nodeId = inp.readUTF()
                val startLayer = inp.readInt()
                val endLayer = inp.readInt()
                val totalBytes = inp.readLong()
                require(totalBytes >= 0L) { "Invalid negative shard size: $totalBytes" }
                val expectedFullSha = inp.readUTF()

                val safeNode = nodeId.replace(Regex("[^A-Za-z0-9_-]"), "_")
                val shaTag = expectedFullSha.take(8).ifBlank { "raw" }
                val partFile = File(shardDirectory, "${safeNode}_L${startLayer}_L${endLayer}_$shaTag.part")
                val finalFile = File(shardDirectory, "${safeNode}_L${startLayer}_L${endLayer}_$shaTag.shard")
                if (partFile.exists()) partFile.delete()

                val fullDigest = MessageDigest.getInstance("SHA-256")
                val chunkDigest = MessageDigest.getInstance("SHA-256")
                val chunkBuf = ByteArray(CHUNK_SIZE)
                var received = 0L

                FileOutputStream(partFile).use { fos ->
                    while (received < totalBytes) {
                        val chunkLen = inp.readInt()
                        require(chunkLen in 1..CHUNK_SIZE) { "Invalid shard chunkLen: $chunkLen" }
                        val expectedChunkHash = ByteArray(32)
                        inp.readFully(expectedChunkHash)
                        inp.readFully(chunkBuf, 0, chunkLen)

                        chunkDigest.reset()
                        chunkDigest.update(chunkBuf, 0, chunkLen)
                        val actualChunkHash = chunkDigest.digest()
                        if (!MessageDigest.isEqual(expectedChunkHash, actualChunkHash)) {
                            out.writeByte(STATUS_CHUNK_RETRY.toInt())
                            out.flush()
                            continue
                        }

                        fos.write(chunkBuf, 0, chunkLen)
                        fullDigest.update(chunkBuf, 0, chunkLen)
                        received += chunkLen
                        out.writeByte(STATUS_CHUNK_OK.toInt())
                        out.flush()
                        onProgress((received.toFloat() / totalBytes.coerceAtLeast(1L)).coerceIn(0f, 1f))
                    }
                    fos.fd.sync()
                }

                val actualFullSha = fullDigest.digest().joinToString("") { "%02x".format(it) }
                if (actualFullSha.equals(expectedFullSha, ignoreCase = true)) {
                    if (finalFile.exists()) finalFile.delete()
                    if (!partFile.renameTo(finalFile)) {
                        partFile.copyTo(finalFile, overwrite = true)
                        partFile.delete()
                    }
                    writeShardSidecar(finalFile, actualFullSha)
                    out.writeByte(STATUS_COMPLETE_OK.toInt())
                    out.writeUTF(actualFullSha)
                    out.flush()
                    onShardVerified(finalFile, startLayer, endLayer, actualFullSha)
                } else {
                    partFile.delete()
                    out.writeByte(STATUS_HASH_MISMATCH.toInt())
                    out.writeUTF(actualFullSha)
                    out.flush()
                }
            } catch (_: Exception) {
                // Handled by caller timeout / retry
            } finally {
                runCatching { socket.close() }
            }
        }

        fun stop() {
            acceptJob?.cancel()
            acceptJob = null
            runCatching { serverSocket?.close() }
            serverSocket = null
        }
    }
}
