package com.edgemesh.llm.network

import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.security.EphemeralTlsIdentity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.net.InetAddress
import java.net.SocketException
import javax.net.ssl.SSLServerSocket
import javax.net.ssl.SSLSocket

/**
 * Port B — Raw Binary Tensor Data Channel (system_design.md §4).
 * Uses persistent TLS 1.3 sockets with TCP_NODELAY and IPTOS_LOWDELAY, zero JSON serialization,
 * transmitting compact 8 KB FP16 (or 4 KB INT8) hidden-state activations per hop.
 */
object TensorWireProtocol {
    const val MAGIC: Short = 0x454D // "EM"
    const val MSG_FORWARD_REQ: Byte = 1
    const val MSG_FORWARD_RESP: Byte = 2
    const val MSG_ERROR: Byte = 3

    const val FLAG_INT8: Int = 1 shl 0
    const val FLAG_PREFILL_CHUNK: Int = 1 shl 1

    private const val MAX_TENSOR_BYTES = 16 * 1024 * 1024

    data class TensorPacket(
        val msgType: Byte,
        val precision: ActivationPrecision,
        val isPrefillChunk: Boolean,
        val requestId: Int,
        val seqPos: Int,
        val chunkLen: Int,
        val hiddenDim: Int,
        val payload: ByteArray
    )

    fun writePacket(out: DataOutputStream, packet: TensorPacket) {
        var flags = 0
        if (packet.precision == ActivationPrecision.INT8) flags = flags or FLAG_INT8
        if (packet.isPrefillChunk) flags = flags or FLAG_PREFILL_CHUNK

        out.writeShort(MAGIC.toInt())
        out.writeByte(packet.msgType.toInt())
        out.writeByte(flags)
        out.writeInt(packet.requestId)
        out.writeInt(packet.seqPos)
        out.writeShort(packet.chunkLen)
        out.writeShort(packet.hiddenDim)
        out.writeInt(packet.payload.size)
        out.write(packet.payload)
        out.flush()
    }

    fun readPacket(input: DataInputStream): TensorPacket {
        val magic = input.readShort()
        require(magic == MAGIC) { "Invalid tensor frame magic: 0x${magic.toString(16)}" }
        val msgType = input.readByte()
        val flags = input.readByte().toInt() and 0xFF
        val requestId = input.readInt()
        val seqPos = input.readInt()
        val chunkLen = input.readUnsignedShort()
        val hiddenDim = input.readUnsignedShort()
        val payloadLen = input.readInt()
        require(payloadLen in 0..MAX_TENSOR_BYTES) { "Invalid tensor payload len: $payloadLen" }
        val payload = ByteArray(payloadLen)
        if (payloadLen > 0) input.readFully(payload)
        return TensorPacket(
            msgType = msgType,
            precision = if ((flags and FLAG_INT8) != 0) ActivationPrecision.INT8 else ActivationPrecision.FP16,
            isPrefillChunk = (flags and FLAG_PREFILL_CHUNK) != 0,
            requestId = requestId,
            seqPos = seqPos,
            chunkLen = chunkLen,
            hiddenDim = hiddenDim,
            payload = payload
        )
    }
}

/**
 * Runs on each Supporting Device (Worker) to execute assigned transformer layers on incoming activations.
 */
class TensorWorkerServer(
    private val tlsIdentity: EphemeralTlsIdentity,
    private val bindAddress: InetAddress,
    private val port: Int,
    private val onForwardRequest: suspend (TensorWireProtocol.TensorPacket) -> ByteArray
) {
    private var serverSocket: SSLServerSocket? = null
    private var acceptJob: Job? = null

    val boundPort: Int
        get() = serverSocket?.localPort ?: port

    fun start(scope: CoroutineScope) {
        stop()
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
                    handleClient(client)
                }
            }
        }
    }

    private suspend fun handleClient(socket: SSLSocket) {
        try {
            val peerIp = socket.inetAddress?.hostAddress.orEmpty()
            if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(peerIp)) {
                throw SecurityException("Rejected non-private tensor peer $peerIp")
            }
            socket.tcpNoDelay = true
            socket.keepAlive = true
            socket.trafficClass = 0x10 // IPTOS_LOWDELAY
            socket.soTimeout = 8000
            socket.startHandshake()
            socket.soTimeout = 0
            val input = DataInputStream(BufferedInputStream(socket.inputStream, 32 * 1024))
            val output = DataOutputStream(BufferedOutputStream(socket.outputStream, 32 * 1024))
            while (!socket.isClosed) {
                val req = TensorWireProtocol.readPacket(input)
                val resp = try {
                    val outPayload = onForwardRequest(req)
                    req.copy(
                        msgType = TensorWireProtocol.MSG_FORWARD_RESP,
                        payload = outPayload
                    )
                } catch (e: Exception) {
                    val errBytes = (e.message ?: "Forward failed").toByteArray(Charsets.UTF_8)
                    req.copy(
                        msgType = TensorWireProtocol.MSG_ERROR,
                        payload = errBytes
                    )
                }
                TensorWireProtocol.writePacket(output, resp)
            }
        } catch (_: Exception) {
            // Connection closed cleanly or reset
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

/**
 * Persistent low-latency TLS 1.3 tensor hop client maintained by the Primary Orchestrator for each Worker.
 */
class TensorHopClient(
    private val tlsIdentity: EphemeralTlsIdentity,
    val host: String,
    val port: Int,
    val peerCertFingerprint: String
) {
    data class HopResult(
        val outputActivation: ByteArray,
        val roundTripMs: Double
    )

    private val ioMutex = Mutex()
    private var socket: SSLSocket? = null
    private var input: DataInputStream? = null
    private var output: DataOutputStream? = null

    private fun ensureConnected() {
        val current = socket
        if (current != null && !current.isClosed && current.isConnected) return
        closeInternal()
        val s = tlsIdentity.createClientSocket(
            host = host,
            port = port,
            expectedPeerFingerprint = peerCertFingerprint,
            connectTimeoutMs = 4000
        )
        s.tcpNoDelay = true
        s.trafficClass = 0x10
        s.soTimeout = 15_000
        socket = s
        input = DataInputStream(BufferedInputStream(s.inputStream, 32 * 1024))
        output = DataOutputStream(BufferedOutputStream(s.outputStream, 32 * 1024))
    }

    suspend fun forwardHop(
        requestId: Int,
        seqPos: Int,
        chunkLen: Int,
        hiddenDim: Int,
        precision: ActivationPrecision,
        isPrefillChunk: Boolean,
        activationBytes: ByteArray
    ): HopResult = withContext(Dispatchers.IO) {
        ioMutex.withLock {
            val req = TensorWireProtocol.TensorPacket(
                msgType = TensorWireProtocol.MSG_FORWARD_REQ,
                precision = precision,
                isPrefillChunk = isPrefillChunk,
                requestId = requestId,
                seqPos = seqPos,
                chunkLen = chunkLen,
                hiddenDim = hiddenDim,
                payload = activationBytes
            )

            var lastErr: Exception? = null
            for (attempt in 0..1) {
                var writeCompleted = false
                try {
                    val t0 = System.nanoTime()
                    ensureConnected()
                    val out = checkNotNull(output)
                    val inp = checkNotNull(input)
                    TensorWireProtocol.writePacket(out, req)
                    writeCompleted = true
                    val resp = TensorWireProtocol.readPacket(inp)
                    require(resp.msgType == TensorWireProtocol.MSG_FORWARD_RESP) {
                        val msg = if (resp.payload.isNotEmpty()) resp.payload.toString(Charsets.UTF_8) else "Worker returned tensor error packet"
                        msg
                    }
                    val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
                    return@withLock HopResult(resp.payload, elapsedMs)
                } catch (ce: CancellationException) {
                    throw ce
                } catch (e: Exception) {
                    lastErr = e
                    closeInternal()
                    if (writeCompleted) break // Avoid duplicating stateful KV-cache updates on retry
                }
            }
            throw checkNotNull(lastErr)
        }
    }

    fun close() {
        closeInternal()
    }

    private fun closeInternal() {
        runCatching { socket?.close() }
        socket = null
        input = null
        output = null
    }
}
