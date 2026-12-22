package com.edgemesh.llm.network

import com.edgemesh.llm.security.EphemeralTlsIdentity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import javax.net.ssl.SSLServerSocket
import javax.net.ssl.SSLSocket

/**
 * Zero-Trust Encrypted mTLS 1.3 Tunnel for `ggml-rpc`:
 * - Worker-side [WorkerRpcTlsIngress] listens on private/loopback interface using pinned mTLS 1.3
 *   and forwards decrypted bytes strictly to local `127.0.0.1:<localRpcPort>`.
 * - Primary-side [PrimaryRpcTlsProxy] listens on `127.0.0.1:<proxyPort>` for `ggml_backend_rpc`
 *   and forwards every byte over pinned mTLS 1.3 to the Worker's [WorkerRpcTlsIngress].
 */
object TlsRpcTunnel {

    private const val PIPE_BUFFER_BYTES = 256 * 1024

    class WorkerRpcTlsIngress(
        private val tlsIdentity: EphemeralTlsIdentity,
        private val bindAddress: InetAddress,
        private val localRpcPort: Int,
        port: Int = 0
    ) {
        private var serverSocket: SSLServerSocket? = null
        private var acceptJob: Job? = null
        private val activeSockets = Collections.synchronizedSet(HashSet<Socket>())
        private val bytesReceivedCounter = AtomicLong(0L)
        private val bytesSentCounter = AtomicLong(0L)
        private val lastActivityAtMs = AtomicLong(0L)
        private val activeTunnelCount = AtomicInteger(0)

        val boundPort: Int
            get() = serverSocket?.localPort ?: 0

        val bytesReceived: Long
            get() = bytesReceivedCounter.get()

        val bytesSent: Long
            get() = bytesSentCounter.get()

        val totalBytesTransferred: Long
            get() = bytesReceivedCounter.get() + bytesSentCounter.get()

        val lastActivityMs: Long
            get() = lastActivityAtMs.get()

        val activeConnections: Int
            get() = activeTunnelCount.get().coerceAtLeast(0)

        fun hasRecentActivity(withinMs: Long = 2000L): Boolean {
            val last = lastActivityAtMs.get()
            return last > 0L && (System.currentTimeMillis() - last) <= withinMs
        }

        fun resetTransferStats() {
            bytesReceivedCounter.set(0L)
            bytesSentCounter.set(0L)
            lastActivityAtMs.set(0L)
        }

        fun start(scope: CoroutineScope): Int {
            stop()
            val server = tlsIdentity.createServerSocket(
                port = 0,
                bindAddress = bindAddress,
                requirePinnedPeer = true
            )
            serverSocket = server
            acceptJob = scope.launch(Dispatchers.IO) {
                while (isActive && !server.isClosed) {
                    val remoteSock = try {
                        server.accept() as SSLSocket
                    } catch (_: SocketException) {
                        break
                    } catch (_: Exception) {
                        continue
                    }
                    launch(Dispatchers.IO) {
                        bridgeInbound(remoteSock, scope)
                    }
                }
            }
            return server.localPort
        }

        private suspend fun bridgeInbound(remoteSock: SSLSocket, scope: CoroutineScope) {
            var localSock: Socket? = null
            activeSockets.add(remoteSock)
            activeTunnelCount.incrementAndGet()
            try {
                val peerIp = remoteSock.inetAddress?.hostAddress.orEmpty()
                if (!NetworkInterfaceBinder.isPrivateOrLoopbackHost(peerIp)) {
                    throw SecurityException("Rejected non-private RPC tunnel peer $peerIp")
                }
                remoteSock.tcpNoDelay = true
                remoteSock.keepAlive = true
                remoteSock.trafficClass = 0x10
                runCatching {
                    remoteSock.sendBufferSize = 1024 * 1024
                    remoteSock.receiveBufferSize = 1024 * 1024
                }
                remoteSock.soTimeout = 8000
                remoteSock.startHandshake()
                remoteSock.soTimeout = 0

                val target = Socket()
                target.tcpNoDelay = true
                target.keepAlive = true
                runCatching {
                    target.sendBufferSize = 1024 * 1024
                    target.receiveBufferSize = 1024 * 1024
                }
                target.connect(InetSocketAddress("127.0.0.1", localRpcPort), 4000)
                localSock = target
                activeSockets.add(target)

                val downJob = scope.launch(Dispatchers.IO) {
                    pipeStream(remoteSock.inputStream, target.outputStream, bytesReceivedCounter, lastActivityAtMs)
                    runCatching { target.shutdownOutput() }
                }
                pipeStream(target.inputStream, remoteSock.outputStream, bytesSentCounter, lastActivityAtMs)
                withTimeoutOrNull(400L) { downJob.join() }
                downJob.cancel()
            } catch (_: Exception) {
                // Tunnel closed or peer disconnected
            } finally {
                activeTunnelCount.decrementAndGet()
                activeSockets.remove(remoteSock)
                localSock?.let { activeSockets.remove(it) }
                runCatching { localSock?.close() }
                runCatching { remoteSock.close() }
            }
        }

        fun closeActiveClients() {
            synchronized(activeSockets) {
                activeSockets.toList().forEach { runCatching { it.close() } }
                activeSockets.clear()
            }
        }

        fun stop() {
            acceptJob?.cancel()
            acceptJob = null
            runCatching { serverSocket?.close() }
            serverSocket = null
            closeActiveClients()
        }
    }

    class PrimaryRpcTlsProxy(
        private val tlsIdentity: EphemeralTlsIdentity,
        private val workerHost: String,
        private val workerRpcTlsPort: Int,
        private val workerCertFingerprint: String
    ) {
        private val serverSocket = ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0), 8)
        }
        private var acceptJob: Job? = null
        private val activeSockets = Collections.synchronizedSet(HashSet<Socket>())
        private val bytesProxiedCounter = AtomicLong(0L)
        private val lastActivityAtMs = AtomicLong(0L)

        val localPort: Int
            get() = serverSocket.localPort

        val localEndpoint: String
            get() = "127.0.0.1:$localPort"

        val bytesProxied: Long
            get() = bytesProxiedCounter.get()

        fun hasRecentActivity(withinMs: Long = 15_000L): Boolean {
            val last = lastActivityAtMs.get()
            return last > 0L && (System.currentTimeMillis() - last) <= withinMs
        }

        fun start(scope: CoroutineScope) {
            acceptJob?.cancel()
            acceptJob = scope.launch(Dispatchers.IO) {
                while (isActive && !serverSocket.isClosed) {
                    val localSock = try {
                        serverSocket.accept()
                    } catch (_: SocketException) {
                        break
                    } catch (_: Exception) {
                        continue
                    }
                    launch(Dispatchers.IO) {
                        bridgeOutbound(localSock, scope)
                    }
                }
            }
        }

        private suspend fun bridgeOutbound(localSock: Socket, scope: CoroutineScope) {
            var remoteSock: SSLSocket? = null
            activeSockets.add(localSock)
            try {
                if (serverSocket.isClosed) return
                localSock.tcpNoDelay = true
                localSock.keepAlive = true
                runCatching {
                    localSock.sendBufferSize = 1024 * 1024
                    localSock.receiveBufferSize = 1024 * 1024
                }
                val tls = tlsIdentity.createClientSocket(
                    host = workerHost,
                    port = workerRpcTlsPort,
                    expectedPeerFingerprint = workerCertFingerprint,
                    connectTimeoutMs = 6000
                )
                tls.tcpNoDelay = true
                tls.keepAlive = true
                tls.trafficClass = 0x10
                runCatching {
                    tls.sendBufferSize = 1024 * 1024
                    tls.receiveBufferSize = 1024 * 1024
                }
                tls.soTimeout = 0
                remoteSock = tls
                activeSockets.add(tls)

                val downJob = scope.launch(Dispatchers.IO) {
                    pipeStream(tls.inputStream, localSock.outputStream, bytesProxiedCounter, lastActivityAtMs)
                    runCatching { localSock.shutdownOutput() }
                }
                pipeStream(localSock.inputStream, tls.outputStream, bytesProxiedCounter, lastActivityAtMs)
                withTimeoutOrNull(400L) { downJob.join() }
                downJob.cancel()
            } catch (_: Exception) {
                // Connection interrupted or closed
            } finally {
                activeSockets.remove(localSock)
                remoteSock?.let { activeSockets.remove(it) }
                runCatching { remoteSock?.close() }
                runCatching { localSock.close() }
            }
        }

        fun close() {
            acceptJob?.cancel()
            acceptJob = null
            runCatching { serverSocket.close() }
            synchronized(activeSockets) {
                activeSockets.toList().forEach { runCatching { it.close() } }
                activeSockets.clear()
            }
        }
    }

    private fun pipeStream(
        inp: InputStream,
        out: OutputStream,
        counter: AtomicLong? = null,
        lastActivityAtMs: AtomicLong? = null
    ) {
        val buf = ByteArray(PIPE_BUFFER_BYTES)
        var bytesSinceFlush = 0
        val flushThresholdBytes = 512 * 1024
        try {
            while (true) {
                val read = inp.read(buf)
                if (read <= 0) break
                out.write(buf, 0, read)
                bytesSinceFlush += read
                // Flush immediately for interactive frames (no buffered bytes waiting),
                // or every 512 KB during bulk weight streaming to avoid small TLS record fragmentation.
                if (bytesSinceFlush >= flushThresholdBytes || runCatching { inp.available() }.getOrDefault(0) == 0) {
                    out.flush()
                    bytesSinceFlush = 0
                }
                counter?.addAndGet(read.toLong())
                lastActivityAtMs?.set(System.currentTimeMillis())
            }
            if (bytesSinceFlush > 0) {
                out.flush()
            }
        } catch (_: Exception) {
            // EOF / socket closed
        }
    }
}
