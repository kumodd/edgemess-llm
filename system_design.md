## 1. Architectural Overview & Topology

**EdgeMesh LLM** uses a **Star-Ring Hybrid Topology** over a private local wireless network (Wi-Fi Direct / Local-Only Hotspot on 5 GHz or 6 GHz bands).

* **Control Plane (Star Topology):** The **Primary Device (Orchestrator)** maintains direct encrypted control sockets with each **Supporting Device (Worker)** for cluster formation, capability profiling, model shard distribution, heartbeat telemetry, and fault recovery.
* **Data Plane (Pipeline Parallelism Ring):** During inference, hidden-state activations flow sequentially through transformer layer shards across devices (`Primary -> Worker 1 -> Worker 2 -> Primary`), minimizing network hops and memory overhead compared to tensor parallelism.

---

## 2. Core System Components

### A. Primary Device (Orchestrator Node)

1. **UI & Chat Presentation Layer (Jetpack Compose):** Renders the chat stream, token-per-second (TPS) metrics, thermal/battery gauges, and cluster topology status.
2. **Cluster & Discovery Manager:** Uses Android `WifiP2pManager` (Wi-Fi Direct) / `NetworkServiceDiscovery` (NSD) paired with out-of-band QR code / PIN SPAKE2 key exchange to establish a private, zero-internet LAN.
3. **Capability Profiler & Shard Planner:** Queries `ActivityManager` (available RAM via `getMemoryInfo`), SoC/NPU/GPU capabilities (Vulkan/OpenCL support), thermal headroom (`PowerManager.getThermalHeadroom`), and battery state to compute an optimal layer-split ratio.
4. **Model Partitioner & Chunk Streamer:** Dynamically slices GGUF/quantized model files (e.g., Q4_K_M 9B model $\approx$ 5.2–5.8 GB total) into contiguous transformer block shards, streaming them over parallel TCP sockets with SHA-256 chunk verification.
5. **Inference Coordinator & KV-Cache Manager:** Holds the tokenizer, embedding layer, initial transformer layers, and final LM head/sampler. Manages conversation state and coordinates distributed KV-cache lifecycle across turns.
6. **Watchdog & Fault Recovery Engine:** Monitors 500 ms heartbeats, triggers thermal throttling, and orchestrates live shard re-allocation if a worker drops.

### B. Supporting Device (Worker Node)

1. **Foreground Execution Service (`connectedDevice` / `dataSync`):** Runs with a persistent notification and `PARTIAL_WAKE_LOCK` + `WIFI_MODE_FULL_LOW_LATENCY` to prevent Android Doze/background process termination.
2. **Shard Receiver & Integrity Verifier:** Writes incoming model layer shards to app-private storage (`Context.getFilesDir()`), validates SHA-256 checksums, and memory-maps (`mmap`) weights into native C++ memory.
3. **Native Inference Worker Engine (JNI + C++ / llama.cpp / MLC-LLM):** Executes assigned transformer layers using ARM NEON/SVE2 CPU intrinsics and Vulkan/OpenCL GPU acceleration. Maintains local KV-cache tensors for its assigned layers.
4. **Telemetry Reporter:** Streams real-time memory pressure, skin/battery temperature, battery drain rate, and layer execution latency back to the Primary Device.

---

## 3. Distributed AI Inference Strategy (9B Parameter Target)

To meet **< 2.8 GB RAM per device** across 3 phones and **4–8 tokens/sec** over Wi-Fi:

| Design Choice | Specification | Rationale |
| --- | --- | --- |
| **Model Format & Quantization** | **4-bit Quantized (Q4_K_M / IQ4_XS)** GGUF (~5.4 GB weights) | Fits comfortably within $3 \times 2.8\text{ GB} = 8.4\text{ GB}$ total cluster budget, leaving ~3.0 GB combined headroom for KV-cache, activations, and OS overhead. |
| **Parallelism Strategy** | **Layer-wise Pipeline Parallelism** | Tensor parallelism requires AllReduce synchronization twice per transformer layer (~64–80 syncs/token), which saturates mobile Wi-Fi latency. Pipeline parallelism requires only **2–3 network transfers per token**. |
| **Activation Compression** | **FP16 / BF16 (or INT8 quantized activations)** | A single token's hidden state ($d_{model} = 4096$) in FP16 is only **8 KB** per hop—transmitting in **< 0.5 ms** over 5/6 GHz Wi-Fi Direct. |
| **Micro-Batching (Prefill)** | **Chunked Prefill Pipelining** | During prompt processing, the prompt is split into chunks (e.g., 64 tokens) so Device 1 processes Chunk 2 while Device 2 processes Chunk 1, hiding network latency. |
| **KV-Cache Management** | **Distributed Local KV-Cache + Sliding Window / Quantized KV (Q8_0)** | Each device stores KV-cache strictly for its own assigned layers, avoiding cross-device cache transfers and preserving multi-turn conversation continuity (`FR-10`). |

---

## 4. Network & Security Architecture

### Private Wireless Transport

* **Primary Transport:** **Wi-Fi Direct (`WifiP2pManager`)** operating on **5 GHz or 6 GHz (Wi-Fi 6/6E)** channels, creating a direct peer-to-peer subnet (`192.168.49.x`) with zero internet routing (`O2`, `O6`).
* **Socket Separation:**
* **Control & Telemetry Channel (Port A):** Lightweight Protobuf/gRPC over TLS 1.3 for cluster state, heartbeats, and KV-cache eviction commands.
* **Tensor Data Channel (Port B):** Raw binary framing over persistent TCP sockets (`TCP_NODELAY` enabled) to eliminate serialization overhead when passing activation tensors.
* **Model Transfer Channel (Port C):** Multi-stream chunked TCP transfer for initial shard distribution.



### Zero-Trust Local Security

1. **Pairing & Authentication:** Primary device generates a session secret and ephemeral public key rendered as a **QR Code** (or 6-digit PIN). Devices perform a **SPAKE2** password-authenticated key exchange to derive a shared session key without external PKI.
2. **Encryption in Transit:** All control, model shard, and activation traffic is encrypted via **TLS 1.3 (AES-256-GCM / ChaCha20-Poly1305)** using ephemeral self-signed X.509 certificates pinned to the SPAKE2 handshake.
3. **Network Isolation:** Sockets bind strictly to the P2P network interface IP (`p2p0` / `wlan1`), preventing exposure on public Wi-Fi or cellular interfaces.

---

## 5. End-to-End Execution Flows

### Phase 1: Cluster Setup & Proportional Shard Allocation

1. **Discovery & Handshake:** Primary creates a Wi-Fi Direct group; Workers scan QR code, connect to P2P group, and complete SPAKE2 + TLS mutual authentication.
2. **Capability Benchmarking:** Each node reports free RAM ($M_i$), thermal headroom ($T_i$), and runs a 200 ms micro-benchmark (matrix multiplication FLOPS) to compute a capability score $S_i$.
3. **Dynamic Layer Partitioning:** Primary calculates layer weights $W_i \propto S_i$ capped by memory ceiling $M_i \le 2.8\text{ GB}$ (e.g., Primary: Layers 0–13 + Embeddings/Head; Worker 1: Layers 14–27; Worker 2: Layers 28–39).
4. **Shard Streaming & Verification:** Primary streams byte ranges of the GGUF file directly from local storage to each Worker. Workers verify SHA-256 hashes and load weights via `mmap`.

### Phase 2: Distributed Token Generation Loop

1. **Tokenization (Primary):** User prompt is tokenized; embeddings are computed on Primary.
2. **Forward Pass (Pipeline):**
* Primary executes Layers $0 \dots L_1$, serializes hidden state tensor ($8\text{ KB}$ in FP16), and pushes over Tensor Socket to Worker 1.
* Worker 1 executes Layers $L_1+1 \dots L_2$, appends to its local KV-cache, and pushes hidden state to Worker 2.
* Worker 2 executes Layers $L_2+1 \dots L_N$ and returns the final hidden state to Primary.


3. **Sampling & Streaming (Primary):** Primary runs the LM Head, applies temperature/top-p sampling, streams the decoded token to the UI, and feeds the new token ID back into Step 2.

---

## 6. Fault Tolerance, Thermal & Resource Management

| Scenario | Detection Mechanism | Automated System Response |
| --- | --- | --- |
| **Thermal Throttling (`FR-13`)** | Android `ThermalStatus` reaches `MODERATE`/`SEVERE` or `getThermalHeadroom() > 0.85` | Primary throttles token generation rate (inserts inter-token cooldown) or shifts 2–3 layers away from the overheating node during idle intervals. |
| **Low Battery (`FR-13`)** | Battery level `< 15%` and not charging | UI alerts user; Primary offers one-tap graceful offload of that node's layers to remaining devices if memory permits. |
| **Worker Disconnection (`FR-14`, `FR-15`)** | Missed 3 consecutive heartbeats (`1.5s`) or TCP `RST` | Inference pauses cleanly. Primary checks if remaining 2 devices have enough combined RAM to absorb the dropped shard (e.g., expanding to 2.8–3.2 GB/device or switching to a smaller context window). If yes, re-streams missing layers and resumes from the saved conversation prompt history. |
| **Android OS Process Kill** | `onTrimMemory(TRIM_MEMORY_RUNNING_CRITICAL)` | Worker evicts non-essential buffers, shrinks KV-cache window, and notifies Primary to cap max context length before OOM occurs. |

---

## 7. Phased Alignment with Delivery Milestones

* **Weeks 1–3 (2-Device Prototype):** Implement `WifiP2pManager` pairing, static 50/50 GGUF layer split over raw TCP, JNI `llama.cpp` pipeline execution, and basic Compose chat UI.
* **Weeks 4–6 (3-Device & Auto-Distribution):** Introduce capability scoring, dynamic range-based shard streaming with SHA-256 checks, chunked prefill pipelining, and stateful multi-turn KV-cache tracking.
* **Weeks 7–8 (Hardening & Telemetry):** Add SPAKE2 QR pairing + TLS 1.3 pinning, `PowerManager` thermal hooks, foreground service wake-locks, live telemetry dashboard, and automatic 3-to-2 node failover recovery.