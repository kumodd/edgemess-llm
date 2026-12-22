#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace edgemesh {

enum class EpMode : int {
    DISABLED = 0,
    LOCAL_ONLY = 1,
    STATIC_REMOTE = 2,
    ADAPTIVE = 3,
};

struct EpPeerMetrics {
    double rttUs = 2500.0;                 // EWMA round-trip latency (microseconds)
    double bandwidthBytesPerUs = 50.0;     // ~50 MB/s default Wi-Fi Direct
    double computeUsPerExpert = 800.0;     // EWMA compute time per routed expert
    uint64_t availableRamBytes = 0;
    int thermalLevel = 0;                  // 0=NOMINAL .. 4=CRITICAL
    double cpuLoadPenalty = 1.0;           // >= 1.0
    bool isHealthy = true;
    int queueDepth = 0;
};

struct EpLayerPlan {
    int32_t layerIndex = -1;
    // primaryOwner[e] -> device index (0 = Primary CPU, 1..N = RPC worker index)
    std::vector<int32_t> primaryOwner;
    // replicas[e] -> additional device indices holding a copy of expert e
    std::vector<std::vector<int32_t>> replicas;
};

struct EpManifestConfig {
    EpMode mode = EpMode::DISABLED;
    int32_t nLayers = 0;
    int32_t nExperts = 0;
    int32_t nExpertUsed = 0;
    std::vector<std::string> deviceIds;    // index 0 = Primary, 1..N = Workers
    std::vector<EpLayerPlan> layers;       // sparse or dense per-layer assignments
    uint64_t maxLocalReplicaBytes = 0;     // bounded hot-expert cache cap
};

struct EpTelemetrySnapshot {
    int mode = 0;
    uint64_t localExpertExecs = 0;
    uint64_t remoteExpertExecs = 0;
    uint64_t adaptiveLocalRedirects = 0;
    uint64_t failoverCount = 0;
    uint64_t rpcDispatchCount = 0;
    uint64_t skippedIdleWorkers = 0;
    uint64_t totalLocalTimeUs = 0;
    uint64_t totalRemoteTimeUs = 0;
    uint64_t networkTransferBytes = 0;
    uint64_t hotCachePromotions = 0;
    uint64_t hotCacheBytesUsed = 0;
    std::vector<uint64_t> allocatedBytesPerDevice;
    std::vector<double> avgLayerLatencyUs;
    std::vector<uint64_t> layerExecCounts;
    std::vector<uint64_t> rpcDispatchesPerDevice;
};

// Incremental Expert Parallelism (EP) runtime plugged into llama.cpp via llama_ep_hooks.
// Preserves original Top-K routing, weights, shared experts, HC streams, PLE, and MTP intact.
class EpRuntime {
public:
    EpRuntime();
    ~EpRuntime();

    EpRuntime(const EpRuntime&) = delete;
    EpRuntime& operator=(const EpRuntime&) = delete;

    // Configure from structured manifest (returns false on invalid config).
    bool configure(const EpManifestConfig& cfg);

    // Configure from JSON emitted by Kotlin EpPlacementPlanner.
    bool configureFromJson(const std::string& json, EpMode modeOverride = static_cast<EpMode>(-1));

    // Must be called before llama_model_load_from_file() so sharded expert tensors
    // allocate directly on each owning device's backend buffer (no 256-expert duplication).
    void bindLoadingDevices(ggml_backend_dev_t const* rpcDevs, size_t nRpcDevs);

    // Set execution mode dynamically (e.g., for A/B/C/D benchmarking).
    void setMode(EpMode mode);
    EpMode mode() const { return mode_.load(std::memory_order_relaxed); }

    // Update live network/device telemetry for adaptive scheduling (Step 7).
    void updatePeerMetrics(size_t deviceIndex, const EpPeerMetrics& metrics);
    void setPeerHealth(size_t deviceIndex, bool healthy);

    // Optional bounded hot-expert caching & selective replication (Step 8).
    // Promotes the hottest remote experts into local CPU replicas without exceeding maxBytesBudget.
    // Returns number of newly promoted experts.
    size_t promoteHotExperts(int32_t maxNewPerLayer, uint64_t maxBytesBudget);

    // Telemetry snapshot & JSON serializer.
    EpTelemetrySnapshot getTelemetry() const;
    std::string getTelemetryJson() const;
    void resetTelemetry();

    // Hook vtable passed via llama_model_params.ep_hooks / .ep_ctx.
    const llama_ep_hooks* hooks() const { return &hooks_; }

    // Exposed static hook trampolines.
    static bool hookIsLayerSharded(void* ctx, int32_t il);
    static bool hookIsLayerActive(void* ctx, int32_t il);
    static bool hookLoadExpertTensor(
            void* ctx,
            int32_t il,
            int32_t role,
            const struct ggml_tensor* tmpl,
            llama_ep_read_range_t read_range,
            void* reader_ud);
    static bool hookFinalizeLoad(void* ctx);
    static void hookBindBackends(
            void* ctx,
            ggml_backend_t cpu_backend,
            ggml_backend_t const* rpc_backends,
            size_t n_rpc_backends,
            int32_t n_threads);
    static struct ggml_tensor* hookBuildMoeGraph(
            void* ctx,
            struct ggml_context* ctx0,
            ggml_backend_sched_t sched,
            struct ggml_cgraph* gf,
            int32_t il,
            struct ggml_tensor* cur,
            struct ggml_tensor* selected_experts,
            struct ggml_tensor* weights,
            const struct llama_ep_moe_desc* desc);

private:
    static constexpr int32_t kNumRoles = 16;
    static constexpr int64_t kMaxChunkTokens = 32;

    struct DeviceTensorSet {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor* tensors[kNumRoles] = {};
        // Compact sorted list of global expert IDs resident on this device for this layer.
        std::vector<int32_t> ownedExperts;
        // globalToLocal[globalId] -> local slice index [0..ownedExperts.size()-1] or -1.
        std::vector<int32_t> globalToLocal;
        // Track whether each local slice is a dynamic replica (for LRU eviction).
        std::vector<bool> isDynamicReplica;
        std::vector<uint64_t> lastUsedStep;
        uint64_t generation = 1; // incremented on dynamic replica rebuild
    };

    struct SubgraphKey {
        int32_t il;
        int32_t devIdx;
        int32_t chunkTokens;
        bool operator<(const SubgraphKey& o) const {
            if (il != o.il) return il < o.il;
            if (devIdx != o.devIdx) return devIdx < o.devIdx;
            return chunkTokens < o.chunkTokens;
        }
    };

    struct CachedSubgraph {
        uint64_t generation = 0;
        ggml_context* inputCtx = nullptr;
        ggml_backend_buffer_t inputBuf = nullptr;
        ggml_context* graphCtx = nullptr;
        ggml_cgraph* gf = nullptr;
        ggml_gallocr_t gallocr = nullptr;
        ggml_tensor* curIn = nullptr;
        ggml_tensor* idsIn = nullptr;
        ggml_tensor* weightsIn = nullptr;
        ggml_tensor* partialOut = nullptr;
        ~CachedSubgraph();
    };

    struct RawTensorMeta {
        bool present = false;
        ggml_type type = GGML_TYPE_F32;
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        size_t nb[GGML_MAX_DIMS] = {0, 0, 0, 0};
        size_t expertSliceBytes = 0;
        int expertDim = 2; // 2 for 3D weights, 1 for 2D biases, 0 for 1D per-expert scales, -1 for scalar
        // Raw host copy kept ONLY if dynamic replication (Step 8) needs to promote from Primary/GGUF later;
        // for zero-duplication on mobile, this stores ONLY the GGUF reader path? No, we keep per-device tensors
        // and promote by pulling from the owning remote RPC backend via ggml_backend_tensor_get!
    };

    struct LayerState {
        int32_t il = -1;
        bool sharded = false;
        int32_t nExpert = 0;
        int32_t nExpertUsed = 0;
        llama_ep_moe_desc desc = {};
        std::vector<int32_t> primaryOwner;
        std::vector<std::vector<int32_t>> replicas;
        std::vector<DeviceTensorSet> devShards; // size = nDevices
        RawTensorMeta metas[kNumRoles];
        std::vector<uint64_t> hitCounts; // per-expert activation counter
        uint64_t bytesPerExpert = 0;
    };

    struct CustomOpArgs {
        EpRuntime* runtime = nullptr;
        int32_t il = -1;
        llama_ep_moe_desc desc = {};
    };

    class RemoteWorker {
    public:
        RemoteWorker(size_t devIdx, ggml_backend_t backend);
        ~RemoteWorker();
        void submit(std::function<bool()> fn);
        bool wait();
        ggml_backend_t backend() const { return backend_; }
    private:
        size_t devIdx_;
        ggml_backend_t backend_;
        std::thread thread_;
        std::mutex mu_;
        std::condition_variable cv_;
        bool stop_ = false;
        bool hasJob_ = false;
        bool jobDone_ = true;
        bool lastOk_ = true;
        std::function<bool()> job_;
        void loop();
    };

    bool isLayerShardedImpl(int32_t il) const;
    bool isLayerActiveImpl(int32_t il) const;
    bool loadExpertTensorImpl(
            int32_t il,
            int32_t role,
            const ggml_tensor* tmpl,
            llama_ep_read_range_t readRange,
            void* readerUd);
    bool finalizeLoadImpl();
    void bindBackendsImpl(
            ggml_backend_t cpuBackend,
            ggml_backend_t const* rpcBackends,
            size_t nRpcBackends,
            int32_t nThreads);
    ggml_tensor* buildMoeGraphImpl(
            ggml_context* ctx0,
            ggml_backend_sched_t sched,
            ggml_cgraph* gf,
            int32_t il,
            ggml_tensor* cur,
            ggml_tensor* selectedExperts,
            ggml_tensor* weights,
            const llama_ep_moe_desc* desc);

    static void customOpThunk(ggml_tensor* dst, int ith, int nth, void* userdata);
    void executeMoeLayer(
            ggml_tensor* dst,
            const ggml_tensor* cur,
            const ggml_tensor* selectedExperts,
            const ggml_tensor* weights,
            const CustomOpArgs& args);

    int32_t selectDeviceForExpert(
            const LayerState& layer,
            int32_t expertId,
            const std::vector<int32_t>& assignedPerDev,
            const std::vector<bool>& devAlreadyActive,
            int32_t nEmb,
            int32_t chunkTokens,
            bool& outRedirectedLocal) const;

    bool runDeviceSubgraph(
            LayerState& layer,
            size_t devIdx,
            int32_t chunkTokens,
            const float* curChunk,
            const int32_t* localIds,
            const float* localWeights,
            float* outPartial,
            uint64_t& outWireBytes,
            uint64_t& outElapsedUs);

    CachedSubgraph* getOrBuildSubgraph(LayerState& layer, size_t devIdx, int32_t chunkTokens);
    ggml_backend_t backendForDevice(size_t devIdx) const;
    ggml_backend_buffer_type_t buftForLoadingDevice(size_t devIdx) const;
    bool rebuildLocalShardWithExtraExperts(LayerState& layer, const std::vector<int32_t>& extraExperts,
                                           const std::vector<int32_t>& srcDevForExtra);
    void releaseSubgraphsForLayer(int32_t il);
    void releaseDeviceResources();
    void stopRemoteWorkers();

    llama_ep_hooks hooks_{};
    std::atomic<EpMode> mode_{EpMode::DISABLED};
    int32_t nLayers_ = 0;
    int32_t nExperts_ = 0;
    int32_t nExpertUsed_ = 0;
    std::vector<std::string> deviceIds_;
    size_t nDevices_ = 1; // 0 = Primary CPU, 1..N = remote Workers

    // Loading-time RPC devices (borrowed pointers valid during llama_model_load_from_file)
    std::vector<ggml_backend_dev_t> loadingRpcDevs_;

    // Execution-time backends
    ggml_backend_t outerCpuBackend_ = nullptr; // Scheduler's CPU backend (for pinning GGML_OP_CUSTOM)
    ggml_backend_t localCpuBackend_ = nullptr; // Dedicated non-polling CPU backend
    std::vector<ggml_backend_t> rpcBackends_;
    std::vector<std::unique_ptr<RemoteWorker>> remoteWorkers_;
    int32_t nThreads_ = 1;

    mutable std::mutex mu_;
    std::vector<LayerState> layers_;
    std::deque<CustomOpArgs> opArgsPool_;
    std::map<SubgraphKey, std::unique_ptr<CachedSubgraph>> subgraphs_;
    std::vector<EpPeerMetrics> peerMetrics_;
    std::vector<uint64_t> allocatedBytesPerDevice_;
    std::atomic<uint64_t> stepCounter_{0};
    uint64_t maxLocalReplicaBytes_ = 0;
    uint64_t hotCacheBytesUsed_ = 0;
    uint64_t hotCachePromotions_ = 0;

    // Telemetry counters
    mutable std::mutex telMu_;
    uint64_t localExpertExecs_ = 0;
    uint64_t remoteExpertExecs_ = 0;
    uint64_t adaptiveLocalRedirects_ = 0;
    uint64_t failoverCount_ = 0;
    uint64_t rpcDispatchCount_ = 0;
    uint64_t skippedIdleWorkers_ = 0;
    uint64_t totalLocalTimeUs_ = 0;
    uint64_t totalRemoteTimeUs_ = 0;
    uint64_t networkTransferBytes_ = 0;
    std::vector<uint64_t> rpcDispatchesPerDevice_;
    std::vector<uint64_t> layerTimeUs_;
    std::vector<uint64_t> layerExecCounts_;
};

} // namespace edgemesh
