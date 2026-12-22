#include "ep_runtime.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

namespace edgemesh {

namespace {

enum LlmFfnOpMirror : int32_t {
    MIRROR_FFN_NONE = 0,
    MIRROR_FFN_SILU = 1,
    MIRROR_FFN_GELU = 2,
    MIRROR_FFN_GELU_ERF = 3,
    MIRROR_FFN_RELU = 4,
    MIRROR_FFN_RELU_SQR = 5,
    MIRROR_FFN_SWIGLU = 6,
    MIRROR_FFN_GEGLU = 7,
    MIRROR_FFN_GEGLU_ERF = 8,
    MIRROR_FFN_REGLU = 9,
    MIRROR_FFN_SWIGLU_OAI_MOE = 10,
    MIRROR_FFN_SITU = 11,
};

uint64_t nowUs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

bool isExpertWeightRole(int32_t role) {
    return role == LLAMA_EP_TENSOR_GATE_UP ||
           role == LLAMA_EP_TENSOR_GATE ||
           role == LLAMA_EP_TENSOR_UP ||
           role == LLAMA_EP_TENSOR_DOWN;
}

bool isExpertBiasRole(int32_t role) {
    return role == LLAMA_EP_TENSOR_GATE_UP_B ||
           role == LLAMA_EP_TENSOR_GATE_B ||
           role == LLAMA_EP_TENSOR_UP_B ||
           role == LLAMA_EP_TENSOR_DOWN_B;
}

double thermalMultiplier(int thermalLevel) {
    switch (thermalLevel) {
        case 0: return 1.00;
        case 1: return 1.15;
        case 2: return 1.45;
        case 3: return 2.20;
        default: return 5.00;
    }
}

// Lightweight self-contained JSON cursor for EpPlacementManifest.
class MiniJson {
public:
    explicit MiniJson(const std::string& s) : s_(s) {}

    void skipWs() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() {
        skipWs();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    bool consume(char c) {
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parseString(std::string& out) {
        skipWs();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '\\' && pos_ < s_.size()) {
                out.push_back(s_[pos_++]);
            } else if (c == '"') {
                return true;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parseInt64(int64_t& out) {
        skipWs();
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ == start) return false;
        out = std::strtoll(s_.c_str() + start, nullptr, 10);
        return true;
    }

    bool parseDouble(double& out) {
        skipWs();
        char* end = nullptr;
        out = std::strtod(s_.c_str() + pos_, &end);
        if (end == s_.c_str() + pos_) return false;
        pos_ = static_cast<size_t>(end - s_.c_str());
        return true;
    }

    bool parseBool(bool& out) {
        skipWs();
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skipValue() {
        char c = peek();
        if (c == '"') {
            std::string tmp;
            return parseString(tmp);
        }
        if (c == '{') {
            consume('{');
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parseString(k) || !consume(':') || !skipValue()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            consume('[');
            if (consume(']')) return true;
            while (true) {
                if (!skipValue()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't') { bool b; return parseBool(b); }
        if (c == 'f') { bool b; return parseBool(b); }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return true; }
        double d;
        return parseDouble(d);
    }

    bool parseIntArray(std::vector<int32_t>& out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            int64_t v = 0;
            if (!parseInt64(v)) return false;
            out.push_back(static_cast<int32_t>(v));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseStringArray(std::vector<std::string>& out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            std::string v;
            if (!parseString(v)) return false;
            out.push_back(std::move(v));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
};

int32_t findDeviceIndex(const std::vector<std::string>& deviceIds, const std::string& id) {
    for (size_t i = 0; i < deviceIds.size(); ++i) {
        if (deviceIds[i] == id) return static_cast<int32_t>(i);
    }
    return -1;
}

} // namespace

// --- CachedSubgraph ---

EpRuntime::CachedSubgraph::~CachedSubgraph() {
    if (gallocr != nullptr) {
        ggml_gallocr_free(gallocr);
        gallocr = nullptr;
    }
    if (inputBuf != nullptr) {
        ggml_backend_buffer_free(inputBuf);
        inputBuf = nullptr;
    }
    if (graphCtx != nullptr) {
        ggml_free(graphCtx);
        graphCtx = nullptr;
    }
    if (inputCtx != nullptr) {
        ggml_free(inputCtx);
        inputCtx = nullptr;
    }
}

// --- RemoteWorker ---

EpRuntime::RemoteWorker::RemoteWorker(size_t devIdx, ggml_backend_t backend)
    : devIdx_(devIdx), backend_(backend) {
    thread_ = std::thread(&RemoteWorker::loop, this);
}

EpRuntime::RemoteWorker::~RemoteWorker() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void EpRuntime::RemoteWorker::submit(std::function<bool()> fn) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = std::move(fn);
        hasJob_ = true;
        jobDone_ = false;
        lastOk_ = true;
    }
    cv_.notify_one();
}

bool EpRuntime::RemoteWorker::wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return jobDone_; });
    return lastOk_;
}

void EpRuntime::RemoteWorker::loop() {
    while (true) {
        std::function<bool()> fn;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || hasJob_; });
            if (stop_ && !hasJob_) {
                return;
            }
            fn = std::move(job_);
            hasJob_ = false;
        }
        bool ok = false;
        try {
            ok = fn ? fn() : true;
        } catch (...) {
            ok = false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            lastOk_ = ok;
            jobDone_ = true;
        }
        cv_.notify_all();
    }
}

// --- EpRuntime ---

EpRuntime::EpRuntime() {
    hooks_.is_layer_sharded  = &EpRuntime::hookIsLayerSharded;
    hooks_.is_layer_active   = &EpRuntime::hookIsLayerActive;
    hooks_.load_expert_tensor = &EpRuntime::hookLoadExpertTensor;
    hooks_.finalize_load     = &EpRuntime::hookFinalizeLoad;
    hooks_.bind_backends     = &EpRuntime::hookBindBackends;
    hooks_.build_moe_graph   = &EpRuntime::hookBuildMoeGraph;
}

EpRuntime::~EpRuntime() {
    stopRemoteWorkers();
    releaseDeviceResources();
    if (localCpuBackend_ != nullptr) {
        ggml_backend_free(localCpuBackend_);
        localCpuBackend_ = nullptr;
    }
}

void EpRuntime::stopRemoteWorkers() {
    remoteWorkers_.clear();
}

void EpRuntime::releaseSubgraphsForLayer(int32_t il) {
    for (auto it = subgraphs_.begin(); it != subgraphs_.end();) {
        if (il < 0 || it->first.il == il) {
            it = subgraphs_.erase(it);
        } else {
            ++it;
        }
    }
}

void EpRuntime::releaseDeviceResources() {
    subgraphs_.clear();
    for (auto& layer : layers_) {
        for (auto& ds : layer.devShards) {
            std::vector<ggml_backend_buffer_t> uniqueBufs;
            if (ds.buf != nullptr) {
                uniqueBufs.push_back(ds.buf);
                ds.buf = nullptr;
            }
            for (int r = 0; r < kNumRoles; ++r) {
                if (ds.tensors[r] != nullptr && ds.tensors[r]->buffer != nullptr) {
                    auto* b = ds.tensors[r]->buffer;
                    if (std::find(uniqueBufs.begin(), uniqueBufs.end(), b) == uniqueBufs.end()) {
                        uniqueBufs.push_back(b);
                    }
                }
                ds.tensors[r] = nullptr;
            }
            for (auto* b : uniqueBufs) {
                ggml_backend_buffer_free(b);
            }
            if (ds.ctx != nullptr) {
                ggml_free(ds.ctx);
                ds.ctx = nullptr;
            }
        }
    }
}

bool EpRuntime::configure(const EpManifestConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    stopRemoteWorkers();
    releaseDeviceResources();

    mode_.store(cfg.mode, std::memory_order_relaxed);
    nLayers_ = cfg.nLayers;
    nExperts_ = cfg.nExperts;
    nExpertUsed_ = cfg.nExpertUsed;
    deviceIds_ = cfg.deviceIds;
    if (deviceIds_.empty()) {
        deviceIds_.push_back("primary");
    }
    nDevices_ = deviceIds_.size();
    maxLocalReplicaBytes_ = cfg.maxLocalReplicaBytes;
    hotCacheBytesUsed_ = 0;
    hotCachePromotions_ = 0;

    if (nLayers_ <= 0 || nExperts_ <= 0) {
        return false;
    }

    layers_.clear();
    layers_.resize(static_cast<size_t>(nLayers_));
    for (int32_t il = 0; il < nLayers_; ++il) {
        auto& ls = layers_[static_cast<size_t>(il)];
        ls.il = il;
        ls.sharded = false;
        ls.nExpert = nExperts_;
        ls.nExpertUsed = nExpertUsed_;
        ls.primaryOwner.assign(static_cast<size_t>(nExperts_), 0);
        ls.replicas.assign(static_cast<size_t>(nExperts_), {});
        ls.devShards.resize(nDevices_);
        ls.hitCounts.assign(static_cast<size_t>(nExperts_), 0);
        for (size_t d = 0; d < nDevices_; ++d) {
            ls.devShards[d].globalToLocal.assign(static_cast<size_t>(nExperts_), -1);
        }
    }

    for (const auto& lp : cfg.layers) {
        if (lp.layerIndex < 0 || lp.layerIndex >= nLayers_) continue;
        auto& ls = layers_[static_cast<size_t>(lp.layerIndex)];
        ls.sharded = true;
        if (lp.primaryOwner.size() == static_cast<size_t>(nExperts_)) {
            for (int32_t e = 0; e < nExperts_; ++e) {
                int32_t owner = lp.primaryOwner[static_cast<size_t>(e)];
                ls.primaryOwner[static_cast<size_t>(e)] =
                    (owner >= 0 && static_cast<size_t>(owner) < nDevices_) ? owner : 0;
            }
        }
        if (lp.replicas.size() == static_cast<size_t>(nExperts_)) {
            for (int32_t e = 0; e < nExperts_; ++e) {
                for (int32_t rd : lp.replicas[static_cast<size_t>(e)]) {
                    if (rd >= 0 && static_cast<size_t>(rd) < nDevices_ && rd != ls.primaryOwner[static_cast<size_t>(e)]) {
                        auto& rvec = ls.replicas[static_cast<size_t>(e)];
                        if (std::find(rvec.begin(), rvec.end(), rd) == rvec.end()) {
                            rvec.push_back(rd);
                        }
                    }
                }
            }
        }
        // Build compact sorted ownedExperts and globalToLocal map per device
        for (size_t d = 0; d < nDevices_; ++d) {
            auto& ds = ls.devShards[d];
            ds.ownedExperts.clear();
            ds.isDynamicReplica.clear();
            ds.lastUsedStep.clear();
            std::fill(ds.globalToLocal.begin(), ds.globalToLocal.end(), -1);
            for (int32_t e = 0; e < nExperts_; ++e) {
                bool isPrimary = (static_cast<size_t>(ls.primaryOwner[static_cast<size_t>(e)]) == d);
                bool isReplica = std::find(ls.replicas[static_cast<size_t>(e)].begin(),
                                           ls.replicas[static_cast<size_t>(e)].end(),
                                           static_cast<int32_t>(d)) != ls.replicas[static_cast<size_t>(e)].end();
                if (isPrimary || isReplica) {
                    int32_t localIdx = static_cast<int32_t>(ds.ownedExperts.size());
                    ds.ownedExperts.push_back(e);
                    ds.globalToLocal[static_cast<size_t>(e)] = localIdx;
                    ds.isDynamicReplica.push_back(false);
                    ds.lastUsedStep.push_back(0);
                }
            }
        }
    }

    peerMetrics_.assign(nDevices_, EpPeerMetrics{});
    allocatedBytesPerDevice_.assign(nDevices_, 0);
    {
        std::lock_guard<std::mutex> tlk(telMu_);
        rpcDispatchesPerDevice_.assign(nDevices_, 0);
        layerTimeUs_.assign(static_cast<size_t>(nLayers_), 0);
        layerExecCounts_.assign(static_cast<size_t>(nLayers_), 0);
    }

    return true;
}

bool EpRuntime::configureFromJson(const std::string& json, EpMode modeOverride) {
    EpManifestConfig cfg;
    std::string modeStr;

    struct RawLayer {
        int32_t layerIndex = -1;
        std::vector<std::pair<std::string, std::vector<int32_t>>> primary;
        std::vector<std::pair<std::string, std::vector<int32_t>>> replica;
    };
    std::vector<RawLayer> rawLayers;

    MiniJson p(json);
    if (!p.consume('{')) return false;
    if (!p.consume('}')) {
        while (true) {
            std::string key;
            if (!p.parseString(key) || !p.consume(':')) return false;
            if (key == "nLayers") {
                int64_t v = 0; if (!p.parseInt64(v)) return false; cfg.nLayers = static_cast<int32_t>(v);
            } else if (key == "nExperts") {
                int64_t v = 0; if (!p.parseInt64(v)) return false; cfg.nExperts = static_cast<int32_t>(v);
            } else if (key == "nExpertUsed") {
                int64_t v = 0; if (!p.parseInt64(v)) return false; cfg.nExpertUsed = static_cast<int32_t>(v);
            } else if (key == "mode") {
                if (p.peek() == '"') {
                    p.parseString(modeStr);
                } else {
                    int64_t v = 0; if (!p.parseInt64(v)) return false;
                    cfg.mode = static_cast<EpMode>(v);
                }
            } else if (key == "deviceOrder") {
                if (!p.parseStringArray(cfg.deviceIds)) return false;
            } else if (key == "maxLocalReplicaBytes") {
                int64_t v = 0; if (!p.parseInt64(v)) return false;
                cfg.maxLocalReplicaBytes = v > 0 ? static_cast<uint64_t>(v) : 0;
            } else if (key == "layers") {
                if (!p.consume('[')) return false;
                if (!p.consume(']')) {
                    while (true) {
                        RawLayer rl;
                        if (!p.consume('{')) return false;
                        if (!p.consume('}')) {
                            while (true) {
                                std::string lkey;
                                if (!p.parseString(lkey) || !p.consume(':')) return false;
                                if (lkey == "layerIndex") {
                                    int64_t v = 0; if (!p.parseInt64(v)) return false;
                                    rl.layerIndex = static_cast<int32_t>(v);
                                } else if (lkey == "primaryAssignments" || lkey == "replicaAssignments") {
                                    auto& target = (lkey == "primaryAssignments") ? rl.primary : rl.replica;
                                    if (!p.consume('{')) return false;
                                    if (!p.consume('}')) {
                                        while (true) {
                                            std::string nodeId;
                                            std::vector<int32_t> ids;
                                            if (!p.parseString(nodeId) || !p.consume(':') || !p.parseIntArray(ids)) return false;
                                            target.emplace_back(std::move(nodeId), std::move(ids));
                                            if (p.consume('}')) break;
                                            if (!p.consume(',')) return false;
                                        }
                                    }
                                } else {
                                    if (!p.skipValue()) return false;
                                }
                                if (p.consume('}')) break;
                                if (!p.consume(',')) return false;
                            }
                        }
                        rawLayers.push_back(std::move(rl));
                        if (p.consume(']')) break;
                        if (!p.consume(',')) return false;
                    }
                }
            } else {
                if (!p.skipValue()) return false;
            }
            if (p.consume('}')) break;
            if (!p.consume(',')) return false;
        }
    }

    if (!modeStr.empty()) {
        if (modeStr == "LOCAL_ONLY") cfg.mode = EpMode::LOCAL_ONLY;
        else if (modeStr == "STATIC_REMOTE") cfg.mode = EpMode::STATIC_REMOTE;
        else if (modeStr == "ADAPTIVE") cfg.mode = EpMode::ADAPTIVE;
        else cfg.mode = EpMode::DISABLED;
    }
    if (static_cast<int>(modeOverride) >= 0) {
        cfg.mode = modeOverride;
    }
    if (cfg.deviceIds.empty()) {
        cfg.deviceIds.push_back("primary");
    }
    for (const auto& rl : rawLayers) {
        EpLayerPlan lp;
        lp.layerIndex = rl.layerIndex;
        lp.primaryOwner.assign(static_cast<size_t>(std::max(0, cfg.nExperts)), 0);
        lp.replicas.assign(static_cast<size_t>(std::max(0, cfg.nExperts)), {});
        for (const auto& [nid, ids] : rl.primary) {
            int32_t d = findDeviceIndex(cfg.deviceIds, nid);
            if (d < 0) continue;
            for (int32_t e : ids) {
                if (e >= 0 && e < cfg.nExperts) {
                    lp.primaryOwner[static_cast<size_t>(e)] = d;
                }
            }
        }
        for (const auto& [nid, ids] : rl.replica) {
            int32_t d = findDeviceIndex(cfg.deviceIds, nid);
            if (d < 0) continue;
            for (int32_t e : ids) {
                if (e >= 0 && e < cfg.nExperts) {
                    lp.replicas[static_cast<size_t>(e)].push_back(d);
                }
            }
        }
        cfg.layers.push_back(std::move(lp));
    }
    return configure(cfg);
}

void EpRuntime::bindLoadingDevices(ggml_backend_dev_t const* rpcDevs, size_t nRpcDevs) {
    std::lock_guard<std::mutex> lock(mu_);
    loadingRpcDevs_.assign(rpcDevs, rpcDevs + nRpcDevs);
}

void EpRuntime::setMode(EpMode mode) {
    mode_.store(mode, std::memory_order_relaxed);
}

void EpRuntime::updatePeerMetrics(size_t deviceIndex, const EpPeerMetrics& metrics) {
    std::lock_guard<std::mutex> lock(mu_);
    if (deviceIndex < peerMetrics_.size()) {
        peerMetrics_[deviceIndex] = metrics;
    }
}

void EpRuntime::setPeerHealth(size_t deviceIndex, bool healthy) {
    std::lock_guard<std::mutex> lock(mu_);
    if (deviceIndex < peerMetrics_.size()) {
        peerMetrics_[deviceIndex].isHealthy = healthy;
    }
}

void EpRuntime::resetTelemetry() {
    std::lock_guard<std::mutex> tlk(telMu_);
    localExpertExecs_ = 0;
    remoteExpertExecs_ = 0;
    adaptiveLocalRedirects_ = 0;
    failoverCount_ = 0;
    rpcDispatchCount_ = 0;
    skippedIdleWorkers_ = 0;
    totalLocalTimeUs_ = 0;
    totalRemoteTimeUs_ = 0;
    networkTransferBytes_ = 0;
    std::fill(rpcDispatchesPerDevice_.begin(), rpcDispatchesPerDevice_.end(), 0);
    std::fill(layerTimeUs_.begin(), layerTimeUs_.end(), 0);
    std::fill(layerExecCounts_.begin(), layerExecCounts_.end(), 0);
}

EpTelemetrySnapshot EpRuntime::getTelemetry() const {
    EpTelemetrySnapshot snap;
    snap.mode = static_cast<int>(mode_.load(std::memory_order_relaxed));
    {
        std::lock_guard<std::mutex> tlk(telMu_);
        snap.localExpertExecs = localExpertExecs_;
        snap.remoteExpertExecs = remoteExpertExecs_;
        snap.adaptiveLocalRedirects = adaptiveLocalRedirects_;
        snap.failoverCount = failoverCount_;
        snap.rpcDispatchCount = rpcDispatchCount_;
        snap.skippedIdleWorkers = skippedIdleWorkers_;
        snap.totalLocalTimeUs = totalLocalTimeUs_;
        snap.totalRemoteTimeUs = totalRemoteTimeUs_;
        snap.networkTransferBytes = networkTransferBytes_;
        snap.rpcDispatchesPerDevice = rpcDispatchesPerDevice_;
        snap.layerExecCounts = layerExecCounts_;
        snap.avgLayerLatencyUs.resize(layerTimeUs_.size(), 0.0);
        for (size_t i = 0; i < layerTimeUs_.size(); ++i) {
            if (layerExecCounts_[i] > 0) {
                snap.avgLayerLatencyUs[i] = static_cast<double>(layerTimeUs_[i]) / static_cast<double>(layerExecCounts_[i]);
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap.allocatedBytesPerDevice = allocatedBytesPerDevice_;
        snap.hotCachePromotions = hotCachePromotions_;
        snap.hotCacheBytesUsed = hotCacheBytesUsed_;
    }
    return snap;
}

std::string EpRuntime::getTelemetryJson() const {
    auto s = getTelemetry();
    std::ostringstream oss;
    oss << "{"
        << "\"mode\":" << s.mode
        << ",\"localExpertExecs\":" << s.localExpertExecs
        << ",\"remoteExpertExecs\":" << s.remoteExpertExecs
        << ",\"adaptiveLocalRedirects\":" << s.adaptiveLocalRedirects
        << ",\"failoverCount\":" << s.failoverCount
        << ",\"rpcDispatchCount\":" << s.rpcDispatchCount
        << ",\"skippedIdleWorkers\":" << s.skippedIdleWorkers
        << ",\"totalLocalTimeUs\":" << s.totalLocalTimeUs
        << ",\"totalRemoteTimeUs\":" << s.totalRemoteTimeUs
        << ",\"networkTransferBytes\":" << s.networkTransferBytes
        << ",\"hotCachePromotions\":" << s.hotCachePromotions
        << ",\"hotCacheBytesUsed\":" << s.hotCacheBytesUsed
        << ",\"allocatedBytesPerDevice\":[";
    for (size_t i = 0; i < s.allocatedBytesPerDevice.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.allocatedBytesPerDevice[i];
    }
    oss << "],\"rpcDispatchesPerDevice\":[";
    for (size_t i = 0; i < s.rpcDispatchesPerDevice.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.rpcDispatchesPerDevice[i];
    }
    oss << "]}";
    return oss.str();
}

// --- Static hook trampolines ---

bool EpRuntime::hookIsLayerSharded(void* ctx, int32_t il) {
    return ctx && static_cast<EpRuntime*>(ctx)->isLayerShardedImpl(il);
}

bool EpRuntime::hookIsLayerActive(void* ctx, int32_t il) {
    return ctx && static_cast<EpRuntime*>(ctx)->isLayerActiveImpl(il);
}

bool EpRuntime::hookLoadExpertTensor(
        void* ctx,
        int32_t il,
        int32_t role,
        const ggml_tensor* tmpl,
        llama_ep_read_range_t readRange,
        void* readerUd) {
    return ctx && static_cast<EpRuntime*>(ctx)->loadExpertTensorImpl(il, role, tmpl, readRange, readerUd);
}

bool EpRuntime::hookFinalizeLoad(void* ctx) {
    return ctx && static_cast<EpRuntime*>(ctx)->finalizeLoadImpl();
}

void EpRuntime::hookBindBackends(
        void* ctx,
        ggml_backend_t cpuBackend,
        ggml_backend_t const* rpcBackends,
        size_t nRpcBackends,
        int32_t nThreads) {
    if (ctx) {
        static_cast<EpRuntime*>(ctx)->bindBackendsImpl(cpuBackend, rpcBackends, nRpcBackends, nThreads);
    }
}

ggml_tensor* EpRuntime::hookBuildMoeGraph(
        void* ctx,
        ggml_context* ctx0,
        ggml_backend_sched_t sched,
        ggml_cgraph* gf,
        int32_t il,
        ggml_tensor* cur,
        ggml_tensor* selectedExperts,
        ggml_tensor* weights,
        const llama_ep_moe_desc* desc) {
    if (!ctx) return nullptr;
    return static_cast<EpRuntime*>(ctx)->buildMoeGraphImpl(ctx0, sched, gf, il, cur, selectedExperts, weights, desc);
}

// --- Hook implementations ---

bool EpRuntime::isLayerShardedImpl(int32_t il) const {
    if (mode_.load(std::memory_order_relaxed) == EpMode::DISABLED) return false;
    if (il < 0 || static_cast<size_t>(il) >= layers_.size()) return false;
    return layers_[static_cast<size_t>(il)].sharded;
}

bool EpRuntime::isLayerActiveImpl(int32_t il) const {
    return isLayerShardedImpl(il);
}

ggml_backend_buffer_type_t EpRuntime::buftForLoadingDevice(size_t devIdx) const {
    if (devIdx == 0) {
        return ggml_backend_cpu_buffer_type();
    }
    const size_t rpcIdx = devIdx - 1;
    if (rpcIdx < loadingRpcDevs_.size() && loadingRpcDevs_[rpcIdx] != nullptr) {
        return ggml_backend_dev_buffer_type(loadingRpcDevs_[rpcIdx]);
    }
    return ggml_backend_cpu_buffer_type();
}

ggml_backend_t EpRuntime::backendForDevice(size_t devIdx) const {
    if (devIdx == 0) {
        return localCpuBackend_;
    }
    const size_t rpcIdx = devIdx - 1;
    if (rpcIdx < rpcBackends_.size()) {
        return rpcBackends_[rpcIdx];
    }
    return nullptr;
}

bool EpRuntime::loadExpertTensorImpl(
        int32_t il,
        int32_t role,
        const ggml_tensor* tmpl,
        llama_ep_read_range_t readRange,
        void* readerUd) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || role < 0 || role >= kNumRoles || !tmpl || !readRange) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto& layer = layers_[static_cast<size_t>(il)];
    if (!layer.sharded) return true;

    RawTensorMeta& meta = layer.metas[role];
    meta.present = true;
    meta.type = tmpl->type;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        meta.ne[d] = tmpl->ne[d];
        meta.nb[d] = tmpl->nb[d];
    }

    int expertDim = -1;
    if (isExpertWeightRole(role)) {
        expertDim = 2;
    } else if (isExpertBiasRole(role)) {
        expertDim = 1;
    } else if (tmpl->ne[0] == layer.nExpert && tmpl->ne[1] == 1 && tmpl->ne[2] == 1) {
        expertDim = 0;
    }
    meta.expertDim = expertDim;

    if (expertDim >= 0) {
        meta.expertSliceBytes = tmpl->nb[expertDim];
        if (isExpertWeightRole(role)) {
            layer.bytesPerExpert += meta.expertSliceBytes;
        }
    } else {
        meta.expertSliceBytes = ggml_nbytes(tmpl);
    }

    std::vector<uint8_t> staging;
    if (expertDim < 0) {
        // Scalar scale: read once and replicate to every device that holds experts for this layer.
        staging.resize(meta.expertSliceBytes);
        if (!readRange(readerUd, 0, staging.data(), staging.size())) {
            return false;
        }
    }

    for (size_t d = 0; d < nDevices_; ++d) {
        auto& ds = layer.devShards[d];
        const size_t k = ds.ownedExperts.size();
        if (k == 0) continue;

        if (!ds.ctx) {
            ggml_init_params p = {
                /*.mem_size   =*/ ggml_tensor_overhead() * static_cast<size_t>(kNumRoles + 4),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ds.ctx = ggml_init(p);
            if (!ds.ctx) return false;
        }

        int64_t newNe[GGML_MAX_DIMS] = { tmpl->ne[0], tmpl->ne[1], tmpl->ne[2], tmpl->ne[3] };
        if (expertDim >= 0) {
            newNe[expertDim] = static_cast<int64_t>(k);
        }
        ggml_tensor* st = ggml_new_tensor(ds.ctx, tmpl->type, GGML_MAX_DIMS, newNe);
        if (!st) return false;
        char nameBuf[GGML_MAX_NAME];
        std::snprintf(nameBuf, sizeof(nameBuf), "ep.l%d.d%zu.r%d", il, d, role);
        ggml_set_name(st, nameBuf);
        ds.tensors[role] = st;

        // Allocate the full device shard buffer once all roles are created? We don't know role order,
        // so store raw slice bytes temporarily? Better: allocate a tiny standalone buffer per tensor?
        // No! Keep 1 buffer per tensor OR finalize in finalizeLoadImpl()!
        // Finalizing in finalizeLoadImpl() wouldn't have readRange anymore, so wait:
        // we allocate a per-role context? No, ds.ctx must stay intact — actually allocate tensor immediately
        // into its own backend buffer OR use a small per-device buffer list!
        // Using ggml_backend_buft_alloc_buffer for each role is ONLY 2–3 buffers per (layer, device)
        // AND avoids any double-allocation on mobile RAM!
        // Wait: ds.buf currently holds one buffer; let's allocate per-role using a temp ctx and keep in ds.
        // Actually even simpler: allocate buffer for st right now via ggml_backend_buft_alloc_buffer + ggml_backend_tensor_alloc.
        ggml_backend_buffer_type_t buft = buftForLoadingDevice(d);
        if (!buft) return false;
        const size_t align = ggml_backend_buft_get_alignment(buft);
        const size_t allocSize = std::max<size_t>(ggml_backend_buft_get_alloc_size(buft, st), ggml_nbytes(st));
        ggml_backend_buffer_t roleBuf = ggml_backend_buft_alloc_buffer(buft, allocSize + align);
        if (!roleBuf) {
            std::fprintf(stderr, "EdgeMesh EP: alloc_buffer failed (layer=%d, dev=%zu, role=%d, size=%zu bytes)\n",
                         il, d, role, allocSize + align);
            return false;
        }
        ggml_backend_buffer_set_usage(roleBuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t* basePtr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(roleBuf));
        ggml_backend_tensor_alloc(roleBuf, st, basePtr);
        allocatedBytesPerDevice_[d] += ggml_backend_buffer_get_size(roleBuf);

        // Remember roleBuf for freeing? Wait — we need to free all roleBufs!
        // Attach to ds.buf? Let's keep roleBufs inside a tiny side-map keyed by st or track in DeviceTensorSet.
        // We can simply record st->buffer = roleBuf (already set by ggml_backend_tensor_alloc) and free unique
        // buffers in releaseDeviceResources()! Let's check: releaseDeviceResources() frees ds.buf only right now.
        // Fix that cleanly below by freeing ds.tensors[r]->buffer!

        if (expertDim < 0) {
            ggml_backend_tensor_set(st, staging.data(), 0, staging.size());
        } else {
            // Stream contiguous runs of owned experts in <= 4 MiB chunks to bound memory spikes and keep RPC responsive.
            constexpr size_t kMaxChunkBytes = 4ULL * 1024ULL * 1024ULL;
            const size_t sliceBytes = meta.expertSliceBytes;
            const size_t maxExpertsPerChunk = (sliceBytes > 0)
                ? std::max<size_t>(1, kMaxChunkBytes / sliceBytes)
                : 1;
            size_t idx = 0;
            while (idx < k) {
                size_t run = 1;
                while (idx + run < k &&
                       run < maxExpertsPerChunk &&
                       ds.ownedExperts[idx + run] == ds.ownedExperts[idx] + static_cast<int32_t>(run)) {
                    ++run;
                }
                const uint64_t srcOff = static_cast<uint64_t>(ds.ownedExperts[idx]) * sliceBytes;
                const size_t runBytes = run * sliceBytes;
                if (staging.size() < runBytes) staging.resize(runBytes);
                if (!readRange(readerUd, srcOff, staging.data(), runBytes)) {
                    return false;
                }
                ggml_backend_tensor_set(st, staging.data(), idx * sliceBytes, runBytes);
                idx += run;
            }
        }
    }

    return true;
}

bool EpRuntime::finalizeLoadImpl() {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& layer : layers_) {
        if (!layer.sharded) continue;
        for (size_t d = 0; d < nDevices_; ++d) {
            const auto& ds = layer.devShards[d];
            if (ds.ownedExperts.empty()) continue;
            bool hasDown = ds.tensors[LLAMA_EP_TENSOR_DOWN] != nullptr;
            bool hasUp = ds.tensors[LLAMA_EP_TENSOR_GATE_UP] != nullptr || ds.tensors[LLAMA_EP_TENSOR_UP] != nullptr;
            if (!hasDown || !hasUp) {
                return false;
            }
        }
    }
    return true;
}

void EpRuntime::bindBackendsImpl(
        ggml_backend_t cpuBackend,
        ggml_backend_t const* rpcBackends,
        size_t nRpcBackends,
        int32_t nThreads) {
    std::lock_guard<std::mutex> lock(mu_);
    stopRemoteWorkers();

    outerCpuBackend_ = cpuBackend;
    nThreads_ = std::max(1, nThreads);
    if (localCpuBackend_ == nullptr) {
        localCpuBackend_ = ggml_backend_cpu_init();
        if (localCpuBackend_ != nullptr) {
            ggml_backend_cpu_set_n_threads(localCpuBackend_, nThreads_);
        }
    } else {
        ggml_backend_cpu_set_n_threads(localCpuBackend_, nThreads_);
    }

    rpcBackends_.assign(rpcBackends, rpcBackends + nRpcBackends);
    for (size_t i = 0; i < rpcBackends_.size(); ++i) {
        remoteWorkers_.push_back(std::make_unique<RemoteWorker>(i + 1, rpcBackends_[i]));
    }
}

ggml_tensor* EpRuntime::buildMoeGraphImpl(
        ggml_context* ctx0,
        ggml_backend_sched_t sched,
        ggml_cgraph* gf,
        int32_t il,
        ggml_tensor* cur,
        ggml_tensor* selectedExperts,
        ggml_tensor* weights,
        const llama_ep_moe_desc* desc) {
    if (!ctx0 || !gf || !cur || !selectedExperts || !weights || !desc) {
        return nullptr;
    }
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || !layers_[static_cast<size_t>(il)].sharded) {
        return nullptr;
    }

    const int64_t nEmb = cur->ne[0];
    const int64_t nTokens = cur->ne[1];

    // Ensure inputs are contiguous F32 / I32 for deterministic host reads inside custom op.
    if (!ggml_is_contiguous(cur) || cur->type != GGML_TYPE_F32) {
        cur = ggml_cont(ctx0, cur);
    }
    if (!ggml_is_contiguous(selectedExperts)) {
        selectedExperts = ggml_cont(ctx0, selectedExperts);
    }
    if (!ggml_is_contiguous(weights)) {
        weights = ggml_cont(ctx0, weights);
    }

    CustomOpArgs* args = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu_);
        layers_[static_cast<size_t>(il)].desc = *desc;
        opArgsPool_.push_back({ this, il, *desc });
        args = &opArgsPool_.back();
    }

    ggml_tensor* inputs[3] = { cur, selectedExperts, weights };
    ggml_tensor* out = ggml_custom_4d(
            ctx0, GGML_TYPE_F32,
            nEmb, nTokens, 1, 1,
            inputs, 3,
            &EpRuntime::customOpThunk,
            1, // single coordinating task; inner execution uses localCpuBackend_ + parallel RPC workers
            args);
    ggml_format_name(out, "ep_moe_out-%d", il);

    // Pin explicitly to the scheduler's CPU backend so ggml_backend_sched never attempts to run GGML_OP_CUSTOM remotely.
    if (sched != nullptr && outerCpuBackend_ != nullptr) {
        ggml_backend_sched_set_tensor_backend(sched, out, outerCpuBackend_);
    }
    ggml_build_forward_expand(gf, out);
    return out;
}

void EpRuntime::customOpThunk(ggml_tensor* dst, int ith, int /*nth*/, void* userdata) {
    if (ith != 0 || dst == nullptr || userdata == nullptr) {
        return;
    }
    auto* args = static_cast<CustomOpArgs*>(userdata);
    if (args->runtime == nullptr) return;
    args->runtime->executeMoeLayer(dst, dst->src[0], dst->src[1], dst->src[2], *args);
}

int32_t EpRuntime::selectDeviceForExpert(
        const LayerState& layer,
        int32_t expertId,
        const std::vector<int32_t>& assignedPerDev,
        const std::vector<bool>& devAlreadyActive,
        int32_t nEmb,
        int32_t chunkTokens,
        bool& outRedirectedLocal) const {
    outRedirectedLocal = false;
    const EpMode curMode = mode_.load(std::memory_order_relaxed);
    const int32_t primary = layer.primaryOwner[static_cast<size_t>(expertId)];

    if (curMode == EpMode::LOCAL_ONLY) {
        // Local EP mode: run locally if present on dev 0, otherwise fall back to primary owner
        return (layer.devShards[0].globalToLocal[static_cast<size_t>(expertId)] >= 0) ? 0 : primary;
    }

    if (curMode == EpMode::STATIC_REMOTE) {
        // Strict primary ownership unless unhealthy & replica exists
        if (primary == 0 || (static_cast<size_t>(primary) < peerMetrics_.size() && peerMetrics_[static_cast<size_t>(primary)].isHealthy)) {
            return primary;
        }
        for (int32_t r : layer.replicas[static_cast<size_t>(expertId)]) {
            if (r == 0 || (static_cast<size_t>(r) < peerMetrics_.size() && peerMetrics_[static_cast<size_t>(r)].isHealthy)) {
                return r;
            }
        }
        return primary;
    }

    // Mode D: ADAPTIVE network-aware EP scheduler
    std::vector<int32_t> candidates;
    candidates.push_back(primary);
    for (int32_t r : layer.replicas[static_cast<size_t>(expertId)]) {
        if (std::find(candidates.begin(), candidates.end(), r) == candidates.end()) {
            candidates.push_back(r);
        }
    }

    const double approxWireBytes = static_cast<double>(nEmb) * static_cast<double>(chunkTokens) * sizeof(float) * 2.0;

    int32_t bestDev = primary;
    double bestCost = std::numeric_limits<double>::infinity();

    for (int32_t d : candidates) {
        if (d < 0 || static_cast<size_t>(d) >= nDevices_) continue;
        if (layer.devShards[static_cast<size_t>(d)].globalToLocal[static_cast<size_t>(expertId)] < 0) continue;

        const EpPeerMetrics& pm = peerMetrics_[static_cast<size_t>(d)];
        if (d > 0 && !pm.isHealthy) continue;

        const double tMult = thermalMultiplier(pm.thermalLevel) * std::max(1.0, pm.cpuLoadPenalty);
        double cost = 0.0;
        if (d == 0) {
            cost = pm.computeUsPerExpert * (1.0 + 0.5 * assignedPerDev[0]) * tMult;
        } else {
            const double bw = std::max(1.0, pm.bandwidthBytesPerUs);
            const double commUs = devAlreadyActive[static_cast<size_t>(d)] ? 0.0 : (pm.rttUs + approxWireBytes / bw);
            const double queuePenalty = pm.queueDepth * 300.0;
            const double ramPenalty = (pm.availableRamBytes > 0 && pm.availableRamBytes < 512ULL * 1024ULL * 1024ULL) ? 1500.0 : 0.0;
            cost = commUs + pm.computeUsPerExpert * (1.0 + 0.5 * assignedPerDev[static_cast<size_t>(d)]) * tMult + queuePenalty + ramPenalty;
        }

        // Tie-break toward local CPU when remote does not beat local cost.
        if (cost < bestCost || (d == 0 && std::abs(cost - bestCost) < 1e-6)) {
            bestCost = cost;
            bestDev = d;
        }
    }

    if (bestDev == 0 && primary != 0) {
        outRedirectedLocal = true;
    }
    return bestDev;
}

EpRuntime::CachedSubgraph* EpRuntime::getOrBuildSubgraph(LayerState& layer, size_t devIdx, int32_t chunkTokens) {
    SubgraphKey key{ layer.il, static_cast<int32_t>(devIdx), chunkTokens };
    auto& ds = layer.devShards[devIdx];
    auto it = subgraphs_.find(key);
    if (it != subgraphs_.end() && it->second && it->second->generation == ds.generation) {
        return it->second.get();
    }

    ggml_backend_t backend = backendForDevice(devIdx);
    if (!backend) return nullptr;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    if (!buft) return nullptr;

    auto sg = std::make_unique<CachedSubgraph>();
    sg->generation = ds.generation;

    const int64_t nEmb = layer.metas[LLAMA_EP_TENSOR_DOWN].ne[1];
    const int64_t nUsed = layer.desc.n_expert_used;
    const auto& desc = layer.desc;

    // Persistent input tensor context & buffer (never aliased by gallocr)
    ggml_init_params inpParams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    sg->inputCtx = ggml_init(inpParams);
    if (!sg->inputCtx) return nullptr;

    sg->curIn = ggml_new_tensor_3d(sg->inputCtx, GGML_TYPE_F32, nEmb, 1, chunkTokens);
    ggml_format_name(sg->curIn, "ep_in_cur.l%d.d%zu", layer.il, devIdx);
    sg->idsIn = ggml_new_tensor_2d(sg->inputCtx, GGML_TYPE_I32, nUsed, chunkTokens);
    ggml_format_name(sg->idsIn, "ep_in_ids.l%d.d%zu", layer.il, devIdx);
    sg->weightsIn = ggml_new_tensor_3d(sg->inputCtx, GGML_TYPE_F32, 1, nUsed, chunkTokens);
    ggml_format_name(sg->weightsIn, "ep_in_w.l%d.d%zu", layer.il, devIdx);

    sg->inputBuf = ggml_backend_alloc_ctx_tensors_from_buft(sg->inputCtx, buft);
    if (!sg->inputBuf) return nullptr;
    ggml_backend_buffer_set_usage(sg->inputBuf, GGML_BACKEND_BUFFER_USAGE_ANY);

    // Graph nodes context
    const size_t nNodesEst = static_cast<size_t>(64 + nUsed * 4);
    ggml_init_params gParams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * nNodesEst + ggml_graph_overhead_custom(nNodesEst, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    sg->graphCtx = ggml_init(gParams);
    if (!sg->graphCtx) return nullptr;

    ggml_context* ctx = sg->graphCtx;
    ggml_tensor* cur = sg->curIn;
    if (desc.weight_before_ffn) {
        ggml_tensor* rep = ggml_repeat_4d(ctx, cur, nEmb, nUsed, chunkTokens, 1);
        cur = ggml_mul(ctx, rep, sg->weightsIn);
    }

    ggml_tensor* up = nullptr;
    if (ds.tensors[LLAMA_EP_TENSOR_GATE_UP] != nullptr) {
        ggml_tensor* gateUp = ggml_mul_mat_id_ext(ctx,
                ds.tensors[LLAMA_EP_TENSOR_GATE_UP], cur, sg->idsIn,
                ds.tensors[LLAMA_EP_TENSOR_GATE_UP_WSCALE],
                ds.tensors[LLAMA_EP_TENSOR_GATE_UP_XSCALE]);
        if (ds.tensors[LLAMA_EP_TENSOR_GATE_UP_B] != nullptr) {
            gateUp = ggml_add_id(ctx, gateUp, ds.tensors[LLAMA_EP_TENSOR_GATE_UP_B], sg->idsIn);
        }
        const int64_t nFf = gateUp->ne[0] / 2;
        cur = ggml_view_3d(ctx, gateUp, nFf, gateUp->ne[1], gateUp->ne[2], gateUp->nb[1], gateUp->nb[2], 0);
        up  = ggml_view_3d(ctx, gateUp, nFf, gateUp->ne[1], gateUp->ne[2], gateUp->nb[1], gateUp->nb[2], nFf * gateUp->nb[0]);
    } else {
        up = ggml_mul_mat_id_ext(ctx,
                ds.tensors[LLAMA_EP_TENSOR_UP], cur, sg->idsIn,
                ds.tensors[LLAMA_EP_TENSOR_UP_WSCALE],
                ds.tensors[LLAMA_EP_TENSOR_UP_XSCALE]);
        if (ds.tensors[LLAMA_EP_TENSOR_UP_B] != nullptr) {
            up = ggml_add_id(ctx, up, ds.tensors[LLAMA_EP_TENSOR_UP_B], sg->idsIn);
        }
        if (ds.tensors[LLAMA_EP_TENSOR_GATE] != nullptr) {
            cur = ggml_mul_mat_id_ext(ctx,
                    ds.tensors[LLAMA_EP_TENSOR_GATE], cur, sg->idsIn,
                    ds.tensors[LLAMA_EP_TENSOR_GATE_WSCALE],
                    ds.tensors[LLAMA_EP_TENSOR_GATE_XSCALE]);
        } else {
            cur = up;
        }
        if (ds.tensors[LLAMA_EP_TENSOR_GATE_B] != nullptr) {
            cur = ggml_add_id(ctx, cur, ds.tensors[LLAMA_EP_TENSOR_GATE_B], sg->idsIn);
        }
    }

    const bool hasGate = (ds.tensors[LLAMA_EP_TENSOR_GATE] != nullptr || ds.tensors[LLAMA_EP_TENSOR_GATE_UP] != nullptr);
    switch (desc.ffn_op) {
        case MIRROR_FFN_SILU:
            if (ds.tensors[LLAMA_EP_TENSOR_GATE] != nullptr && desc.clamp_exp > 1e-6f) {
                if (desc.use_swiglu_clamp_op) {
                    cur = ggml_swiglu_clamp(ctx, cur, up, desc.clamp_exp);
                } else {
                    up = ggml_clamp(ctx, up, -desc.clamp_exp, desc.clamp_exp);
                    ggml_tensor* ga = ggml_clamp(ctx, ggml_silu(ctx, cur), -INFINITY, desc.clamp_exp);
                    cur = ggml_mul(ctx, ga, up);
                }
            } else if (hasGate) {
                cur = ggml_swiglu_split(ctx, cur, up);
            } else {
                cur = ggml_silu(ctx, cur);
            }
            break;
        case MIRROR_FFN_SITU: {
            const float beta = desc.situ_beta;
            const float lb = desc.situ_linear_beta;
            ggml_tensor* act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / beta)), beta);
            act = ggml_mul(ctx, act, ggml_sigmoid(ctx, cur));
            if (lb > 0.0f) {
                up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lb)), lb);
            }
            cur = ggml_mul(ctx, act, up);
            break;
        }
        case MIRROR_FFN_GELU:
            cur = hasGate ? ggml_geglu_split(ctx, cur, up) : ggml_gelu(ctx, cur);
            break;
        case MIRROR_FFN_SWIGLU_OAI_MOE:
            cur = ggml_swiglu_oai(ctx, cur, up, 1.702f, 7.0f);
            break;
        case MIRROR_FFN_RELU:
            cur = hasGate ? ggml_reglu_split(ctx, cur, up) : ggml_relu(ctx, cur);
            break;
        case MIRROR_FFN_RELU_SQR:
            cur = ggml_sqr(ctx, ggml_relu(ctx, cur));
            break;
        default:
            cur = hasGate ? ggml_swiglu_split(ctx, cur, up) : ggml_silu(ctx, cur);
            break;
    }

    ggml_tensor* experts = ggml_mul_mat_id_ext(ctx,
            ds.tensors[LLAMA_EP_TENSOR_DOWN], cur, sg->idsIn,
            ds.tensors[LLAMA_EP_TENSOR_DOWN_WSCALE],
            ds.tensors[LLAMA_EP_TENSOR_DOWN_XSCALE]);
    if (ds.tensors[LLAMA_EP_TENSOR_DOWN_B] != nullptr) {
        experts = ggml_add_id(ctx, experts, ds.tensors[LLAMA_EP_TENSOR_DOWN_B], sg->idsIn);
    }

    // Zero-weight masking guarantees skipped (-1) slots contribute exact 0.0 even when biases exist.
    if (!desc.weight_before_ffn) {
        experts = ggml_mul(ctx, experts, sg->weightsIn);
    }

    // Reduce across n_expert_used on the owning device -> [n_embd, chunkTokens] (8x smaller wire payload for Top-8!).
    ggml_tensor* partial = ggml_view_2d(ctx, experts, nEmb, chunkTokens, experts->nb[2], 0);
    for (int64_t k = 1; k < nUsed; ++k) {
        ggml_tensor* slice = ggml_view_2d(ctx, experts, nEmb, chunkTokens, experts->nb[2], static_cast<size_t>(k) * experts->nb[1]);
        partial = ggml_add(ctx, partial, slice);
    }
    if (nUsed == 1) {
        partial = ggml_cont(ctx, partial);
    }
    ggml_format_name(partial, "ep_partial.l%d.d%zu", layer.il, devIdx);
    ggml_set_output(partial);
    sg->partialOut = partial;

    sg->gf = ggml_new_graph_custom(ctx, nNodesEst, false);
    ggml_build_forward_expand(sg->gf, partial);

    sg->gallocr = ggml_gallocr_new(buft);
    if (!sg->gallocr || !ggml_gallocr_alloc_graph(sg->gallocr, sg->gf)) {
        return nullptr;
    }

    CachedSubgraph* raw = sg.get();
    subgraphs_[key] = std::move(sg);
    return raw;
}

bool EpRuntime::runDeviceSubgraph(
        LayerState& layer,
        size_t devIdx,
        int32_t chunkTokens,
        const float* curChunk,
        const int32_t* localIds,
        const float* localWeights,
        float* outPartial,
        uint64_t& outWireBytes,
        uint64_t& outElapsedUs) {
    outWireBytes = 0;
    const uint64_t t0 = nowUs();

    CachedSubgraph* sg = nullptr;
    ggml_backend_t backend = backendForDevice(devIdx);
    if (!backend) return false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        sg = getOrBuildSubgraph(layer, devIdx, chunkTokens);
    }
    if (!sg || !sg->gf) return false;

    const size_t curBytes = ggml_nbytes(sg->curIn);
    const size_t idsBytes = ggml_nbytes(sg->idsIn);
    const size_t wBytes   = ggml_nbytes(sg->weightsIn);
    const size_t outBytes = ggml_nbytes(sg->partialOut);

    ggml_backend_tensor_set(sg->curIn, curChunk, 0, curBytes);
    ggml_backend_tensor_set(sg->idsIn, localIds, 0, idsBytes);
    ggml_backend_tensor_set(sg->weightsIn, localWeights, 0, wBytes);

    enum ggml_status st = ggml_backend_graph_compute(backend, sg->gf);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(sg->partialOut, outPartial, 0, outBytes);

    outElapsedUs = nowUs() - t0;
    if (devIdx > 0) {
        outWireBytes = curBytes + idsBytes + wBytes + outBytes;
    }
    return true;
}

void EpRuntime::executeMoeLayer(
        ggml_tensor* dst,
        const ggml_tensor* cur,
        const ggml_tensor* selectedExperts,
        const ggml_tensor* weights,
        const CustomOpArgs& args) {
    const uint64_t layerT0 = nowUs();
    const uint64_t curStep = stepCounter_.fetch_add(1, std::memory_order_relaxed) + 1;

    LayerState& layer = layers_[static_cast<size_t>(args.il)];
    const int64_t nEmb = dst->ne[0];
    const int64_t nTokens = dst->ne[1];
    const int32_t nUsed = args.desc.n_expert_used;
    const size_t nDevs = nDevices_;

    const float* curData = static_cast<const float*>(cur->data);
    const int32_t* idsData = static_cast<const int32_t*>(selectedExperts->data);
    const float* wData = static_cast<const float*>(weights->data);
    float* dstData = static_cast<float*>(dst->data);

    std::memset(dstData, 0, static_cast<size_t>(nEmb) * static_cast<size_t>(nTokens) * sizeof(float));

    std::vector<int32_t> devLocalIds(nDevs * static_cast<size_t>(nUsed) * kMaxChunkTokens, -1);
    std::vector<float> devLocalWeights(nDevs * static_cast<size_t>(nUsed) * kMaxChunkTokens, 0.0f);
    std::vector<std::vector<float>> devPartials(nDevs);
    for (size_t d = 0; d < nDevs; ++d) {
        devPartials[d].resize(static_cast<size_t>(nEmb) * kMaxChunkTokens, 0.0f);
    }

    uint64_t stepLocalExecs = 0;
    uint64_t stepRemoteExecs = 0;
    uint64_t stepRedirects = 0;
    uint64_t stepFailovers = 0;
    uint64_t stepRpcDispatches = 0;
    uint64_t stepSkippedIdle = 0;
    uint64_t stepLocalUs = 0;
    uint64_t stepRemoteUs = 0;
    uint64_t stepWireBytes = 0;
    std::vector<uint64_t> stepDevDispatches(nDevs, 0);

    for (int64_t tStart = 0; tStart < nTokens; tStart += kMaxChunkTokens) {
        const int32_t chunkTokens = static_cast<int32_t>(std::min<int64_t>(kMaxChunkTokens, nTokens - tStart));
        const size_t slotStride = static_cast<size_t>(nUsed) * static_cast<size_t>(chunkTokens);
        const float* curChunk = curData + static_cast<size_t>(tStart) * static_cast<size_t>(nEmb);

        std::vector<int32_t> assignedPerDev(nDevs, 0);
        std::vector<bool> devActive(nDevs, false);
        std::vector<int32_t> chosenDev(slotStride, 0);
        std::vector<int32_t> globalIds(slotStride, 0);
        std::vector<float> origWeights(slotStride, 0.0f);

        for (size_t d = 0; d < nDevs; ++d) {
            std::fill_n(devLocalIds.data() + d * slotStride, slotStride, -1);
            std::fill_n(devLocalWeights.data() + d * slotStride, slotStride, 0.0f);
        }

        // Partition Top-K expert slots across owning / replica devices preserving exact IDs & weights.
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int32_t ct = 0; ct < chunkTokens; ++ct) {
                const int64_t tok = tStart + ct;
                for (int32_t k = 0; k < nUsed; ++k) {
                    const size_t flat = static_cast<size_t>(ct) * static_cast<size_t>(nUsed) + static_cast<size_t>(k);
                    const int32_t e = *reinterpret_cast<const int32_t*>(
                            reinterpret_cast<const char*>(idsData) + tok * selectedExperts->nb[1] + k * selectedExperts->nb[0]);
                    const float w = *reinterpret_cast<const float*>(
                            reinterpret_cast<const char*>(wData) + tok * weights->nb[2] + k * weights->nb[1]);

                    globalIds[flat] = e;
                    origWeights[flat] = w;
                    if (e < 0 || e >= layer.nExpert) continue;

                    layer.hitCounts[static_cast<size_t>(e)]++;
                    bool redirected = false;
                    int32_t targetDev = selectDeviceForExpert(
                            layer, e, assignedPerDev, devActive, static_cast<int32_t>(nEmb), chunkTokens, redirected);
                    int32_t localIdx = layer.devShards[static_cast<size_t>(targetDev)].globalToLocal[static_cast<size_t>(e)];
                    if (localIdx < 0) {
                        targetDev = layer.primaryOwner[static_cast<size_t>(e)];
                        localIdx = layer.devShards[static_cast<size_t>(targetDev)].globalToLocal[static_cast<size_t>(e)];
                    }
                    if (localIdx < 0) continue;

                    chosenDev[flat] = targetDev;
                    devLocalIds[static_cast<size_t>(targetDev) * slotStride + flat] = localIdx;
                    devLocalWeights[static_cast<size_t>(targetDev) * slotStride + flat] = w;
                    assignedPerDev[static_cast<size_t>(targetDev)]++;
                    devActive[static_cast<size_t>(targetDev)] = true;
                    layer.devShards[static_cast<size_t>(targetDev)].lastUsedStep[static_cast<size_t>(localIdx)] = curStep;
                    if (targetDev == 0) {
                        stepLocalExecs++;
                        if (redirected) stepRedirects++;
                    } else {
                        stepRemoteExecs++;
                    }
                }
            }
        }

        // Dispatch active remote workers asynchronously in parallel (zero traffic to idle workers!).
        std::vector<uint64_t> devWire(nDevs, 0);
        std::vector<uint64_t> devUs(nDevs, 0);
        std::vector<bool> devOk(nDevs, true);
        std::vector<bool> dispatchedRemote(nDevs, false);

        for (size_t d = 1; d < nDevs; ++d) {
            if (!devActive[d]) {
                stepSkippedIdle++;
                continue;
            }
            if (d - 1 >= remoteWorkers_.size()) {
                devOk[d] = false;
                continue;
            }
            dispatchedRemote[d] = true;
            stepRpcDispatches++;
            stepDevDispatches[d]++;
            {
                std::lock_guard<std::mutex> lock(mu_);
                peerMetrics_[d].queueDepth++;
            }
            const int32_t* lIds = devLocalIds.data() + d * slotStride;
            const float* lW = devLocalWeights.data() + d * slotStride;
            float* outP = devPartials[d].data();
            remoteWorkers_[d - 1]->submit([&, d, chunkTokens, curChunk, lIds, lW, outP]() -> bool {
                return runDeviceSubgraph(layer, d, chunkTokens, curChunk, lIds, lW, outP, devWire[d], devUs[d]);
            });
        }

        // Concurrently execute local experts (dev 0) on dedicated local CPU backend.
        if (devActive[0]) {
            devOk[0] = runDeviceSubgraph(
                    layer, 0, chunkTokens, curChunk,
                    devLocalIds.data(),
                    devLocalWeights.data(),
                    devPartials[0].data(),
                    devWire[0],
                    devUs[0]);
            stepLocalUs += devUs[0];
            if (assignedPerDev[0] > 0) {
                const double perExp = static_cast<double>(devUs[0]) / assignedPerDev[0];
                std::lock_guard<std::mutex> lock(mu_);
                peerMetrics_[0].computeUsPerExpert = 0.8 * peerMetrics_[0].computeUsPerExpert + 0.2 * perExp;
            }
        }

        // Wait for all active remote workers.
        for (size_t d = 1; d < nDevs; ++d) {
            if (!dispatchedRemote[d]) continue;
            devOk[d] = remoteWorkers_[d - 1]->wait();
            stepRemoteUs += devUs[d];
            stepWireBytes += devWire[d];
            {
                std::lock_guard<std::mutex> lock(mu_);
                peerMetrics_[d].queueDepth = std::max(0, peerMetrics_[d].queueDepth - 1);
                if (devOk[d]) {
                    if (devWire[d] > 0 && devUs[d] > 0) {
                        const double obsPerExp = static_cast<double>(devUs[d]) / std::max(1, assignedPerDev[d]);
                        peerMetrics_[d].computeUsPerExpert = 0.8 * peerMetrics_[d].computeUsPerExpert + 0.2 * obsPerExp;
                    }
                } else {
                    peerMetrics_[d].isHealthy = false;
                }
            }
        }

        // Transparent failover if any remote worker errored and a healthy replica exists.
        bool anyFailed = false;
        for (size_t d = 1; d < nDevs; ++d) {
            if (dispatchedRemote[d] && !devOk[d]) {
                anyFailed = true;
                break;
            }
        }
        std::vector<float> failoverAccum;
        if (anyFailed) {
            failoverAccum.assign(static_cast<size_t>(nEmb) * static_cast<size_t>(chunkTokens), 0.0f);
            std::vector<int32_t> foIds(slotStride, -1);
            std::vector<float> foW(slotStride, 0.0f);
            std::vector<float> foOut(static_cast<size_t>(nEmb) * static_cast<size_t>(chunkTokens), 0.0f);

            for (size_t r = 0; r < nDevs; ++r) {
                std::fill(foIds.begin(), foIds.end(), -1);
                std::fill(foW.begin(), foW.end(), 0.0f);
                int32_t foCount = 0;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    for (size_t flat = 0; flat < slotStride; ++flat) {
                        int32_t cd = chosenDev[flat];
                        if (cd == 0 || devOk[static_cast<size_t>(cd)]) continue;
                        if (r > 0 && !peerMetrics_[r].isHealthy) continue;
                        int32_t e = globalIds[flat];
                        if (e < 0 || e >= layer.nExpert) continue;
                        int32_t localIdx = layer.devShards[r].globalToLocal[static_cast<size_t>(e)];
                        if (localIdx < 0) continue;
                        foIds[flat] = localIdx;
                        foW[flat] = origWeights[flat];
                        chosenDev[flat] = static_cast<int32_t>(r);
                        foCount++;
                        stepFailovers++;
                    }
                }
                if (foCount > 0) {
                    uint64_t fw = 0, fu = 0;
                    if (runDeviceSubgraph(layer, r, chunkTokens, curChunk, foIds.data(), foW.data(), foOut.data(), fw, fu)) {
                        for (size_t i = 0; i < failoverAccum.size(); ++i) {
                            failoverAccum[i] += foOut[i];
                        }
                        if (r > 0) {
                            stepWireBytes += fw;
                            stepRemoteUs += fu;
                        } else {
                            stepLocalUs += fu;
                        }
                    }
                }
            }
        }

        // Deterministic FP32 weighted output aggregation in ascending device order.
        float* dstChunk = dstData + static_cast<size_t>(tStart) * static_cast<size_t>(nEmb);
        const size_t chunkElems = static_cast<size_t>(nEmb) * static_cast<size_t>(chunkTokens);
        for (size_t d = 0; d < nDevs; ++d) {
            if (!devActive[d] || !devOk[d]) continue;
            const float* p = devPartials[d].data();
            for (size_t i = 0; i < chunkElems; ++i) {
                dstChunk[i] += p[i];
            }
        }
        if (anyFailed) {
            for (size_t i = 0; i < chunkElems; ++i) {
                dstChunk[i] += failoverAccum[i];
            }
        }
    }

    const uint64_t layerElapsed = nowUs() - layerT0;
    {
        std::lock_guard<std::mutex> tlk(telMu_);
        localExpertExecs_ += stepLocalExecs;
        remoteExpertExecs_ += stepRemoteExecs;
        adaptiveLocalRedirects_ += stepRedirects;
        failoverCount_ += stepFailovers;
        rpcDispatchCount_ += stepRpcDispatches;
        skippedIdleWorkers_ += stepSkippedIdle;
        totalLocalTimeUs_ += stepLocalUs;
        totalRemoteTimeUs_ += stepRemoteUs;
        networkTransferBytes_ += stepWireBytes;
        for (size_t d = 0; d < nDevs && d < rpcDispatchesPerDevice_.size(); ++d) {
            rpcDispatchesPerDevice_[d] += stepDevDispatches[d];
        }
        if (static_cast<size_t>(args.il) < layerTimeUs_.size()) {
            layerTimeUs_[static_cast<size_t>(args.il)] += layerElapsed;
            layerExecCounts_[static_cast<size_t>(args.il)]++;
        }
    }
}

bool EpRuntime::rebuildLocalShardWithExtraExperts(
        LayerState& layer,
        const std::vector<int32_t>& extraExperts,
        const std::vector<int32_t>& srcDevForExtra) {
    if (extraExperts.empty()) return true;
    auto& localShard = layer.devShards[0];

    std::vector<int32_t> newOwned = localShard.ownedExperts;
    std::vector<bool> newIsDyn = localShard.isDynamicReplica;
    std::vector<uint64_t> newLastUsed = localShard.lastUsedStep;
    const uint64_t curStep = stepCounter_.load(std::memory_order_relaxed);

    for (size_t i = 0; i < extraExperts.size(); ++i) {
        int32_t e = extraExperts[i];
        if (localShard.globalToLocal[static_cast<size_t>(e)] >= 0) continue;
        newOwned.push_back(e);
        newIsDyn.push_back(true);
        newLastUsed.push_back(curStep);
    }
    const size_t newK = newOwned.size();
    const size_t oldK = localShard.ownedExperts.size();
    if (newK == oldK) return true;

    ggml_init_params p = {
        /*.mem_size   =*/ ggml_tensor_overhead() * static_cast<size_t>(kNumRoles + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context* newCtx = ggml_init(p);
    if (!newCtx) return false;

    ggml_tensor* newTensors[kNumRoles] = {};
    std::vector<ggml_backend_buffer_t> newBufs;
    ggml_backend_buffer_type_t cpuBuft = ggml_backend_cpu_buffer_type();
    std::vector<uint8_t> tmp;

    for (int r = 0; r < kNumRoles; ++r) {
        const auto& meta = layer.metas[r];
        if (!meta.present) continue;
        int64_t newNe[GGML_MAX_DIMS] = { meta.ne[0], meta.ne[1], meta.ne[2], meta.ne[3] };
        if (meta.expertDim >= 0) {
            newNe[meta.expertDim] = static_cast<int64_t>(newK);
        }
        ggml_tensor* nt = ggml_new_tensor(newCtx, meta.type, GGML_MAX_DIMS, newNe);
        if (!nt) return false;
        char nameBuf[GGML_MAX_NAME];
        std::snprintf(nameBuf, sizeof(nameBuf), "ep.l%d.d0.r%d.g%llu", layer.il, r,
                      static_cast<unsigned long long>(localShard.generation + 1));
        ggml_set_name(nt, nameBuf);

        const size_t align = ggml_backend_buft_get_alignment(cpuBuft);
        const size_t allocSize = std::max<size_t>(ggml_backend_buft_get_alloc_size(cpuBuft, nt), ggml_nbytes(nt));
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(cpuBuft, allocSize + align);
        if (!buf) {
            for (auto* b : newBufs) ggml_backend_buffer_free(b);
            ggml_free(newCtx);
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(buf, nt, static_cast<uint8_t*>(ggml_backend_buffer_get_base(buf)));
        newBufs.push_back(buf);
        newTensors[r] = nt;

        if (meta.expertDim < 0) {
            const size_t sz = ggml_nbytes(nt);
            tmp.resize(sz);
            if (localShard.tensors[r] != nullptr) {
                ggml_backend_tensor_get(localShard.tensors[r], tmp.data(), 0, sz);
            } else {
                ggml_backend_tensor_get(layer.devShards[static_cast<size_t>(srcDevForExtra[0])].tensors[r], tmp.data(), 0, sz);
            }
            ggml_backend_tensor_set(nt, tmp.data(), 0, sz);
        } else {
            const size_t sliceBytes = meta.expertSliceBytes;
            if (oldK > 0 && localShard.tensors[r] != nullptr) {
                tmp.resize(oldK * sliceBytes);
                ggml_backend_tensor_get(localShard.tensors[r], tmp.data(), 0, oldK * sliceBytes);
                ggml_backend_tensor_set(nt, tmp.data(), 0, oldK * sliceBytes);
            }
            tmp.resize(sliceBytes);
            for (size_t i = oldK; i < newK; ++i) {
                int32_t e = newOwned[i];
                int32_t srcDev = layer.primaryOwner[static_cast<size_t>(e)];
                int32_t srcLocal = layer.devShards[static_cast<size_t>(srcDev)].globalToLocal[static_cast<size_t>(e)];
                ggml_tensor* srcT = layer.devShards[static_cast<size_t>(srcDev)].tensors[r];
                if (!srcT || srcLocal < 0) continue;
                ggml_backend_tensor_get(srcT, tmp.data(), static_cast<size_t>(srcLocal) * sliceBytes, sliceBytes);
                ggml_backend_tensor_set(nt, tmp.data(), i * sliceBytes, sliceBytes);
            }
        }
    }

    // Free old local shard buffers & swap in expanded shard.
    std::vector<ggml_backend_buffer_t> oldBufs;
    for (int r = 0; r < kNumRoles; ++r) {
        if (localShard.tensors[r] && localShard.tensors[r]->buffer) {
            auto* b = localShard.tensors[r]->buffer;
            if (std::find(oldBufs.begin(), oldBufs.end(), b) == oldBufs.end()) {
                oldBufs.push_back(b);
            }
        }
        localShard.tensors[r] = newTensors[r];
    }
    for (auto* b : oldBufs) ggml_backend_buffer_free(b);
    if (localShard.ctx) ggml_free(localShard.ctx);
    localShard.ctx = newCtx;
    localShard.ownedExperts = std::move(newOwned);
    localShard.isDynamicReplica = std::move(newIsDyn);
    localShard.lastUsedStep = std::move(newLastUsed);
    std::fill(localShard.globalToLocal.begin(), localShard.globalToLocal.end(), -1);
    for (size_t i = 0; i < localShard.ownedExperts.size(); ++i) {
        localShard.globalToLocal[static_cast<size_t>(localShard.ownedExperts[i])] = static_cast<int32_t>(i);
    }
    localShard.generation++;
    releaseSubgraphsForLayer(layer.il);
    return true;
}

size_t EpRuntime::promoteHotExperts(int32_t maxNewPerLayer, uint64_t maxBytesBudget) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t effectiveBudget = (maxBytesBudget > 0) ? maxBytesBudget : maxLocalReplicaBytes_;
    if (maxNewPerLayer <= 0 || effectiveBudget == 0 || nDevices_ <= 1) {
        return 0;
    }

    size_t promotedTotal = 0;
    for (auto& layer : layers_) {
        if (!layer.sharded || layer.bytesPerExpert == 0) continue;
        if (hotCacheBytesUsed_ + layer.bytesPerExpert > effectiveBudget) break;

        struct Candidate { int32_t expertId; uint64_t hits; int32_t srcDev; };
        std::vector<Candidate> cands;
        for (int32_t e = 0; e < layer.nExpert; ++e) {
            if (layer.devShards[0].globalToLocal[static_cast<size_t>(e)] >= 0) continue;
            uint64_t hits = layer.hitCounts[static_cast<size_t>(e)];
            if (hits == 0) continue;
            int32_t owner = layer.primaryOwner[static_cast<size_t>(e)];
            if (owner <= 0) continue;
            cands.push_back({ e, hits, owner });
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            return a.hits > b.hits;
        });

        std::vector<int32_t> toPromote;
        std::vector<int32_t> srcDevs;
        for (const auto& c : cands) {
            if (static_cast<int32_t>(toPromote.size()) >= maxNewPerLayer) break;
            if (hotCacheBytesUsed_ + layer.bytesPerExpert > effectiveBudget) break;
            toPromote.push_back(c.expertId);
            srcDevs.push_back(c.srcDev);
            hotCacheBytesUsed_ += layer.bytesPerExpert;
        }
        if (!toPromote.empty() && rebuildLocalShardWithExtraExperts(layer, toPromote, srcDevs)) {
            for (int32_t e : toPromote) {
                auto& rvec = layer.replicas[static_cast<size_t>(e)];
                if (std::find(rvec.begin(), rvec.end(), 0) == rvec.end()) {
                    rvec.push_back(0);
                }
            }
            promotedTotal += toPromote.size();
            hotCachePromotions_ += toPromote.size();
            allocatedBytesPerDevice_[0] += static_cast<uint64_t>(toPromote.size()) * layer.bytesPerExpert;
        }
    }
    return promotedTotal;
}

} // namespace edgemesh
