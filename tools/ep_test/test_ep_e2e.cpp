#include "ep_runtime.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using edgemesh::EpLayerPlan;
using edgemesh::EpManifestConfig;
using edgemesh::EpMode;
using edgemesh::EpPeerMetrics;
using edgemesh::EpRuntime;

namespace {

uint64_t nowUs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

double getPeakRssMb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

struct RunResult {
    std::vector<float> logits;
    std::vector<int32_t> generatedTokens;
    double ttftMs = 0.0;
    double decodeMs = 0.0;
    double tps = 0.0;
    edgemesh::EpTelemetrySnapshot epTel;
    double peakRssMb = 0.0;
};

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int32_t argmax(const float* v, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

struct RpcWorkerServer {
    int port = 0;
    int64_t handle = 0;
    std::string endpoint;

    explicit RpcWorkerServer(int p) : port(p) {
        std::string bindEp = "127.0.0.1:" + std::to_string(port);
        ggml_backend_dev_t cpuDev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        int boundPort = port;
        handle = ggml_backend_rpc_start_server_ex(bindEp.c_str(), nullptr, 2, 1, &cpuDev, 0, &boundPort);
        if (boundPort > 0) port = boundPort;
        endpoint = "127.0.0.1:" + std::to_string(port);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    ~RpcWorkerServer() {
        if (handle != 0) {
            ggml_backend_rpc_stop_server(handle);
            handle = 0;
        }
    }
};

RunResult runInference(
        const std::string& modelPath,
        const std::vector<llama_token>& prompt,
        int genSteps,
        EpRuntime* ep,
        const std::vector<ggml_backend_dev_t>& rpcDevs,
        int remoteLayers) {
    RunResult res;
    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.use_extra_bufts = false;
    std::vector<ggml_backend_dev_t> devList = rpcDevs;
    if (!devList.empty()) {
        devList.push_back(nullptr);
        mparams.devices = devList.data();
        mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mparams.n_gpu_layers = remoteLayers;
    } else {
        mparams.n_gpu_layers = 0;
    }
    if (ep != nullptr) {
        ep->bindLoadingDevices(rpcDevs.data(), rpcDevs.size());
        mparams.ep_hooks = ep->hooks();
        mparams.ep_ctx = ep;
        ep->resetTelemetry();
    }

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), mparams);
    if (!model) {
        std::cerr << "FAIL: llama_model_load_from_file failed for " << modelPath << "\n";
        std::exit(2);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 32;
    cparams.n_ubatch = 32;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "FAIL: llama_init_from_model failed\n";
        llama_model_free(model);
        std::exit(3);
    }

    const int nVocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // Prefill
    const uint64_t t0 = nowUs();
    std::vector<llama_token> p = prompt;
    llama_batch batch = llama_batch_get_one(p.data(), static_cast<int32_t>(p.size()));
    if (llama_decode(ctx, batch) != 0) {
        std::cerr << "FAIL: prefill llama_decode failed\n";
        std::exit(4);
    }
    const float* prefillLogits = llama_get_logits_ith(ctx, static_cast<int32_t>(p.size()) - 1);
    res.logits.assign(prefillLogits, prefillLogits + nVocab);
    res.ttftMs = (nowUs() - t0) / 1000.0;

    int32_t nextTok = argmax(prefillLogits, nVocab);
    res.generatedTokens.push_back(nextTok);

    // Multi-step decode
    const uint64_t td0 = nowUs();
    for (int s = 1; s < genSteps; ++s) {
        llama_token tok = nextTok;
        llama_batch db = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, db) != 0) {
            std::cerr << "FAIL: decode step " << s << " failed\n";
            std::exit(5);
        }
        const float* dl = llama_get_logits_ith(ctx, 0);
        res.logits.insert(res.logits.end(), dl, dl + nVocab);
        nextTok = argmax(dl, nVocab);
        res.generatedTokens.push_back(nextTok);
    }
    res.decodeMs = (nowUs() - td0) / 1000.0;
    if (genSteps > 1 && res.decodeMs > 0.0) {
        res.tps = static_cast<double>(genSteps - 1) / (res.decodeMs / 1000.0);
    }
    if (ep != nullptr) {
        res.epTel = ep->getTelemetry();
    }
    res.peakRssMb = getPeakRssMb();

    llama_free(ctx);
    llama_model_free(model);
    return res;
}

EpManifestConfig makeUniformManifest(
        EpMode mode, int nLayers, int nExperts, int nExpertUsed,
        int nDevices, bool addLocalReplicas, uint64_t replicaCapBytes = 0) {
    EpManifestConfig cfg;
    cfg.mode = mode;
    cfg.nLayers = nLayers;
    cfg.nExperts = nExperts;
    cfg.nExpertUsed = nExpertUsed;
    cfg.maxLocalReplicaBytes = replicaCapBytes;
    for (int d = 0; d < nDevices; ++d) {
        cfg.deviceIds.push_back(d == 0 ? "primary" : ("worker" + std::to_string(d)));
    }
    for (int il = 0; il < nLayers; ++il) {
        EpLayerPlan lp;
        lp.layerIndex = il;
        lp.primaryOwner.resize(nExperts, 0);
        lp.replicas.resize(nExperts);
        for (int e = 0; e < nExperts; ++e) {
            int owner = (e * nDevices) / nExperts;
            lp.primaryOwner[e] = owner;
            if (addLocalReplicas && owner != 0) {
                lp.replicas[e].push_back(0);
            }
        }
        cfg.layers.push_back(lp);
    }
    return cfg;
}

bool sameTokens(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a == b;
}

} // namespace

int main(int argc, char** argv) {
    llama_backend_init();

    std::string modeArg = (argc > 1) ? argv[1] : "all";
    std::string q3Path  = (argc > 2) ? argv[2] : "synth_qwen3moe.gguf";
    std::string q4Path  = (argc > 3) ? argv[3] : "synth_qwen4exp.gguf";

    const std::vector<llama_token> prompt = { 1, 5, 12, 23, 7, 19 };
    const int genSteps = 6;
    const float tol = 1e-4f;

    bool allOk = true;

    // ------------------------------------------------------------------------
    // STEP 2: Local EP Abstraction (Zero Behavior Change)
    // ------------------------------------------------------------------------
    if (modeArg == "step2" || modeArg == "all") {
        std::cout << "\n=== STEP 2: Local EP Abstraction vs Baseline (qwen3moe) ===\n";
        auto base = runInference(q3Path, prompt, genSteps, nullptr, {}, 0);
        EpRuntime ep;
        auto cfg = makeUniformManifest(EpMode::LOCAL_ONLY, 2, 8, 2, 1, false);
        ep.configure(cfg);
        auto loc = runInference(q3Path, prompt, genSteps, &ep, {}, 0);
        float diff = maxAbsDiff(base.logits, loc.logits);
        bool tokOk = sameTokens(base.generatedTokens, loc.generatedTokens);
        std::cout << "  max_abs_diff=" << diff << " tokens_match=" << (tokOk ? "YES" : "NO")
                  << " local_expert_execs=" << loc.epTel.localExpertExecs
                  << " dev0_alloc_bytes=" << (loc.epTel.allocatedBytesPerDevice.empty() ? 0 : loc.epTel.allocatedBytesPerDevice[0])
                  << "\n";
        if (diff >= tol || !tokOk || loc.epTel.localExpertExecs == 0) {
            std::cerr << "FAIL Step 2\n";
            allOk = false;
        }
        if (modeArg == "step2") return allOk ? 0 : 1;
    }

    // Start 2 real loopback ggml-rpc worker servers for Steps 4, 5, 6, 7, 8, 9
    static RpcWorkerServer w1(50141);
    static RpcWorkerServer w2(50142);
    ggml_backend_reg_t r1 = ggml_backend_rpc_add_server(w1.endpoint.c_str());
    ggml_backend_reg_t r2 = ggml_backend_rpc_add_server(w2.endpoint.c_str());
    ggml_backend_dev_t d1 = ggml_backend_reg_dev_get(r1, 0);
    ggml_backend_dev_t d2 = ggml_backend_reg_dev_get(r2, 0);
    std::vector<ggml_backend_dev_t> rpcDevs = { d1, d2 };

    // ------------------------------------------------------------------------
    // STEPS 4 & 5: Remote EP Dispatch + Exact Aggregation (qwen3moe)
    // ------------------------------------------------------------------------
    if (modeArg == "step45" || modeArg == "all") {
        std::cout << "\n=== STEPS 4 & 5: Remote EP over ggml-rpc (Primary + 2 Workers) ===\n";
        auto base = runInference(q3Path, prompt, genSteps, nullptr, {}, 0);
        auto singleCfg = makeUniformManifest(EpMode::LOCAL_ONLY, 2, 8, 2, 1, false);
        EpRuntime epSingle;
        epSingle.configure(singleCfg);
        auto refLoc = runInference(q3Path, prompt, genSteps, &epSingle, {}, 0);
        uint64_t fullExpertBytes = refLoc.epTel.allocatedBytesPerDevice[0];

        EpRuntime ep;
        auto cfg = makeUniformManifest(EpMode::STATIC_REMOTE, 2, 8, 2, 3, false);
        ep.configure(cfg);
        auto rem = runInference(q3Path, prompt, genSteps, &ep, rpcDevs, 0);
        float diff = maxAbsDiff(base.logits, rem.logits);
        bool tokOk = sameTokens(base.generatedTokens, rem.generatedTokens);
        bool shardedOk = (rem.epTel.allocatedBytesPerDevice.size() == 3 &&
                          rem.epTel.allocatedBytesPerDevice[0] < fullExpertBytes &&
                          rem.epTel.allocatedBytesPerDevice[1] < fullExpertBytes &&
                          rem.epTel.allocatedBytesPerDevice[2] < fullExpertBytes);
        std::cout << "  max_abs_diff=" << diff << " tokens_match=" << (tokOk ? "YES" : "NO")
                  << " local_execs=" << rem.epTel.localExpertExecs
                  << " remote_execs=" << rem.epTel.remoteExpertExecs
                  << " rpc_dispatches=" << rem.epTel.rpcDispatchCount
                  << " skipped_idle_workers=" << rem.epTel.skippedIdleWorkers
                  << " wire_bytes=" << rem.epTel.networkTransferBytes
                  << "\n  alloc_bytes=[dev0:" << rem.epTel.allocatedBytesPerDevice[0]
                  << ", dev1:" << rem.epTel.allocatedBytesPerDevice[1]
                  << ", dev2:" << rem.epTel.allocatedBytesPerDevice[2]
                  << "] vs full=" << fullExpertBytes << " sharded=" << (shardedOk ? "YES" : "NO") << "\n";
        if (diff >= tol || !tokOk || !shardedOk || rem.epTel.remoteExpertExecs == 0) {
            std::cerr << "FAIL Steps 4&5\n";
            allOk = false;
        }
        if (modeArg == "step45") std::exit(allOk ? 0 : 1);
    }

    // ------------------------------------------------------------------------
    // STEP 6: Hybrid PP + EP (Layer 1 on RPC Worker 1, Experts EP-sharded on all 3)
    // ------------------------------------------------------------------------
    if (modeArg == "step6" || modeArg == "all") {
        std::cout << "\n=== STEP 6: Hybrid PP + EP (qwen3moe: PP split + EP 3-way) ===\n";
        auto base = runInference(q3Path, prompt, genSteps, nullptr, {}, 0);
        EpRuntime ep;
        auto cfg = makeUniformManifest(EpMode::STATIC_REMOTE, 2, 8, 2, 3, false);
        ep.configure(cfg);
        auto hyb = runInference(q3Path, prompt, genSteps, &ep, rpcDevs, 1);
        float diff = maxAbsDiff(base.logits, hyb.logits);
        bool tokOk = sameTokens(base.generatedTokens, hyb.generatedTokens);
        std::cout << "  max_abs_diff=" << diff << " tokens_match=" << (tokOk ? "YES" : "NO")
                  << " local_execs=" << hyb.epTel.localExpertExecs
                  << " remote_execs=" << hyb.epTel.remoteExpertExecs
                  << " rpc_dispatches=" << hyb.epTel.rpcDispatchCount
                  << "\n";
        if (diff >= tol || !tokOk) {
            std::cerr << "FAIL Step 6\n";
            allOk = false;
        }
    }

    // ------------------------------------------------------------------------
    // STEP 7: Network-Aware Adaptive EP Scheduler
    // ------------------------------------------------------------------------
    if (modeArg == "step7" || modeArg == "all") {
        std::cout << "\n=== STEP 7: Network-Aware Adaptive EP Scheduler ===\n";
        auto base = runInference(q3Path, prompt, genSteps, nullptr, {}, 0);
        EpRuntime ep;
        auto cfg = makeUniformManifest(EpMode::ADAPTIVE, 2, 8, 2, 3, true);
        ep.configure(cfg);
        // Simulate severe RTT & thermal throttling on Worker 1 -> scheduler redirects replicated experts locally
        EpPeerMetrics localM; localM.computeUsPerExpert = 300.0; localM.thermalLevel = 0; localM.isHealthy = true;
        EpPeerMetrics w1Slow; w1Slow.rttUs = 25000.0; w1Slow.thermalLevel = 3; w1Slow.computeUsPerExpert = 1200.0; w1Slow.isHealthy = true;
        EpPeerMetrics w2Ok;   w2Ok.rttUs = 15000.0;   w2Ok.thermalLevel = 0;   w2Ok.computeUsPerExpert = 500.0;   w2Ok.isHealthy = true;
        ep.updatePeerMetrics(0, localM);
        ep.updatePeerMetrics(1, w1Slow);
        ep.updatePeerMetrics(2, w2Ok);
        auto adapt = runInference(q3Path, prompt, genSteps, &ep, rpcDevs, 0);
        float diff = maxAbsDiff(base.logits, adapt.logits);
        bool tokOk = sameTokens(base.generatedTokens, adapt.generatedTokens);
        std::cout << "  max_abs_diff=" << diff << " tokens_match=" << (tokOk ? "YES" : "NO")
                  << " adaptive_local_redirects=" << adapt.epTel.adaptiveLocalRedirects
                  << " local_execs=" << adapt.epTel.localExpertExecs
                  << " remote_execs=" << adapt.epTel.remoteExpertExecs << "\n";
        if (diff >= tol || !tokOk || adapt.epTel.adaptiveLocalRedirects == 0) {
            std::cerr << "FAIL Step 7\n";
            allOk = false;
        }
    }

    // ------------------------------------------------------------------------
    // STEP 8: Hot-Expert Caching & Selective Replication
    // ------------------------------------------------------------------------
    if (modeArg == "step8" || modeArg == "all") {
        std::cout << "\n=== STEP 8: Dynamic Hot-Expert Promotion & Bounded Cache ===\n";
        auto base = runInference(q3Path, prompt, genSteps, nullptr, {}, 0);
        EpRuntime ep;
        auto cfg = makeUniformManifest(EpMode::ADAPTIVE, 2, 8, 2, 3, false, /*replicaCapBytes=*/ 256 * 1024);
        ep.configure(cfg);
        // Load model once and keep alive across two passes so dynamic promotion operates on live shards
        llama_model_params mparams = llama_model_default_params();
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        mparams.use_extra_bufts = false;
        std::vector<ggml_backend_dev_t> devList = rpcDevs;
        devList.push_back(nullptr);
        mparams.devices = devList.data();
        mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mparams.n_gpu_layers = 0;
        ep.bindLoadingDevices(rpcDevs.data(), rpcDevs.size());
        mparams.ep_hooks = ep.hooks();
        mparams.ep_ctx = &ep;
        llama_model* model = llama_model_load_from_file(q3Path.c_str(), mparams);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 128; cparams.n_batch = 32; cparams.n_ubatch = 32;
        cparams.n_threads = 2; cparams.n_threads_batch = 2;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context* ctx = llama_init_from_model(model, cparams);
        const int nVocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

        auto p1 = prompt;
        ep.resetTelemetry();
        llama_decode(ctx, llama_batch_get_one(p1.data(), static_cast<int32_t>(p1.size())));
        auto beforeTel = ep.getTelemetry();

        size_t promoted = ep.promoteHotExperts(1, 256 * 1024);
        // Make local fast so adaptive scheduler immediately hits promoted local replicas
        EpPeerMetrics lm; lm.computeUsPerExpert = 200.0; lm.isHealthy = true;
        EpPeerMetrics rm; rm.rttUs = 10000.0; rm.computeUsPerExpert = 800.0; rm.isHealthy = true;
        ep.updatePeerMetrics(0, lm);
        ep.updatePeerMetrics(1, rm);
        ep.updatePeerMetrics(2, rm);

        llama_memory_clear(llama_get_memory(ctx), true);
        ep.resetTelemetry();
        llama_decode(ctx, llama_batch_get_one(p1.data(), static_cast<int32_t>(p1.size())));
        auto afterTel = ep.getTelemetry();
        const float* l2 = llama_get_logits_ith(ctx, static_cast<int32_t>(p1.size()) - 1);
        std::vector<float> basePrefill(base.logits.begin(), base.logits.begin() + nVocab);
        std::vector<float> afterPrefill(l2, l2 + nVocab);
        float diff = maxAbsDiff(basePrefill, afterPrefill);

        std::cout << "  promoted=" << promoted
                  << " cache_bytes_used=" << afterTel.hotCacheBytesUsed
                  << " before(local=" << beforeTel.localExpertExecs << ",remote=" << beforeTel.remoteExpertExecs << ")"
                  << " after(local=" << afterTel.localExpertExecs << ",remote=" << afterTel.remoteExpertExecs << ")"
                  << " max_abs_diff=" << diff << "\n";
        llama_free(ctx);
        llama_model_free(model);
        if (promoted == 0 || afterTel.localExpertExecs <= beforeTel.localExpertExecs || diff >= tol) {
            std::cerr << "FAIL Step 8\n";
            allOk = false;
        }
    }

    // ------------------------------------------------------------------------
    // STEP 9: Qwen4-35B-A3B (qwen4exp) Validation & A/B/C/D Benchmark Table
    // ------------------------------------------------------------------------
    if (modeArg == "step9" || modeArg == "all") {
        std::cout << "\n=== STEP 9: qwen4exp (Hybrid DeltaNet + QSA + HC + PLE + MoE + Shared Expert) ===\n";
        auto rA = runInference(q4Path, prompt, genSteps, nullptr, rpcDevs, 2); // Mode A: existing PP (2 remote layers)

        EpRuntime epB;
        epB.configure(makeUniformManifest(EpMode::LOCAL_ONLY, 4, 16, 4, 1, false));
        auto rB = runInference(q4Path, prompt, genSteps, &epB, rpcDevs, 2); // Mode B: PP + Local EP

        EpRuntime epC;
        epC.configure(makeUniformManifest(EpMode::STATIC_REMOTE, 4, 16, 4, 3, false));
        auto rC = runInference(q4Path, prompt, genSteps, &epC, rpcDevs, 2); // Mode C: PP + Remote EP (3-way)

        EpRuntime epD;
        epD.configure(makeUniformManifest(EpMode::ADAPTIVE, 4, 16, 4, 3, true));
        EpPeerMetrics lm; lm.computeUsPerExpert = 250.0; lm.isHealthy = true;
        EpPeerMetrics wm1; wm1.rttUs = 8000.0; wm1.computeUsPerExpert = 500.0; wm1.isHealthy = true;
        EpPeerMetrics wm2; wm2.rttUs = 500.0;  wm2.computeUsPerExpert = 500.0; wm2.isHealthy = true;
        epD.updatePeerMetrics(0, lm);
        epD.updatePeerMetrics(1, wm1);
        epD.updatePeerMetrics(2, wm2);
        auto rD = runInference(q4Path, prompt, genSteps, &epD, rpcDevs, 2); // Mode D: PP + Adaptive EP

        auto baseQ4 = runInference(q4Path, prompt, genSteps, nullptr, {}, 0); // Single-device reference

        auto printRow = [&](const char* label, const RunResult& r) {
            float d = maxAbsDiff(baseQ4.logits, r.logits);
            bool ok = sameTokens(baseQ4.generatedTokens, r.generatedTokens);
            double avgLayerMs = 0.0;
            int cnt = 0;
            for (double u : r.epTel.avgLayerLatencyUs) { if (u > 0.0) { avgLayerMs += u / 1000.0; cnt++; } }
            if (cnt > 0) avgLayerMs /= cnt;
            double locMs = r.epTel.totalLocalTimeUs / 1000.0;
            double remMs = r.epTel.totalRemoteTimeUs / 1000.0;
            std::printf("  %-26s | TPS=%6.1f | TTFT=%6.2fms | Layer=%5.2fms | Loc=%5.2fms | Rem=%5.2fms | Wire=%7lluB | RSS=%5.1fMB | Diff=%.2e | Tok=%s\n",
                        label, r.tps, r.ttftMs, avgLayerMs, locMs, remMs,
                        static_cast<unsigned long long>(r.epTel.networkTransferBytes),
                        r.peakRssMb, d, ok ? "OK" : "MISMATCH");
            if (d >= tol || !ok) allOk = false;
        };

        printRow("A: Existing PP", rA);
        printRow("B: PP + Local EP", rB);
        printRow("C: PP + Remote EP (3-way)", rC);
        printRow("D: PP + Adaptive EP", rD);

        std::cout << "  Mode C expert alloc/device: ["
                  << rC.epTel.allocatedBytesPerDevice[0] << ", "
                  << rC.epTel.allocatedBytesPerDevice[1] << ", "
                  << rC.epTel.allocatedBytesPerDevice[2] << "] bytes\n";
    }

    std::cout << "\nOVERALL: " << (allOk ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << "\n";
    std::fflush(stdout);
    std::_Exit(allOk ? 0 : 1);
}
