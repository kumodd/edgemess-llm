#include "llama_engine.h"
#include "ep_runtime.h"

#include <android/log.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "llama.h"

#define LLAMA_TAG "EdgeMeshLlama"
#define LLOGI(...) __android_log_print(ANDROID_LOG_INFO, LLAMA_TAG, __VA_ARGS__)
#define LLOGE(...) __android_log_print(ANDROID_LOG_ERROR, LLAMA_TAG, __VA_ARGS__)

namespace edgemesh {
namespace {

bool checkCpuCompatibility(std::string& outErr) {
#if defined(__aarch64__) && defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
    if ((hwcap & HWCAP_ASIMDDP) == 0 || (hwcap & HWCAP_FPHP) == 0) {
        outErr = "Device SoC lacks ARMv8.2 dotprod/fp16 instructions required by native ggml-cpu";
        return false;
    }
#endif
    return true;
}

size_t readAvailableSystemRamBytes() {
#if defined(__linux__) || defined(__ANDROID__)
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) {
        return 0;
    }
    std::string line;
    while (std::getline(meminfo, line)) {
        size_t kb = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %zu kB", &kb) == 1 && kb > 0) {
            return kb * 1024ULL;
        }
    }
#endif
    return 0;
}

struct CpuTopology {
    int32_t decodeThreads = 4;
    int32_t prefillThreads = 4;
    std::array<bool, GGML_MAX_N_THREADS> decodeCpumask{};
    std::array<bool, GGML_MAX_N_THREADS> prefillCpumask{};
    bool hasAffinity = false;
};

bool readSysfsInt64(const std::string& path, int64_t& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    int64_t val = 0;
    if (!(ifs >> val)) return false;
    out = val;
    return true;
}

CpuTopology detectBigLittleTopology(int32_t requestedHint) {
    CpuTopology topo;
    const long confCpus = ::sysconf(_SC_NPROCESSORS_CONF);
    const int maxScan = static_cast<int>(
        std::clamp<long>(confCpus > 0 ? confCpus : 8, 1, GGML_MAX_N_THREADS)
    );

    struct CoreInfo {
        int cpuId;
        int64_t metric;
        int tier;
    };

    std::vector<CoreInfo> onlineCores;
    std::vector<CoreInfo> fallbackOnlineCores;
    bool allHaveMetric = true;

    for (int cpu = 0; cpu < maxScan; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        int64_t online = 1;
        if (readSysfsInt64(base + "/online", online) && online == 0) {
            continue;
        }
        fallbackOnlineCores.push_back({cpu, 0, 0});

        int64_t freq = 0;
        if (!readSysfsInt64(base + "/cpufreq/cpuinfo_max_freq", freq) || freq <= 0) {
            if (!readSysfsInt64(base + "/cpu_capacity", freq) || freq <= 0) {
                allHaveMetric = false;
                continue;
            }
        }
        onlineCores.push_back({cpu, freq, 0});
    }

    const int32_t totalOnline = static_cast<int32_t>(fallbackOnlineCores.size());
    if (!allHaveMetric || onlineCores.empty()) {
        topo.hasAffinity = false;
        const int32_t upper = totalOnline > 0 ? totalOnline : 8;
        topo.decodeThreads = std::clamp<int32_t>(requestedHint, 2, std::min<int32_t>(4, std::max<int32_t>(2, upper)));
        topo.prefillThreads = std::clamp<int32_t>(requestedHint, 2, std::min<int32_t>(6, std::max<int32_t>(2, upper)));
        LLOGI("CPU topology fallback: total=%d decode=%d prefill=%d affinity=0",
              totalOnline, topo.decodeThreads, topo.prefillThreads);
        return topo;
    }

    std::sort(onlineCores.begin(), onlineCores.end(), [](const CoreInfo& a, const CoreInfo& b) {
        if (a.metric != b.metric) return a.metric > b.metric;
        return a.cpuId > b.cpuId;
    });

    int currentTier = 0;
    int64_t tierRep = onlineCores[0].metric;
    onlineCores[0].tier = 0;
    for (size_t i = 1; i < onlineCores.size(); ++i) {
        // Group within 5% tolerance into the same frequency tier
        if (onlineCores[i].metric * 100 >= tierRep * 95) {
            onlineCores[i].tier = currentTier;
        } else {
            ++currentTier;
            tierRep = onlineCores[i].metric;
            onlineCores[i].tier = currentTier;
        }
    }
    const int numTiers = currentTier + 1;

    std::vector<CoreInfo> perfCores;
    for (const auto& c : onlineCores) {
        if (numTiers == 1 || (numTiers == 2 && c.tier == 0) || (numTiers >= 3 && c.tier < numTiers - 1)) {
            perfCores.push_back(c);
        }
    }

    topo.hasAffinity = true;
    const int32_t perfCount = static_cast<int32_t>(perfCores.size());
    topo.decodeThreads = std::clamp<int32_t>(perfCount, std::min<int32_t>(2, totalOnline), std::min<int32_t>(4, totalOnline));
    const auto& decodeSource = (perfCount >= 2 || totalOnline < 2) ? perfCores : onlineCores;
    for (int32_t i = 0; i < topo.decodeThreads && i < static_cast<int32_t>(decodeSource.size()); ++i) {
        const int cpuId = decodeSource[static_cast<size_t>(i)].cpuId;
        if (cpuId >= 0 && cpuId < GGML_MAX_N_THREADS) {
            topo.decodeCpumask[static_cast<size_t>(cpuId)] = true;
        }
    }

    topo.prefillThreads = std::clamp<int32_t>(
        std::max<int32_t>(perfCount, std::min<int32_t>(4, totalOnline)),
        std::min<int32_t>(2, totalOnline),
        std::min<int32_t>(6, totalOnline)
    );
    for (int32_t i = 0; i < topo.prefillThreads && i < static_cast<int32_t>(onlineCores.size()); ++i) {
        const int cpuId = onlineCores[static_cast<size_t>(i)].cpuId;
        if (cpuId >= 0 && cpuId < GGML_MAX_N_THREADS) {
            topo.prefillCpumask[static_cast<size_t>(cpuId)] = true;
        }
    }

    LLOGI("CPU topology: total=%d tiers=%d perf=%zu decode=%d prefill=%d affinity=1",
          totalOnline, numTiers, perfCores.size(), topo.decodeThreads, topo.prefillThreads);
    return topo;
}

// Ensures JNI NewStringUTF never receives a trailing incomplete multi-byte UTF-8 sequence.
size_t validUtf8PrefixLen(const std::string& s) {
    if (s.empty()) return 0;
    size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80u) == 0x00u) {
            return n;
        }
        if ((c & 0xC0u) == 0xC0u) {
            size_t expectedLen = 1;
            if ((c & 0xE0u) == 0xC0u) expectedLen = 2;
            else if ((c & 0xF0u) == 0xE0u) expectedLen = 3;
            else if ((c & 0xF8u) == 0xF0u) expectedLen = 4;
            if (back < expectedLen) {
                return n - back;
            }
            return n;
        }
    }
    return n;
}

void fillBatchRange(
    llama_batch_ext* batch,
    const llama_token* tokens,
    int32_t count,
    llama_pos startPos,
    bool outputLastLogits
) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = startPos + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (outputLastLogits && count > 0) {
        llama_batch_ext_set_output_logits(batch, count - 1, true);
    }
}

std::string buildChatFormattedPrompt(
    llama_model* model,
    bool isQwen3,
    const std::vector<std::pair<std::string, std::string>>& messages
) {
    if (isQwen3) {
        std::string sysPrompt =
            "You are a helpful, accurate AI assistant skilled in programming, mathematics, and clear explanations. "
            "Format code in fenced Markdown blocks, tables in Markdown, and math equations in LaTeX.";
        size_t startIdx = 0;
        if (!messages.empty() && messages[0].first == "system" && !messages[0].second.empty()) {
            sysPrompt = messages[0].second;
            startIdx = 1;
        }
        std::string out = "<|im_start|>system\n" + sysPrompt + "<|im_end|>\n";
        for (size_t i = startIdx; i < messages.size(); ++i) {
            const auto& role = messages[i].first;
            const auto& content = messages[i].second;
            if (role == "user") {
                // Keep /no_think consistent across every user turn so multi-turn KV prefixes match
                out += "<|im_start|>user\n" + content + " /no_think<|im_end|>\n";
            } else if (role == "assistant") {
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content + "<|im_end|>\n";
            }
        }
        out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    }

    const char* tmpl = llama_model_chat_template(model, nullptr);
    std::vector<llama_chat_message> chatMsgs;
    std::vector<std::string> ownedStrings;
    const bool hasExplicitSystem = !messages.empty() && messages[0].first == "system";
    ownedStrings.reserve(messages.size() * 2 + (hasExplicitSystem ? 0 : 2));

    if (!hasExplicitSystem) {
        ownedStrings.emplace_back("system");
        ownedStrings.emplace_back(
            "You are a helpful, accurate AI assistant skilled in programming, mathematics, and clear explanations. "
            "Provide direct answers and clean, working code."
        );
        chatMsgs.push_back({ownedStrings[0].c_str(), ownedStrings[1].c_str()});
    }

    for (const auto& m : messages) {
        ownedStrings.push_back(m.first);
        ownedStrings.push_back(m.second);
        chatMsgs.push_back({
            ownedStrings[ownedStrings.size() - 2].c_str(),
            ownedStrings[ownedStrings.size() - 1].c_str()
        });
    }

    if (tmpl != nullptr) {
        std::vector<char> buf(4096);
        int32_t len = llama_chat_apply_template(
            tmpl,
            chatMsgs.data(),
            chatMsgs.size(),
            true,
            buf.data(),
            static_cast<int32_t>(buf.size())
        );
        if (len > static_cast<int32_t>(buf.size())) {
            buf.resize(static_cast<size_t>(len) + 16);
            len = llama_chat_apply_template(
                tmpl,
                chatMsgs.data(),
                chatMsgs.size(),
                true,
                buf.data(),
                static_cast<int32_t>(buf.size())
            );
        }
        if (len > 0) {
            return std::string(buf.data(), static_cast<size_t>(len));
        }
    }

    std::string fallback;
    if (!hasExplicitSystem) {
        fallback = "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n";
    }
    for (const auto& m : messages) {
        fallback += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
    }
    fallback += "<|im_start|>assistant\n";
    return fallback;
}

}  // namespace

LlamaRuntimeManager& LlamaRuntimeManager::instance() {
    static LlamaRuntimeManager mgr;
    return mgr;
}

void LlamaRuntimeManager::recordNativeLogError(const char* text) {
    if (!text) return;
    std::string s(text);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    if (s.empty()) return;
    std::lock_guard<std::mutex> lock(logErrorMutex_);
    lastLlamaLogError_ = std::move(s);
}

std::string LlamaRuntimeManager::getLastNativeLogError() const {
    std::lock_guard<std::mutex> lock(logErrorMutex_);
    return lastLlamaLogError_;
}

void LlamaRuntimeManager::clearLastNativeLogError() {
    std::lock_guard<std::mutex> lock(logErrorMutex_);
    lastLlamaLogError_.clear();
}

void LlamaRuntimeManager::ensureBackendInitializedLocked() {
    if (!backendInitialized_) {
        std::signal(SIGPIPE, SIG_IGN);
        llama_log_set([](enum ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_WARN && text) {
                __android_log_print(ANDROID_LOG_WARN, LLAMA_TAG, "%s", text);
                if (level >= GGML_LOG_LEVEL_ERROR ||
                    std::strstr(text, "error loading model:") != nullptr ||
                    std::strstr(text, "denied by mem_limit") != nullptr ||
                    std::strstr(text, "denied by live OS headroom") != nullptr ||
                    std::strstr(text, "Remote RPC peer disconnected") != nullptr ||
                    std::strstr(text, "Failed to connect") != nullptr) {
                    LlamaRuntimeManager::instance().recordNativeLogError(text);
                }
            }
        }, nullptr);
        llama_backend_init();
        backendInitialized_ = true;
    }
}

void LlamaRuntimeManager::cleanupActiveRpcServersLocked() {
    for (const auto& ep : activeRpcEndpoints_) {
        ggml_backend_rpc_remove_server(ep.c_str());
    }
    activeRpcEndpoints_.clear();
}

void LlamaRuntimeManager::releaseThreadpoolsLocked() {
    if (ctx_ != nullptr) {
        llama_detach_threadpool(ctx_);
    }
    if (tpPrefill_ != nullptr && tpPrefill_ != tpDecode_) {
        ggml_threadpool_free(tpPrefill_);
    }
    if (tpDecode_ != nullptr) {
        ggml_threadpool_free(tpDecode_);
    }
    tpDecode_ = nullptr;
    tpPrefill_ = nullptr;
}

bool LlamaRuntimeManager::loadModel(const std::string& modelPath, int32_t nCtx, int32_t nThreads) {
    LlamaLoadConfig cfg;
    cfg.modelPath = modelPath;
    cfg.nCtx = nCtx;
    cfg.nThreads = nThreads;
    return loadModelDistributed(cfg);
}

bool LlamaRuntimeManager::loadModelDistributed(const LlamaLoadConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    struct ThreadpoolPauseGuard {
        ggml_threadpool* decode;
        ggml_threadpool* prefill;
        ~ThreadpoolPauseGuard() {
            if (decode != nullptr) ggml_threadpool_pause(decode);
            if (prefill != nullptr && prefill != decode) ggml_threadpool_pause(prefill);
        }
    } pauseGuard{tpDecode_, tpPrefill_};

    lastError_.clear();
    clearLastNativeLogError();
    abortRequested_.store(false, std::memory_order_relaxed);

    if (!checkCpuCompatibility(lastError_)) {
        LLOGE("%s", lastError_.c_str());
        return false;
    }

    if (ctx_ != nullptr) {
        releaseThreadpoolsLocked();
        llama_free(ctx_);
        ctx_ = nullptr;
    } else {
        releaseThreadpoolsLocked();
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    epRuntime_.reset();
    loadedPath_.clear();
    cachedTokens_.clear();
    cleanupActiveRpcServersLocked();

    ensureBackendInitializedLocked();

    llama_model_params mparams = llama_model_default_params();
    // Demand-map arch-marked lazy tensors (e.g., Gemma 4 per_layer_token_embd PLE) even under LOAD_MODE_NONE
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;

    const bool enableEp = (config.epMode != 0 && !config.epManifestJson.empty());
    if (enableEp) {
        epRuntime_ = std::make_unique<EpRuntime>();
        if (!epRuntime_->configureFromJson(config.epManifestJson, static_cast<EpMode>(config.epMode))) {
            LLOGE("EdgeMesh EP manifest parse failed; falling back to pure PP");
            epRuntime_.reset();
        }
    }

    std::vector<ggml_backend_dev_t> rpcDevices;
    std::vector<float> normalizedSplits;
    llama_model_tensor_buft_override cpuHeadOverrides[2] = {
        {nullptr, nullptr},
        {nullptr, nullptr}
    };

    const bool useDistributedRpc = !config.rpcEndpoints.empty() && config.remoteLayerCount > 0;
    if (useDistributedRpc) {
        for (const auto& ep : config.rpcEndpoints) {
            ggml_backend_reg_t reg = ggml_backend_rpc_add_server(ep.c_str());
            if (reg == nullptr) {
                lastError_ = "Failed to connect to worker RPC endpoint " + ep;
                LLOGE("%s", lastError_.c_str());
                cleanupActiveRpcServersLocked();
                return false;
            }
            activeRpcEndpoints_.push_back(ep);
            size_t devCount = ggml_backend_reg_dev_count(reg);
            if (devCount == 0) {
                lastError_ = "Worker RPC endpoint reported zero compute devices: " + ep;
                LLOGE("%s", lastError_.c_str());
                cleanupActiveRpcServersLocked();
                return false;
            }
            rpcDevices.push_back(ggml_backend_reg_dev_get(reg, 0));
        }
        rpcDevices.push_back(nullptr);

        mparams.devices = rpcDevices.data();
        mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
        // +1 accounts for dev_output slot so exact remoteLayerCount repeating layers offload
        mparams.n_gpu_layers = config.remoteLayerCount + 1;

        // Keep LM output norm + projection on Primary CPU so logits (~vocab_size floats) never cross Wi-Fi
        cpuHeadOverrides[0].pattern = "^(output|output_norm|lm_head)(\\..*)?$";
        cpuHeadOverrides[0].buft = ggml_backend_cpu_buffer_type();
        mparams.tensor_buft_overrides = cpuHeadOverrides;

        // Stream remote tensors through a single staging buffer instead of mapping the entire file on Primary
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        // Local layers are already anonymous RAM under LOAD_MODE_NONE, so CPU_REPACK adds zero extra RAM
        mparams.use_extra_bufts = true;

        const size_t nWorkers = config.rpcEndpoints.size();
        const size_t splitBufLen = std::max<size_t>(nWorkers, llama_max_devices());
        normalizedSplits.assign(splitBufLen, 0.0f);
        for (size_t i = 0; i < nWorkers; ++i) {
            float raw = (i < config.tensorSplit.size()) ? config.tensorSplit[i] : 1.0f;
            normalizedSplits[i] = std::max(1.0f, raw);
        }
        // Offset cumulative boundary by -0.1 and absorb +1 output slot on the final worker
        normalizedSplits[0] = std::max(0.5f, normalizedSplits[0] - 0.1f);
        normalizedSplits[nWorkers - 1] += 1.1f;
        mparams.tensor_split = normalizedSplits.data();

        LLOGI("Loading distributed model '%s' across Primary + %zu RPC worker(s) (remoteLayers=%d, lowRam=%d, q8Kv=%d)",
              config.modelPath.c_str(), nWorkers, config.remoteLayerCount,
              config.lowRamMode ? 1 : 0, config.useQ8KvCache ? 1 : 0);
    } else {
        mparams.n_gpu_layers = 0;
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        mparams.use_extra_bufts = !config.lowRamMode;
        LLOGI("Loading local single-node model '%s' (lowRam=%d, q8Kv=%d)",
              config.modelPath.c_str(), config.lowRamMode ? 1 : 0, config.useQ8KvCache ? 1 : 0);
    }

    if (epRuntime_) {
        const size_t nWorkers = useDistributedRpc ? config.rpcEndpoints.size() : 0;
        epRuntime_->bindLoadingDevices(nWorkers > 0 ? rpcDevices.data() : nullptr, nWorkers);
        mparams.ep_hooks = epRuntime_->hooks();
        mparams.ep_ctx = epRuntime_.get();
        LLOGI("EdgeMesh EP active (mode=%d, rpcWorkers=%zu)", config.epMode, nWorkers);
    }

    const size_t availPrimaryRam = readAvailableSystemRamBytes();
    if (availPrimaryRam > 0 && availPrimaryRam < 600ULL * 1024ULL * 1024ULL) {
        lastError_ = "Insufficient free RAM on Primary device (< 600 MB available)";
        LLOGE("%s (%zu bytes)", lastError_.c_str(), availPrimaryRam);
        cleanupActiveRpcServersLocked();
        return false;
    }

    struct ProgressCtx {
        const LlamaLoadConfig* config;
        std::atomic<bool>* abortFlag;
        float lastReported = -1.0f;
        std::string* lastError;
    } progressCtx{&config, &abortRequested_, -1.0f, &lastError_};

    if (config.onLoadProgress) {
        mparams.progress_callback = [](float progress, void* userData) -> bool {
            auto* p = static_cast<ProgressCtx*>(userData);
            if (p == nullptr) return true;
            if (p->abortFlag && p->abortFlag->load(std::memory_order_relaxed)) {
                if (p->lastError) *p->lastError = "Model distribution cancelled by user";
                return false;
            }
            if (progress >= 1.0f || p->lastReported < 0.0f || (progress - p->lastReported) >= 0.01f) {
                p->lastReported = progress;
                if (p->config && p->config->onLoadProgress && !p->config->onLoadProgress(progress)) {
                    if (p->lastError) *p->lastError = "Model distribution cancelled by user";
                    return false;
                }
            }
            return true;
        };
        mparams.progress_callback_user_data = &progressCtx;
    } else {
        mparams.progress_callback = [](float, void* userData) -> bool {
            auto* flag = static_cast<std::atomic<bool>*>(userData);
            return !(flag && flag->load(std::memory_order_relaxed));
        };
        mparams.progress_callback_user_data = &abortRequested_;
    }

    try {
        model_ = llama_model_load_from_file(config.modelPath.c_str(), mparams);
    } catch (const std::bad_alloc&) {
        model_ = nullptr;
        lastError_ = "Out of memory allocating model tensors on Primary device";
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        cleanupActiveRpcServersLocked();
        return false;
    } catch (const std::exception& e) {
        model_ = nullptr;
        lastError_ = std::string("Model load exception: ") + e.what();
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        cleanupActiveRpcServersLocked();
        return false;
    }

    if (model_ == nullptr) {
        const std::string logDetail = getLastNativeLogError();
        if (abortRequested_.load(std::memory_order_relaxed)) {
            if (lastError_.empty()) {
                lastError_ = "Model distribution cancelled by user";
            }
        } else if (hasAnyRpcFailed()) {
            lastError_ = logDetail.empty()
                ? "Worker RPC connection dropped while streaming model weights"
                : "Worker RPC connection dropped while streaming model weights (" + logDetail + ")";
        } else if (!logDetail.empty()) {
            std::string lower = logDetail;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            const bool isRamError =
                lower.find("mem_limit") != std::string::npos ||
                lower.find("headroom") != std::string::npos ||
                lower.find("alloc") != std::string::npos ||
                lower.find("out of memory") != std::string::npos ||
                lower.find("buffer") != std::string::npos;
            if (isRamError) {
                lastError_ = "Insufficient cluster RAM — model weights exceeded safe memory budget on one or more devices (" + logDetail + ")";
            } else {
                lastError_ = "Model load failed: " + logDetail;
            }
        } else {
            lastError_ = "Model failed to load across cluster devices — check worker connection and available RAM";
        }
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        epRuntime_.reset();
        cleanupActiveRpcServersLocked();
        return false;
    }

    nCtx_ = std::clamp(config.nCtx, 256, 16384);
    const CpuTopology topo = detectBigLittleTopology(config.nThreads);
    nThreads_ = topo.decodeThreads;
    nThreadsBatch_ = topo.prefillThreads;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx_);
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = nThreads_;
    cparams.n_threads_batch = nThreadsBatch_;
    cparams.offload_kqv = true;
    cparams.swa_full = false;
    if (config.useQ8KvCache) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    cparams.abort_callback = [](void* userData) -> bool {
        auto* flag = static_cast<std::atomic<bool>*>(userData);
        return flag != nullptr && flag->load(std::memory_order_relaxed);
    };
    cparams.abort_callback_data = &abortRequested_;

    try {
        ctx_ = llama_init_from_model(model_, cparams);
    } catch (const std::bad_alloc&) {
        ctx_ = nullptr;
        lastError_ = "Out of memory allocating KV cache context (reduce context window or add another phone)";
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        llama_model_free(model_);
        model_ = nullptr;
        cleanupActiveRpcServersLocked();
        return false;
    } catch (const std::exception& e) {
        ctx_ = nullptr;
        lastError_ = std::string("KV cache initialization exception: ") + e.what();
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        llama_model_free(model_);
        model_ = nullptr;
        cleanupActiveRpcServersLocked();
        return false;
    }

    if (ctx_ == nullptr) {
        lastError_ = hasAnyRpcFailed()
            ? "Worker RPC disconnected while allocating distributed KV cache"
            : "Failed to allocate KV cache context (reduce context window or add another phone)";
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        llama_model_free(model_);
        model_ = nullptr;
        epRuntime_.reset();
        cleanupActiveRpcServersLocked();
        return false;
    }

    loadedPath_ = config.modelPath;

    struct ggml_threadpool_params tppDecode = ggml_threadpool_params_default(nThreads_);
    tppDecode.poll = 50;
    tppDecode.paused = true;
    if (topo.hasAffinity) {
        std::memcpy(tppDecode.cpumask, topo.decodeCpumask.data(), GGML_MAX_N_THREADS);
        tppDecode.strict_cpu = true;
    }
    tpDecode_ = ggml_threadpool_new(&tppDecode);

    struct ggml_threadpool_params tppPrefill = ggml_threadpool_params_default(nThreadsBatch_);
    tppPrefill.poll = 50;
    tppPrefill.paused = true;
    if (topo.hasAffinity) {
        std::memcpy(tppPrefill.cpumask, topo.prefillCpumask.data(), GGML_MAX_N_THREADS);
        tppPrefill.strict_cpu = true;
    }
    if (ggml_threadpool_params_match(&tppDecode, &tppPrefill)) {
        tpPrefill_ = tpDecode_;
    } else {
        tpPrefill_ = ggml_threadpool_new(&tppPrefill);
    }
    if (tpDecode_ != nullptr || tpPrefill_ != nullptr) {
        llama_attach_threadpool(ctx_, tpDecode_, tpPrefill_);
    }

    char archBuf[64] = {0};
    int32_t archLen = llama_model_meta_val_str(model_, "general.architecture", archBuf, sizeof(archBuf));
    std::string arch = (archLen > 0) ? std::string(archBuf, static_cast<size_t>(archLen)) : "";
    isQwen3Family_ = (arch == "qwen3" || arch == "qwen3moe");

    LLOGI("Loaded llama.cpp model '%s' (arch=%s, isQwen3=%d, nCtx=%d, decodeThreads=%d, prefillThreads=%d, rpcWorkers=%zu)",
          config.modelPath.c_str(), arch.c_str(), isQwen3Family_ ? 1 : 0, nCtx_, nThreads_, nThreadsBatch_,
          activeRpcEndpoints_.size());
    return true;
}

void LlamaRuntimeManager::unloadModel() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_ != nullptr) {
        releaseThreadpoolsLocked();
        llama_free(ctx_);
        ctx_ = nullptr;
    } else {
        releaseThreadpoolsLocked();
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    epRuntime_.reset();
    loadedPath_.clear();
    cachedTokens_.clear();
    cleanupActiveRpcServersLocked();
}

void LlamaRuntimeManager::updateEpPeerTelemetry(
        size_t deviceIndex,
        double rttMs,
        double throughputMbps,
        uint64_t availableRamBytes,
        int thermalLevel,
        bool isHealthy) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!epRuntime_) return;
    EpPeerMetrics m;
    m.rttUs = std::max(50.0, rttMs * 1000.0);
    // Mbps -> bytes / microsecond (1 Mbps = 0.125 bytes/us)
    m.bandwidthBytesPerUs = std::max(1.0, throughputMbps * 0.125);
    m.availableRamBytes = availableRamBytes;
    m.thermalLevel = std::clamp(thermalLevel, 0, 4);
    m.isHealthy = isHealthy;
    epRuntime_->updatePeerMetrics(deviceIndex, m);
}

std::string LlamaRuntimeManager::getEpTelemetryJson() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!epRuntime_) return "{\"mode\":0}";
    return epRuntime_->getTelemetryJson();
}

bool LlamaRuntimeManager::isModelLoaded() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return model_ != nullptr && ctx_ != nullptr;
}

std::string LlamaRuntimeManager::loadedModelPath() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loadedPath_;
}

std::string LlamaRuntimeManager::lastError() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lastError_;
}

void LlamaRuntimeManager::resetConversation() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_ != nullptr) {
        llama_memory_clear(llama_get_memory(ctx_), true);
    }
    cachedTokens_.clear();
}

void LlamaRuntimeManager::shrinkContext(int32_t keepRecentTokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_ == nullptr || cachedTokens_.empty()) return;
    int32_t total = static_cast<int32_t>(cachedTokens_.size());
    if (total <= keepRecentTokens) return;

    const int32_t keepHead = std::min<int32_t>(32, keepRecentTokens / 4);
    const int32_t keepTail = std::max<int32_t>(64, keepRecentTokens - keepHead);
    const int32_t discardStart = keepHead;
    const int32_t discardEnd = total - keepTail;

    llama_memory_t mem = llama_get_memory(ctx_);
    if (discardEnd > discardStart && llama_memory_seq_rm(mem, 0, discardStart, discardEnd)) {
        llama_memory_seq_add(mem, 0, discardEnd, -1, -(discardEnd - discardStart));
        std::vector<int32_t> trimmed;
        trimmed.reserve(static_cast<size_t>(keepHead + keepTail));
        trimmed.insert(trimmed.end(), cachedTokens_.begin(), cachedTokens_.begin() + keepHead);
        trimmed.insert(trimmed.end(), cachedTokens_.end() - keepTail, cachedTokens_.end());
        cachedTokens_.swap(trimmed);
        LLOGI("Trimmed real llama.cpp KV cache from %d to %zu tokens", total, cachedTokens_.size());
    } else {
        llama_memory_clear(mem, false);
        cachedTokens_.clear();
    }
}

void LlamaRuntimeManager::requestAbort() {
    abortRequested_.store(true);
}

void LlamaRuntimeManager::setThermalCooldownMs(int64_t cooldownMs) {
    thermalCooldownMs_.store(std::max<int64_t>(0, cooldownMs));
}

bool LlamaRuntimeManager::hasAnyRpcFailed() const {
    for (const auto& ep : activeRpcEndpoints_) {
        if (ggml_backend_rpc_has_failed(ep.c_str())) {
            return true;
        }
    }
    return false;
}

int64_t LlamaRuntimeManager::startRpcWorkerServer(
    const std::string& bindHost,
    int32_t port,
    const std::string& cacheDir,
    int32_t nThreads,
    uint64_t memLimitBytes,
    int32_t* outBoundPort
) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string compatErr;
    if (!checkCpuCompatibility(compatErr)) {
        lastError_ = compatErr;
        LLOGE("%s", compatErr.c_str());
        return -1;
    }
    ensureBackendInitializedLocked();

    ggml_backend_dev_t cpuDev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpuDev == nullptr) {
        lastError_ = "No ggml CPU device available for worker RPC server";
        return -1;
    }
    std::string endpoint = bindHost + ":" + std::to_string(port);
    int boundPort = 0;
    int64_t handle = ggml_backend_rpc_start_server_ex(
        endpoint.c_str(),
        cacheDir.empty() ? nullptr : cacheDir.c_str(),
        static_cast<size_t>(std::clamp(nThreads, 1, 8)),
        1,
        &cpuDev,
        static_cast<size_t>(memLimitBytes),
        &boundPort
    );
    if (outBoundPort != nullptr) {
        *outBoundPort = boundPort;
    }
    LLOGI("Started worker RPC server handle=%lld endpoint=%s:%d cache=%s memCap=%llu MB",
          static_cast<long long>(handle), bindHost.c_str(), boundPort, cacheDir.c_str(),
          static_cast<unsigned long long>(memLimitBytes / (1024ULL * 1024ULL)));
    return handle;
}

void LlamaRuntimeManager::stopRpcWorkerServer(int64_t serverHandle) {
    if (serverHandle <= 0) return;
    ggml_backend_rpc_stop_server(serverHandle);
    LLOGI("Stopped worker RPC server handle=%lld", static_cast<long long>(serverHandle));
}

void LlamaRuntimeManager::updateRpcWorkerMemLimit(int64_t serverHandle, uint64_t memLimitBytes) {
    if (serverHandle <= 0) return;
    ggml_backend_rpc_update_mem_limit(serverHandle, static_cast<size_t>(memLimitBytes));
}

uint64_t LlamaRuntimeManager::getProcessRssBytes() {
    std::ifstream smaps("/proc/self/smaps_rollup");
    if (smaps.is_open()) {
        std::string line;
        while (std::getline(smaps, line)) {
            if (line.rfind("Pss:", 0) == 0) {
                std::istringstream iss(line.substr(4));
                uint64_t kb = 0;
                if (iss >> kb) {
                    return kb * 1024ULL;
                }
            }
        }
    }
    std::ifstream statm("/proc/self/statm");
    if (statm.is_open()) {
        uint64_t vmPages = 0;
        uint64_t rssPages = 0;
        if (statm >> vmPages >> rssPages) {
            long pageSize = ::sysconf(_SC_PAGE_SIZE);
            if (pageSize > 0) {
                return rssPages * static_cast<uint64_t>(pageSize);
            }
        }
    }
    return 0ULL;
}

LlamaGenerationStats LlamaRuntimeManager::generateChatStream(
    const std::vector<std::pair<std::string, std::string>>& messages,
    float temperature,
    float topP,
    int32_t maxNewTokens,
    const std::function<bool(const std::string&, int32_t, int32_t)>& onTokenPiece
) {
    LlamaGenerationStats stats;
    abortRequested_.store(false);

    std::lock_guard<std::mutex> lock(mutex_);
    struct ThreadpoolPauseGuard {
        ggml_threadpool* decode;
        ggml_threadpool* prefill;
        ~ThreadpoolPauseGuard() {
            if (decode != nullptr) ggml_threadpool_pause(decode);
            if (prefill != nullptr && prefill != decode) ggml_threadpool_pause(prefill);
        }
    } pauseGuard{tpDecode_, tpPrefill_};

    lastError_.clear();
    clearLastNativeLogError();
    abortRequested_.store(false, std::memory_order_relaxed);
    if (model_ == nullptr || ctx_ == nullptr) {
        stats.error = "Real GGUF model is not loaded in llama.cpp";
        lastError_ = stats.error;
        return stats;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model_);
    std::string formattedPrompt = buildChatFormattedPrompt(model_, isQwen3Family_, messages);

    int32_t nTokens = -llama_tokenize(
        vocab,
        formattedPrompt.c_str(),
        static_cast<int32_t>(formattedPrompt.size()),
        nullptr,
        0,
        true,
        true
    );
    if (nTokens <= 0) {
        stats.error = "Prompt tokenization returned empty sequence";
        lastError_ = stats.error;
        return stats;
    }

    std::vector<llama_token> promptTokens(static_cast<size_t>(nTokens));
    if (llama_tokenize(
            vocab,
            formattedPrompt.c_str(),
            static_cast<int32_t>(formattedPrompt.size()),
            promptTokens.data(),
            static_cast<int32_t>(promptTokens.size()),
            true,
            true
        ) < 0) {
        stats.error = "Failed to tokenize formatted chat prompt";
        lastError_ = stats.error;
        return stats;
    }

    const int32_t targetGen = std::clamp(maxNewTokens, 32, 1024);
    const int32_t maxPromptAllowed = std::max(128, nCtx_ - targetGen - 16);
    if (static_cast<int32_t>(promptTokens.size()) > maxPromptAllowed) {
        const int32_t keepHead = std::min<int32_t>(48, maxPromptAllowed / 4);
        const int32_t keepTail = maxPromptAllowed - keepHead;
        std::vector<llama_token> trimmed;
        trimmed.reserve(static_cast<size_t>(maxPromptAllowed));
        trimmed.insert(trimmed.end(), promptTokens.begin(), promptTokens.begin() + keepHead);
        trimmed.insert(trimmed.end(), promptTokens.end() - keepTail, promptTokens.end());
        promptTokens.swap(trimmed);
        llama_memory_clear(llama_get_memory(ctx_), false);
        cachedTokens_.clear();
    }

    size_t commonPrefix = 0;
    const size_t maxPrefix = std::min(cachedTokens_.size(), promptTokens.size() > 0 ? promptTokens.size() - 1 : 0);
    while (commonPrefix < maxPrefix && cachedTokens_[commonPrefix] == promptTokens[commonPrefix]) {
        ++commonPrefix;
    }

    if (commonPrefix < cachedTokens_.size()) {
        bool rmOk = llama_memory_seq_rm(
            llama_get_memory(ctx_),
            0,
            static_cast<llama_pos>(commonPrefix),
            -1
        );
        if (!rmOk) {
            llama_memory_clear(llama_get_memory(ctx_), false);
            commonPrefix = 0;
        }
        cachedTokens_.resize(commonPrefix);
    }

    stats.promptTokens = static_cast<int32_t>(promptTokens.size());
    stats.kvCacheHitTokens = static_cast<int32_t>(commonPrefix);

    llama_batch_ext* batch = llama_batch_ext_init(ctx_);
    auto tStart = std::chrono::steady_clock::now();

    const int32_t prefillBatchCap = 512;
    size_t cursor = commonPrefix;
    while (cursor < promptTokens.size()) {
        if (abortRequested_.load()) {
            llama_batch_ext_free(batch);
            stats.error = "Generation stopped";
            lastError_ = stats.error;
            return stats;
        }
        size_t end = std::min(promptTokens.size(), cursor + static_cast<size_t>(prefillBatchCap));
        int32_t chunkCount = static_cast<int32_t>(end - cursor);
        bool isLastChunk = (end == promptTokens.size());

        fillBatchRange(
            batch,
            promptTokens.data() + cursor,
            chunkCount,
            static_cast<llama_pos>(cursor),
            isLastChunk
        );

        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0 || hasAnyRpcFailed()) {
            llama_batch_ext_free(batch);
            llama_memory_clear(llama_get_memory(ctx_), false);
            cachedTokens_.clear();
            stats.error = hasAnyRpcFailed()
                ? "RPC_WORKER_FAILED: Worker disconnected during distributed prefill"
                : ("llama_process prefill failed with code " + std::to_string(rc));
            lastError_ = stats.error;
            return stats;
        }

        cachedTokens_.insert(
            cachedTokens_.end(),
            promptTokens.begin() + static_cast<ptrdiff_t>(cursor),
            promptTokens.begin() + static_cast<ptrdiff_t>(end)
        );
        cursor = end;
    }

    auto tAfterPrefill = std::chrono::steady_clock::now();
    stats.ttftMs = std::chrono::duration<double, std::milli>(tAfterPrefill - tStart).count();

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    // Filter 152K-262K vocab down to top 64 candidates before running penalty hash lookups
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(64));
    llama_sampler_chain_add(
        sampler,
        llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.08f, 0.0f, 0.0f)
    );
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(std::clamp(topP, 0.1f, 1.0f), 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(std::clamp(temperature, 0.05f, 1.8f)));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string pendingUtf8;
    int32_t generated = 0;
    bool rpcFailedMidDecode = false;

    for (int32_t step = 0; step < targetGen; ++step) {
        if (abortRequested_.load()) break;
        if (static_cast<int32_t>(cachedTokens_.size()) >= nCtx_ - 4) break;

        int64_t cooldownMs = thermalCooldownMs_.load(std::memory_order_relaxed);
        if (step > 0 && cooldownMs > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(cooldownMs));
            if (abortRequested_.load()) break;
        }

        llama_token nextId = llama_sampler_sample(sampler, ctx_, -1);
        llama_sampler_accept(sampler, nextId);

        if (llama_vocab_is_eog(vocab, nextId)) {
            break;
        }

        char pieceBuf[256];
        int32_t pieceLen = llama_token_to_piece(vocab, nextId, pieceBuf, sizeof(pieceBuf), 0, false);
        if (pieceLen > 0) {
            std::string rawPiece(pieceBuf, static_cast<size_t>(pieceLen));
            if (rawPiece == "<|im_end|>" || rawPiece == "<|endoftext|>" ||
                rawPiece == "<end_of_turn>" || rawPiece == "<turn|>" ||
                rawPiece == "<|eot_id|>") {
                break;
            }
            pendingUtf8.append(rawPiece);
        }

        generated++;
        llama_pos pos = static_cast<llama_pos>(cachedTokens_.size());
        cachedTokens_.push_back(nextId);

        size_t safeLen = validUtf8PrefixLen(pendingUtf8);
        if (safeLen > 0) {
            std::string emit = pendingUtf8.substr(0, safeLen);
            pendingUtf8.erase(0, safeLen);
            bool keepGoing = onTokenPiece(
                emit,
                generated,
                static_cast<int32_t>(cachedTokens_.size())
            );
            if (!keepGoing) break;
        }

        fillBatchRange(batch, &nextId, 1, pos, true);
        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0 || hasAnyRpcFailed()) {
            rpcFailedMidDecode = hasAnyRpcFailed();
            LLOGE("llama_process decode returned %d at pos=%d (rpcFailed=%d)", rc, pos, rpcFailedMidDecode ? 1 : 0);
            break;
        }
    }

    if (!pendingUtf8.empty()) {
        onTokenPiece(pendingUtf8, generated, static_cast<int32_t>(cachedTokens_.size()));
    }

    llama_sampler_free(sampler);
    llama_batch_ext_free(batch);

    if (rpcFailedMidDecode) {
        stats.success = false;
        stats.error = "RPC_WORKER_FAILED: Worker disconnected during token generation";
        lastError_ = stats.error;
    } else {
        stats.success = true;
    }
    stats.generatedTokens = generated;
    stats.totalKvUsed = static_cast<int32_t>(cachedTokens_.size());
    return stats;
}

}  // namespace edgemesh
