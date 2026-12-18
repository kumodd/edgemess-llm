#include "llama_engine.h"

#include <android/log.h>
#include <algorithm>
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
            const bool isLastUser = (i + 1 == messages.size() && role == "user");
            if (role == "user") {
                out += "<|im_start|>user\n" + content;
                if (isLastUser) out += " /no_think";
                out += "<|im_end|>\n";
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

void LlamaRuntimeManager::ensureBackendInitializedLocked() {
    if (!backendInitialized_) {
        std::signal(SIGPIPE, SIG_IGN);
        llama_log_set([](enum ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_WARN && text) {
                __android_log_print(ANDROID_LOG_WARN, LLAMA_TAG, "%s", text);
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

bool LlamaRuntimeManager::loadModel(const std::string& modelPath, int32_t nCtx, int32_t nThreads) {
    LlamaLoadConfig cfg;
    cfg.modelPath = modelPath;
    cfg.nCtx = nCtx;
    cfg.nThreads = nThreads;
    return loadModelDistributed(cfg);
}

bool LlamaRuntimeManager::loadModelDistributed(const LlamaLoadConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    lastError_.clear();

    if (!checkCpuCompatibility(lastError_)) {
        LLOGE("%s", lastError_.c_str());
        return false;
    }

    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    loadedPath_.clear();
    cachedTokens_.clear();
    cleanupActiveRpcServersLocked();

    ensureBackendInitializedLocked();

    llama_model_params mparams = llama_model_default_params();
    // Avoid duplicating Q4_K/Q4_0 tensors into non-evictable anonymous heap when RAM is tight
    mparams.use_extra_bufts = !config.lowRamMode;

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
        cpuHeadOverrides[0].pattern = "^output(\\.|_norm\\.)";
        cpuHeadOverrides[0].buft = ggml_backend_cpu_buffer_type();
        mparams.tensor_buft_overrides = cpuHeadOverrides;

        // Stream remote tensors through a single staging buffer instead of mapping the entire file on Primary
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;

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
        LLOGI("Loading local single-node model '%s' (lowRam=%d, q8Kv=%d)",
              config.modelPath.c_str(), config.lowRamMode ? 1 : 0, config.useQ8KvCache ? 1 : 0);
    }

    const size_t availPrimaryRam = readAvailableSystemRamBytes();
    if (availPrimaryRam > 0 && availPrimaryRam < 600ULL * 1024ULL * 1024ULL) {
        lastError_ = "Insufficient free RAM on Primary device (< 600 MB available)";
        LLOGE("%s (%zu bytes)", lastError_.c_str(), availPrimaryRam);
        cleanupActiveRpcServersLocked();
        return false;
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
        if (hasAnyRpcFailed()) {
            lastError_ = "Worker RPC connection dropped while streaming model weights";
        } else {
            lastError_ = "Insufficient cluster RAM — model weights exceeded safe memory budget on one or more devices";
        }
        LLOGE("%s: %s", lastError_.c_str(), config.modelPath.c_str());
        cleanupActiveRpcServersLocked();
        return false;
    }

    nCtx_ = std::clamp(config.nCtx, 256, 16384);
    nThreads_ = std::clamp(config.nThreads, 2, 8);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx_);
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = nThreads_;
    cparams.n_threads_batch = nThreads_;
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
        cleanupActiveRpcServersLocked();
        return false;
    }

    loadedPath_ = config.modelPath;

    char archBuf[64] = {0};
    int32_t archLen = llama_model_meta_val_str(model_, "general.architecture", archBuf, sizeof(archBuf));
    std::string arch = (archLen > 0) ? std::string(archBuf, static_cast<size_t>(archLen)) : "";
    isQwen3Family_ = (arch == "qwen3" || arch == "qwen3moe");

    LLOGI("Loaded llama.cpp model '%s' (arch=%s, isQwen3=%d, nCtx=%d, threads=%d, rpcWorkers=%zu)",
          config.modelPath.c_str(), arch.c_str(), isQwen3Family_ ? 1 : 0, nCtx_, nThreads_,
          activeRpcEndpoints_.size());
    return true;
}

void LlamaRuntimeManager::unloadModel() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    loadedPath_.clear();
    cachedTokens_.clear();
    cleanupActiveRpcServersLocked();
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
    lastError_.clear();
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

    const int32_t prefillBatchCap = 256;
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
        if (cooldownMs > 0) {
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
