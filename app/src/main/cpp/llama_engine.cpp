#include "llama_engine.h"

#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <cstring>

#include "llama.h"

#define LLAMA_TAG "EdgeMeshLlama"
#define LLOGI(...) __android_log_print(ANDROID_LOG_INFO, LLAMA_TAG, __VA_ARGS__)
#define LLOGE(...) __android_log_print(ANDROID_LOG_ERROR, LLAMA_TAG, __VA_ARGS__)

namespace edgemesh {
namespace {

// Ensures JNI NewStringUTF never receives a trailing incomplete multi-byte UTF-8 sequence.
size_t validUtf8PrefixLen(const std::string& s) {
    if (s.empty()) return 0;
    size_t n = s.size();
    // Check up to the last 3 bytes for an incomplete UTF-8 lead byte
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80u) == 0x00u) {
            // Single-byte ASCII at end -> valid if back == 1
            return (back == 1) ? n : n;
        }
        if ((c & 0xC0u) == 0xC0u) {
            // Found UTF-8 start byte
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
        // Explicit Qwen3 ChatML with /no_think + empty <think> block so code & math answers stream immediately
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
    ownedStrings.reserve(messages.size() * 2 + 2);

    ownedStrings.emplace_back("system");
    ownedStrings.emplace_back(
        "You are a helpful, accurate AI assistant skilled in programming, mathematics, and clear explanations. "
        "Provide direct answers and clean, working code."
    );
    chatMsgs.push_back({ownedStrings[0].c_str(), ownedStrings[1].c_str()});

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

    // Universal ChatML fallback if GGUF lacks chat_template metadata
    std::string fallback = "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n";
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

bool LlamaRuntimeManager::loadModel(const std::string& modelPath, int32_t nCtx, int32_t nThreads) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (model_ != nullptr && ctx_ != nullptr && loadedPath_ == modelPath) {
        LLOGI("Reusing already-loaded llama.cpp model: %s", modelPath.c_str());
        return true;
    }

    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    cachedTokens_.clear();

    if (!backendInitialized_) {
        llama_log_set([](enum ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_WARN && text) {
                __android_log_print(ANDROID_LOG_WARN, LLAMA_TAG, "%s", text);
            }
        }, nullptr);
        llama_backend_init();
        backendInitialized_ = true;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    model_ = llama_model_load_from_file(modelPath.c_str(), mparams);
    if (model_ == nullptr) {
        LLOGE("Failed to load GGUF model via llama.cpp: %s", modelPath.c_str());
        return false;
    }

    nCtx_ = std::clamp(nCtx, 512, 8192);
    nThreads_ = std::clamp(nThreads, 2, 8);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx_);
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = nThreads_;
    cparams.n_threads_batch = nThreads_;

    ctx_ = llama_init_from_model(model_, cparams);
    if (ctx_ == nullptr) {
        LLOGE("Failed to initialize llama_context for: %s", modelPath.c_str());
        llama_model_free(model_);
        model_ = nullptr;
        return false;
    }

    loadedPath_ = modelPath;

    // Detect Qwen3 family by architecture metadata or template inspection
    char archBuf[64] = {0};
    int32_t archLen = llama_model_meta_val_str(model_, "general.architecture", archBuf, sizeof(archBuf));
    std::string arch = (archLen > 0) ? std::string(archBuf, static_cast<size_t>(archLen)) : "";
    const char* tmpl = llama_model_chat_template(model_, nullptr);
    std::string tmplStr = tmpl ? tmpl : "";
    isQwen3Family_ = (arch.find("qwen3") != std::string::npos) ||
                     (modelPath.find("qwen3") != std::string::npos) ||
                     (tmplStr.find("<think>") != std::string::npos);

    LLOGI("Loaded real llama.cpp model '%s' (arch=%s, isQwen3=%d, nCtx=%d, threads=%d)",
          modelPath.c_str(), arch.c_str(), isQwen3Family_ ? 1 : 0, nCtx_, nThreads_);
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
}

bool LlamaRuntimeManager::isModelLoaded() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return model_ != nullptr && ctx_ != nullptr;
}

std::string LlamaRuntimeManager::loadedModelPath() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loadedPath_;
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
    if (static_cast<int32_t>(cachedTokens_.size()) <= keepRecentTokens) return;
    llama_memory_clear(llama_get_memory(ctx_), false);
    cachedTokens_.clear();
}

void LlamaRuntimeManager::requestAbort() {
    abortRequested_.store(true);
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
    if (model_ == nullptr || ctx_ == nullptr) {
        stats.error = "Real GGUF model is not loaded in llama.cpp";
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
        return stats;
    }

    // Ensure prompt fits safely inside context window with room for generation
    const int32_t targetGen = std::clamp(maxNewTokens, 32, 1024);
    const int32_t maxPromptAllowed = std::max(128, nCtx_ - targetGen - 16);
    if (static_cast<int32_t>(promptTokens.size()) > maxPromptAllowed) {
        // Keep beginning (system prompt) + most recent tail
        const int32_t keepHead = 48;
        const int32_t keepTail = maxPromptAllowed - keepHead;
        std::vector<llama_token> trimmed;
        trimmed.reserve(static_cast<size_t>(maxPromptAllowed));
        trimmed.insert(trimmed.end(), promptTokens.begin(), promptTokens.begin() + keepHead);
        trimmed.insert(trimmed.end(), promptTokens.end() - keepTail, promptTokens.end());
        promptTokens.swap(trimmed);
        llama_memory_clear(llama_get_memory(ctx_), false);
        cachedTokens_.clear();
    }

    // Compute exact multi-turn KV-cache prefix reuse (FR-10)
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

    // Prefill only delta tokens [commonPrefix .. promptTokens.size()) in chunks of 256
    const int32_t prefillBatchCap = 256;
    size_t cursor = commonPrefix;
    while (cursor < promptTokens.size()) {
        if (abortRequested_.load()) {
            llama_batch_ext_free(batch);
            stats.error = "Generation stopped";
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
        if (rc != 0) {
            llama_batch_ext_free(batch);
            llama_memory_clear(llama_get_memory(ctx_), false);
            cachedTokens_.clear();
            stats.error = "llama_process prefill failed with code " + std::to_string(rc);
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

    // Configure sampler chain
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

    for (int32_t step = 0; step < targetGen; ++step) {
        if (abortRequested_.load()) break;
        if (static_cast<int32_t>(cachedTokens_.size()) >= nCtx_ - 4) break;

        llama_token nextId = llama_sampler_sample(sampler, ctx_, -1);
        llama_sampler_accept(sampler, nextId);

        if (llama_vocab_is_eog(vocab, nextId)) {
            break;
        }

        char pieceBuf[256];
        int32_t pieceLen = llama_token_to_piece(vocab, nextId, pieceBuf, sizeof(pieceBuf), 0, false);
        if (pieceLen > 0) {
            std::string rawPiece(pieceBuf, static_cast<size_t>(pieceLen));
            // Stop cleanly if model emits literal ChatML end tags
            if (rawPiece == "<|im_end|>" || rawPiece == "<|endoftext|>" || rawPiece == "<end_of_turn>") {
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

        // Decode next token into KV cache for subsequent steps
        fillBatchRange(batch, &nextId, 1, pos, true);
        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            LLOGE("llama_process decode returned %d at pos=%d", rc, pos);
            break;
        }
    }

    if (!pendingUtf8.empty()) {
        onTokenPiece(pendingUtf8, generated, static_cast<int32_t>(cachedTokens_.size()));
    }

    llama_sampler_free(sampler);
    llama_batch_ext_free(batch);

    stats.success = true;
    stats.generatedTokens = generated;
    stats.totalKvUsed = static_cast<int32_t>(cachedTokens_.size());
    return stats;
}

}  // namespace edgemesh
