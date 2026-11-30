#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

struct llama_model;
struct llama_context;

namespace edgemesh {

struct LlamaGenerationStats {
    bool success = false;
    std::string error;
    int32_t promptTokens = 0;
    int32_t kvCacheHitTokens = 0;
    int32_t generatedTokens = 0;
    int32_t totalKvUsed = 0;
    double ttftMs = 0.0;
};

class LlamaRuntimeManager {
public:
    static LlamaRuntimeManager& instance();

    bool loadModel(const std::string& modelPath, int32_t nCtx, int32_t nThreads);
    void unloadModel();
    bool isModelLoaded() const;
    std::string loadedModelPath() const;

    void resetConversation();
    void shrinkContext(int32_t keepRecentTokens);
    void requestAbort();

    // Callback receives (utf8Piece, generatedTokenCount, currentKvUsedTokens) and returns false to stop early.
    LlamaGenerationStats generateChatStream(
        const std::vector<std::pair<std::string, std::string>>& messages,
        float temperature,
        float topP,
        int32_t maxNewTokens,
        const std::function<bool(const std::string&, int32_t, int32_t)>& onTokenPiece
    );

private:
    LlamaRuntimeManager() = default;

    mutable std::mutex mutex_;
    bool backendInitialized_ = false;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    std::string loadedPath_;
    int32_t nCtx_ = 2048;
    int32_t nThreads_ = 4;
    bool isQwen3Family_ = false;
    std::vector<int32_t> cachedTokens_;
    std::atomic<bool> abortRequested_{false};
};

}  // namespace edgemesh
