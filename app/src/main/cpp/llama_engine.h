#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

struct llama_model;
struct llama_context;
struct ggml_threadpool;

namespace edgemesh {
class EpRuntime;

struct LlamaGenerationStats {
    bool success = false;
    std::string error;
    int32_t promptTokens = 0;
    int32_t kvCacheHitTokens = 0;
    int32_t generatedTokens = 0;
    int32_t totalKvUsed = 0;
    double ttftMs = 0.0;
};

struct LlamaLoadConfig {
    std::string modelPath;
    int32_t nCtx = 2048;
    int32_t nThreads = 4;
    std::vector<std::string> rpcEndpoints;
    int32_t remoteLayerCount = 0;
    std::vector<float> tensorSplit;
    bool useQ8KvCache = true;
    bool lowRamMode = false;
    // Optional Expert Parallelism (EP) configuration (0 = DISABLED / pure PP)
    int32_t epMode = 0;
    std::string epManifestJson;
    std::function<bool(float)> onLoadProgress;
};

class LlamaRuntimeManager {
public:
    static LlamaRuntimeManager& instance();

    bool loadModel(const std::string& modelPath, int32_t nCtx, int32_t nThreads);
    bool loadModelDistributed(const LlamaLoadConfig& config);
    void unloadModel();
    bool isModelLoaded() const;
    std::string loadedModelPath() const;
    std::string lastError() const;

    void resetConversation();
    void shrinkContext(int32_t keepRecentTokens);
    void requestAbort();
    void setThermalCooldownMs(int64_t cooldownMs);
    bool hasAnyRpcFailed() const;

    // Expert Parallelism (EP) runtime telemetry & live scheduling hooks
    void updateEpPeerTelemetry(
        size_t deviceIndex,
        double rttMs,
        double throughputMbps,
        uint64_t availableRamBytes,
        int thermalLevel,
        bool isHealthy
    );
    std::string getEpTelemetryJson() const;

    // Worker-side ggml-rpc server lifecycle (bound to 127.0.0.1 and wrapped in mTLS 1.3 tunnel)
    int64_t startRpcWorkerServer(
        const std::string& bindHost,
        int32_t port,
        const std::string& cacheDir,
        int32_t nThreads,
        uint64_t memLimitBytes,
        int32_t* outBoundPort
    );
    void stopRpcWorkerServer(int64_t serverHandle);
    void updateRpcWorkerMemLimit(int64_t serverHandle, uint64_t memLimitBytes);

    static uint64_t getProcessRssBytes();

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

    void ensureBackendInitializedLocked();
    void cleanupActiveRpcServersLocked();
    void releaseThreadpoolsLocked();
    void recordNativeLogError(const char* text);
    std::string getLastNativeLogError() const;
    void clearLastNativeLogError();

    mutable std::mutex mutex_;
    mutable std::mutex logErrorMutex_;
    bool backendInitialized_ = false;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    std::unique_ptr<EpRuntime> epRuntime_;
    ggml_threadpool* tpDecode_ = nullptr;
    ggml_threadpool* tpPrefill_ = nullptr;
    std::string loadedPath_;
    std::string lastError_;
    std::string lastLlamaLogError_;
    std::vector<std::string> activeRpcEndpoints_;
    int32_t nCtx_ = 2048;
    int32_t nThreads_ = 4;
    int32_t nThreadsBatch_ = 4;
    bool isQwen3Family_ = false;
    std::vector<int32_t> cachedTokens_;
    std::atomic<bool> abortRequested_{false};
    std::atomic<int64_t> thermalCooldownMs_{0};
};

}  // namespace edgemesh
