#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace edgemesh {

struct BenchmarkResult {
    double gflops = 0.0;
    double elapsedMs = 0.0;
    bool neonAccelerated = false;
};

struct ShardTelemetry {
    int32_t startLayer = 0;
    int32_t endLayer = -1;
    int32_t kvCachedTokens = 0;
    int32_t kvMaxTokens = 4096;
    uint64_t mmapBytes = 0;
    uint64_t kvCacheBytes = 0;
    double lastForwardMs = 0.0;
};

class PipelineEngineManager {
public:
    static PipelineEngineManager& instance();

    BenchmarkResult runMatmulBenchmark(int32_t durationMs);

    // Maps an assigned GGUF shard into native memory via POSIX mmap() and initializes
    // local Q8_0 KV-cache tensors strictly for [startLayer..endLayer].
    int64_t loadShardMmap(
        const std::string& shardPath,
        int32_t startLayer,
        int32_t endLayer,
        int32_t hiddenDim,
        int32_t maxContextTokens
    );

    // Runs forward pass through [startLayer..endLayer] on FP16 or INT8 activation buffer.
    // useInt8=false: input/output are FP16 (2 bytes/elem, 8 KB for d_model=4096)
    // useInt8=true:  input/output are INT8 symmetric quantized (4 B scale + 1 B/elem)
    std::vector<uint8_t> forwardLayers(
        int64_t handle,
        const uint8_t* inputBytes,
        size_t inputLen,
        int32_t seqPos,
        int32_t chunkLen,
        bool useInt8,
        double* outElapsedMs
    );

    void resetKvCache(int64_t handle);
    void shrinkKvCache(int64_t handle, int32_t newMaxTokens);
    ShardTelemetry getTelemetry(int64_t handle);
    void unloadShard(int64_t handle);

private:
    struct ShardSession {
        int64_t handle = 0;
        int fd = -1;
        uint8_t* mappedPtr = nullptr;
        size_t mappedSize = 0;
        int32_t startLayer = 0;
        int32_t endLayer = -1;
        int32_t hiddenDim = 4096;
        int32_t maxContextTokens = 4096;
        int32_t kvDim = 256;  // Projected compact KV head dimension per layer for Q8_0 cache
        int32_t kvUsedTokens = 0;
        double lastForwardMs = 0.0;

        // Quantized Q8_0 KV cache strictly for this node's assigned layers:
        // [layerOffset][tokenPos * kvDim]
        std::vector<std::vector<int8_t>> kCacheQ8;
        std::vector<std::vector<int8_t>> vCacheQ8;
        std::vector<std::vector<float>> kScales;
        std::vector<std::vector<float>> vScales;
    };

    std::mutex mutex_;
    int64_t nextHandle_ = 1;
    std::unordered_map<int64_t, ShardSession> sessions_;
};

}  // namespace edgemesh
