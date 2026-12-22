#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edgemesh {

struct GgufTensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggmlType = 0;
    uint64_t relativeOffset = 0;
    uint64_t byteSize = 0;
    int32_t layerIndex = -1;  // -1 = shared/embedding/head, >=0 = transformer block blk.<idx>
};

struct GgufLayerRange {
    int32_t layerIndex = 0;
    uint64_t startOffset = 0;  // Absolute byte offset in the GGUF file
    uint64_t endOffset = 0;    // Exclusive byte offset in the GGUF file
    uint64_t byteSize = 0;
    int32_t tensorCount = 0;
    uint64_t expertByteSize = 0;
    uint64_t nonExpertByteSize = 0;
};

struct GgufModelInfo {
    bool valid = false;
    std::string error;
    uint32_t version = 0;
    uint64_t fileSizeBytes = 0;
    uint64_t tensorDataOffset = 0;
    uint64_t alignment = 32;
    std::string modelName;
    std::string architecture;
    std::string quantizationLabel;
    int32_t layerCount = 0;
    int32_t embeddingLength = 0;
    int32_t contextLength = 4096;
    int32_t headCount = 32;
    int32_t headCountKv = 8;
    int32_t headDim = 128;
    int32_t slidingWindowSize = 0;
    int32_t vocabSize = 32000;
    uint64_t parameterEstimate = 0;
    uint64_t embeddingAndHeadBytes = 0;
    // MoE metadata for Expert Parallelism (EP) placement planning
    int32_t expertCount = 0;
    int32_t expertUsedCount = 0;
    int32_t expertFeedForwardLength = 0;
    int32_t expertSharedFeedForwardLength = 0;
    bool hasSharedExpert = false;
    uint64_t totalExpertBytes = 0;
    std::vector<GgufTensorEntry> tensors;
    std::vector<GgufLayerRange> layerRanges;
};

GgufModelInfo parseGgufFile(const std::string& path);

// Creates a structurally valid GGUF v3 file with real tensor headers & Q4_K_M/Q8_0 weights
// so users can verify end-to-end slicing, SHA-256 streaming, mmap, and pipeline inference offline.
bool createDemoQuantizedGguf(
    const std::string& outputPath,
    const std::string& modelName,
    int32_t layerCount,
    int32_t embeddingLength,
    int32_t contextLength
);

std::string ggufModelInfoToJson(const GgufModelInfo& info);

}  // namespace edgemesh
