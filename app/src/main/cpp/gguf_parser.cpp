#include "gguf_parser.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <sys/stat.h>

namespace edgemesh {
namespace {

constexpr uint32_t GGUF_MAGIC_U32 = 0x46554747u;  // "GGUF" little-endian

int32_t extractLayerIndex(const std::string& tensorName) {
    const std::string prefix = "blk.";
    if (tensorName.rfind(prefix, 0) != 0) return -1;
    size_t dotPos = tensorName.find('.', prefix.size());
    if (dotPos == std::string::npos) return -1;
    try {
        return std::stoi(tensorName.substr(prefix.size(), dotPos - prefix.size()));
    } catch (...) {
        return -1;
    }
}

std::string escapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (static_cast<unsigned char>(c) >= 0x20) {
            out.push_back(c);
        }
    }
    return out;
}

std::string readMetaString(const struct gguf_context* ctx, const std::string& key) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) return "";
    const char* v = gguf_get_val_str(ctx, id);
    return v ? std::string(v) : "";
}

int32_t readMetaInt32(const struct gguf_context* ctx, const std::string& key, int32_t fallback) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return static_cast<int32_t>(gguf_get_val_u32(ctx, id));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, id);
        case GGUF_TYPE_UINT64: return static_cast<int32_t>(gguf_get_val_u64(ctx, id));
        case GGUF_TYPE_INT64:  return static_cast<int32_t>(gguf_get_val_i64(ctx, id));
        case GGUF_TYPE_UINT16: return static_cast<int32_t>(gguf_get_val_u16(ctx, id));
        case GGUF_TYPE_INT16:  return static_cast<int32_t>(gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_UINT8:  return static_cast<int32_t>(gguf_get_val_u8(ctx, id));
        case GGUF_TYPE_INT8:   return static_cast<int32_t>(gguf_get_val_i8(ctx, id));
        case GGUF_TYPE_ARRAY: {
            // Handle per-layer arrays (e.g., Gemma 4 head_count_kv per layer) safely
            size_t n = gguf_get_arr_n(ctx, id);
            if (n == 0) return fallback;
            enum gguf_type arrType = gguf_get_arr_type(ctx, id);
            const void* data = gguf_get_arr_data(ctx, id);
            if (!data) return fallback;
            int64_t sum = 0;
            if (arrType == GGUF_TYPE_UINT32) {
                const auto* arr = static_cast<const uint32_t*>(data);
                for (size_t i = 0; i < n; ++i) sum += arr[i];
                return static_cast<int32_t>(std::max<int64_t>(1, (sum + static_cast<int64_t>(n) - 1) / static_cast<int64_t>(n)));
            }
            if (arrType == GGUF_TYPE_INT32) {
                const auto* arr = static_cast<const int32_t*>(data);
                for (size_t i = 0; i < n; ++i) sum += arr[i];
                return static_cast<int32_t>(std::max<int64_t>(1, (sum + static_cast<int64_t>(n) - 1) / static_cast<int64_t>(n)));
            }
            return fallback;
        }
        default:
            return fallback;
    }
}

template <typename T>
void writePod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void writeGgufString(std::ofstream& out, const std::string& s) {
    uint64_t len = static_cast<uint64_t>(s.size());
    writePod(out, len);
    out.write(s.data(), static_cast<std::streamsize>(len));
}

void writeKvString(std::ofstream& out, const std::string& k, const std::string& v) {
    writeGgufString(out, k);
    uint32_t type = GGUF_TYPE_STRING;
    writePod(out, type);
    writeGgufString(out, v);
}

void writeKvU32(std::ofstream& out, const std::string& k, uint32_t v) {
    writeGgufString(out, k);
    uint32_t type = GGUF_TYPE_UINT32;
    writePod(out, type);
    writePod(out, v);
}

uint64_t alignUp(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

uint64_t estimateGgmlTensorBytes(uint32_t ggmlType, uint64_t elementCount) {
    switch (ggmlType) {
        case 0: return elementCount * 4;
        case 1: return elementCount * 2;
        case 8: return ((elementCount + 31) / 32) * 34;
        case 12: return ((elementCount + 255) / 256) * 144;
        default: return ((elementCount + 31) / 32) * 18;
    }
}

}  // namespace

GgufModelInfo parseGgufFile(const std::string& path) {
    GgufModelInfo info;

    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || st.st_size <= 0) {
        info.error = "Unable to open GGUF file: " + path;
        return info;
    }
    info.fileSizeBytes = static_cast<uint64_t>(st.st_size);

    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    struct gguf_context* ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        info.error = "Invalid or corrupt GGUF file: " + path;
        return info;
    }

    info.version = gguf_get_version(ctx);
    info.alignment = gguf_get_alignment(ctx);
    info.tensorDataOffset = gguf_get_data_offset(ctx);

    info.modelName = readMetaString(ctx, "general.name");
    info.architecture = readMetaString(ctx, "general.architecture");
    if (info.architecture.empty()) {
        info.architecture = "llama";
    }

    // Read architecture-scoped keys strictly so vision/audio sub-blocks never clobber LLM params
    const std::string& arch = info.architecture;
    info.layerCount = readMetaInt32(ctx, arch + ".block_count", 0);
    info.embeddingLength = readMetaInt32(ctx, arch + ".embedding_length", 0);
    info.contextLength = readMetaInt32(ctx, arch + ".context_length", 4096);
    info.headCount = readMetaInt32(ctx, arch + ".attention.head_count", 32);
    info.headCountKv = readMetaInt32(ctx, arch + ".attention.head_count_kv", info.headCount);
    info.slidingWindowSize = readMetaInt32(ctx, arch + ".attention.sliding_window", 0);
    int32_t explicitKeyLen = readMetaInt32(ctx, arch + ".attention.key_length", 0);
    if (explicitKeyLen > 0) {
        info.headDim = explicitKeyLen;
    } else if (info.embeddingLength > 0 && info.headCount > 0) {
        info.headDim = std::max(32, info.embeddingLength / info.headCount);
    }

    // Parse MoE architecture metadata for Expert Parallelism (EP) placement planning
    info.expertCount = readMetaInt32(ctx, arch + ".expert_count", 0);
    info.expertUsedCount = readMetaInt32(ctx, arch + ".expert_used_count", 0);
    info.expertFeedForwardLength = readMetaInt32(ctx, arch + ".expert_feed_forward_length", 0);
    info.expertSharedFeedForwardLength = readMetaInt32(ctx, arch + ".expert_shared_feed_forward_length", 0);

    info.quantizationLabel = readMetaString(ctx, "edgemesh.quant_label");
    int32_t fileType = readMetaInt32(ctx, "general.file_type", -1);
    if (info.quantizationLabel.empty() && fileType >= 0) {
        const char* ftName = llama_ftype_name(static_cast<enum llama_ftype>(fileType));
        if (ftName != nullptr && std::string(ftName) != "unknown") {
            info.quantizationLabel = ftName;
        }
    }

    int32_t paramBillionsX10 = readMetaInt32(ctx, "edgemesh.param_billions_x10", 0);
    if (paramBillionsX10 > 0) {
        info.parameterEstimate = static_cast<uint64_t>(paramBillionsX10) * 100000000ull;
    }

    int64_t tokKey = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokKey >= 0 && gguf_get_kv_type(ctx, tokKey) == GGUF_TYPE_ARRAY) {
        info.vocabSize = static_cast<int32_t>(gguf_get_arr_n(ctx, tokKey));
    }

    const int64_t nTensors = gguf_get_n_tensors(ctx);
    info.tensors.reserve(static_cast<size_t>(std::min<int64_t>(nTensors, 32768)));

    uint64_t totalElements = 0;
    uint64_t embedAndHeadBytes = 0;
    enum ggml_type dominantType = GGML_TYPE_Q4_K;
    uint64_t maxTypeBytes = 0;

    std::map<int32_t, GgufLayerRange> byLayer;
    int32_t maxLayerSeen = -1;

    for (int64_t i = 0; i < nTensors; ++i) {
        GgufTensorEntry entry;
        const char* tName = gguf_get_tensor_name(ctx, i);
        entry.name = tName ? tName : "";
        const int64_t* ne = gguf_get_tensor_ne(ctx, i);
        uint64_t elems = 1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (ne[d] > 1 || d == 0) {
                entry.dims.push_back(static_cast<uint64_t>(std::max<int64_t>(1, ne[d])));
            }
            elems *= static_cast<uint64_t>(std::max<int64_t>(1, ne[d]));
        }
        enum ggml_type tType = gguf_get_tensor_type(ctx, i);
        entry.ggmlType = static_cast<uint32_t>(tType);
        entry.relativeOffset = static_cast<uint64_t>(gguf_get_tensor_offset(ctx, i));
        entry.byteSize = static_cast<uint64_t>(gguf_get_tensor_size(ctx, i));
        entry.layerIndex = extractLayerIndex(entry.name);

        totalElements += elems;

        if (entry.layerIndex >= 0) {
            maxLayerSeen = std::max(maxLayerSeen, entry.layerIndex);
            if (entry.byteSize > maxTypeBytes) {
                maxTypeBytes = entry.byteSize;
                dominantType = tType;
            }
            uint64_t absStart = info.tensorDataOffset + entry.relativeOffset;
            uint64_t absEnd = std::min(info.fileSizeBytes, absStart + entry.byteSize);
            const bool isExpertTensor =
                entry.name.find(".ffn_gate_up_exps.") != std::string::npos ||
                entry.name.find(".ffn_gate_exps.") != std::string::npos ||
                entry.name.find(".ffn_up_exps.") != std::string::npos ||
                entry.name.find(".ffn_down_exps.") != std::string::npos;
            if (entry.name.find("shexp") != std::string::npos) {
                info.hasSharedExpert = true;
            }
            if (isExpertTensor) {
                info.totalExpertBytes += entry.byteSize;
            }
            auto it = byLayer.find(entry.layerIndex);
            if (it == byLayer.end()) {
                GgufLayerRange lr;
                lr.layerIndex = entry.layerIndex;
                lr.startOffset = absStart;
                lr.endOffset = absEnd;
                lr.byteSize = entry.byteSize; // Sum exact tensor byte sizes, never max-min span!
                lr.tensorCount = 1;
                lr.expertByteSize = isExpertTensor ? entry.byteSize : 0;
                lr.nonExpertByteSize = isExpertTensor ? 0 : entry.byteSize;
                byLayer[entry.layerIndex] = lr;
            } else {
                it->second.startOffset = std::min(it->second.startOffset, absStart);
                it->second.endOffset = std::max(it->second.endOffset, absEnd);
                it->second.byteSize += entry.byteSize;
                it->second.tensorCount += 1;
                if (isExpertTensor) {
                    it->second.expertByteSize += entry.byteSize;
                } else {
                    it->second.nonExpertByteSize += entry.byteSize;
                }
            }
        } else {
            if (entry.name.rfind("per_layer_token_embd", 0) == 0) {
                // LLAMA_LAZY_MODE_ON demand-maps PLE tables from flash; reserve only a 64 MB hot-row working set
                embedAndHeadBytes += std::min<uint64_t>(entry.byteSize, 64ULL * 1024ULL * 1024ULL);
            } else if (entry.name.rfind("token_embd", 0) == 0 ||
                       entry.name.rfind("output", 0) == 0) {
                embedAndHeadBytes += entry.byteSize;
            }
        }

        info.tensors.push_back(std::move(entry));
    }

    gguf_free(ctx);

    if (info.layerCount <= 0 && maxLayerSeen >= 0) {
        info.layerCount = maxLayerSeen + 1;
    }
    if (info.embeddingLength <= 0) {
        info.embeddingLength = 4096;
    }
    if (info.modelName.empty()) {
        info.modelName = "Imported GGUF Model";
    }
    if (info.quantizationLabel.empty()) {
        const char* tName = ggml_type_name(dominantType);
        info.quantizationLabel = tName ? tName : "Q4_K";
    }
    if (info.parameterEstimate == 0) {
        info.parameterEstimate = totalElements;
    }
    info.embeddingAndHeadBytes = embedAndHeadBytes;

    for (auto& kv : byLayer) {
        info.layerRanges.push_back(kv.second);
    }
    info.valid = true;
    return info;
}

bool createDemoQuantizedGguf(
    const std::string& outputPath,
    const std::string& modelName,
    int32_t layerCount,
    int32_t embeddingLength,
    int32_t contextLength
) {
    std::ofstream out(outputPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;

    const uint32_t alignment = 32;
    const uint32_t ggmlTypeQ4K = 12;  // Q4_K_M
    const uint64_t kvCount = 9;

    struct Spec {
        std::string name;
        uint64_t dim0;
        uint64_t dim1;
        uint32_t ggmlType;
        uint64_t relOffset;
        uint64_t byteSize;
    };

    std::vector<Spec> specs;
    specs.reserve(static_cast<size_t>(layerCount * 2 + 2));

    const uint64_t compactRows = 256;
    const uint64_t compactCols = 256;
    uint64_t cursor = 0;

    auto pushTensor = [&](const std::string& name, uint64_t d0, uint64_t d1, uint32_t type) {
        uint64_t bytes = estimateGgmlTensorBytes(type, d0 * d1);
        Spec s{name, d0, d1, type, cursor, bytes};
        cursor = alignUp(cursor + bytes, alignment);
        specs.push_back(std::move(s));
    };

    pushTensor("token_embd.weight", compactRows, compactCols, ggmlTypeQ4K);
    for (int32_t l = 0; l < layerCount; ++l) {
        pushTensor("blk." + std::to_string(l) + ".attn_qkv.weight", compactRows, compactCols, ggmlTypeQ4K);
        pushTensor("blk." + std::to_string(l) + ".ffn_up.weight", compactRows, compactCols, ggmlTypeQ4K);
    }
    pushTensor("output.weight", compactRows, compactCols, ggmlTypeQ4K);

    writePod(out, GGUF_MAGIC_U32);
    uint32_t version = 3;
    writePod(out, version);
    uint64_t tensorCount = static_cast<uint64_t>(specs.size());
    writePod(out, tensorCount);
    writePod(out, kvCount);

    writeKvString(out, "general.architecture", "gemma2");
    writeKvString(out, "general.name", modelName);
    writeKvU32(out, "general.alignment", alignment);
    writeKvU32(out, "gemma2.block_count", static_cast<uint32_t>(layerCount));
    writeKvU32(out, "gemma2.embedding_length", static_cast<uint32_t>(embeddingLength));
    writeKvU32(out, "gemma2.context_length", static_cast<uint32_t>(contextLength));
    writeKvU32(out, "gemma2.attention.head_count", 32);
    writeKvString(out, "edgemesh.quant_label", "Q4_K_M");
    writeKvU32(out, "edgemesh.param_billions_x10", 90);

    for (const auto& s : specs) {
        writeGgufString(out, s.name);
        uint32_t nDims = 2;
        writePod(out, nDims);
        writePod(out, s.dim0);
        writePod(out, s.dim1);
        writePod(out, s.ggmlType);
        writePod(out, s.relOffset);
    }

    uint64_t headerEnd = static_cast<uint64_t>(out.tellp());
    uint64_t dataStart = alignUp(headerEnd, alignment);
    if (dataStart > headerEnd) {
        std::vector<char> pad(static_cast<size_t>(dataStart - headerEnd), 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    std::vector<uint8_t> blockBuf;
    uint32_t seed = 0x5EED1234u;
    for (size_t idx = 0; idx < specs.size(); ++idx) {
        uint64_t alignedSize = alignUp(specs[idx].byteSize, alignment);
        blockBuf.resize(static_cast<size_t>(alignedSize));
        for (size_t b = 0; b < blockBuf.size(); ++b) {
            seed = seed * 1664525u + 1013904223u;
            blockBuf[b] = static_cast<uint8_t>((seed >> 24) ^ static_cast<uint32_t>(idx));
        }
        out.write(reinterpret_cast<const char*>(blockBuf.data()), static_cast<std::streamsize>(blockBuf.size()));
    }

    out.flush();
    return static_cast<bool>(out);
}

std::string ggufModelInfoToJson(const GgufModelInfo& info) {
    std::ostringstream oss;
    oss << "{";
    oss << "\"valid\":" << (info.valid ? "true" : "false") << ",";
    oss << "\"error\":\"" << escapeJson(info.error) << "\",";
    oss << "\"version\":" << info.version << ",";
    oss << "\"fileSizeBytes\":" << info.fileSizeBytes << ",";
    oss << "\"tensorDataOffset\":" << info.tensorDataOffset << ",";
    oss << "\"modelName\":\"" << escapeJson(info.modelName) << "\",";
    oss << "\"architecture\":\"" << escapeJson(info.architecture) << "\",";
    oss << "\"quantizationLabel\":\"" << escapeJson(info.quantizationLabel) << "\",";
    oss << "\"layerCount\":" << info.layerCount << ",";
    oss << "\"embeddingLength\":" << info.embeddingLength << ",";
    oss << "\"contextLength\":" << info.contextLength << ",";
    oss << "\"headCount\":" << info.headCount << ",";
    oss << "\"headCountKv\":" << info.headCountKv << ",";
    oss << "\"headDim\":" << info.headDim << ",";
    oss << "\"slidingWindowSize\":" << info.slidingWindowSize << ",";
    oss << "\"vocabSize\":" << info.vocabSize << ",";
    oss << "\"parameterEstimate\":" << info.parameterEstimate << ",";
    oss << "\"embeddingAndHeadBytes\":" << info.embeddingAndHeadBytes << ",";
    oss << "\"expertCount\":" << info.expertCount << ",";
    oss << "\"expertUsedCount\":" << info.expertUsedCount << ",";
    oss << "\"expertFeedForwardLength\":" << info.expertFeedForwardLength << ",";
    oss << "\"expertSharedFeedForwardLength\":" << info.expertSharedFeedForwardLength << ",";
    oss << "\"hasSharedExpert\":" << (info.hasSharedExpert ? "true" : "false") << ",";
    oss << "\"totalExpertBytes\":" << info.totalExpertBytes << ",";
    oss << "\"layerRanges\":[";
    for (size_t i = 0; i < info.layerRanges.size(); ++i) {
        const auto& lr = info.layerRanges[i];
        if (i > 0) oss << ",";
        oss << "{\"layerIndex\":" << lr.layerIndex
            << ",\"startOffset\":" << lr.startOffset
            << ",\"endOffset\":" << lr.endOffset
            << ",\"byteSize\":" << lr.byteSize
            << ",\"tensorCount\":" << lr.tensorCount
            << ",\"expertByteSize\":" << lr.expertByteSize
            << ",\"nonExpertByteSize\":" << lr.nonExpertByteSize << "}";
    }
    oss << "]}";
    return oss.str();
}

}  // namespace edgemesh
