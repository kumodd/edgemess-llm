#include "gguf_parser.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace edgemesh {
namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747u;  // "GGUF" little-endian

enum GgufValueType : uint32_t {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct BinaryReader {
    std::ifstream file;
    uint64_t fileSize = 0;

    bool open(const std::string& path) {
        file.open(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) return false;
        fileSize = static_cast<uint64_t>(file.tellg());
        file.seekg(0, std::ios::beg);
        return true;
    }

    template <typename T>
    bool read(T& out) {
        return static_cast<bool>(file.read(reinterpret_cast<char*>(&out), sizeof(T)));
    }

    bool readString(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || len > (64ull * 1024ull * 1024ull)) return false;
        out.resize(static_cast<size_t>(len));
        if (len == 0) return true;
        return static_cast<bool>(file.read(out.data(), static_cast<std::streamsize>(len)));
    }

    bool skip(uint64_t bytes) {
        file.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
        return static_cast<bool>(file);
    }

    uint64_t pos() {
        return static_cast<uint64_t>(file.tellg());
    }
};

uint64_t scalarSize(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

bool skipValue(BinaryReader& r, uint32_t valueType) {
    if (valueType == GGUF_TYPE_STRING) {
        uint64_t len = 0;
        return r.read(len) && r.skip(len);
    }
    if (valueType == GGUF_TYPE_ARRAY) {
        uint32_t elemType = 0;
        uint64_t count = 0;
        if (!r.read(elemType) || !r.read(count)) return false;
        uint64_t fixed = scalarSize(elemType);
        if (fixed > 0) {
            return r.skip(fixed * count);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skipValue(r, elemType)) return false;
        }
        return true;
    }
    uint64_t sz = scalarSize(valueType);
    return sz > 0 && r.skip(sz);
}

// Compute approximate GGML tensor byte size for standard GGUF quantization types
uint64_t estimateGgmlTensorBytes(uint32_t ggmlType, uint64_t elementCount) {
    switch (ggmlType) {
        case 0: return elementCount * 4;                          // F32
        case 1: return elementCount * 2;                          // F16
        case 2: return ((elementCount + 31) / 32) * 18;           // Q4_0
        case 3: return ((elementCount + 31) / 32) * 20;           // Q4_1
        case 6: return ((elementCount + 31) / 32) * 22;           // Q5_0
        case 7: return ((elementCount + 31) / 32) * 24;           // Q5_1
        case 8: return ((elementCount + 31) / 32) * 34;           // Q8_0
        case 12: return ((elementCount + 255) / 256) * 144;       // Q4_K (Q4_K_M)
        case 13: return ((elementCount + 255) / 256) * 176;       // Q5_K
        case 14: return ((elementCount + 255) / 256) * 210;       // Q6_K
        case 23: return ((elementCount + 255) / 256) * 136;       // IQ4_XS
        default: return ((elementCount + 31) / 32) * 18;
    }
}

std::string ggmlTypeName(uint32_t ggmlType) {
    switch (ggmlType) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 8: return "Q8_0";
        case 12: return "Q4_K_M";
        case 13: return "Q5_K_M";
        case 14: return "Q6_K";
        case 23: return "IQ4_XS";
        default: return "Q4_K_M";
    }
}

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

}  // namespace

GgufModelInfo parseGgufFile(const std::string& path) {
    GgufModelInfo info;
    BinaryReader r;
    if (!r.open(path)) {
        info.error = "Unable to open GGUF file: " + path;
        return info;
    }
    info.fileSizeBytes = r.fileSize;

    uint32_t magic = 0;
    if (!r.read(magic) || magic != GGUF_MAGIC) {
        info.error = "Invalid GGUF header magic (expected 'GGUF')";
        return info;
    }
    if (!r.read(info.version) || (info.version < 2 || info.version > 3)) {
        info.error = "Unsupported GGUF version: " + std::to_string(info.version);
        return info;
    }

    uint64_t tensorCount = 0;
    uint64_t kvCount = 0;
    if (!r.read(tensorCount) || !r.read(kvCount)) {
        info.error = "Truncated GGUF header counts";
        return info;
    }

    for (uint64_t i = 0; i < kvCount; ++i) {
        std::string key;
        uint32_t valType = 0;
        if (!r.readString(key) || !r.read(valType)) {
            info.error = "Corrupt GGUF metadata entry";
            return info;
        }

        if (key == "general.name" && valType == GGUF_TYPE_STRING) {
            if (!r.readString(info.modelName)) return info;
        } else if (key == "general.architecture" && valType == GGUF_TYPE_STRING) {
            if (!r.readString(info.architecture)) return info;
        } else if (key == "general.alignment" && valType == GGUF_TYPE_UINT32) {
            uint32_t a = 32;
            if (!r.read(a)) return info;
            if (a > 0) info.alignment = a;
        } else if (key.size() >= 12 && key.rfind(".block_count") == key.size() - 12 &&
                   (valType == GGUF_TYPE_UINT32 || valType == GGUF_TYPE_INT32)) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.layerCount = static_cast<int32_t>(v);
        } else if (key.size() >= 17 && key.rfind(".embedding_length") == key.size() - 17 &&
                   (valType == GGUF_TYPE_UINT32 || valType == GGUF_TYPE_INT32)) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.embeddingLength = static_cast<int32_t>(v);
        } else if (key.size() >= 15 && key.rfind(".context_length") == key.size() - 15 &&
                   (valType == GGUF_TYPE_UINT32 || valType == GGUF_TYPE_INT32)) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.contextLength = static_cast<int32_t>(v);
        } else if (key.size() >= 21 && key.rfind(".attention.head_count") == key.size() - 21 &&
                   (valType == GGUF_TYPE_UINT32 || valType == GGUF_TYPE_INT32)) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.headCount = static_cast<int32_t>(v);
        } else if (key.size() >= 24 && key.rfind(".attention.head_count_kv") == key.size() - 24 &&
                   (valType == GGUF_TYPE_UINT32 || valType == GGUF_TYPE_INT32)) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.headCountKv = static_cast<int32_t>(v);
        } else if (key == "edgemesh.quant_label" && valType == GGUF_TYPE_STRING) {
            if (!r.readString(info.quantizationLabel)) return info;
        } else if (key == "edgemesh.param_billions_x10" && valType == GGUF_TYPE_UINT32) {
            uint32_t v = 0;
            if (!r.read(v)) return info;
            info.parameterEstimate = static_cast<uint64_t>(v) * 100000000ull;
        } else if (key == "tokenizer.ggml.tokens" && valType == GGUF_TYPE_ARRAY) {
            uint32_t elemType = 0;
            uint64_t count = 0;
            if (!r.read(elemType) || !r.read(count)) return info;
            info.vocabSize = static_cast<int32_t>(count);
            for (uint64_t j = 0; j < count; ++j) {
                if (!skipValue(r, elemType)) return info;
            }
        } else {
            if (!skipValue(r, valType)) {
                info.error = "Failed skipping metadata key: " + key;
                return info;
            }
        }
    }

    info.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(tensorCount, 16384)));
    uint64_t totalElements = 0;
    uint32_t dominantType = 12;

    for (uint64_t i = 0; i < tensorCount; ++i) {
        GgufTensorEntry entry;
        uint32_t nDims = 0;
        if (!r.readString(entry.name) || !r.read(nDims) || nDims > 8) {
            info.error = "Corrupt tensor descriptor at index " + std::to_string(i);
            return info;
        }
        uint64_t elems = 1;
        entry.dims.resize(nDims);
        for (uint32_t d = 0; d < nDims; ++d) {
            if (!r.read(entry.dims[d])) {
                info.error = "Truncated tensor dimensions";
                return info;
            }
            elems *= entry.dims[d];
        }
        if (!r.read(entry.ggmlType) || !r.read(entry.relativeOffset)) {
            info.error = "Truncated tensor offset";
            return info;
        }
        entry.byteSize = estimateGgmlTensorBytes(entry.ggmlType, elems);
        entry.layerIndex = extractLayerIndex(entry.name);
        if (entry.layerIndex >= 0) {
            dominantType = entry.ggmlType;
        }
        totalElements += elems;
        info.tensors.push_back(std::move(entry));
    }

    info.tensorDataOffset = alignUp(r.pos(), info.alignment);

    // Group contiguous byte ranges per transformer block
    std::map<int32_t, GgufLayerRange> byLayer;
    int32_t maxLayerSeen = -1;
    for (const auto& t : info.tensors) {
        if (t.layerIndex < 0) continue;
        maxLayerSeen = std::max(maxLayerSeen, t.layerIndex);
        uint64_t absStart = info.tensorDataOffset + t.relativeOffset;
        uint64_t absEnd = std::min(info.fileSizeBytes, absStart + t.byteSize);
        auto it = byLayer.find(t.layerIndex);
        if (it == byLayer.end()) {
            GgufLayerRange lr;
            lr.layerIndex = t.layerIndex;
            lr.startOffset = absStart;
            lr.endOffset = absEnd;
            lr.byteSize = (absEnd > absStart) ? (absEnd - absStart) : 0;
            lr.tensorCount = 1;
            byLayer[t.layerIndex] = lr;
        } else {
            it->second.startOffset = std::min(it->second.startOffset, absStart);
            it->second.endOffset = std::max(it->second.endOffset, absEnd);
            it->second.byteSize = it->second.endOffset - it->second.startOffset;
            it->second.tensorCount += 1;
        }
    }

    if (info.layerCount <= 0 && maxLayerSeen >= 0) {
        info.layerCount = maxLayerSeen + 1;
    }
    if (info.embeddingLength <= 0) {
        info.embeddingLength = 4096;
    }
    if (info.modelName.empty()) {
        info.modelName = "Imported GGUF Model";
    }
    if (info.architecture.empty()) {
        info.architecture = "llama";
    }
    if (info.quantizationLabel.empty()) {
        info.quantizationLabel = ggmlTypeName(dominantType);
    }
    if (info.parameterEstimate == 0) {
        info.parameterEstimate = totalElements;
    }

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

    // 2 tensors per transformer block (attn_qkv + ffn_gate_up) + token_embd + output_norm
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

    // Compact weights per layer (~64 KB/layer = ~2.6 MB total for 40 layers)
    // so offline cluster setup, SHA-256 verification, and mmap succeed in < 2 seconds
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

    // Header
    writePod(out, GGUF_MAGIC);
    uint32_t version = 3;
    writePod(out, version);
    uint64_t tensorCount = static_cast<uint64_t>(specs.size());
    writePod(out, tensorCount);
    writePod(out, kvCount);

    // Metadata KVs matching 9B Q4_K_M architectural topology
    writeKvString(out, "general.architecture", "gemma2");
    writeKvString(out, "general.name", modelName);
    writeKvU32(out, "general.alignment", alignment);
    writeKvU32(out, "gemma2.block_count", static_cast<uint32_t>(layerCount));
    writeKvU32(out, "gemma2.embedding_length", static_cast<uint32_t>(embeddingLength));
    writeKvU32(out, "gemma2.context_length", static_cast<uint32_t>(contextLength));
    writeKvU32(out, "gemma2.attention.head_count", 32);
    writeKvString(out, "edgemesh.quant_label", "Q4_K_M");
    writeKvU32(out, "edgemesh.param_billions_x10", 90);  // 9.0B topology target

    // Tensor descriptors
    for (const auto& s : specs) {
        writeGgufString(out, s.name);
        uint32_t nDims = 2;
        writePod(out, nDims);
        writePod(out, s.dim0);
        writePod(out, s.dim1);
        writePod(out, s.ggmlType);
        writePod(out, s.relOffset);
    }

    // Pad header up to alignment
    uint64_t headerEnd = static_cast<uint64_t>(out.tellp());
    uint64_t dataStart = alignUp(headerEnd, alignment);
    if (dataStart > headerEnd) {
        std::vector<char> pad(static_cast<size_t>(dataStart - headerEnd), 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    // Deterministic quantized weight blocks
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
    oss << "\"vocabSize\":" << info.vocabSize << ",";
    oss << "\"parameterEstimate\":" << info.parameterEstimate << ",";
    oss << "\"layerRanges\":[";
    for (size_t i = 0; i < info.layerRanges.size(); ++i) {
        const auto& lr = info.layerRanges[i];
        if (i > 0) oss << ",";
        oss << "{\"layerIndex\":" << lr.layerIndex
            << ",\"startOffset\":" << lr.startOffset
            << ",\"endOffset\":" << lr.endOffset
            << ",\"byteSize\":" << lr.byteSize
            << ",\"tensorCount\":" << lr.tensorCount << "}";
    }
    oss << "]}";
    return oss.str();
}

}  // namespace edgemesh
