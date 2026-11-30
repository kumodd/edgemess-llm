#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(EDGEMESH_ARM64_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edgemesh {

// IEEE-754 binary16 <-> binary32 conversion for compact 8 KB hidden-state hops (d_model=4096)
inline uint16_t float32ToFloat16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mantissa = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mantissa |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mantissa >> shift));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mantissa >> 13));
}

inline float float16ToFloat32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mantissa = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exp;
            }
            mantissa &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mantissa << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mantissa << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void encodeFp16Buffer(const float* src, uint8_t* dst, size_t count) {
    auto* out16 = reinterpret_cast<uint16_t*>(dst);
    size_t i = 0;
#if defined(EDGEMESH_ARM64_NEON) && defined(__aarch64__)
    for (; i + 4 <= count; i += 4) {
        float32x4_t f32 = vld1q_f32(src + i);
        float16x4_t f16 = vcvt_f16_f32(f32);
        vst1_u16(out16 + i, vreinterpret_u16_f16(f16));
    }
#endif
    for (; i < count; ++i) {
        out16[i] = float32ToFloat16(src[i]);
    }
}

inline void decodeFp16Buffer(const uint8_t* src, float* dst, size_t count) {
    const auto* in16 = reinterpret_cast<const uint16_t*>(src);
    size_t i = 0;
#if defined(EDGEMESH_ARM64_NEON) && defined(__aarch64__)
    for (; i + 4 <= count; i += 4) {
        uint16x4_t u16 = vld1_u16(in16 + i);
        float32x4_t f32 = vcvt_f32_f16(vreinterpret_f16_u16(u16));
        vst1q_f32(dst + i, f32);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = float16ToFloat32(in16[i]);
    }
}

// Symmetric per-tensor INT8 activation quantization: [4-byte FP32 scale][count x int8]
// Reduces 4096-dim activation hop from 8 KB (FP16) down to 4 KB + 4 B on congested links
inline std::vector<uint8_t> encodeInt8Activation(const float* src, size_t count) {
    float maxAbs = 1e-6f;
    for (size_t i = 0; i < count; ++i) {
        float a = std::fabs(src[i]);
        if (a > maxAbs) maxAbs = a;
    }
    float scale = maxAbs / 127.0f;
    float invScale = 127.0f / maxAbs;

    std::vector<uint8_t> out(sizeof(float) + count);
    std::memcpy(out.data(), &scale, sizeof(float));
    auto* q = reinterpret_cast<int8_t*>(out.data() + sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        int32_t v = static_cast<int32_t>(std::lrintf(src[i] * invScale));
        q[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
    return out;
}

inline void decodeInt8Activation(const uint8_t* src, size_t payloadBytes, float* dst, size_t count) {
    if (payloadBytes < sizeof(float) + count) {
        std::fill(dst, dst + count, 0.0f);
        return;
    }
    float scale = 1.0f;
    std::memcpy(&scale, src, sizeof(float));
    const auto* q = reinterpret_cast<const int8_t*>(src + sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(q[i]) * scale;
    }
}

}  // namespace edgemesh
