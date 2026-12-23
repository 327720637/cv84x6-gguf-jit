#pragma once

#include "cv84x6/gguf.hpp"
#include "bf16_neon.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::detail {

// A worker owns complete 256-value blocks in three disjoint final planes.
// Return false on a non-finite scale so the caller can rewrite the whole tile
// with the reference packer before publishing it.
template<GgmlType Type>
inline bool pack_iq4_planes(const uint8_t* src, size_t blocks, uint8_t* low,
                            uint8_t* high, uint8_t* scales) {
    static_assert(Type == GgmlType::IQ4_XS || Type == GgmlType::IQ4_NL);
    constexpr bool xs = Type == GgmlType::IQ4_XS;
    static constexpr float code[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    auto word = [](const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); };
    for (size_t b = 0; b < blocks; ++b, src += xs ? 136 : 144) {
        uint8_t q[8][32];
        uint32_t params[8];
        float step[8], minval[8], span[8];
        for (unsigned g = 0; g < 8; ++g) {
            const uint8_t* p = src + (xs ? 8 + g * 16 : 2 + g * 18);
            float d = f16_to_f32(word(xs ? src : p - 2));
            if (!std::isfinite(d)) return false;
            if constexpr (xs) {
                const int lo = (src[4 + g / 2] >> (4 * (g % 2))) & 15;
                const int hi = (word(src + 2) >> (2 * g)) & 3;
                d *= float(lo + hi * 16 - 32);
            }
            // The codebook is monotone. Find the two endpoints in the
            // original nibbles before expanding any of the 32 values.
#if defined(__aarch64__) && defined(__ARM_NEON)
            const auto packed = vld1q_u8(p);
            const auto a = vandq_u8(packed, vdupq_n_u8(15));
            const auto c = vshrq_n_u8(packed, 4);
            const auto lo = vminvq_u8(vminq_u8(a, c));
            const auto hi = vmaxvq_u8(vmaxq_u8(a, c));
#else
            unsigned lo = 15, hi = 0;
            for (unsigned i = 0; i < 16; ++i) {
                const unsigned a = p[i] & 15, c = p[i] >> 4;
                lo = std::min(lo, std::min(a, c));
                hi = std::max(hi, std::max(a, c));
            }
#endif
            const float vmin = d * code[d > 0 ? lo : hi];
            const float vmax = d * code[d > 0 ? hi : lo];
            step[g] = d;
            minval[g] = vmin;
            span[g] = vmax - vmin;
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        // Match pack_iq4_group_w5, including both BF16 round trips. Run
        // the dependent divisions four groups at a time. Constant groups
        // use a safe denominator and receive their exact encoding below.
        float inverse[8];
        for (unsigned i = 0; i < 8; i += 4) {
            const auto sc = round_bf16(vdivq_f32(vld1q_f32(span + i), vdupq_n_f32(31.f)));
            const auto denom = vreinterpretq_f32_u32(vshll_n_u16(sc, 16));
            const auto one = vdupq_n_f32(1.f);
            const auto inv = vdivq_f32(one, vbslq_f32(vceqzq_f32(denom), one, denom));
            const auto zp = round_bf16(vmulq_f32(vnegq_f32(vld1q_f32(minval + i)), inv));
            vst1q_f32(inverse + i, inv);
            vst1q_u32(params + i, vorrq_u32(vshll_n_u16(sc, 16), vmovl_u16(zp)));
        }
#endif
        for (unsigned g = 0; g < 8; ++g) {
            const uint8_t* p = src + (xs ? 8 + g * 16 : 2 + g * 18);
            const float d = step[g], vmin = minval[g];
            if (span[g] == 0) {
                params[g] = vmin == 0 ? 0 : pack_dq2_scale_zp(f32_to_bf16(vmin), f32_to_bf16(-1.f));
                std::memset(q[g], 0, 32);
                continue;
            }
#if defined(__aarch64__) && defined(__ARM_NEON)
            const auto packed = vld1q_u8(p);
            const auto a = vandq_u8(packed, vdupq_n_u8(15));
            const auto c = vshrq_n_u8(packed, 4);
            const auto inv = inverse[g];
            const auto zp = uint16_t(params[g]);
            // Match the scalar packer's multiply-add (including the build's
            // FP contraction policy). Moving the half-step changes ties.
            const auto four = [&](unsigned i) {
                const auto v = vmulq_n_f32(vld1q_f32(code + i), d);
                const auto x = v * vdupq_n_f32(inv) + vdupq_n_f32(bf16_to_f32(zp));
                return vmovn_u32(vcvtq_u32_f32(vaddq_f32(x, vdupq_n_f32(0.5f))));
            };
            const auto first = vqmovn_u16(vcombine_u16(four(0), four(4)));
            const auto last = vqmovn_u16(vcombine_u16(four(8), four(12)));
            const auto table = vminq_u8(vcombine_u8(first, last), vdupq_n_u8(31));
            vst1q_u8(q[g], vqtbl1q_u8(table, a));
            vst1q_u8(q[g] + 16, vqtbl1q_u8(table, c));
#else
            // Even the smallest nonzero FP16 step divided by 31 is
            // representable as a nonzero normal BF16.
            const auto sc = f32_to_bf16(span[g] / 31.f);
            const float inv = 1.f / bf16_to_f32(sc);
            const auto zp = f32_to_bf16(-vmin * inv);
            params[g] = pack_dq2_scale_zp(sc, zp);
            uint8_t lut[16];
            for (unsigned j = 0; j < 16; ++j) {
                const float v = d * code[j];
                const int value = static_cast<int>(v * inv + bf16_to_f32(zp) + 0.5f);
                lut[j] = static_cast<uint8_t>(std::clamp(value, 0, 31));
            }
            for (unsigned j = 0; j < 16; ++j) {
                q[g][j] = lut[p[j] & 15];
                q[g][16 + j] = lut[p[j] >> 4];
            }
#endif
        }
        for (unsigned i = 0; i < 32; ++i) {
            unsigned bits = 0;
            for (unsigned g = 0; g < 8; g += 2) {
                const unsigned a = q[g][i], c = q[g + 1][i];
                low[128 * b + g * 16 + i] = uint8_t((a & 15) | (c << 4));
                bits |= ((a >> 4) | ((c >> 4) << 1)) << g;
            }
            high[32 * b + i] = uint8_t(bits);
        }
        std::memcpy(scales + b * sizeof(params), params, sizeof(params));
    }
    return true;
}

} // namespace cv84x6::detail
