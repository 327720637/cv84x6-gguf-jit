#pragma once

#include "cv84x6/types.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cv84x6::detail {

// ViT already uses BF16 projection weights. Convert directly, preserving
// the result of f32_to_bf16(f16_to_f32(h)) even when FPCR flushes FP16
// subnormals. The two-term embedding representation below is separate.
inline void round_half_weights(const uint16_t* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        const auto h = vld1q_u16(src + i);
        const auto mag = vandq_u16(h, vdupq_n_u16(0x7fffu));
        const auto special = vorrq_u16(vcgeq_u16(mag, vdupq_n_u16(0x7c00u)),
            vandq_u16(vcltq_u16(mag, vdupq_n_u16(0x0400u)), vcgtq_u16(mag, vdupq_n_u16(0))));
        if (vmaxvq_u16(special)) {
            for (size_t j = i; j < i + 8; ++j) dst[j] = f32_to_bf16(f16_to_f32(src[j]));
            continue;
        }
        // 10 -> 7 fraction bits, ties to even, exponent bias 15 -> 127.
        const auto lsb = vandq_u16(vshrq_n_u16(mag, 3), vdupq_n_u16(1));
        const auto rounded = vshrq_n_u16(vaddq_u16(mag, vaddq_u16(lsb, vdupq_n_u16(3))), 3);
        const auto sign = vandq_u16(h, vdupq_n_u16(0x8000u));
        const auto bias = vandq_u16(vcgtq_u16(mag, vdupq_n_u16(0)), vdupq_n_u16(0x3800u));
        vst1q_u16(dst + i, vorrq_u16(sign, vaddq_u16(rounded, bias)));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16(f16_to_f32(src[i]));
}

// Binary16 has at most 11 significant bits. Rounding the high part to
// BF16 leaves at most three significant bits, and even 2^-24 is normal
// in BF16. Keep the residual as a second input to the same FP32 dot.
inline void split_half_row(const uint16_t* src, uint16_t* dst, uint32_t width) {
    for (uint32_t i = 0; i < width; ++i) {
        const float value = f16_to_f32(src[i]);
        if (!std::isfinite(value))
            throw std::domain_error("non-finite FP16 projection weight");
        dst[i] = f32_to_bf16(value);
        dst[i + width] = f32_to_bf16(value - bf16_to_f32(dst[i]));
    }
}

} // namespace cv84x6::detail
