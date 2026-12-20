#pragma once

#if defined(__aarch64__)
#include <arm_neon.h>

namespace cv84x6::detail {

// Match f32_to_bf16, including signed zero, tie-to-even and quiet NaNs.
// No FEAT_BF16 requirement.
inline uint16x4_t round_bf16(float32x4_t x) {
    const uint32x4_t u = vreinterpretq_u32_f32(x);
    const auto hi = vshrq_n_u32(u, 16);
    const auto nan = vcgtq_u32(vandq_u32(u, vdupq_n_u32(0x7fffffffu)), vdupq_n_u32(0x7f800000u));
    const auto bias = vaddq_u32(vdupq_n_u32(0x7fffu), vandq_u32(hi, vdupq_n_u32(1)));
    const auto rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
    return vmovn_u32(vbslq_u32(nan, vorrq_u32(hi, vdupq_n_u32(0x40u)), rounded));
}

inline void scaled_s8_to_bf16(uint16_t* dst, int8x16_t values, float scale) {
    auto convert = [=](int16x8_t q) {
        auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q)));
        auto hi = vcvtq_f32_s32(vmovl_high_s16(q));
        return vcombine_u16(round_bf16(vmulq_n_f32(lo, scale)), round_bf16(vmulq_n_f32(hi, scale)));
    };
    vst1q_u16(dst, convert(vmovl_s8(vget_low_s8(values))));
    vst1q_u16(dst + 8, convert(vmovl_high_s8(values)));
}

} // namespace cv84x6::detail
#endif
