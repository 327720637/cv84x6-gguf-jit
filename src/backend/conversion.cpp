#include "conversion.hpp"
#include "workers.hpp"
#include "bf16_neon.hpp"

namespace cv84x6::backend {

// Fast F32 <-> BF16 conversion (NEON-accelerated + 4-thread pool for large vectors)
void f32_to_bf16_range(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1_u16(dst + i, detail::round_bf16(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16(src[i]);
    }
}

void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n) {
    if (n >= 65536u) {
        g_thread_pool().parallel_for(n, 16384u, [&](size_t b, size_t e) {
            f32_to_bf16_range(src + b, dst + b, e - b);
        });
    } else {
        f32_to_bf16_range(src, dst, n);
    }
}

void bf16_to_f32_range(const uint16_t* src, float* dst, size_t n) {
#if defined(__aarch64__)
    const size_t n8 = n & ~static_cast<size_t>(7u);
    for (size_t i = 0; i < n8; i += 8) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t lo = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t hi = vshll_n_u16(vget_high_u16(b), 16);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i), lo);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i + 4), hi);
    }
    for (size_t i = n8; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#endif
}

void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n) {
    if (n >= 32768u) {
        g_thread_pool().parallel_for(n, 8192u, [&](size_t b, size_t e) {
            bf16_to_f32_range(src + b, dst + b, e - b);
        });
    } else {
        bf16_to_f32_range(src, dst, n);
    }
}

} // namespace cv84x6::backend
