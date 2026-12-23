#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core NPU Generic 4D Permute, Channel Affine, Multi-Scale
// Segment Context Pooling, Segmented Gated Write, and Statistics Pooling
// Primitives (zero GGML/device dependencies, verifiable via G2/G3).
// ============================================================================

enum class TdnnActKind : uint8_t {
    None = 0,
    Relu = 1,
    Sigmoid = 2,
    Silu = 3,
};

// 1. 4-Core NCHW -> NWCH Permute: [N, C, H, W] BF16 -> [N, W, C, H] BF16
//    Viewed as 2D, output has shape [N * W, C * H] with element (c, h) at col c * H + h.
struct PermuteNchwToNwchConfig {
    uint32_t N = 1;
    uint32_t C = 1;
    uint32_t H = 1;
    uint32_t W = 1;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// 2. 4-Core Per-Channel Affine + Optional Activation:
//      out[t, c] = bf16(act(fp32(in[t, c]) * scale[c] + shift[c]))
//    Supports custom input/output row strides (e.g. dense concatenation buffers).
struct ChannelAffineActConfig {
    uint32_t T = 1;
    uint32_t C = 16;
    uint32_t in_row_stride = 0;   // 0 -> C
    uint32_t out_row_stride = 0;  // 0 -> C
    TdnnActKind act = TdnnActKind::None;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_params = 9;       // F32 scale [C] and shift [C]
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_scale = 0;
    uint64_t offset_shift = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// 3. 4-Core Multi-Scale Segment + Global Mean Context Pooling:
//    Input:  x [T, C] BF16 (C multiple of 16)
//    Output: ctx_seg [S, C] BF16, where S = ceil(T / seg_len), and
//            ctx_seg[s, c] = bf16(mean_{t in seg s}(x[t, c]) + mean_{t in 0..T}(x[t, c]))
struct SegmentContextPoolConfig {
    uint32_t T = 1;
    uint32_t C = 128;             // Positive multiple of 16
    uint32_t seg_len = 100;       // Segment length (>= 1)
    uint32_t in_row_stride = 0;   // 0 -> C

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// 4. 4-Core Segmented Gated Multiply + Strided Column Write:
//    Input:  y [T, C] BF16, m_seg [S, C] BF16 (S = ceil(T / seg_len))
//    Output: dst[t, dst_col_offset + c] = bf16(fp32(y[t, c]) * fp32(m_seg[t / seg_len, c]))
struct GatedMulSegWriteConfig {
    uint32_t T = 1;
    uint32_t C = 32;              // Positive multiple of 16
    uint32_t seg_len = 100;       // Segment length (>= 1)
    uint32_t y_row_stride = 0;    // 0 -> C
    uint32_t dst_row_stride = 0;  // 0 -> dst_col_offset + C
    uint32_t dst_col_offset = 0;  // Column offset inside dst row

    uint8_t tag_y = 4;
    uint8_t tag_m_seg = 4;
    uint8_t tag_dst = 4;
    uint64_t offset_y = 0;
    uint64_t offset_m_seg = 0;
    uint64_t offset_dst = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// 5. 4-Core Temporal Statistics Pooling (Mean + Unbiased/Biased Std):
//    Input:  x [T, C] BF16 (C multiple of 16)
//    Output: out [1, 2 * C] BF16 where out[0..C) = mean, out[C..2*C) = std
struct StatsPoolConfig {
    uint32_t T = 2;
    uint32_t C = 512;             // Positive multiple of 16
    uint32_t in_row_stride = 0;   // 0 -> C
    bool unbiased = true;         // True: multiply variance by T / (T - 1) when T > 1

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ============================================================================
// 1/2/4-Core NPU ISA Emitters (append without finalize)
// ============================================================================

uint32_t emit_permute_nchw_to_nwch_4core(MultiCoreCmdBuffer& cmd_buf, const PermuteNchwToNwchConfig& cfg);
uint32_t emit_channel_affine_act_4core(MultiCoreCmdBuffer& cmd_buf, const ChannelAffineActConfig& cfg);
uint32_t emit_segment_context_pool_4core(MultiCoreCmdBuffer& cmd_buf, const SegmentContextPoolConfig& cfg);
uint32_t emit_gated_mul_seg_write_4core(MultiCoreCmdBuffer& cmd_buf, const GatedMulSegWriteConfig& cfg);
uint32_t emit_stats_pool_4core(MultiCoreCmdBuffer& cmd_buf, const StatsPoolConfig& cfg);

// ============================================================================
// Pure FP32 CPU Reference Helpers (for Host/G3 Verification)
// ============================================================================

std::vector<float> cpu_ref_permute_nchw_to_nwch(const float* src, uint32_t N, uint32_t C, uint32_t H, uint32_t W);
std::vector<float> cpu_ref_channel_affine_act(const float* src, uint32_t T, uint32_t C,
                                              const float* scale, const float* shift, TdnnActKind act);
std::vector<float> cpu_ref_segment_context_pool(const float* src, uint32_t T, uint32_t C, uint32_t seg_len);
std::vector<float> cpu_ref_gated_mul_seg_write(const float* y, const float* m_seg,
                                               uint32_t T, uint32_t C, uint32_t seg_len);
std::vector<float> cpu_ref_stats_pool(const float* src, uint32_t T, uint32_t C, bool unbiased);

} // namespace cv84x6
