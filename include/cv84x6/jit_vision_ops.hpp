#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>

namespace cv84x6 {

// Pure-topology 1/2/4-core block-diagonal windowed self-attention primitive.
// Input Q/K/V: planar [S, n_heads * head_dim] BF16 (contiguous rows of H).
// Output:      [S, n_heads * head_dim] BF16.
// Each contiguous group of `window_size` tokens attends exclusively to itself,
// yielding exact O(S * window_size) compute with zero cross-window leakage.
struct VisionWindowAttentionConfig {
    uint32_t S = 1024;           // Sequence length (>= window_size, multiple of window_size)
    uint32_t window_size = 4;    // Contiguous window size W (1 <= W <= 64)
    uint32_t n_heads = 16;       // >= 1 (balanced across 1/2/4 cores)
    uint32_t head_dim = 72;      // Multiple of 8
    float attn_scale = 0.0f;     // 0.0 => 1 / sqrt(head_dim)

    uint8_t tag_act = 4;
    uint64_t offset_q = 0;       // Planar Q [S, H] BF16
    uint64_t offset_k = 0;       // Planar K [S, H] BF16
    uint64_t offset_v = 0;       // Planar V [S, H] BF16
    uint64_t offset_out = 0;     // Output   [S, H] BF16

    uint8_t tag_mask = 10;
    uint64_t offset_window_mask = 0; // Static FP32 [B_w, B_w] block-diagonal mask (0 inside window, -1e9 outside)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Choose the tile height/width B_w (largest multiple of window_size <= min(S, 64) fitting LMEM).
uint32_t plan_vision_window_attention_tile(uint32_t S, uint32_t window_size, uint32_t head_dim);

// Fill a host FP32 [B_w, B_w] block-diagonal mask: 0.0f if (r/W == c/W) else -1e9f.
void fill_vision_window_mask(uint32_t B_w, uint32_t window_size, float* out_mask);

// Emit 1/2/4-core block-diagonal windowed self-attention into cmd_buf.
// Returns peak per-lane LMEM usage in bytes.
uint32_t emit_vision_window_attention_4core(MultiCoreCmdBuffer& cmd_buf,
                                            const VisionWindowAttentionConfig& cfg);

} // namespace cv84x6
