#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Cross-Frontend 1/2/4-Core NPU Audio & Encoder-Decoder JIT Primitives
// Reusable across ASR (1D Conv + Bidirectional Encoder + Cross-Attention
// Decoder), Multimodal Audio Projectors, and Seq2Seq Encoder-Decoder graphs.
// ============================================================================

constexpr uint16_t kSymZpQ5_0 = 0x4180u; // bf16(16.0f) for lossless Q5_0 dq2

// Compute exact output length for 1D convolution:
//   L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1
uint32_t conv1d_output_length(uint32_t L_in, uint32_t kernel_size,
                              uint32_t stride, uint32_t padding, uint32_t dilation = 1);

// Compute exact padded input length required in DDR for zero-im2col strided GDMA:
//   X_pad has `padding` leading zero rows, `L_in` data rows, and `pad_right` trailing zero rows.
void plan_conv1d_input_padding(uint32_t L_in, uint32_t kernel_size,
                               uint32_t stride, uint32_t padding, uint32_t dilation,
                               uint32_t& out_l_out, uint32_t& out_pad_right, uint32_t& out_l_pad);

// Generic 1/2/4-Core 1D Convolution with optional F32 bias and fused GELU(tanh/erf).
//
// Operates directly on token-major BF16 tensors without materializing an im2col DDR buffer:
//   - Input X_pad: [L_pad, C_in] BF16 at (tag_input, offset_input), where data rows live at
//     row indices [padding .. padding + L_in - 1]. If auto_zero_pad_rows == true, the NPU
//     zeroes the leading `padding` rows and trailing `pad_right` rows before convolution.
//   - Weight W_packed: [kernel_size, C_out, C_in] BF16 at (tag_weight, offset_weight),
//     where tap k occupies [C_out, C_in] row-major (packed via pack_conv1d_weight_*).
//   - Bias (optional): [C_out] F32 at (tag_bias, offset_bias).
//   - Output Y: [L_out, C_out] BF16 written starting at row `out_row_offset` inside
//     (tag_output, offset_output), allowing Conv1 to write directly into Conv2's padded buffer.
struct Conv1dConfig {
    uint32_t L_in = 3000;
    uint32_t C_in = 80;        // Positive multiple of 16
    uint32_t C_out = 384;      // Positive multiple of 16
    uint32_t kernel_size = 3;  // >= 1
    uint32_t stride = 1;       // >= 1
    uint32_t padding = 1;      // >= 0
    uint32_t dilation = 1;     // >= 1

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;

    uint32_t out_row_offset = 0; // Row offset in destination buffer (e.g. next layer's padding)
    bool auto_zero_pad_rows = true;
    bool has_bias = true;
    MatMulPostAct post_act = MatMulPostAct::GeluTanh;

    bool emit_barriers = false;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;
};

// Generic 1/2/4-Core 2D BF16 Transpose with optional BF16 additive bias:
//   out[c, r] = in[r, c] (+ add[c, r])
// Input:  [rows, cols] BF16
// Output: [cols, rows] BF16
struct Transpose2dBf16Config {
    uint32_t rows = 1;
    uint32_t cols = 1;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_add = 9;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_add = 0;
    bool has_add = false;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Multi-Head Attention supporting:
//   1. Non-causal Bidirectional Self-Attention (arbitrary S_q == S_kv, e.g. 1500)
//   2. Encoder-Decoder Cross-Attention reusing persistent head-major ION Cross-KV
//   3. Autoregressive Masked Self-Attention with persistent Self-KV cache write (Greedy + Beam)
// Supports ANY n_heads >= 1 on 1/2/4 cores (even when n_heads is not divisible by num_cores, e.g. 6).
struct AudioAttentionConfig {
    uint32_t S_q = 1;            // Query sequence length (>= 1)
    uint32_t S_kv = 1;           // Valid KV length to attend over (>= 1)
    uint32_t kv_stride_seq = 0;  // Head stride in sequence rows for persistent KV (0 -> S_kv_pad)
    uint32_t n_heads = 6;        // Any positive head count (>= 1)
    uint32_t head_dim = 64;      // Multiple of 8

    float attn_scale = 0.0f;     // Softmax score scale (0.0 -> 1/sqrt(head_dim))
    float q_scale = 1.0f;        // Optional pre-attention scalar applied to Q
    float k_scale = 1.0f;        // Optional pre-write scalar applied to K (when writing K)

    // Mode switches
    bool kv_already_head_major = false; // True: read K/V directly from [n_heads, kv_stride_seq, D] ION
    bool write_kv_to_cache = false;     // True: write planar K_in/V_in [S_q, H] to cache at kv_write_pos
    uint32_t kv_write_pos = 0;          // Starting row inside [n_heads, kv_stride_seq, D] when writing
    bool has_attn_mask = false;         // True: add per-block F32 mask [S_q, S_kv_pad] (causal/beam)

    // Planar Q / K / V / Out activations [S, n_heads * head_dim] BF16
    uint8_t tag_act = 4;
    uint64_t offset_q = 0;
    uint64_t offset_k_in = 0;    // Used when !kv_already_head_major || write_kv_to_cache
    uint64_t offset_v_in = 0;
    uint64_t offset_out = 0;

    // Head-major KV scratch or persistent KV cache [n_heads, kv_stride_seq, head_dim] BF16
    uint8_t tag_kv_k = 4;
    uint8_t tag_kv_v = 4;
    uint64_t offset_kv_k = 0;
    uint64_t offset_kv_v = 0;

    // Optional separate write tags + sub-256B byte remainder for static-program KV cache writes
    // (0 -> reuse tag_kv_k / tag_kv_v and kv_write_pos * head_dim * 2)
    uint8_t tag_kv_k_write = 0;
    uint8_t tag_kv_v_write = 0;
    uint64_t offset_kv_k_write = 0;
    uint64_t offset_kv_v_write = 0;
    uint32_t kv_write_rem_bytes = 0;

    // Optional F32 tail mask [1, B_kv] (when !has_attn_mask && S_kv_pad > S_kv)
    // OR full F32 attention mask [S_q, S_kv_pad] (when has_attn_mask == true)
    uint8_t tag_mask = 10;
    uint64_t offset_mask = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Elementwise GELU(tanh/erf) (FP32 internal, BF16 I/O, supports in-place)
struct GeluConfig {
    uint32_t M = 1;
    uint32_t N = 1024; // Multiple of 16
    bool gelu_erf = false;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Pack planar K [S_kv, H] (with optional k_scale) and V [S_kv, H] into persistent head-major
// ION Cross-KV [n_heads, S_kv_pad, head_dim] BF16, zero-filling padded tail rows [S_kv..S_kv_pad).
struct CrossKvPackConfig {
    uint32_t S_kv = 1500;
    uint32_t n_heads = 6;
    uint32_t head_dim = 64;
    float k_scale = 1.0f;

    uint8_t tag_in = 4;
    uint64_t offset_k_in = 0;
    uint64_t offset_v_in = 0;

    uint8_t tag_kv_k = 5;
    uint8_t tag_kv_v = 6;
    uint64_t offset_kv_k = 0;
    uint64_t offset_kv_v = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Plan padded KV sequence length and KV tile block size for AudioAttentionConfig / CrossKvPackConfig.
void plan_audio_attn_scratch(uint32_t S_kv, uint32_t head_dim,
                             uint32_t& out_s_pad, uint32_t& out_b_kv);

// Emit 1/2/4-core 1D Convolution into cmd_buf (returns peak LMEM bytes/lane).
uint32_t emit_conv1d_4core(MultiCoreCmdBuffer& cmd_buf, const Conv1dConfig& cfg);

// Emit 1/2/4-core 2D BF16 Transpose (+ optional BF16 add) into cmd_buf (returns peak LMEM bytes/lane).
uint32_t emit_transpose_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Transpose2dBf16Config& cfg);

// Emit 1/2/4-core Bidirectional / Masked Self-Attention or Cross-Attention (returns peak LMEM bytes/lane).
uint32_t emit_audio_attn_4core(MultiCoreCmdBuffer& cmd_buf, const AudioAttentionConfig& cfg);

// Emit 1/2/4-core persistent Cross-KV Head-Major Packer + Tail Zero-Fill (returns peak LMEM bytes/lane).
uint32_t emit_cross_kv_pack_4core(MultiCoreCmdBuffer& cmd_buf, const CrossKvPackConfig& cfg);

// Emit 1/2/4-core elementwise GELU(tanh/erf) (returns peak LMEM bytes/lane).
uint32_t emit_gelu_4core(MultiCoreCmdBuffer& cmd_buf, const GeluConfig& cfg);

// ============================================================================
// Weight Packing & Lossless Q5_0 Repacking Helpers
// ============================================================================

// Pack GGML conv1d kernel [K_w, C_in, C_out] (where element (oc, ic, k) is at
// (oc * C_in + ic) * K_w + k) into tap-major [K_w, C_out_pad, C_in_pad] BF16.
std::vector<uint16_t> pack_conv1d_weight_f16_to_bf16(const uint16_t* src_f16,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad = 0, uint32_t C_out_pad = 0);
std::vector<uint16_t> pack_conv1d_weight_f32_to_bf16(const float* src_f32,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad = 0, uint32_t C_out_pad = 0);

// Exact GGML Q5_0 dequantization & lossless DQ2 repacking (0 requantization error):
//   - When compact_w5 && (K % 256 == 0): 5-bit split-plane W5-g32 (4B scale_zp, zp=bf16(16.0f))
//   - Otherwise (K % 32 == 0):           8-bit W8-g32 (optional 2B sym_zp_bf16=0x4180)
//   - Optional N_pad >= N appends zeroed trailing rows for non-multiple-of-16 vocab projections.
std::vector<float> dequantize_q5_0_to_f32(const uint8_t* raw, size_t numel);
void dequantize_q5_0_to_bf16(const uint8_t* raw, size_t numel, uint16_t* dst, float scale = 1.0f);
Dq2PackedWeight repack_q5_0_to_dq2(const uint8_t* raw, uint32_t N, uint32_t K,
                                   bool compact_w5 = true, bool compact_sym_scale = true,
                                   uint32_t N_pad = 0);

// ============================================================================
// Pure FP32 CPU Reference Helpers (for Host/G3/Board Verification)
// ============================================================================

std::vector<float> cpu_ref_conv1d(const float* x_lc, uint32_t L_in, uint32_t C_in,
                                  const float* w_kocic, uint32_t C_out,
                                  uint32_t K_w, uint32_t stride, uint32_t padding, uint32_t dilation,
                                  const float* bias, MatMulPostAct post_act);

std::vector<float> cpu_ref_audio_attn(const float* q, const float* k, const float* v,
                                      uint32_t S_q, uint32_t S_kv, uint32_t n_heads, uint32_t head_dim,
                                      float attn_scale, const float* attn_mask = nullptr,
                                      float q_scale = 1.0f, float k_scale = 1.0f);

} // namespace cv84x6
