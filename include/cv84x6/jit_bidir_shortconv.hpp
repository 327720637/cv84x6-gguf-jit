#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core Primitives for:
//   1. Bidirectional Encoder Family (non-causal 2D-masked FlashAttention,
//      optional QK-Norm RMS/LayerNorm, optional NORMAL/NEOX RoPE,
//      plain MLP unary activations, fused split-GLU, L2 normalize)
//   2. Gated Causal Short Convolution (shortconv with multi-stream state ring)
//   3. Parallel Dense + Sparse MoE Dual-Branch FFN (reusing 1-Launch GDMA_gather)
// All functions append descriptors into MultiCoreCmdBuffer without finalize().
// ============================================================================

enum class UnaryActKind : uint8_t {
    GeluTanh = 0,
    GeluErf = 1,
    Silu = 2,
    Relu = 3,
    Tanh = 4,
};

enum class BidirNormKind : uint8_t {
    None = 0,
    RmsNorm = 1,
    LayerNorm = 2,
};

// 1/2/4-Core Bidirectional Multi-Head / GQA Online FlashAttention
// Supports arbitrary S >= 1, real 2D F32 mask [S, kv_bucket] (batch separation,
// padding, symmetric SWA — never assumes causal upper-triangular mask),
// optional QK-Norm (RMSNorm or LayerNorm), and optional RoPE (NEOX or NORMAL).
struct BidirAttentionConfig {
    uint32_t S = 64;               // Sequence length (total tokens in batch, >= 1)
    uint32_t n_heads = 12;         // Query heads
    uint32_t n_kv_heads = 12;      // KV heads (n_heads % n_kv_heads == 0)
    uint32_t head_dim = 64;        // Head dimension (multiple of 16)
    uint32_t rotary_dim = 0;       // 0 = full head_dim (when apply_rope == true)
    float attn_scale = 0.0f;       // 0.0 = 1 / sqrt(head_dim)

    bool qkv_planar = false;       // false: interleaved [S, q_dim + 2*kv_dim]; true: separate Q/K/V slabs
    bool apply_rope = false;       // true: apply RoPE to Q and K
    bool rope_interleaved = false; // false: NEOX half-split; true: NORMAL adjacent pairs

    BidirNormKind qk_norm = BidirNormKind::None;
    bool qk_norm_has_bias = false; // Only when qk_norm == LayerNorm
    float qk_norm_eps = 1e-6f;
    bool has_v_norm = false;       // Optional unweighted per-head RMSNorm on V
    float v_norm_eps = 1e-6f;

    uint8_t tag_act = 4;
    uint64_t offset_q = 0;         // [S, q_dim] (planar) or [S, q_dim + 2*kv_dim] (interleaved) BF16
    uint64_t offset_k = 0;         // [S, kv_dim] BF16 (used when qkv_planar == true)
    uint64_t offset_v = 0;         // [S, kv_dim] BF16 (used when qkv_planar == true)
    uint64_t offset_k_scratch = 0; // Scratch [n_kv_heads, kv_bucket, head_dim] BF16
    uint64_t offset_v_scratch = 0; // Scratch [n_kv_heads, kv_bucket, head_dim] BF16
    uint64_t offset_out = 0;       // Output [S, n_heads * head_dim] BF16

    uint8_t tag_qk_norm_w = 9;
    uint64_t offset_q_norm_w = 0;  // F32 [head_dim]
    uint64_t offset_q_norm_b = 0;  // F32 [head_dim] (optional)
    uint64_t offset_k_norm_w = 0;  // F32 [head_dim]
    uint64_t offset_k_norm_b = 0;  // F32 [head_dim] (optional)

    uint8_t tag_rope_mask = 10;
    uint64_t offset_rope_cos = 0;  // [S, rotary_dim / 2] F32
    uint64_t offset_rope_sin = 0;  // [S, rotary_dim / 2] F32
    uint64_t offset_attn_mask = 0; // [S, kv_bucket] F32 or [n_heads, S, kv_bucket] F32 (0.0 visible, -1e9 masked)
    uint64_t attn_mask_head_stride = 0; // Byte stride between adjacent heads' masks (0 = broadcast 2D mask across heads)

    // Optional streaming KV prefix (total KV length S_kv = kv_prefix + S):
    //   Pre-rotated K_prefix / V_prefix live as planar [kv_prefix, n_kv_heads * head_dim] BF16
    //   at (tag_kv_state, offset_k_state_in / offset_v_state_in).
    //   When write_kv_state_out == true, trailing kv_prefix rows [S .. S + kv_prefix) of
    //   [K_prefix | K_new] and [V_prefix | V_new] are written back in planar layout.
    uint32_t kv_prefix = 0;
    bool write_kv_state_out = false;
    uint8_t tag_kv_state = 4;
    uint64_t offset_k_state_in = 0;
    uint64_t offset_v_state_in = 0;
    uint64_t offset_k_state_out = 0;
    uint64_t offset_v_state_out = 0;

    // Optional per-head sigmoid gate on attention output:
    //   gate logits [S, attn_gate_stride] BF16 in tag_act (attn_gate_stride == 0 -> n_heads).
    bool has_attn_gate = false;
    uint64_t offset_attn_gate = 0;
    uint32_t attn_gate_stride = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
    uint16_t kv_ready_msg_id = 0x1A; // Used only when n_kv_heads < num_cores (shared KV sync)
};

// Query padded kv_bucket (multiple of B_kv) and KV block size B_kv for BidirAttentionConfig
void plan_bidir_attention_scratch(uint32_t S, uint32_t head_dim,
                                  uint32_t& out_kv_bucket, uint32_t& out_b_kv);

// Emit 1/2/4-core Bidirectional FlashAttention with arbitrary 2D F32 mask
uint32_t emit_bidir_attention_4core(MultiCoreCmdBuffer& cmd_buf, const BidirAttentionConfig& cfg);

// 1/2/4-Core Elementwise Unary Activation on [M, N] BF16 (FP32 internal)
struct UnaryActConfig {
    uint32_t M = 1;
    uint32_t N = 1024;
    UnaryActKind kind = UnaryActKind::GeluTanh;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_unary_act_4core(MultiCoreCmdBuffer& cmd_buf, const UnaryActConfig& cfg);

// 1/2/4-Core Split-GLU on fused [M, 2 * ffn_size] BF16 -> [M, ffn_size] BF16 (FP32 internal)
// Matches GGML unary ggml_glu(x, nullptr, op, swapped):
//   gate = swapped ? x[:, ffn..2*ffn) : x[:, 0..ffn)
//   up   = swapped ? x[:, 0..ffn)     : x[:, ffn..2*ffn)
//   out  = act(gate) * up
struct SplitGluConfig {
    uint32_t M = 1;
    uint32_t ffn_size = 1024;
    GluAct act = GluAct::GeluErf;
    bool swapped = false;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_split_glu_4core(MultiCoreCmdBuffer& cmd_buf, const SplitGluConfig& cfg);

// 1/2/4-Core Row-Wise L2 Normalization on [M, hidden] BF16 (FP32 internal):
//   out[m, :] = in[m, :] / sqrt(max(sum_j in[m, j]^2, eps^2))
struct L2NormConfig {
    uint32_t M = 1;
    uint32_t hidden = 768;
    float eps = 1e-12f;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_l2_norm_4core(MultiCoreCmdBuffer& cmd_buf, const L2NormConfig& cfg);

// 1/2/4-Core Gated Causal Short Convolution (shortconv):
//   Input bcx: [M, 3 * hidden] BF16 (M = n_seqs * n_seq_tokens)
//     For each token t in sequence s: b = bcx[m, 0..H), c = bcx[m, H..2H), x = bcx[m, 2H..3H)
//   State conv_state: per-sequence [d_conv, hidden] FP32 (time-major, d_conv = conv_kernel - 1)
//     at (tag_conv_state, offset_conv_state + s * conv_state_slot_stride)
//   Weight conv_w: [conv_kernel, hidden] FP32 (time-major)
//   Computation (pure FP32 internal):
//     bx[t] = b[t] * x[t]
//     conv_out[t] = sum_{k=0}^{conv_kernel-1} bx_ext[t + k] * conv_w[k]
//     out[t] = bf16(c[t] * conv_out[t])
//     conv_state_new[0..d_conv-1] = last d_conv rows of bx_ext
struct GatedShortConvConfig {
    uint32_t hidden = 2048;       // Multiple of (num_cores * 16)
    uint32_t conv_kernel = 3;     // L_cache in [2..8], d_conv = conv_kernel - 1
    uint32_t n_seqs = 1;          // Active sequence streams
    uint32_t n_seq_tokens = 1;    // Tokens per sequence (M = n_seqs * n_seq_tokens)
    bool has_state = true;        // False = stateless causal conv from zero state

    uint8_t tag_act = 4;
    uint64_t offset_bcx = 0;      // Input [M, 3 * hidden] BF16
    uint64_t offset_out = 0;      // Output [M, hidden] BF16

    uint8_t tag_weights = 9;
    uint64_t offset_conv_w = 0;   // [conv_kernel, hidden] FP32 (time-major)
    PatchRole conv_w_role = PatchRole::Weight;
    uint32_t slot_conv_w = 0;

    uint8_t tag_conv_state = 14;
    uint64_t offset_conv_state = 0;        // Base of layer's [n_cells, d_conv, hidden] FP32
    uint64_t conv_state_slot_stride = 0;   // Byte stride between adjacent sequence slots
    PatchRole conv_state_role = PatchRole::Custom;
    uint32_t slot_conv_state = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_gated_shortconv_4core(MultiCoreCmdBuffer& cmd_buf, const GatedShortConvConfig& cfg);

// 1/2/4-Core Gated Depthwise Spatial 2D Convolution (Hybrid Vision Conv2D block):
//   Input proj: [grid_h * grid_w, 3 * hidden] BF16 (raster-scan [y, x, c])
//     first = proj[..., 0..H), middle = proj[..., H..2H), third = proj[..., 2H..3H)
//   Weight conv_w: [kh * kw, hidden] FP32 (tap-major [ky * kw + kx, ch], optional)
//   Computation (pure FP32 internal, stride=1, symmetric zero-pad = floor(k/2)):
//     gated[y, x, c]    = fp32(first[y, x, c]) * fp32(third[y, x, c])
//     conv_out[y, x, c] = has_spatial_conv ? sum_{ky,kx} conv_w[ky,kx,c] * gated_pad[y+ky-py, x+kx-px, c]
//                                          : gated[y, x, c]
//     out[y, x, c]      = bf16(fp32(middle[y, x, c]) * conv_out[y, x, c])
struct GatedConv2dDwConfig {
    uint32_t grid_h = 32;
    uint32_t grid_w = 32;
    uint32_t hidden = 1024;       // Multiple of (num_cores * 16)
    uint32_t kh = 3;              // Odd spatial kernel height (1..5), pad_y = kh / 2
    uint32_t kw = 3;              // Odd spatial kernel width  (1..5), pad_x = kw / 2
    bool has_spatial_conv = true; // False skips spatial conv (out = middle * first * third)

    uint8_t tag_act = 4;
    uint64_t offset_proj = 0;     // Input  [grid_h * grid_w, 3 * hidden] BF16
    uint64_t offset_out = 0;      // Output [grid_h * grid_w, hidden] BF16

    uint8_t tag_weights = 18;
    uint64_t offset_conv_w = 0;   // [kh * kw, hidden] FP32 (tap-major)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_gated_conv2d_dw_4core(MultiCoreCmdBuffer& cmd_buf, const GatedConv2dDwConfig& cfg);

// 1/2/4-Core 2x2 Spatial Block Interleave (S2S GDMA only, zero TIU):
//   Input:  [grid_h, grid_w, hidden] BF16 (raster-scan)
//   Output: [grid_h / 2, grid_w / 2, 2, 2, hidden] BF16 (2x2 spatial blocks of 4*hidden)
struct VitSpatialInterleave2x2Config {
    uint32_t grid_h = 32;         // Even >= 2
    uint32_t grid_w = 32;         // Even >= 2
    uint32_t hidden = 1024;       // Multiple of 16, 2 * hidden <= 65535

    uint8_t tag_input = 4;
    uint64_t offset_input = 0;
    uint8_t tag_output = 4;
    uint64_t offset_output = 0;   // Must not overlap input range

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

void emit_vit_spatial_interleave_2x2_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const VitSpatialInterleave2x2Config& cfg);

// 1/2/4-Core Parallel Dense + Sparse MoE Dual-Branch FFN acting on the same residual input:
//   Dense branch:  [PreNorm1] -> Dense GLU FFN (Silu/GeluTanh/GeluErf) -> [PostNorm1] -> dense_out
//   MoE branch:    [PreNorm2] -> [RouterNorm] -> On-chip Top-K + 1-Launch GDMA_gather Sparse MoE -> [PostNorm2] -> moe_out
//   Combine:       combined = dense_out + moe_out -> [CombinedPostNorm] -> out = residual + combined
struct ParallelDenseMoeConfig {
    uint32_t hidden_size = 2048;   // Multiple of 64
    uint32_t dense_ffn_size = 512; // Multiple of 64
    uint32_t moe_ffn_size = 512;   // Multiple of 64
    uint32_t n_experts = 16;
    uint32_t top_k = 4;
    uint32_t group_size = 32;

    // Dense branch quantization & activation
    uint32_t dense_gate_bits = 4;
    uint32_t dense_up_bits = 4;
    uint32_t dense_down_bits = 4;
    uint16_t dense_gate_sym_zp = 0;
    uint16_t dense_up_sym_zp = 0;
    uint16_t dense_down_sym_zp = 0;
    GluAct dense_glu_act = GluAct::GeluTanh;

    // Sparse MoE branch quantization & activation (reuses Expert-Major N-Sliced GDMA_gather layout)
    uint32_t moe_gate_bits = 4;
    uint32_t moe_up_bits = 4;
    uint32_t moe_down_bits = 4;
    uint16_t moe_gate_sym_zp = 0;
    uint16_t moe_up_sym_zp = 0;
    uint16_t moe_down_sym_zp = 0;
    GluAct moe_glu_act = GluAct::GeluTanh;

    MoeSlicedWeightLayout moe_gate_sliced;
    MoeSlicedWeightLayout moe_up_sliced;
    MoeSlicedWeightLayout moe_down_sliced;

    // Router config
    bool router_weight_quantized = false;
    uint32_t router_bits = 8;
    uint16_t router_sym_zp = 0;
    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;
    bool normalize_weights = true;
    float norm_eps = 0.0f;
    float clamp_min = 6.103515625e-5f;
    float weights_scale = 1.0f;
    bool has_exp_probs_bias = false;

    // Independent branch norms (all optional)
    bool has_dense_pre_norm = true;
    float dense_pre_norm_eps = 1e-6f;
    bool has_dense_post_norm = false;
    float dense_post_norm_eps = 1e-6f;

    bool has_moe_pre_norm = true;
    bool moe_shares_dense_pre_norm = false;
    float moe_pre_norm_eps = 1e-6f;
    bool has_moe_post_norm = false;
    float moe_post_norm_eps = 1e-6f;

    bool has_router_pre_norm = false; // Separate RMSNorm(attn_out, router_scale_w, eps, weight_scale)
    bool router_pre_norm_has_weight = true;
    float router_pre_norm_eps = 1e-6f;
    float router_in_scale = 1.0f;

    bool has_combined_post_norm = false;
    float combined_post_norm_eps = 1e-6f;
    bool fuse_residual_add = true;

    // Weight offsets in tag_weights
    uint8_t tag_weights = 9;
    uint8_t tag_aux = 13;
    uint64_t offset_dense_pre_norm_w = 0;
    uint64_t offset_dense_gate_w = 0, offset_dense_gate_q = 0;
    uint64_t offset_dense_up_w = 0, offset_dense_up_q = 0;
    uint64_t offset_dense_down_w = 0, offset_dense_down_q = 0;
    uint64_t offset_dense_post_norm_w = 0;

    uint64_t offset_moe_pre_norm_w = 0;
    uint64_t offset_router_pre_norm_w = 0;
    uint64_t offset_router_w = 0, offset_router_q = 0;
    uint64_t offset_iota_u32 = 0;
    uint64_t offset_exp_probs_bias = 0;
    uint64_t offset_moe_post_norm_w = 0;
    uint64_t offset_combined_post_norm_w = 0;

    // Activation scratch offsets in tag_act
    uint8_t tag_act = 4;
    uint64_t offset_residual_in = 0;  // [1, hidden] BF16
    uint64_t offset_hidden_out = 0;   // [1, hidden] BF16 (may alias offset_residual_in)
    uint64_t offset_norm_dense = 0;   // [1, hidden] BF16
    uint64_t offset_norm_moe = 0;     // [1, hidden] BF16
    uint64_t offset_router_in = 0;    // [1, hidden] BF16
    uint64_t offset_dense_gate = 0;   // [1, dense_ffn] BF16
    uint64_t offset_dense_up = 0;     // [1, dense_ffn] BF16
    uint64_t offset_dense_act = 0;    // [1, dense_ffn] BF16
    uint64_t offset_dense_out = 0;    // [1, hidden] BF16
    uint64_t offset_moe_act = 0;      // [top_k, moe_ffn] BF16
    uint64_t offset_moe_out = 0;      // [1, hidden] BF16
    uint64_t offset_router_scores = 0;// [n_experts] FP32
    uint64_t offset_top_idx_eu = 0;   // [top_k * 8] U32
    uint64_t offset_top_w_eu = 0;     // [top_k * 8] FP32

    bool emit_end_barrier = true;
};

uint32_t emit_parallel_dense_moe_4core(MultiCoreCmdBuffer& cmd_buf,
                                       const ParallelDenseMoeConfig& cfg,
                                       uint16_t& msg);

// 1/2/4-Core Channel-Wise Linear Interpolation (Lerp):
//   out[m, ch] = bf16(fp32(y_conv[m, ch]) + (fp32(y_attn[m, ch]) - fp32(y_conv[m, ch])) * mix_w[ch])
struct LocalMixLerpConfig {
    uint32_t M = 1;
    uint32_t hidden = 768;       // Multiple of (num_cores * 16)

    uint8_t tag_act = 4;
    uint64_t offset_y_attn = 0;  // [M, hidden] BF16
    uint64_t offset_y_conv = 0;  // [M, hidden] BF16
    uint64_t offset_out = 0;     // [M, hidden] BF16 (may alias offset_y_attn or offset_y_conv)

    uint8_t tag_weights = 9;
    uint64_t offset_mix_w = 0;   // [hidden] FP32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_local_mix_lerp_4core(MultiCoreCmdBuffer& cmd_buf, const LocalMixLerpConfig& cfg);

// 1/2/4-Core Gated Cross-Layer Value Residual:
//   Input z:      [M, z_stride] BF16 (z_stride >= n_kv * (1 + n_kv_0))
//   Input v_in:   [M, n_kv * head_dim] BF16
//   Input v0:     [M, n_kv_0 * head_dim] BF16 (anchor layer raw V projection)
//   Weight lambda:[n_kv, n_kv_0] FP32 (row-major: head g, anchor head h)
//   Output v_out: [M, n_kv * head_dim] BF16 (may alias v_in)
//   Computation (FP32 internal):
//     gate[m, g]     = gate_scale * sigmoid(z[m, g] * z_scale)
//     mix[m, g, h]   = tanh(z[m, n_kv + g * n_kv_0 + h] * z_scale) + lambda[g, h]
//     v_out[m, g, d] = bf16(gate[m, g] * v_in[m, g, d] + sum_{h=0..n_kv_0-1} mix[m, g, h] * v0[m, h, d])
struct ValueResidualConfig {
    uint32_t M = 1;
    uint32_t n_kv = 12;
    uint32_t n_kv_0 = 12;
    uint32_t head_dim = 64;      // Multiple of 16
    uint32_t z_stride = 156;     // Row stride of z in BF16 elements (>= n_kv * (1 + n_kv_0))
    float z_scale = 1.0f;
    float gate_scale = 2.0f;

    uint8_t tag_act = 4;
    uint64_t offset_v_in = 0;    // [M, n_kv * head_dim] BF16
    uint64_t offset_v0 = 0;      // [M, n_kv_0 * head_dim] BF16
    uint64_t offset_z = 0;       // [M, z_stride] BF16
    uint64_t offset_v_out = 0;   // [M, n_kv * head_dim] BF16

    uint8_t tag_lambda = 9;
    uint64_t offset_lambda = 0;  // [n_kv, n_kv_0] FP32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_value_residual_4core(MultiCoreCmdBuffer& cmd_buf, const ValueResidualConfig& cfg);

// Pure CPU FP32 reference helpers for unit testing & G3 ISA emulation verification
void cpu_ref_bidir_attention(const float* q, const float* k, const float* v,
                             const float* mask_f32, uint32_t S, uint32_t kv_bucket,
                             uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                             float scale, float* out);

void cpu_ref_gated_shortconv(const float* bcx, const float* conv_w_time_major,
                             float* conv_state_time_major,
                             uint32_t hidden, uint32_t conv_kernel,
                             uint32_t n_seqs, uint32_t n_seq_tokens,
                             bool has_state, float* out);

void cpu_ref_gated_conv2d_dw(const float* proj, const float* conv_w_tap_major,
                             uint32_t grid_h, uint32_t grid_w, uint32_t hidden,
                             uint32_t kh, uint32_t kw, bool has_spatial_conv,
                             float* out);

void cpu_ref_local_mix_lerp(const float* y_attn, const float* y_conv, const float* mix_w,
                            uint32_t M, uint32_t hidden, float* out);

void cpu_ref_value_residual(const float* v_in, const float* v0, const float* z, const float* lambda,
                            uint32_t M, uint32_t n_kv, uint32_t n_kv_0, uint32_t head_dim,
                            uint32_t z_stride, float z_scale, float gate_scale, float* v_out);

} // namespace cv84x6
