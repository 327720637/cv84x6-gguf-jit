#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>

namespace cv84x6 {

// ============================================================================
// Pure C++17 4-Core Operator Instruction Generators for CV84X6
// All functions append descriptors into an existing MultiCoreCmdBuffer without
// calling finalize(), allowing full-layer / multi-layer single-launch fusion.
// ============================================================================

struct RmsNormConfig {
    uint32_t M = 1;           // Number of tokens (rows)
    uint32_t hidden = 1024;   // Hidden size (cols, multiple of 16)
    float eps = 1e-6f;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;   // F32 gamma [hidden]
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_output = 0;

    PatchRole input_role = PatchRole::None;
    PatchRole weight_role = PatchRole::Weight;
    PatchRole output_role = PatchRole::None;
    uint32_t patch_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct SwiGluConfig {
    uint32_t M = 1;
    uint32_t ffn_size = 3072; // Multiple of 64 (4 cores * 16)

    uint8_t tag_gate = 4;
    uint8_t tag_up = 4;
    uint8_t tag_output = 4;

    uint64_t offset_gate = 0;
    uint64_t offset_up = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct ResidualAddConfig {
    uint32_t M = 1;
    uint32_t hidden = 1024;   // Multiple of 64 (4 cores * 16)

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_output = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Fused 4-core QK-Norm + RoPE + KV Cache Write + GQA Online FlashAttention
//
// Core partitioning: each core owns (n_kv_heads / 4) KV heads and their
// corresponding (n_heads / 4) Q heads.
//
// Input tensors (BF16 in DDR):
//   Q: [M, n_heads * head_dim]
//   K: [M, n_kv_heads * head_dim]
//   V: [M, n_kv_heads * head_dim]
//   q_norm_w: [head_dim] F32 (if has_qk_norm)
//   k_norm_w: [head_dim] F32 (if has_qk_norm)
//   rope_cos: [M, head_dim / 2] F32 (NEOX half-split cosines)
//   rope_sin: [M, head_dim / 2] F32 (NEOX half-split sines)
//   attn_mask: [M, kv_bucket] F32 (0.0 for valid positions, -1e9 for masked)
//
// Persistent KV Cache layout (BF16 in DDR, head-major per layer):
//   K_cache: [n_kv_heads, max_seq, head_dim]
//   V_cache: [n_kv_heads, max_seq, head_dim]
//   Read uses (tag_kv_k_read, offset_kv_k_read) at base pos=0.
//   Write uses (tag_kv_k_write, offset_kv_k_write) where Tag user_addr is
//   shifted by +pos * head_dim * 2 by the runtime (zero GDMA re-upload!).
//
// Output tensor (BF16 in DDR):
//   attn_out: [M, n_heads * head_dim]
struct GqaAttentionConfig {
    uint32_t M = 1;
    uint32_t kv_bucket = 64;   // Active KV window to attend over (multiple of 64)
    uint32_t max_seq = 2048;   // Stride between KV heads in persistent KV cache
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t rotary_dim = 0;   // 0 = full head_dim; Qwen3.5 = 64 (Partial RoPE on [0..63])
    bool has_qk_norm = true;
    bool attn_output_gate = false; // Qwen3.5: q_proj outputs interleaved [Q, Gate] per head; out *= sigmoid(Gate)
    float rms_eps = 1e-6f;

    // Activation buffers (BF16)
    uint8_t tag_q = 4;
    uint8_t tag_k = 4;
    uint8_t tag_v = 4;
    uint8_t tag_out = 4;
    uint64_t offset_q = 0;
    uint64_t offset_k = 0;
    uint64_t offset_v = 0;
    uint64_t offset_out = 0;

    // QK-Norm F32 weights
    uint8_t tag_qk_norm_w = 9;
    uint64_t offset_q_norm_w = 0;
    uint64_t offset_k_norm_w = 0;
    uint32_t slot_q_norm_w = 0;
    uint32_t slot_k_norm_w = 0;

    // Persistent KV Cache (BF16)
    uint8_t tag_kv_k_read = 5;
    uint8_t tag_kv_v_read = 6;
    uint8_t tag_kv_k_write = 7;
    uint8_t tag_kv_v_write = 8;
    uint64_t offset_kv_k_read = 0;
    uint64_t offset_kv_v_read = 0;
    uint64_t offset_kv_k_write = 0;
    uint64_t offset_kv_v_write = 0;
    uint32_t slot_kv_k_read = 0;
    uint32_t slot_kv_v_read = 0;
    uint32_t slot_kv_k_write = 0;
    uint32_t slot_kv_v_write = 0;

    // RoPE cos/sin & Attention Mask (F32 in per-step dynamic buffer)
    uint8_t tag_rope_mask = 10;
    uint64_t offset_rope_cos = 0;  // [M, head_dim / 2] F32
    uint64_t offset_rope_sin = 0;  // [M, head_dim / 2] F32
    uint64_t offset_attn_mask = 0; // [M, kv_bucket] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Full 4-core GDN (Gated DeltaNet) core:
//   Causal depthwise Conv1d (k=4) + persistent ION conv_state + SiLU
//   + exp(g) = exp(neg_a * softplus(alpha + dt_bias)) + beta = sigmoid(beta_in)
//   + L2-Norm Q (scaled by 1/sqrt(head_dim)) & K
//   + Pure-FP32 LMEM-resident Gated Delta Rule with persistent ION recurrent_state [32, 128, 128]
//   + RMSNormGated(o) * silu(z) -> BF16 attn_out [M, num_v_heads * head_dim]
struct GdnCoreConfig {
    uint32_t M = 1;
    uint32_t num_k_heads = 16;
    uint32_t num_v_heads = 32;
    uint32_t head_dim = 128;
    uint32_t conv_kernel = 4;
    float rms_eps = 1e-6f;

    // Activation buffers in kTagActNeuron
    uint8_t tag_act = 4;
    uint64_t offset_qkv = 0;      // Input [M, conv_dim] BF16 (conv_dim = 2*key_dim + val_dim)
    uint64_t offset_z = 0;        // Input [M, val_dim] BF16
    uint64_t offset_alpha = 0;    // Input [M, num_v_heads] BF16
    uint64_t offset_beta = 0;     // Input [M, num_v_heads] BF16
    uint64_t offset_conv_buf = 0; // Scratch [3 + M, conv_dim] FP32 (used for M > 1)
    uint64_t offset_qkv_act = 0;  // Scratch [M, conv_dim] FP32
    uint64_t offset_gb_buf = 0;   // Scratch [2 * M, num_v_heads] FP32 (exp_g, beta)
    uint64_t offset_o_buf = 0;    // Scratch [M, val_dim] FP32
    uint64_t offset_out = 0;      // Output [M, val_dim] BF16

    // Weights in kTagLayerWeights (all FP32, patchable via PatchTable)
    uint8_t tag_weights = 9;
    uint64_t offset_conv_w = 0;   // [conv_kernel, conv_dim] FP32 (time-major)
    uint64_t offset_neg_a = 0;    // [num_v_heads] FP32 (-exp(A_log))
    uint64_t offset_dt_bias = 0;  // [num_v_heads] FP32
    uint64_t offset_ssm_norm = 0; // [head_dim] FP32
    uint32_t slot_conv_w = 0;
    uint32_t slot_neg_a = 0;
    uint32_t slot_dt_bias = 0;
    uint32_t slot_ssm_norm = 0;

    // Persistent ION states (FP32, patchable per GDN layer)
    uint8_t tag_conv_state = 14;
    uint8_t tag_rec_state = 15;
    uint64_t offset_conv_state = 0; // [conv_kernel, conv_dim] FP32
    uint64_t offset_rec_state = 0;  // [num_v_heads, head_dim, head_dim] FP32 (S_T[v, k])
    uint32_t slot_conv_state = 0;
    uint32_t slot_rec_state = 0;

    // Chunkwise WY prefill constants (uploaded once into tag_act at offset_wy_const)
    uint64_t offset_wy_const = 0;
    bool use_chunkwise_wy = true;   // Enabled automatically when use_chunkwise_wy && M > 8

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

constexpr uint32_t kGdnWyChunkSize = 64u;

struct GdnWyConstLayout {
    uint64_t tril_off = 0;      // [C, C] FP32: 1 if i >= j else 0
    uint64_t stril_off = 0;     // [C, C] FP32: 1 if i > j else 0
    uint64_t eye_off = 0;       // [C, C] FP32: 1 if i == j else 0
    uint64_t mb_off[6] = {0};   // 6 x [C, C] FP32: block-doubling masks for b = 1,2,4,8,16,32
    uint64_t last_mask_off = 0; // [1, C] FP32: 1 at index C-1, 0 elsewhere
    uint64_t total_bytes = 0;
};

GdnWyConstLayout plan_gdn_wy_const_layout(uint32_t C = kGdnWyChunkSize);
void fill_gdn_wy_constants(std::vector<uint8_t>& out_buf, uint32_t C = kGdnWyChunkSize);

// Low-level FP32 exp(x) emitted directly on a single core's LMEM
// Range-clamped to [-87, +87] for guaranteed 0 NaN/Inf and ~1.9e-6 max error.
void emit_lmem_fp32_exp(CoreCmdStream& st, uint32_t c, uint32_t w,
                        uint32_t x_addr, uint32_t out_addr,
                        uint32_t tmp0, uint32_t tmp1, uint32_t tmp2);

// Low-level FP32 sigmoid(x) = 1 / (1 + exp(-x))
void emit_lmem_fp32_sigmoid(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t x_addr, uint32_t out_addr,
                            uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3);

// Low-level FP32 softplus(x) = max(x, 0) + ln(1 + exp(-|x|)) (~2e-6 max error, 0 NaN/Inf, zero LUT)
void emit_lmem_fp32_softplus(CoreCmdStream& st, uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp2,
                             uint32_t tmp3, uint32_t tmp4);

// Emit 4-core RMSNorm (FP32 internal reduction & scale, BF16 I/O)
uint32_t emit_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const RmsNormConfig& cfg);

// Emit 4-core SwiGLU: out = silu(gate) * up (FP32 internal, BF16 I/O)
uint32_t emit_swiglu_4core(MultiCoreCmdBuffer& cmd_buf, const SwiGluConfig& cfg);

// Emit 4-core Residual Add: out = a + b (FP32 internal accumulation, BF16 I/O)
uint32_t emit_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualAddConfig& cfg);

// Emit fused 4-core QK-Norm + (Partial) NEOX RoPE + KV Cache Write + GQA Online FlashAttention (+ Output Gate)
uint32_t emit_gqa_attention_4core(MultiCoreCmdBuffer& cmd_buf, const GqaAttentionConfig& cfg);

// Emit full 4-core GDN (Gated DeltaNet) core (Conv1d + SiLU + L2Norm + Delta Rule + RMSNormGated)
uint32_t emit_gdn_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdnCoreConfig& cfg);

} // namespace cv84x6
