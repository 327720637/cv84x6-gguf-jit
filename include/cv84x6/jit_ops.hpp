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
    bool has_qk_norm = true;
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

// Low-level FP32 exp(x) emitted directly on a single core's LMEM
// Range-clamped to [-87, +87] for guaranteed 0 NaN/Inf and ~1.9e-6 max error.
void emit_lmem_fp32_exp(CoreCmdStream& st, uint32_t c, uint32_t w,
                        uint32_t x_addr, uint32_t out_addr,
                        uint32_t tmp0, uint32_t tmp1, uint32_t tmp2);

// Emit 4-core RMSNorm (FP32 internal reduction & scale, BF16 I/O)
uint32_t emit_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const RmsNormConfig& cfg);

// Emit 4-core SwiGLU: out = silu(gate) * up (FP32 internal, BF16 I/O)
uint32_t emit_swiglu_4core(MultiCoreCmdBuffer& cmd_buf, const SwiGluConfig& cfg);

// Emit 4-core Residual Add: out = a + b (FP32 internal accumulation, BF16 I/O)
uint32_t emit_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualAddConfig& cfg);

// Emit fused 4-core QK-Norm + NEOX RoPE + KV Cache Write + GQA Online FlashAttention
uint32_t emit_gqa_attention_4core(MultiCoreCmdBuffer& cmd_buf, const GqaAttentionConfig& cfg);

} // namespace cv84x6
