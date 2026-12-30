#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cv84x6 {

struct Dq2MatMulConfig {
    uint32_t M = 1;               // Batch / sequence tokens (>= 1)
    uint32_t K = 1024;            // Input hidden dim (multiple of group_size)
    uint32_t N = 1024;            // Output dim (>= 1)
    uint32_t group_size = 32;     // 32 / 64 / 128 / 256 (for W6, each u32 holds 2 packed BF16 g=16 scales)
    uint32_t weight_bits = 4;     // 4 (W4), 5 (compact Q5_K), 6 (compact Q6_K), or 8 (W8)
    bool weight_signed = false;   // false = uint4/uint8 (standard dq2)
    uint16_t sym_zp_bf16 = 0;     // 0 = 4B scale_zp; non-zero (e.g. 0x4100/0x4300) = 2B scale_bf16 + LMEM expand

    // Tagged DDR addressing (defaults to Weight-as-Input Tags 4..7)
    uint8_t tag_input = 4;
    uint8_t tag_output = 5;
    uint8_t tag_scale_zp = 6;
    uint8_t tag_weight = 7;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_weight = 0;

    // Optional slot ID recorded in PatchTable (useful when chaining multiple ops)
    uint32_t patch_slot_id = 0;

    // Optional override of tile sizes (0 = auto-select optimal LMEM double-buffered tiling)
    uint32_t force_tm = 0;
    uint32_t force_tk = 0;
    uint32_t force_tn = 0;

    // Enable generic K-outer resident-Y multi-K tiling when it increases Tm (reduces weight passes & X reloads)
    bool allow_k_outer_resident_y = true;

    // Barrier message IDs (default 0x18 start, 0x18 end — matches hardware convention)
    bool emit_barriers = true;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;
    uint64_t offset_weight_hi = 0; // Optional explicit Plane-1 base for sliced W5/W6 merged weights

    // Optional per-core N-sliced weight addressing (for MoE expert-major sliced tensors)
    bool weight_per_core_sliced = false; // If true: core c reads from offset_* + c*core_stride + local_n
    uint32_t weight_lane_major_slice_n = 0; // >0: each slice is stored [16, (slice_n/16)*row_bytes] (single-K)
    uint64_t weight_core_stride = 0;
    uint64_t weight_hi_core_stride = 0;
    uint64_t scale_core_stride = 0;
    uint32_t out_n_stride = 0;     // 0 = cfg.N; >0 = full output DDR row stride
    uint32_t out_n_offset = 0;     // Starting column offset in output DDR row
    // Equal-length, independent sequences share weight loads, but their
    // reduction order must remain the same as in a single request.
    uint32_t rows_per_sequence = 0;
};

struct Dq2MatMulTilingInfo {
    uint32_t tm = 0;
    uint32_t tk = 0;
    uint32_t tn = 0;
    bool use_decode_transpose_path = false; // M == 1: W_dq @ X^T + wc_ts
    bool use_k_outer_resident_y = false;    // K-outer, N-inner with Y[tm, n_len] resident in LMEM
    bool preload_all_scale_zp = false;
    bool reuse_split_low = false;         // Alternate BF16 tiles reclaim the consumed W5/W6 low plane
    uint32_t peak_lmem_bytes_per_lane = 0;
    uint32_t core_n_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t core_n_len[kCoreNum] = {0, 0, 0, 0};
};

// Generic Multi-Projection Shared-Input Quantized MatMul (e.g. Q+K+V, GDN QKV+Z+alpha+beta)
// Loads shared X[tm, K] ONCE into LMEM and streams all projections continuously with zero inter-proj drain bubbles.
struct Dq2MultiProjSpec {
    uint32_t N = 1024;
    uint32_t group_size = 32;
    uint32_t weight_bits = 4;
    bool weight_signed = false;

    uint8_t tag_output = 4;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_weight = 9;

    uint64_t offset_output = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_weight = 0;
    uint32_t patch_slot_id = 0;

    // Optional fused F32 bias (eliminates separate bias_add DDR pass & barrier!)
    bool has_bias = false;
    uint8_t tag_bias = 9;
    uint64_t offset_bias = 0;
    uint32_t bias_slot_id = 0;
    uint64_t offset_weight_hi = 0; // Optional explicit Plane-1 base for sliced W5/W6 merged weights
    uint16_t sym_zp_bf16 = 0;      // 0 = 4B scale_zp; non-zero = 2B symmetric scale_bf16
};

struct Dq2MultiMatMulConfig {
    uint32_t M = 1;
    uint32_t K = 1024;
    uint8_t tag_input = 4;
    uint64_t offset_input = 0;
    std::vector<Dq2MultiProjSpec> projs;
    bool allow_k_outer_resident_y = true;
    bool emit_barriers = false;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;
};

// Generic Fused Dual-Projection + SwiGLU: out = silu(X @ W_gate^T) * (X @ W_up^T)
// Computed directly in LMEM per (tm, tn) tile — zero gate/up DDR traffic, zero SwiGLU barrier,
// bit-exact with unfused gate(BF16) + up(BF16) + FP32 SwiGLU -> BF16.
// Reusable across Qwen3.5, Qwen3, Llama 3, Qwen2.5, Mistral, DeepSeek, and MoE FFN experts.
struct Dq2FusedSwiGluConfig {
    uint32_t M = 1;
    uint32_t K = 1024;
    uint32_t N = 3072; // ffn_size (multiple of 64)
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    GluAct act = GluAct::Silu;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
    bool weight_signed = false;
    uint16_t gate_sym_zp_bf16 = 0;
    uint16_t up_sym_zp_bf16 = 0;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_up_weight = 0;   // 0 = reuse tag_weight (allows independent runtime relocation!)
    uint8_t tag_up_scale_zp = 0; // 0 = reuse tag_scale_zp

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_gate_w = 0;
    uint64_t offset_gate_w_hi = 0;
    uint64_t offset_gate_q = 0;
    uint64_t offset_up_w = 0;
    uint64_t offset_up_w_hi = 0;
    uint64_t offset_up_q = 0;

    uint32_t slot_gate = 0;
    uint32_t slot_up = 0;

    // Optional per-output F32 biases for gate & up projections ([N] F32)
    bool has_gate_bias = false;
    bool has_up_bias = false;
    uint8_t tag_bias = 9;
    uint64_t offset_gate_bias = 0;
    uint64_t offset_up_bias = 0;

    // Optional per-core N-sliced weight addressing (for MoE expert-major sliced tensors)
    bool weight_per_core_sliced = false;
    uint32_t gate_lane_major_slice_n = 0; // >0: gate slice is stored [16, (slice_n/16)*row_bytes]
    uint32_t up_lane_major_slice_n = 0;   // >0: up slice is stored [16, (slice_n/16)*row_bytes]
    uint64_t gate_w_core_stride = 0;
    uint64_t gate_whi_core_stride = 0;
    uint64_t gate_q_core_stride = 0;
    uint64_t up_w_core_stride = 0;
    uint64_t up_whi_core_stride = 0;
    uint64_t up_q_core_stride = 0;
    uint32_t out_n_stride = 0;
    uint32_t out_n_offset = 0;

    bool emit_barriers = false;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;

    uint32_t input_rows = 0;    // Nonzero selects rows of a shared matrix using U32 indices.
    uint64_t offset_input_indices = 0;
};

// Generic 4-Core BF16 Dense MatMul with optional F32 Bias, GELU(tanh)/GELU(erf), and Residual Add.
// Reusable across ViT (patch_embed, qkv, attn_out, fc1+GELU, fc2, merger), CLIP, Whisper, and BF16 LLMs.
enum class MatMulPostAct : uint8_t {
    None = 0,
    GeluTanh = 1, // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    GeluErf = 2,  // 0.5 * x * (1 + erf(x / sqrt(2)))
    Relu = 3,     // max(0, x)
    Sigmoid = 4,  // 1 / (1 + exp(-x))
    Silu = 5,     // x * sigmoid(x)
};

struct Bf16MatMulConfig {
    uint32_t M = 1;
    uint32_t K = 1024; // Multiple of 16
    uint32_t N = 1024; // Multiple of 16

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_weight = 9;    // Row-major [N, K] BF16
    uint8_t tag_bias = 9;      // [N] F32 (if has_bias)
    uint8_t tag_residual = 4;  // [M, N] BF16 (if fuse_residual)

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;
    uint64_t offset_residual = 0;

    bool has_bias = false;
    bool has_in_clamp = false;
    float in_clamp_min = -1e9f;
    float in_clamp_max = 1e9f;
    bool has_out_clamp = false;
    float out_clamp_min = -1e9f;
    float out_clamp_max = 1e9f;
    MatMulPostAct post_act = MatMulPostAct::None;
    bool fuse_residual = false; // If true: out = act(clamp(X @ W^T + bias)) + residual (in FP32 -> BF16)

    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_barriers = false;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;

    // Row-concatenated inputs retain the reduction order of a single item.
    uint32_t rows_per_item = 0;
    // [X,X] @ [high,low]^T with K = 2 * input_width. The input row
    // is replicated by the DMA descriptor without allocating a copy.
    bool repeat_input = false;
    // Shard M (rows) across cores instead of N (columns): eliminates N-way
    // input DDR read amplification on large-M, small-N GEMMs (e.g. high-res Conv2D).
    bool shard_m = false;
    // Optional explicit per-core row counts when shard_m == true (sum must equal M).
    std::array<uint32_t, kCoreNum> core_m_rows = {0, 0, 0, 0};
};

// Compute optimal 1/2/4-core LMEM double-buffered tiling for any (M, K, N)
Dq2MatMulTilingInfo plan_dq2_matmul_tiling(const Dq2MatMulConfig& cfg,
                                           uint32_t num_cores = kCoreNum);

// Optional two-rank output exchange. Scratch is an unused M*N BF16
// block in the output tag. If the matmul cannot pipeline its stores,
// emitted stays false and the caller performs the ordinary reduction.
struct C2cProjection {
    uint64_t scratch;
    uint32_t sequence;
    bool emitted = false;
};

// Emit a complete 1/2/4-core dq2 W4/W5/W6/W8 BF16 MatMul into an existing MultiCoreCmdBuffer
Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg);
Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg,
                                          C2cProjection* exchange);

// Emit a fused multi-projection shared-input 1/2/4-core quantized MatMul (returns peak LMEM bytes/lane)
uint32_t emit_dq2_multi_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const Dq2MultiMatMulConfig& cfg);

// Emit a fused 1/2/4-core Dual-Proj (gate + up) + SwiGLU directly in LMEM (returns peak LMEM bytes/lane)
uint32_t emit_dq2_fused_swiglu_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const Dq2FusedSwiGluConfig& cfg);

// Emit a generic 1/2/4-core BF16 Dense MatMul with optional Bias, GELU(tanh/erf), and Residual Add
uint32_t emit_bf16_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                const Bf16MatMulConfig& cfg);

// Convenience helper: generate and finalize a standalone 1/2/4-core MultiCoreCmdBuffer
MultiCoreCmdBuffer jit_dq2_matmul_4core(const Dq2MatMulConfig& cfg,
                                        Dq2MatMulTilingInfo* out_tiling = nullptr,
                                        uint32_t num_cores = kCoreNum,
                                        uint32_t core_start = 0);

// Low-level LMEM online bit-unpack + dq2 dequant for W4/W5/W6/W8/MXFP4 into BF16 dq_lmem [1, tn, 1, tk].
// Shared by jit_matmul and jit_moe (for W5/W6/MXFP4, dq_lmem temporarily aliases unpack scratch).
// When sym_zp_bf16 != 0 (W4/W8/MXFP4 symmetric 2B scale mode), q_lmem holds compact [tn, tk/group_size]
// uint16_t scale_bf16 which is expanded in-place to uint32_t (scale_bf16 << 16 | sym_zp_bf16) before dq2
// unless scale_preexpanded is true.
void emit_dequant_weight_tile_lmem(CoreCmdStream& st, uint32_t tn, uint32_t tk,
                                   uint32_t group_size, uint32_t weight_bits, bool weight_signed,
                                   uint32_t w_lo_lmem, uint32_t w_hi_lmem,
                                   uint32_t u8_q_lmem, uint32_t q_lmem, uint32_t dq_lmem,
                                   uint16_t sym_zp_bf16 = 0, bool scale_preexpanded = false,
                                   uint32_t full_k = 0);

} // namespace cv84x6
