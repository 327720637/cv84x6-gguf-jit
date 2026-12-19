#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 4-Core Sparse MoE Operator Family for CV84X6
//   - Router MatMul + Softmax / Sigmoid gating (FP32 logits/probs on 4 cores)
//   - Exact GGML-compatible Top-K routing, weight renorm & token-to-expert bucketing
//   - Sparse MUL_MAT_ID Decode (M=1): Tag-shifted active Top-K experts ONLY
//     (zero full-expert scan, in-LMEM FP32 weighted accum, fused shared expert)
//   - Bucketed MUL_MAT_ID Prefill (M>1): 4-core on-NPU Gather + active-bucket
//     FusedSwiGLU/DownProj + 4-core FP32 Weighted Scatter-Reduce + shared expert
// ============================================================================

enum class MoeGatingFunc : uint8_t {
    Softmax = 0,       // probs = softmax(logits); topk(probs + bias); optional renorm
    Sigmoid = 1,       // probs = sigmoid(logits); topk(probs + bias); optional renorm
    SoftmaxWeight = 2, // topk(logits + bias); weights = softmax(topk_logits)
};

struct MoeRoutingParams {
    uint32_t n_experts = 0;
    uint32_t top_k = 0;
    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;
    bool normalize_weights = true;
    float norm_eps = 0.0f;            // If > 0: sum += norm_eps; else clamp(sum, clamp_min)
    float clamp_min = 6.103515625e-5f; // F16 min normal (llama.cpp default)
    float weights_scale = 1.0f;
};

struct MoeExpertBucket {
    uint32_t expert_id = 0;
    uint32_t row_offset = 0; // Start row in packed_in / packed_out [M * top_k, hidden]
    uint32_t count = 0;      // Number of tokens in this bucket (1 .. max_bucket_tm)
};

struct MoeRouteResult {
    uint32_t M = 0;
    uint32_t top_k = 0;
    // Per-(token, k) selected expert IDs and final normalized/scaled weights [M * top_k]
    std::vector<uint32_t> expert_ids;
    std::vector<float> expert_weights;
    // Token-to-expert bucket schedule (only active experts with count > 0)
    std::vector<MoeExpertBucket> buckets;
    // gather_tok[p] = input token index m in [0, M) for packed row p in [0, M * top_k)
    std::vector<uint32_t> gather_tok;
    // scatter_pos[m * top_k + k] = packed row index p for (token m, slot k)
    std::vector<uint32_t> scatter_pos;
};

// Exact GGML-compatible Top-K routing + weight normalization + token-to-expert bucketing.
// `scores_f32` has shape [M, n_experts]:
//   - If `scores_are_probs == true` (already passed through NPU Softmax or Sigmoid),
//     uses `scores_f32` directly as `probs`;
//   - If `scores_are_probs == false` (raw router logits), applies `gating_func` first.
// `exp_probs_bias` is optional [n_experts] F32 selection bias (DeepSeek-V3 style).
MoeRouteResult moe_route_tokens(const float* scores_f32,
                                uint32_t M,
                                const MoeRoutingParams& params,
                                bool scores_are_probs = false,
                                const float* exp_probs_bias = nullptr,
                                uint32_t max_bucket_tm = 64u);

// 4-Core Router Linear + Optional Softmax / Sigmoid Gating:
//   Input:  X [M, hidden] BF16 at (tag_input, offset_input)
//   Weight: W_router [n_experts, hidden] BF16 (when !weight_is_quantized) or dq2 quantized
//   Output: scores [M, n_experts] FP32 at (tag_output, offset_output)
//   When apply_gating_on_npu == true and gating_func is Softmax or Sigmoid, computes
//   exact FP32 softmax / sigmoid across all n_experts on NPU before storing!
struct MoeRouterConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of 16
    uint32_t n_experts = 256;    // >= 4 (typically 8, 16, 64, 128, 256)

    bool weight_is_quantized = false;
    uint32_t weight_bits = 8;
    uint32_t group_size = 32;

    bool apply_gating_on_npu = true;
    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_output = 11;

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_output = 0;

    uint32_t patch_slot_id = 0;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Emit 4-core Router MatMul (+ optional FP32 Softmax/Sigmoid) into an existing MultiCoreCmdBuffer
uint32_t emit_moe_router_4core(MultiCoreCmdBuffer& cmd_buf, const MoeRouterConfig& cfg);

// 4-Core Shared Expert Scalar Gate:
//   gate_out[m] = sigmoid(sum_k(fp32(X[m, k]) * w_gate[k]))  (FP32 [M])
struct MoeSharedGateConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of 16

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9; // F32 [hidden_size]
    uint8_t tag_output = 4; // F32 [M]

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_output = 0;

    uint32_t patch_slot_id = 0;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_moe_shared_gate_4core(MultiCoreCmdBuffer& cmd_buf, const MoeSharedGateConfig& cfg);

// Per-expert tag/offset descriptor for Decode (M=1) sparse MUL_MAT_ID
struct MoeDecodeExpertSlot {
    uint8_t tag_gate_w = 16;
    uint8_t tag_gate_q = 16;
    uint8_t tag_up_w = 16;
    uint8_t tag_up_q = 16;
    uint8_t tag_down_w = 24;
    uint8_t tag_down_q = 24;

    uint64_t offset_gate_w = 0;
    uint64_t offset_gate_q = 0;
    uint64_t offset_up_w = 0;
    uint64_t offset_up_q = 0;
    uint64_t offset_down_w = 0;
    uint64_t offset_down_q = 0;
};

// 4-Core Sparse MoE FFN for Decode (M=1):
//   Strictly reads ONLY the `slots.size()` active experts (zero full-expert scan!).
//   Runs all active experts' FusedSwiGLU (+ optional shared expert) barrier-free,
//   then all DownProjs with in-LMEM FP32 weighted accumulation + optional gated
//   shared expert + optional ResidualAdd2 into `hidden_out`.
struct MoeFfnDecodeConfig {
    uint32_t hidden_size = 2048; // Multiple of 64
    uint32_t ffn_exp_size = 512; // Multiple of 64
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 5;

    std::vector<MoeDecodeExpertSlot> slots; // Active expert slots (typically top_k = 8)

    // Dynamic routing weights [slots.size()] FP32 at (tag_routing_w, offset_routing_w)
    uint8_t tag_routing_w = 10;
    uint64_t offset_routing_w = 0;

    // Optional Shared Expert (all in tag_shexp_weights)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t ffn_shexp_size = 512; // Multiple of 64
    uint32_t shexp_gate_bits = 8;
    uint32_t shexp_up_bits = 8;
    uint32_t shexp_down_bits = 8;
    uint8_t tag_shexp_weights = 9;
    uint64_t offset_shexp_gate_w = 0;
    uint64_t offset_shexp_gate_q = 0;
    uint64_t offset_shexp_up_w = 0;
    uint64_t offset_shexp_up_q = 0;
    uint64_t offset_shexp_down_w = 0;
    uint64_t offset_shexp_down_q = 0;
    uint64_t offset_shexp_gate_inp = 0; // F32 [hidden_size] (if has_shared_gate)

    // Activation scratch buffers in tag_act
    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;     // Input [1, hidden_size] BF16
    uint64_t offset_hidden = 0;     // Residual in/out [1, hidden_size] BF16
    uint64_t offset_moe_swiglu = 0; // Scratch [slots.size(), ffn_exp_size] BF16
    uint64_t offset_shexp_swiglu = 0; // Scratch [1, ffn_shexp_size] BF16 (if has_shared_expert)
    bool fuse_residual_add = true;  // If true: hidden = hidden + moe_out (+ shexp_out)

    bool emit_start_barrier = true;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

// Emit 4-core Sparse MoE FFN Decode (M=1) into an existing MultiCoreCmdBuffer
uint32_t emit_moe_ffn_decode_4core(MultiCoreCmdBuffer& cmd_buf, const MoeFfnDecodeConfig& cfg);

// 4-Core Bucketed Sparse MoE FFN for Prefill (M >= 1):
//   1. 4-core on-NPU Gather: norm_x[M, hidden] -> packed_in[M * top_k, hidden]
//   2. Optional Shared Expert (FusedSwiGLU + DownProj + optional Sigmoid scalar gate)
//   3. All active expert buckets' barrier-free FusedSwiGLU -> 1 barrier -> barrier-free DownProj
//   4. 4-core FP32 Weighted Scatter-Reduce + optional gated Shared Expert + ResidualAdd2
struct MoeFfnPrefillConfig {
    uint32_t M = 64;
    uint32_t hidden_size = 2048; // Multiple of 64
    uint32_t ffn_exp_size = 512; // Multiple of 64
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 5;

    // 3D Expert Weight Bases & Uniform Per-Expert Strides in tag_weights
    uint8_t tag_weights = 9;
    uint64_t base_gate_w = 0;
    uint64_t base_gate_q = 0;
    uint64_t stride_gate = 0;
    uint64_t base_up_w = 0;
    uint64_t base_up_q = 0;
    uint64_t stride_up = 0;
    uint64_t base_down_w = 0;
    uint64_t base_down_q = 0;
    uint64_t stride_down = 0;

    // Optional Shared Expert (in tag_weights)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t ffn_shexp_size = 512;
    uint32_t shexp_gate_bits = 8;
    uint32_t shexp_up_bits = 8;
    uint32_t shexp_down_bits = 8;
    uint64_t offset_shexp_gate_w = 0;
    uint64_t offset_shexp_gate_q = 0;
    uint64_t offset_shexp_up_w = 0;
    uint64_t offset_shexp_up_q = 0;
    uint64_t offset_shexp_down_w = 0;
    uint64_t offset_shexp_down_q = 0;
    uint64_t offset_shexp_gate_inp = 0; // F32 [hidden_size]

    // Activation scratch buffers in tag_act
    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;       // Input [M, hidden] BF16
    uint64_t offset_hidden = 0;       // Residual in/out [M, hidden] BF16
    uint64_t offset_packed_in = 0;    // Scratch [M * top_k, hidden] BF16
    uint64_t offset_packed_swiglu = 0;// Scratch [M * top_k, ffn_exp_size] BF16
    uint64_t offset_packed_out = 0;   // Scratch [M * top_k, hidden] BF16
    uint64_t offset_shexp_swiglu = 0; // Scratch [M, ffn_shexp_size] BF16
    uint64_t offset_shexp_out = 0;    // Scratch [M, hidden] BF16
    uint64_t offset_shexp_gate_f = 0; // Scratch [M] F32

    bool fuse_residual_add = true;
    bool emit_start_barrier = true;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

// Emit 4-core Bucketed Sparse MoE FFN Prefill into an existing MultiCoreCmdBuffer
uint32_t emit_moe_ffn_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const MoeFfnPrefillConfig& cfg,
                                    const MoeRouteResult& route);

// Plan scratch byte offsets inside a dedicated MoE scratch buffer (or neuron tail)
struct MoeScratchLayout {
    uint64_t packed_in = 0;     // [M * top_k, hidden] BF16 (M > 1)
    uint64_t packed_swiglu = 0; // [M * top_k, ffn_exp] BF16
    uint64_t packed_out = 0;    // [M * top_k, hidden] BF16 (M > 1)
    uint64_t shexp_swiglu = 0;  // [M, ffn_shexp] BF16
    uint64_t shexp_out = 0;     // [M, hidden] BF16 (M > 1)
    uint64_t shexp_gate_f = 0;  // [M] F32
    uint64_t total_bytes = 0;
};

MoeScratchLayout plan_moe_scratch_layout(uint32_t M,
                                         uint32_t hidden_size,
                                         uint32_t ffn_exp_size,
                                         uint32_t top_k,
                                         uint32_t ffn_shexp_size = 0);

} // namespace cv84x6
