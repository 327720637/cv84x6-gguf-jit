#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstdint>
#include <functional>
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
                                uint32_t max_bucket_tm = 64u,
                                const float* down_exps_scale = nullptr);

// EU-padded device selections. Each slot occupies eight 32-bit words.
// Only the first word of an index slot is defined.
MoeRouteResult moe_bucket_topk(const void* ids, const void* weights, uint32_t M,
                               uint32_t n_experts, uint32_t top_k, uint32_t max_bucket_tm);

// Dense row [K u32 IDs, K unnormalized FP32 probabilities, FP32 sum over E].
MoeRouteResult moe_route_selected(const void* rows, uint32_t M, const MoeRoutingParams& params,
                                  uint32_t max_bucket_tm,
                                  const float* down_exps_scale = nullptr);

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
    uint16_t sym_zp_bf16 = 0;

    bool apply_gating_on_npu = true;
    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;
    bool has_router_bias = false;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_bias = 13;
    uint8_t tag_output = 11;

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_router_bias = 0;
    uint64_t offset_output = 0;

    uint32_t patch_slot_id = 0;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;

    // Optional unbiased prefill. Instead of M*E scores write M*(2K+1) words.
    uint32_t select_k = 0;
    uint64_t offset_iota_u32 = 0; // [E] consecutive uint32_t in tag_output
};

// Emit 1/2/4-core Router MatMul (+ optional FP32 Softmax/Sigmoid) into an existing MultiCoreCmdBuffer
uint32_t emit_moe_router_4core(MultiCoreCmdBuffer& cmd_buf, const MoeRouterConfig& cfg);

// Expert-Major N-Sliced 3D MoE Weight Layout for hardware GDMA_gather (cmd_type=7, src_hstride <= 65535)
// Stores W0 as [n_slices][E][slice_n, p0_kb], optional W1 as [n_slices][E][slice_n, p1_kb],
// and Q as [n_slices][E][slice_n, ng * q_elem_bytes], where n_slices is a multiple of kCoreNum (4)
// and slice_n = N / n_slices is a multiple of kNpuNum (16). Compatible with 1/2/4-core & Prefill/CB.
struct MoeSlicedWeightLayout {
    uint32_t n_slices = 0;        // 0 = legacy per-expert contiguous; >0 = N-sliced expert-major
    uint32_t slice_n = 0;         // Rows per slice (N / n_slices, multiple of 16)
    uint32_t n_experts = 0;       // E
    uint32_t p0_kb = 0;           // Plane 0 bytes per row
    uint32_t p1_kb = 0;           // Plane 1 bytes per row (W5/W6; 0 for W4/W8)
    uint32_t ng = 0;              // K / group_size
    uint32_t q_elem_bytes = 4;    // 4 (scale_zp) or 2 (compact sym scale_bf16)

    uint64_t w0_base = 0;         // Offset of Plane 0 inside owning ION buffer
    uint64_t w0_slice_stride = 0; // align256(E * w0_exp_stride)
    uint64_t w0_exp_stride = 0;   // slice_n * p0_kb

    uint64_t w1_base = 0;         // Offset of Plane 1 (if p1_kb > 0)
    uint64_t w1_slice_stride = 0; // align256(E * w1_exp_stride)
    uint64_t w1_exp_stride = 0;   // slice_n * p1_kb

    uint64_t q_base = 0;          // Offset of scale(_zp)
    uint64_t q_slice_stride = 0;  // align256(E * q_exp_stride)
    uint64_t q_exp_stride = 0;    // slice_n * ng * q_elem_bytes

    uint64_t total_bytes = 0;     // align4096 total ION size
    bool lane_major = false;      // True: each [E] slice is stored [16, (slice_n/16) * row_bytes] for 16-lane bursts

    bool enabled() const { return n_slices > 0; }
};

// Plan universal Expert-Major N-Sliced layout for any 3D MoE tensor [N, K, E] (returns false if ineligible).
bool plan_moe_sliced_weight_layout(uint32_t N, uint32_t K, uint32_t E,
                                   uint32_t weight_bits, uint32_t group_size,
                                   uint16_t sym_zp_bf16,
                                   MoeSlicedWeightLayout& out,
                                   bool lane_major = false,
                                   uint32_t slice_mult = kCoreNum);

// On-Chip 1/2/4-Core Router MatMul + Gating + Iterative Exact Top-K + Weight Renorm (M = 1..8):
//   Single-token decode consumes selections on chip. CB reads them to bucket experts.
//   Outputs EU-padded top_idx_eu [M, top_k * 8] U32 and top_w_eu [M, top_k * 8] F32 directly to DDR scratch.
struct MoeRouterTopKConfig {
    uint32_t hidden_size = 2048; // Multiple of 16
    uint32_t n_experts = 256;    // >= 4
    uint32_t top_k = 8;          // 1 <= top_k <= n_experts

    bool weight_is_quantized = false;
    uint32_t weight_bits = 8;
    uint32_t group_size = 32;
    uint16_t sym_zp_bf16 = 0;

    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;
    bool normalize_weights = true;
    float norm_eps = 0.0f;
    float clamp_min = 6.103515625e-5f;
    float weights_scale = 1.0f;
    bool has_exp_probs_bias = false;
    bool has_router_bias = false;
    bool has_down_exps_scale = false;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_aux = 13;        // Holds static iota_u32 [E] and optional exp_probs_bias / router_bias / down_exps_scale [E] F32
    uint8_t tag_scratch = 4;     // Holds router_scores [E] F32, top_idx_eu [K*8] U32, top_w_eu [K*8] F32

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_iota_u32 = 0;
    uint64_t offset_exp_probs_bias = 0;
    uint64_t offset_router_bias = 0;
    uint64_t offset_down_exps_scale = 0;
    uint64_t offset_router_scores = 0;
    uint64_t offset_top_idx_eu = 0;
    uint64_t offset_top_w_eu = 0;

    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
    uint32_t index_scale = 1; // Scale selected IDs only after selection for strided gather views.
    bool compensated_norm = false; // Match routes previously normalized by FP64 host accumulation.
    uint32_t M = 1; // Each row owns E scores and K EU-aligned index and weight slots.
    // Optional 2-chip hardware C2C sharded router: each rank computes E/2 experts and
    // exchanges half-scores bit-exactly over C2C before Core 0 Top-K (requires M == 1, E even, BF16 weights).
    uint32_t router_shard_count = 1;
    uint32_t router_shard_rank = 0;
    uint32_t* router_c2c_seq = nullptr;
};

uint32_t emit_moe_router_topk_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const MoeRouterTopKConfig& cfg,
                                    uint16_t& msg);

// 4-Core Shared Expert Scalar Gate:
//   gate_out[m] = sigmoid(sum_k(fp32(X[m, k]) * w_gate[k]))  (FP32 [M])
struct MoeSharedGateConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of 16

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9; // F32 or BF16 [hidden_size]
    uint8_t tag_output = 4; // F32 [M]

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_output = 0;

    uint32_t patch_slot_id = 0;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
    bool weight_bf16 = false;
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

// Decode execution mode for emit_moe_ffn_decode_4core (all bit-exact FP32 accum)
enum class MoeDecodeMode : uint8_t {
    ZeroBubble = 0,     // Cross-expert flattened continuous ping-pong (4-core N-sharded, 16-lane FP32 accum)
    ExpertParallel = 1, // Each core owns k/4 complete experts (SwiGLU stays in LMEM -> zero DDR intermediate)
    Legacy = 2,         // Original per-expert loop (kept for A/B ablation)
};

// 4-Core Sparse MoE FFN for Decode (M=1):
//   Strictly reads ONLY the `slots.size()` active experts (zero full-expert scan!).
//   Supports:
//     - ZeroBubble: flattened cross-expert continuous ping-pong queue + 16-lane FP32 accum
//     - ExpertParallel: each core owns k/4 complete experts, SwiGLU stays in LMEM (0 DDR intermediate)
//     - Legacy: per-expert Phase 1 / Phase 2 baseline
struct MoeFfnDecodeConfig {
    uint32_t hidden_size = 2048; // Multiple of 64
    uint32_t ffn_exp_size = 512; // Multiple of 64
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 5;
    uint16_t gate_sym_zp = 0;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;

    std::vector<MoeDecodeExpertSlot> slots; // Active expert slots (typically top_k = 8)

    // Dynamic routing weights at (tag_routing_w, offset_routing_w):
    //   - routing_w_eu_padded == false: [slots.size()] FP32 (stride 4B)
    //   - routing_w_eu_padded == true:  [slots.size() * 8] FP32 (each slot replicated/aligned to 32B EU!)
    uint8_t tag_routing_w = 10;
    uint64_t offset_routing_w = 0;
    bool routing_w_eu_padded = false;

    // Optional Shared Expert (all in tag_shexp_weights)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t ffn_shexp_size = 512; // Multiple of 64
    uint32_t shexp_gate_bits = 8;
    uint32_t shexp_up_bits = 8;
    uint32_t shexp_down_bits = 8;
    uint16_t shexp_gate_sym_zp = 0;
    uint16_t shexp_up_sym_zp = 0;
    uint16_t shexp_down_sym_zp = 0;
    uint8_t tag_shexp_weights = 9;
    uint64_t offset_shexp_gate_w = 0;
    uint64_t offset_shexp_gate_q = 0;
    uint64_t offset_shexp_up_w = 0;
    uint64_t offset_shexp_up_q = 0;
    uint64_t offset_shexp_down_w = 0;
    uint64_t offset_shexp_down_q = 0;
    uint64_t offset_shexp_gate_inp = 0; // F32 or BF16 [hidden_size] (if has_shared_gate)

    // Activation scratch buffers in tag_act
    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;      // Input [1, hidden_size] BF16
    uint64_t offset_hidden = 0;      // Residual in/out [1, hidden_size] BF16
    uint64_t offset_out = UINT64_MAX;// Output offset (UINT64_MAX -> write to offset_hidden)
    uint64_t offset_moe_swiglu = 0;  // Scratch [slots.size(), ffn_exp_size] BF16
    uint64_t offset_shexp_swiglu = 0;// Scratch [1, ffn_shexp_size] BF16 (if has_shared_expert)
    uint64_t offset_ep_partial = 0;  // Scratch [4, hidden_size] FP32 (for ExpertParallel mode)
    bool fuse_residual_add = true;   // If true: out = hidden + moe_out (+ shexp_out)

    MoeDecodeMode decode_mode = MoeDecodeMode::ZeroBubble;
    uint32_t max_phase2_tn = 256;    // Unlock Phase 2 tile N up to 256 (or 512)

    bool emit_start_barrier = true;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
    bool shared_gate_bf16 = false;
    GluAct glu_act = GluAct::Silu;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
};

// Emit 1/2/4-core Sparse MoE FFN Decode (M=1, host-routed) into an existing MultiCoreCmdBuffer
uint32_t emit_moe_ffn_decode_4core(MultiCoreCmdBuffer& cmd_buf, const MoeFfnDecodeConfig& cfg);

// On-Chip GDMA_gather Sparse MoE FFN Decode (M=1, Zero Host-Route & 1-Launch Chaining!):
//   Reads active expert indices from DDR (top_idx_eu) into LMEM and uses hardware DMA_gather (cmd_type=7)
//   directly on Expert-Major N-Sliced DDR tensors (100% contiguous bandwidth, 0 tag-shifting).
struct MoeFfnOnChipDecodeConfig {
    uint32_t hidden_size = 2048; // Multiple of 64
    uint32_t ffn_exp_size = 512; // Multiple of 64
    uint32_t n_experts = 256;
    uint32_t top_k = 8;
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 5;
    uint16_t gate_sym_zp = 0;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;

    uint8_t tag_weights = 9;
    MoeSlicedWeightLayout gate_sliced;
    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;

    // On-chip Top-K outputs (written by emit_moe_router_topk_4core into tag_act scratch)
    uint8_t tag_routing = 4;
    uint64_t offset_top_idx_eu = 0; // [top_k * 8] U32 (32B aligned per slot)
    uint64_t offset_top_w_eu = 0;   // [top_k * 8] F32 (32B aligned per slot)

    // Optional Shared Expert (all in tag_shexp_weights)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t ffn_shexp_size = 512;
    uint32_t shexp_gate_bits = 8;
    uint32_t shexp_up_bits = 8;
    uint32_t shexp_down_bits = 8;
    uint16_t shexp_gate_sym_zp = 0;
    uint16_t shexp_up_sym_zp = 0;
    uint16_t shexp_down_sym_zp = 0;
    uint8_t tag_shexp_weights = 9;
    uint64_t offset_shexp_gate_w = 0;
    uint64_t offset_shexp_gate_q = 0;
    uint64_t offset_shexp_up_w = 0;
    uint64_t offset_shexp_up_q = 0;
    uint64_t offset_shexp_down_w = 0;
    uint64_t offset_shexp_down_q = 0;
    uint64_t offset_shexp_gate_inp = 0;

    // Activation scratch buffers in tag_act
    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;
    uint64_t offset_hidden = 0;
    uint64_t offset_out = UINT64_MAX;
    uint64_t offset_moe_swiglu = 0;
    uint64_t offset_shexp_swiglu = 0;
    bool fuse_residual_add = true;
    uint32_t max_phase2_tn = 256;

    bool emit_start_barrier = false;
    bool emit_end_barrier = true;
    bool shared_gate_bf16 = false;
    GluAct glu_act = GluAct::Silu;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
    // Optional per-expert F32 biases: gate/up [n_experts, ffn_exp_size], down [n_experts, hidden_size]
    bool has_gate_exps_bias = false;
    bool has_up_exps_bias = false;
    bool has_down_exps_bias = false;
    uint8_t tag_exps_bias = 9;
    uint64_t offset_gate_exps_bias = 0;
    uint64_t offset_up_exps_bias = 0;
    uint64_t offset_down_exps_bias = 0;
    uint64_t gate_exps_bias_stride = 0; // 0 => ffn_exp_size * 4
    uint64_t up_exps_bias_stride = 0;   // 0 => ffn_exp_size * 4
    uint32_t shexp_phase1_n_start = 0; // Columns [0..shexp_phase1_n_start) already computed (e.g., overlapped with Core 0 Top-K)
};

uint32_t emit_moe_ffn_decode_onchip_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const MoeFfnOnChipDecodeConfig& cfg,
                                          uint16_t& msg);

// Route up to eight rows together. Each row consumes its own EU-padded
// expert ids and weights, reusing the intermediate FFN scratch after a fence.
void emit_moe_routed_rows(MultiCoreCmdBuffer& cmd, const MoeRouterTopKConfig& router,
                          const MoeFfnOnChipDecodeConfig& ffn, uint16_t& msg);

// 4-Core Bucketed Sparse MoE FFN for Prefill & Continuous Batching (M >= 1):
//   1. 4-core on-NPU 16-lane Gather: norm_x[M, hidden] -> packed_in[M * top_k, hidden]
//   2. Optional Shared Expert (FusedSwiGLU + DownProj + optional Sigmoid scalar gate; can be pre-emitted statically!)
//   3. All active expert buckets' barrier-free FusedSwiGLU (with cross-bucket pipelining for small buckets)
//      -> 1 barrier -> barrier-free DownProj (with cross-bucket pipelining for small buckets)
//   4. 4-core 64-lane Vectorized Double-Buffered FP32 Weighted Scatter-Reduce + Shared Expert + ResidualAdd2
struct MoeFfnPrefillConfig {
    uint32_t M = 64;
    uint32_t hidden_size = 2048; // Multiple of 64
    uint32_t ffn_exp_size = 512; // Multiple of 64
    uint32_t group_size = 32;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 5;
    uint16_t gate_sym_zp = 0;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;

    // 3D Expert Weight Bases & Uniform Per-Expert Strides in tag_weights (legacy contiguous layout)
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

    // Optional Expert-Major N-Sliced layouts (when enabled(), overrides base_* / stride_* above)
    MoeSlicedWeightLayout gate_sliced;
    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;

    // Optional Shared Expert (in tag_weights)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t ffn_shexp_size = 512;
    uint32_t shexp_gate_bits = 8;
    uint32_t shexp_up_bits = 8;
    uint32_t shexp_down_bits = 8;
    uint16_t shexp_gate_sym_zp = 0;
    uint16_t shexp_up_sym_zp = 0;
    uint16_t shexp_down_sym_zp = 0;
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
    uint64_t offset_gather_tok = UINT64_MAX; // [M * top_k] U32 -> token in norm_x
    bool direct_gather = false; // Read normalized rows into the SwiGLU input tile without staging in DDR.
    uint64_t offset_scatter_t = UINT64_MAX;  // [top_k, M] U32 -> row in packed_out
    uint64_t offset_routing_w_t = UINT64_MAX; // Optional [top_k, M] F32 transposed routing weights for N-batched Stage 4!

    // Wave-split & optimization toggles (defaults = full single-wave with all opts ON)
    uint32_t bucket_begin = 0;         // Inclusive start index into route.buckets
    uint32_t bucket_end = UINT32_MAX;  // Exclusive end index into route.buckets
    bool emit_stage1_gather = true;    // Run Stage 1 Gather in this wave
    bool emit_shared_expert = true;    // Run Shared Expert SwiGLU+Gate+Down in this wave
    bool emit_stage4_scatter = true;   // Run Stage 4 Scatter-Reduce in this wave
    bool vectorize_scatter_64lane = true;  // 16-lane/core (64-lane total) double-buffered Scatter-Reduce
    bool cross_bucket_zero_bubble = true;  // Pipeline small buckets across expert boundaries

    bool fuse_residual_add = true;
    bool emit_start_barrier = true;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
    bool shared_gate_bf16 = false;
    bool apply_shared_gate_to_out = false; // Multiply shexp_out [M, H] by shexp_gate_f [M] in-place
    GluAct glu_act = GluAct::Silu;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
    // Optional per-expert F32 biases: gate/up [n_experts, ffn_exp_size], down [n_experts, hidden_size]
    bool has_gate_exps_bias = false;
    bool has_up_exps_bias = false;
    bool has_down_exps_bias = false;
    uint8_t tag_exps_bias = 9;
    uint64_t offset_gate_exps_bias = 0;
    uint64_t offset_up_exps_bias = 0;
    uint64_t offset_down_exps_bias = 0;
    uint64_t gate_exps_bias_stride = 0; // 0 = ffn_exp_size * 4ULL (override for merged gate_up_exps_b)
    uint64_t up_exps_bias_stride = 0;   // 0 = ffn_exp_size * 4ULL

    // Optional concurrent 2-chip C2C BF16 AllReduce overlapped inside Stage 2+3 on Core 3 GDMA + CDMA.
    // Caller guarantees target buffer is ready in DDR before launch and disjoint from MoE buffers.
    uint32_t overlap_c2c_ar_elems = 0;
    uint8_t overlap_c2c_ar_tag = 4;
    uint64_t overlap_c2c_ar_offset = 0;
    uint32_t overlap_c2c_ar_seq_base = 0;
};

// Emit static Shared Expert Prefill/CB command buffer (FusedSwiGLU + SharedGate + DownProj).
// Independent of routing so NPU can launch it immediately while CPU routes & builds Wave 1!
uint32_t emit_moe_shared_expert_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const MoeFfnPrefillConfig& cfg);

// Estimate conservative per-core BDC/GDMA byte upper bounds for pre-sizing external mapped ION buffers.
void estimate_moe_ffn_prefill_bytes(const MoeFfnPrefillConfig& cfg,
                                    const MoeRouteResult& route,
                                    std::array<size_t, kCoreNum>& out_bdc_cap,
                                    std::array<size_t, kCoreNum>& out_gdma_cap,
                                    uint32_t num_cores = kCoreNum);

// Emit 4-core Bucketed Sparse MoE FFN Prefill/CB into an existing MultiCoreCmdBuffer.
// If `finalize_in_workers` is true, each worker thread finalizes its core and invokes
// `on_core_finalized(core_id, bdc_bytes, gdma_bytes)` (ideal for parallel mapped-ION flush!).
uint32_t emit_moe_ffn_prefill_4core(
    MultiCoreCmdBuffer& cmd_buf,
    const MoeFfnPrefillConfig& cfg,
    const MoeRouteResult& route,
    bool finalize_in_workers = false,
    const std::function<void(uint32_t, size_t, size_t)>& on_core_finalized = nullptr);

// Plan scratch byte offsets inside a dedicated MoE scratch buffer (or neuron tail)
struct MoeScratchLayout {
    uint64_t packed_in = 0;     // [M * top_k, hidden] BF16 (M > 1)
    uint64_t packed_swiglu = 0; // [M * top_k, ffn_exp] BF16
    uint64_t packed_out = 0;    // max([M * top_k, hidden] BF16, [4, hidden] FP32 for EP partial)
    uint64_t ep_partial = 0;    // [4, hidden] FP32 (aliases packed_out during M=1 decode)
    uint64_t shexp_swiglu = 0;  // [M, ffn_shexp] BF16
    uint64_t shexp_out = 0;     // [M, hidden] BF16 (M > 1)
    uint64_t shexp_gate_f = 0;  // [M] F32
    uint64_t gather_tok = 0;    // [M * top_k] U32
    uint64_t scatter_t = 0;     // [top_k, M] U32
    uint64_t routing_w_t = 0;   // [top_k, M] F32 transposed routing weights for batched Stage 4
    uint64_t router_scores = 0; // [max_E] F32 on-chip router scores (M=1 1-launch)
    uint64_t top_idx_eu = 0;    // [top_k * 8] U32 on-chip Top-K indices (M=1 1-launch)
    uint64_t top_w_eu = 0;      // [top_k * 8] F32 on-chip Top-K weights (M=1 1-launch)
    uint64_t total_bytes = 0;
};

MoeScratchLayout plan_moe_scratch_layout(uint32_t M,
                                         uint32_t hidden_size,
                                         uint32_t ffn_exp_size,
                                         uint32_t top_k,
                                         uint32_t ffn_shexp_size = 0,
                                         bool reuse_input_rows = false);

} // namespace cv84x6
