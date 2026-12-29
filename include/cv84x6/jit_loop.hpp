#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core Primitives for Loop Transformer Family
//   1. Per-head L2-Norm Clip (+ optional per-head scale & per-token log tau)
//      and unweighted per-head RMSNorm
//   2. Attention-over-Depth Residual Mixing (attn_res & cross-pass msg_query)
//   3. Low-Rank Loop Controller Blend: (1 - tanh(forget)) * cur + tanh(gain) * msg
//   4. Residual Causal Short Convolution with optional per-head dynamic taps
//   5. NoPE GQA Online FlashAttention with indexed relative-position bias,
//      per-query sink projection, zero sink, and fused sigmoid output gating
//   6. Sparse MoE FFN with SiTU activation (beta*tanh(g/beta)*sig(g) * lb*tanh(u/lb)),
//      merged gate_up_exps + per-expert FP32 gate_up_scale, and lossless NVFP4 support
// All emitters append into MultiCoreCmdBuffer without calling finalize().
// ============================================================================

struct L2ClipConfig {
    uint32_t M = 1;
    uint32_t n_heads = 24;
    uint32_t head_dim = 128; // Multiple of 16
    float threshold = 22.6274166f;
    bool is_rms_norm = false; // True: unweighted per-head RMSNorm(x, rms_eps) instead of L2 clip
    float rms_eps = 1e-6f;
    bool has_scale = false;   // Optional per-(head, dim) F32 scale [n_heads, head_dim]
    bool has_tau = false;     // Optional per-token F32 scalar multiplier [M]

    uint8_t tag_act = 4;
    uint64_t offset_in = 0;   // [M, n_heads * head_dim] BF16
    uint64_t offset_out = 0;  // [M, n_heads * head_dim] BF16 (may alias offset_in)

    uint8_t tag_aux = 13;
    uint64_t offset_scale = 0; // [n_heads, head_dim] F32

    uint8_t tag_dyn = 10;
    uint64_t offset_tau = 0;   // [M] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_l2_clip_4core(MultiCoreCmdBuffer& cmd_buf, const L2ClipConfig& cfg);

struct DepthMixConfig {
    static constexpr uint32_t kMaxStates = 16;
    static constexpr uint32_t kMaxQueries = 8;

    uint32_t M = 1;
    uint32_t hidden = 2304;  // Multiple of 16
    uint32_t n_states = 1;   // 1..kMaxStates
    uint32_t n_queries = 1;  // 1..kMaxQueries
    float rms_eps = 1e-6f;
    float score_scale = 0.0f; // 0.0f -> 1 / sqrt(hidden)

    uint8_t tag_act = 4;
    std::array<uint64_t, kMaxStates> state_offsets = {}; // Each [M, hidden] BF16
    std::array<bool, kMaxStates> state_is_normed = {};   // True if already RMS-normalized
    std::array<uint64_t, kMaxQueries> out_offsets = {};  // Each [M, hidden] BF16

    // Optional: save RMS-normalized copy of state[save_norm_idx] to DDR for later reuse
    int32_t save_norm_state_idx = -1;
    uint64_t save_norm_out_offset = 0;

    uint8_t tag_aux = 13;
    uint64_t offset_query = 0; // [n_queries, hidden] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_depth_mix_4core(MultiCoreCmdBuffer& cmd_buf, const DepthMixConfig& cfg);

struct LoopControlBlendConfig {
    uint32_t M = 1;
    uint32_t hidden = 2304; // Multiple of (num_cores * 16)

    uint8_t tag_act = 4;
    uint64_t offset_cur = 0;        // [M, hidden] BF16
    uint64_t offset_msg = 0;        // [M, hidden] BF16
    uint64_t offset_gain_pre = 0;   // [M, hidden] BF16 (pre-tanh)
    uint64_t offset_forget_pre = 0; // [M, hidden] BF16 (pre-tanh)
    uint64_t offset_out = 0;        // [M, hidden] BF16

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_loop_control_blend_4core(MultiCoreCmdBuffer& cmd_buf, const LoopControlBlendConfig& cfg);

struct ResidualShortConvConfig {
    uint32_t channels = 1024;    // Multiple of (num_cores * 16)
    uint32_t conv_kernel = 4;    // L_cache in [2..8], d_conv = conv_kernel - 1
    uint32_t n_seqs = 1;
    uint32_t n_seq_tokens = 1;   // M = n_seqs * n_seq_tokens
    bool has_state = true;
    bool has_dynamic = false;    // Input-dependent per-head taps
    uint32_t n_dyn_heads = 0;    // Must divide channels; (channels / n_dyn_heads) % 16 == 0
    uint32_t dyn_stride = 0;     // Row stride of offset_dynamic in BF16 elems (0 -> n_dyn_heads * conv_kernel)
    float out_scale = 0.0f;      // 0.0f -> 1 / sqrt((has_dynamic ? 2 : 1) * conv_kernel + 1)
    bool fuse_residual_add = false;

    uint8_t tag_act = 4;
    uint64_t offset_in = 0;       // [M, channels] BF16
    uint64_t offset_dynamic = 0;  // [M, n_dyn_heads * conv_kernel] BF16 (if has_dynamic)
    uint64_t offset_residual = 0; // [M, channels] BF16 (if fuse_residual_add)
    uint64_t offset_out = 0;      // [M, channels] BF16

    uint8_t tag_aux = 13;
    uint64_t offset_conv_w = 0;   // Time-major [conv_kernel, channels] F32

    uint8_t tag_conv_state = 14;
    uint64_t offset_conv_state = 0;      // Base of layer slice [d_conv, channels] F32
    uint64_t conv_state_slot_stride = 0; // Byte stride between sequence cells

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

bool validate_residual_shortconv_config(const ResidualShortConvConfig& cfg,
                                        uint32_t num_cores,
                                        std::string* err = nullptr);
uint32_t emit_residual_shortconv_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualShortConvConfig& cfg);

enum class RelBiasBlockKind : uint8_t {
    GeneralGather = 0, // Fallback: GDMA_gather from S_rel using offset_bias_idxs
    AllZeroBin = 1,    // Every active entry maps to the zero-padded bin (bias = 0 - sink)
    Contiguous2D = 2,  // Reversed S_rel_rev: col(q, j) = rev_start - q * rev_dq + j (rev_dq in {0, 1})
};

struct RelBiasFaBlockPlan {
    bool all_masked = false;    // Entire [cur_bq, B_kv] block is <= -1e8f (skip block)
    bool all_zero_mask = false; // Entire [cur_bq, B_kv] block has mask == 0.0f (skip mask DMA+Add)
    RelBiasBlockKind rel_kind = RelBiasBlockKind::GeneralGather;
    uint16_t rev_start = 0;     // For Contiguous2D: column in S_rel_rev for (q=0, j=0)
    uint8_t rev_dq = 0;         // For Contiguous2D: 0 (cstride=L) or 1 (cstride=L-1)
};

// Recommended Q-tile height B_q and GQA-shared group count for emit_rel_bias_fa_4core.
uint32_t rel_bias_fa_recommended_bq(uint32_t n_tps, uint32_t gqa_ratio,
                                    uint32_t head_dim, uint32_t n_rel, uint32_t rel_bins);
uint32_t rel_bias_fa_recommended_gqa_group(uint32_t n_tps, uint32_t gqa_ratio,
                                           uint32_t head_dim, uint32_t n_rel, uint32_t rel_bins,
                                           uint32_t num_cores, uint32_t n_kv_heads);

struct RelBiasFaConfig {
    static constexpr uint32_t kMaxTagStreams = 8;

    uint32_t M = 1;
    uint32_t n_streams = 1;   // M % n_streams == 0
    uint32_t kv_bucket = 64;  // Active KV slots (multiple of 64)
    uint32_t max_seq = 2048;  // Persistent KV stride per head
    uint32_t n_heads = 24;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t n_rel = 16;      // Relative bias embedding dim (16)
    uint32_t rel_bins = 1025; // extent + 1 (last bin is 0-padded, or row 0 when rel_bias_reversed)
    uint32_t sink_proj_stride = 0; // Row stride of offset_sink_proj in BF16 elems (0 -> n_heads)
    float attn_scale = 0.0f;  // 0.0f -> 1 / sqrt(head_dim)
    bool has_zero_sink = true;
    bool has_output_gate = true;
    bool rel_bias_reversed = false; // True: row 0 = 0 (out-of-range), row (rel_bins-1-b) = bin b

    bool write_kv_cache = true;
    bool per_token_kv_write = false;
    bool per_stream_kv_read = false;
    std::vector<KvWriteRun> kv_write_runs;
    std::array<uint8_t, kMaxTagStreams> kv_write_k_tags = {7, 7, 7, 7, 7, 7, 7, 7};
    std::array<uint8_t, kMaxTagStreams> kv_write_v_tags = {8, 8, 8, 8, 8, 8, 8, 8};
    std::array<uint32_t, kMaxTagStreams> kv_write_sub256_offs = {};
    std::array<uint8_t, kMaxTagStreams> kv_read_k_tags = {5, 5, 5, 5, 5, 5, 5, 5};
    std::array<uint8_t, kMaxTagStreams> kv_read_v_tags = {6, 6, 6, 6, 6, 6, 6, 6};

    uint8_t tag_act = 4;
    uint64_t offset_q = 0;         // [M, n_heads * head_dim] BF16 (pre-clipped)
    uint64_t offset_k = 0;         // [M, n_kv_heads * head_dim] BF16 (pre-clipped)
    uint64_t offset_v = 0;         // [M, n_kv_heads * head_dim] BF16 (pre-RMSNorm)
    uint64_t offset_r = 0;         // [M, n_heads * n_rel] BF16 (pre-clipped)
    uint64_t offset_sink_proj = 0; // [M, n_heads] BF16 (per-query sink logit t)
    uint64_t offset_attn_gate = 0; // [M, n_heads * head_dim] BF16 (pre-sigmoid)
    uint64_t offset_out = 0;       // [M, n_heads * head_dim] BF16

    uint8_t tag_aux = 13;
    uint64_t offset_rel_bias_bf16 = 0; // [rel_bins, n_rel] BF16

    uint8_t tag_kv_k_read = 5;
    uint8_t tag_kv_v_read = 6;
    uint8_t tag_kv_k_write = 7;
    uint8_t tag_kv_v_write = 8;
    uint64_t offset_kv_k = 0;
    uint64_t offset_kv_v = 0;
    // Non-unified multi-stream KV support (when k_cache->ne[2] > 1):
    //   - kv_stream_stride_b > 0 splits KvWriteRun::cell_offset into (strm = cell / max_seq, loc = cell % max_seq)
    //     and writes to strm * kv_stream_stride_b + head_kv_off + loc * head_dim * 2.
    //   - kv_read_base_off / kv_read_stream_stride_b offset Phase B reads per active FA stream s.
    uint64_t kv_stream_stride_b = 0;
    uint64_t kv_read_base_off = 0;
    uint64_t kv_read_stream_stride_b = 0;
    // Optional per-core DDR scratch in tag_act for hoisted R @ rel_bias^T - sink precomputation
    // (requires >= gqa_group * B_q * align64(rel_bins) * 4 bytes per core).
    uint64_t offset_rel_tbl_scratch = UINT64_MAX;
    uint64_t rel_tbl_core_stride_b = 0;

    uint8_t tag_dyn = 10;
    uint64_t offset_attn_mask = 0; // [M, kv_bucket] F32 (0.0 visible, -1e9 masked)
    uint64_t offset_bias_idxs = 0; // [M, kv_bucket] U32 in [0 .. rel_bins - 1]

    // Optional per-(stream, q_tile, kv_block) sparsity & contiguous rel-bias plan (size = n_streams * n_qtiles * n_blks).
    uint32_t plan_bq = 0;
    std::vector<RelBiasFaBlockPlan> block_plans;
    // Optional per-(stream, q_tile) active bin range [bin_min, bin_max) in rel_bias table.
    std::vector<uint32_t> qtile_bin_min;
    std::vector<uint32_t> qtile_bin_max;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
    uint16_t kv_ready_msg_id = 0x1A;
};

uint32_t emit_rel_bias_fa_4core(MultiCoreCmdBuffer& cmd_buf, const RelBiasFaConfig& cfg);

struct SituMoeDecodeConfig {
    uint32_t hidden_size = 2304;
    uint32_t ffn_exp_size = 1152;
    uint32_t n_experts = 128;
    uint32_t top_k = 8;

    uint32_t gate_up_bits = 4;
    uint32_t gate_up_group_size = 16;
    uint16_t gate_up_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout gate_up_sliced; // N = 2 * ffn_exp_size (first half gate, second half up)

    uint32_t down_bits = 4;
    uint32_t down_group_size = 16;
    uint16_t down_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout down_sliced; // N = hidden_size

    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    bool has_gate_up_scale = false; // Optional [n_experts] F32 per-expert pre-SiTU scale
    bool has_down_scale = false;    // Optional [n_experts] F32 per-expert post-down scale

    uint8_t tag_gate_up_weights = 9;
    uint8_t tag_down_weights = 9;
    uint8_t tag_aux = 13;
    uint64_t offset_gate_up_scale = 0; // [n_experts] F32 in tag_aux
    uint64_t offset_down_scale = 0;    // [n_experts] F32 in tag_aux

    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;       // [1, hidden_size] BF16
    uint64_t offset_out = 0;          // [1, hidden_size] BF16
    uint64_t offset_moe_act = 0;      // Scratch [top_k, ffn_exp_size] BF16
    uint64_t offset_top_idx_eu = 0;   // [top_k * 8] U32 in tag_act
    uint64_t offset_top_w_eu = 0;     // [top_k * 8] F32 in tag_act

    bool emit_start_barrier = false;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

uint32_t emit_situ_moe_decode_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const SituMoeDecodeConfig& cfg,
                                    uint16_t& msg);

// Statically-cacheable Union-Expert SiTU MoE for Continuous Batching (M = 2..8):
//   Gathers the U_cap unique active experts via hardware GDMA_gather (zero per-step
//   dynamic command generation/flush!), computes SiTU across all M tokens in parallel
//   on the 16-row systolic array, and accumulates weighted outputs via route_mat [U_cap, M] F32.
struct SituMoeCbUnionConfig {
    uint32_t M = 8;              // Active batch size (2..8)
    uint32_t U_cap = 8;          // Active expert union slots (1..64)
    uint32_t hidden_size = 2304;
    uint32_t ffn_exp_size = 1152;
    uint32_t n_experts = 128;

    uint32_t gate_up_bits = 4;
    uint32_t gate_up_group_size = 16;
    uint16_t gate_up_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout gate_up_sliced;

    uint32_t down_bits = 4;
    uint32_t down_group_size = 16;
    uint16_t down_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout down_sliced;

    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    bool has_gate_up_scale = false;

    uint8_t tag_gate_up_weights = 22;
    uint8_t tag_down_weights = 23;
    uint8_t tag_gate_up_scale = 24;
    uint64_t offset_gate_up_scale = 0; // [n_experts] F32

    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;        // [M, hidden_size] BF16
    uint64_t offset_out = 0;           // [M, hidden_size] BF16
    uint64_t offset_moe_act = 0;       // Scratch [U_cap, M, ffn_exp_size] BF16

    uint8_t tag_dyn = 10;
    uint64_t offset_uniq_idx_eu = 0;   // [U_cap * 8] U32 (EU-padded expert IDs)
    uint64_t offset_route_mat = 0;     // [U_cap, M] F32 (folds down_exps_scale; 0.0f if unselected)

    bool emit_start_barrier = false;
    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

uint32_t emit_situ_moe_cb_union_4core(MultiCoreCmdBuffer& cmd_buf,
                                      const SituMoeCbUnionConfig& cfg,
                                      uint16_t& msg);

struct SituMoePrefillConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2304;
    uint32_t ffn_exp_size = 1152;
    uint32_t n_experts = 128;
    uint32_t top_k = 8;

    uint32_t gate_up_bits = 4;
    uint32_t gate_up_group_size = 16;
    uint16_t gate_up_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout gate_up_sliced; // Or legacy expert_stride when !enabled()
    uint64_t gate_up_w_base = 0;
    uint64_t gate_up_q_base = 0;
    uint64_t gate_up_exp_stride = 0;

    uint32_t down_bits = 4;
    uint32_t down_group_size = 16;
    uint16_t down_sym_zp = kSymZpMxfp4;
    MoeSlicedWeightLayout down_sliced;
    uint64_t down_w_base = 0;
    uint64_t down_q_base = 0;
    uint64_t down_exp_stride = 0;

    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    const float* gate_up_scale_host = nullptr; // Optional [n_experts] F32 host array
    const float* down_scale_host = nullptr;    // Optional [n_experts] F32 host array

    uint8_t tag_gate_up_weights = 9;
    uint8_t tag_down_weights = 9;
    uint8_t tag_act = 4;
    uint64_t offset_norm_x = 0;       // [M, hidden_size] BF16
    uint64_t offset_packed_in = 0;    // [M * top_k, hidden_size] BF16
    uint64_t offset_packed_act = 0;   // [M * top_k, ffn_exp_size] BF16
    uint64_t offset_packed_out = 0;   // [M * top_k, hidden_size] BF16
    uint64_t offset_out = 0;          // [M, hidden_size] BF16
    uint64_t offset_gather_tok = UINT64_MAX; // Optional [M * top_k] U32 in tag_act

    uint8_t tag_dyn = 10;
    uint64_t offset_routing_w = 0; // [M, top_k] F32 in tag_dyn (already folds down_exps_scale)

    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

uint32_t emit_situ_moe_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const SituMoePrefillConfig& cfg,
                                     const MoeRouteResult& route,
                                     uint16_t& msg);

} // namespace cv84x6
