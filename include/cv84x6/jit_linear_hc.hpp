#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core Generic Primitives for CV84X6:
//   1. Linear Multi-Stream Hyper-Connections (read+RMSNorm, mix+write)
//   2. Soft-Capped Squared ReLU: relu(limit * tanh(x / limit))^2
//   3. Weighted Lightning Indexer Scoring: sum_h relu(q_h . k) * w_h + mask
//   4. Gated DeltaProduct (multi-step Householder recurrent attention)
//   5. On-Chip Non-Gated Clamped ReLU^2 Sparse MoE (Decode + Prefill)
//
// All emitters obey cmd_buf.num_cores() (1/2/4-core) & cmd_buf.map_msg_id().
// Zero model-name or architecture-name hardcoding.
// ============================================================================

constexpr uint32_t kLinearHcMaxStreams = 8u;

// ----------------------------------------------------------------------------
// 1. Linear Multi-Stream Hyper-Connections
// ----------------------------------------------------------------------------

// Weighted stream read + RMSNorm:
//   sum[m, d] = sum_{s=0}^{n_stream-1} w_read[s] * streams[m, s, d]
//   out[m, d] = bf16(rmsnorm(sum[m, :], norm_w, rms_eps))
// Optional second fused read (has_second_read) reads `streams` once from DDR
// and produces both `offset_out` and `offset_out2` in one pass.
struct LinearHcReadConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 3072; // Multiple of 16
    uint32_t n_stream = 3;       // 1..kLinearHcMaxStreams

    std::array<float, kLinearHcMaxStreams> w_read = {};
    float rms_eps = 1e-6f;

    bool has_second_read = false;
    std::array<float, kLinearHcMaxStreams> w_read2 = {};
    float rms_eps2 = 1e-6f;

    uint8_t tag_act = 4;
    uint64_t offset_streams = 0; // Input [M, n_stream, hidden_size] BF16
    uint64_t offset_out = 0;     // Output [M, hidden_size] BF16
    uint64_t offset_out2 = 0;    // Output 2 [M, hidden_size] BF16 (when has_second_read)

    uint8_t tag_norm_w = 9;
    uint64_t offset_norm_w = 0;  // [hidden_size] F32
    uint8_t tag_norm_w2 = 9;
    uint64_t offset_norm_w2 = 0; // [hidden_size] F32 (when has_second_read)

    bool vectorize_m1 = true;    // 16-lane vectorized M==1 path
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Linear multi-stream mix + residual update (in-place safe):
//   streams_out[m, s', d] = bf16(sum_{s=0}^{n_stream-1} mix[s' * n_stream + s] * streams_in[m, s, d]
//                                + w_write[s'] * update[m, d])
struct LinearHcWriteConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 3072; // Multiple of 16
    uint32_t n_stream = 3;       // 1..kLinearHcMaxStreams

    // Row-major [n_stream, n_stream]: mix[s_out * n_stream + s_in]
    std::array<float, kLinearHcMaxStreams * kLinearHcMaxStreams> mix = {};
    std::array<float, kLinearHcMaxStreams> w_write = {};

    uint8_t tag_act = 4;
    uint64_t offset_streams_in = 0;  // [M, n_stream, hidden_size] BF16
    uint64_t offset_update = 0;      // [M, hidden_size] BF16
    bool has_second_update = false;  // If true: effective update = update + update2 (fused residual add!)
    uint64_t offset_update2 = 0;     // [M, hidden_size] BF16 (when has_second_update)
    uint64_t offset_streams_out = 0; // [M, n_stream, hidden_size] BF16 (may alias streams_in)

    bool vectorize_m1 = true;        // 64-lane vectorized M==1 path
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_linear_hc_read_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const LinearHcReadConfig& cfg);
uint32_t emit_linear_hc_write_4core(MultiCoreCmdBuffer& cmd_buf, const LinearHcWriteConfig& cfg);

// ----------------------------------------------------------------------------
// 2. Soft-Capped Squared ReLU: relu(limit * tanh(x / limit))^2
// ----------------------------------------------------------------------------

struct ReluSqrConfig {
    uint32_t M = 1;
    uint32_t N = 4096;
    float cap_limit = 16.0f; // >0: relu(limit * tanh(x / limit))^2; <=0: relu(x)^2

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;  // [M, N] BF16
    uint64_t offset_output = 0; // [M, N] BF16 (may alias offset_input)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_relu_sqr_4core(MultiCoreCmdBuffer& cmd_buf, const ReluSqrConfig& cfg);

// LMEM-fused DQ2 MatMul + Soft-Capped ReLU^2: out = relu_sqr(X @ W^T, cap_limit)
// Eliminates intermediate DDR round-trip and barrier between UpProj and ReluSqr.
struct Dq2ReluSqrConfig {
    uint32_t M = 1;
    uint32_t K = 3072;
    uint32_t N = 4096;
    uint32_t group_size = 32;
    uint32_t weight_bits = 8;
    uint16_t sym_zp_bf16 = 0;
    float cap_limit = 16.0f;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_weight_hi = 0;
    uint64_t offset_scale_zp = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_dq2_relu_sqr_4core(MultiCoreCmdBuffer& cmd_buf, const Dq2ReluSqrConfig& cfg);

// Low-level in-LMEM FP32 -> BF16 soft-capped ReLU^2 helper (uses 4 FP32 scratch slots)
void emit_lmem_fp32_relu_sqr_to_bf16(CoreCmdStream& st, uint32_t c, uint32_t w,
                                     float cap_limit, uint32_t x_f32, uint32_t out_bf16,
                                     uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3);

// ----------------------------------------------------------------------------
// 3. Weighted Lightning Indexer Scoring
// ----------------------------------------------------------------------------

// scores[m, ik] = sum_{h=0}^{idx_n_heads-1} max(dot(q_idx[m, h, :], k_cache[ik, :]), 0.0f)
//                 * (w_idx[m, h] * w_scale) + mask[m, ik]
struct WeightedIndexerScoreConfig {
    uint32_t M = 1;
    uint32_t n_kv = 2048;
    uint32_t idx_n_heads = 4;
    uint32_t idx_head_dim = 128; // Multiple of 16
    float w_scale = 1.0f;        // e.g. 1 / sqrt(idx_head_dim * idx_n_heads)

    uint8_t tag_q_idx = 4;
    uint64_t offset_q_idx = 0;   // [M, idx_n_heads, idx_head_dim] BF16
    uint8_t tag_w_idx = 4;
    uint64_t offset_w_idx = 0;   // [M, idx_n_heads] BF16

    uint8_t tag_k_cache = 12;
    uint64_t offset_k_cache = 0; // [n_kv, idx_head_dim] BF16

    uint8_t tag_mask = 10;
    uint64_t offset_mask = 0;    // [M, n_kv] F32 (0.0f or -1e9f)

    uint8_t tag_scores = 11;
    uint64_t offset_scores = 0;  // Output [M, n_kv] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_weighted_indexer_score_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const WeightedIndexerScoreConfig& cfg);

// On-chip exact Top-K sparse mask generator for M==1 decode via bottom-n_drop selection:
//   Given `scores [kv_bucket]` F32 (valid tokens in [0..n_kv_active), invalid padded with <= -1e9f)
//   and `base_mask [kv_bucket]` F32, drops the `n_drop = kv_bucket - top_k` smallest scores
//   (exact tie-break: larger index dropped first) and writes `out_mask [kv_bucket]` F32
//   with dropped positions set to -1e9f. Runs in 1 launch with zero host round-trip!
struct IndexerBottomKMaskConfig {
    uint32_t kv_bucket = 2176; // Multiple of 16
    uint32_t top_k = 2048;     // 0 < top_k < kv_bucket

    uint8_t tag_scores = 19;
    uint64_t offset_scores = 0;    // [kv_bucket] F32
    uint8_t tag_base_mask = 20;
    uint64_t offset_base_mask = 0; // [kv_bucket] F32
    uint8_t tag_out_mask = 10;
    uint64_t offset_out_mask = 0;  // [kv_bucket] F32
    uint8_t tag_aux = 13;
    uint64_t offset_iota_u32 = 0;  // [kv_bucket] U32 containing 1, 2, ..., kv_bucket (1-based!)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_indexer_bottomk_mask_4core(MultiCoreCmdBuffer& cmd_buf,
                                         const IndexerBottomKMaskConfig& cfg);

// On-chip 4-core exact Top-K sparse causal mask generator for prefill (M >= 1):
//   Given `scores [M, kv_bucket]` F32 (from weighted_indexer_score) and `base_mask [M, kv_bucket]` F32,
//   selects the exact top `top_k` entries per row using 32-bit order-preserving IEEE-754 signed key
//   binary search + exact smallest-index tie-break (100% bit-exact with Host Top-K, NaN-poison safe),
//   writing `out_mask [M, kv_bucket]` F32 with dropped positions set to -1e9f.
//   Eliminates all Host D2S/S2D mask transfers and launch_sync stalls across sparse FA layers!
struct IndexerTopKMaskPrefillConfig {
    uint32_t M = 0;            // Query rows (>= 1)
    uint32_t kv_bucket = 0;    // Width (> top_k, fits 5 * kv_bucket * 4 B + scalars <= LMEM)
    uint32_t top_k = 2048;     // 0 < top_k < kv_bucket

    uint8_t tag_scores = 19;
    uint64_t offset_scores = 0;    // [M, kv_bucket] F32
    uint8_t tag_base_mask = 20;
    uint64_t offset_base_mask = 0; // [M, kv_bucket] F32
    uint8_t tag_out_mask = 10;
    uint64_t offset_out_mask = 0;  // [M, kv_bucket] F32
    uint8_t tag_aux = 13;
    uint64_t offset_iota_1based = 0; // [1, kv_bucket] U32 containing 1, 2, ..., kv_bucket

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_indexer_topk_mask_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const IndexerTopKMaskPrefillConfig& cfg);

// ----------------------------------------------------------------------------
// 4. Gated DeltaProduct Core (Multi-Step Householder Recurrent Attention)
// ----------------------------------------------------------------------------

struct GdpCoreConfig {
    uint32_t M = 1;
    uint32_t n_seqs = 1;         // M % n_seqs == 0
    uint32_t num_heads = 24;     // Divisible by num_cores
    uint32_t head_k_dim = 128;   // Multiple of 16
    uint32_t head_v_dim = 64;    // <= head_k_dim, multiple of 16
    uint32_t r_steps = 3;        // Householder steps per token (>= 1)
    uint32_t conv_kernel = 4;    // Causal conv1d kernel size (4)
    float rms_eps = 1e-6f;
    float l2_eps = 1e-6f;
    bool has_decay_clamp = false;
    float decay_min = 0.0f;      // Negative lower bound when has_decay_clamp == true
    bool use_chunkwise_wy = true;// Use 64-step Chunkwise WY when n_seq_tokens > 8
    bool use_fused_decode_m1 = true; // Single-pass 16-lane LMEM-resident decode for M==1, n_seqs==1

    // Activations in tag_act (optional per-I/O & WY-const tag overrides; 0 = inherit tag_act)
    uint8_t tag_act = 4;
    uint8_t tag_q_in = 0;
    uint8_t tag_k_in = 0;
    uint8_t tag_v_in = 0;
    uint8_t tag_g_out = 0;
    uint8_t tag_alpha = 0;
    uint8_t tag_beta = 0;
    uint8_t tag_out = 0;
    uint8_t tag_wy_const = 0;
    uint64_t offset_q_in = 0;     // Input  [M, h * d] BF16
    uint64_t offset_k_in = 0;     // Input  [M, r * h * d] BF16
    uint64_t offset_v_in = 0;     // Input  [M, r * h * v] BF16
    uint64_t offset_g_out = 0;    // Input  [M, h * v] BF16 (wg @ x, silu-gated BEFORE rmsnorm!)
    uint64_t offset_alpha = 0;    // Input  [M, h] BF16
    uint64_t offset_beta = 0;     // Input  [M, r * h] BF16
    uint64_t offset_conv_buf = 0; // Scratch [(3 + n_seq_tokens), seg_max] BF16 (prefill)
    uint64_t offset_q_act = 0;    // Scratch [h, M, d] FP32 (head-major)
    uint64_t offset_k_act = 0;    // Scratch [h, M * r, d] FP32 (head-major, step-interleaved per token)
    uint64_t offset_v_act = 0;    // Scratch [h, M * r, v] FP32 (head-major, step-interleaved per token)
    uint64_t offset_g_buf = 0;    // Scratch [h, M] FP32 (g for WY or exp(g) for decode)
    uint64_t offset_beta_buf = 0; // Scratch [h, M * r] FP32 (sigmoid(beta))
    uint64_t offset_o_buf = 0;    // Scratch [h, M, v] FP32
    uint64_t offset_out = 0;      // Output [M, h * v] BF16
    uint64_t offset_wy_const = 0; // WY static masks (same format as fill_gdn_wy_constants(64))

    // Weights (FP32)
    uint8_t tag_conv_w = 13;      // Transposed [conv_kernel, channels] FP32 in aux
    uint64_t offset_conv_w = 0;
    uint8_t tag_ssm_a = 9;        // [num_heads] FP32
    uint64_t offset_ssm_a = 0;
    uint8_t tag_dt_bias = 9;      // [num_heads] FP32
    uint64_t offset_dt_bias = 0;
    uint8_t tag_ssm_norm = 9;     // [num_heads * head_v_dim] FP32
    uint64_t offset_ssm_norm = 0;

    // Persistent ION states (FP32)
    uint8_t tag_conv_state = 14;
    uint64_t offset_conv_state = 0;      // [4, channels] FP32 per slot
    uint64_t conv_state_slot_stride = 0; // Byte stride between sequence slots
    uint8_t tag_rec_state = 15;
    uint64_t offset_rec_state = 0;       // Native [num_heads, head_k_dim, head_k_dim] FP32 (active [head_v_dim, head_k_dim])
    uint64_t rec_state_slot_stride = 0;  // Byte stride between sequence slots
    uint64_t rec_head_stride_bytes = 0;  // 0 = head_k_dim * head_k_dim * 4 (native llama.cpp s_l stride)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_gdp_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdpCoreConfig& cfg);

// ----------------------------------------------------------------------------
// 5. On-Chip Non-Gated Clamped ReLU^2 Sparse MoE (Decode + Prefill)
// ----------------------------------------------------------------------------

// M == 1 On-Chip GDMA_gather Non-Gated Clamped ReLU^2 Sparse MoE:
//   Reads latent_in [1, latent_dim] BF16 + top_idx_eu [K*8] U32 + top_w_eu [K*8] F32.
//   Phase 1: For k = 0..K-1, act[k] = relu_sqr(latent_in @ up_exps[e_k]^T, cap_limit)
//   Phase 2: latent_out = sum_{k=0}^{K-1} top_w[k] * (act[k] @ down_exps[e_k]^T)
struct LatentMoeOnChipDecodeConfig {
    uint32_t latent_dim = 768;    // Multiple of (num_cores * 16)
    uint32_t ffn_exp_size = 4096; // Multiple of (num_cores * 16)
    uint32_t n_experts = 512;
    uint32_t top_k = 10;
    uint32_t group_size = 32;
    uint32_t up_bits = 4;
    uint32_t down_bits = 4;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;
    float relu_cap_limit = 16.0f;

    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;

    uint8_t tag_act = 4;
    uint8_t tag_up_weights = 9;
    uint8_t tag_down_weights = 9;

    uint64_t offset_latent_in = 0;  // Input [1, latent_dim] BF16
    uint64_t offset_top_idx_eu = 0; // Input [top_k * 8] U32
    uint64_t offset_top_w_eu = 0;   // Input [top_k * 8] F32
    uint64_t offset_exp_act = 0;    // Scratch [top_k, ffn_exp_size] BF16
    uint64_t offset_latent_out = 0; // Output [1, latent_dim] BF16

    bool emit_start_barrier = false;
    bool emit_end_barrier = true;
    bool flatten_phase2 = true; // Cross-expert continuous ping-pong in Phase 2
    uint32_t max_phase1_tn = 512u;
};

uint32_t emit_latent_moe_decode_onchip_4core(MultiCoreCmdBuffer& cmd_buf,
                                             const LatentMoeOnChipDecodeConfig& cfg,
                                             uint16_t& msg);

// Prefill (M >= 1) Bucketed Non-Gated Clamped ReLU^2 Sparse MoE on sliced expert weights:
//   Stage 1 (optional): 4-core gather latent_in [M, latent_dim] -> packed_in [P, latent_dim]
//                       (eliminated completely when direct_gather == true via hardware GDMA_gather)
//   Stage 2: Per active bucket [bucket_begin..bucket_end):
//              packed_act = relu_sqr(packed_in @ up_exps[e]^T, cap_limit)  (LMEM-fused when cross_bucket_zero_bubble!)
//              packed_out = packed_act @ down_exps[e]^T
//   Stage 3 (optional): 4-core weighted scatter-reduce packed_out -> latent_out [M, latent_dim]
struct LatentMoePrefillConfig {
    uint32_t M = 1;
    uint32_t latent_dim = 768;
    uint32_t ffn_exp_size = 4096;
    uint32_t n_experts = 512;
    uint32_t group_size = 32;
    uint32_t up_bits = 4;
    uint32_t down_bits = 4;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;
    float relu_cap_limit = 16.0f;

    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;

    uint8_t tag_act = 4;
    uint8_t tag_up_weights = 9;
    uint8_t tag_down_weights = 9;
    uint8_t tag_routing = 10;

    uint64_t offset_latent_in = 0;      // [M, latent_dim] BF16
    uint64_t offset_packed_in = 0;      // [P, latent_dim] BF16
    uint64_t offset_packed_act = 0;     // [wave_rows, ffn_exp_size] BF16 (bucket rows shifted by -act_row_base)
    uint64_t offset_packed_out = 0;     // [P, latent_dim] BF16
    uint64_t offset_latent_out = 0;     // [M, latent_dim] BF16
    uint64_t offset_gather_tok = 0;     // [P] U32 in tag_routing
    uint64_t offset_scatter_pos = 0;    // [M * top_k] U32 in tag_routing
    uint64_t offset_scatter_w = 0;      // [M * top_k] F32 in tag_routing
    uint64_t offset_scatter_t = UINT64_MAX;   // [top_k, M] U32 in tag_routing (transposed scatter_pos for batched gather)
    uint64_t offset_routing_w_t = UINT64_MAX; // [top_k, M] F32 in tag_routing (transposed weights for batched scatter)

    size_t bucket_begin = 0;
    size_t bucket_end = SIZE_MAX;
    uint32_t act_row_base = 0;          // Subtracted from bk.row_offset when indexing offset_packed_act
    bool emit_stage1_gather = true;
    bool emit_stage3_scatter = true;
    bool emit_end_barrier = true;

    // High-throughput fast-path toggles (default false in struct to keep legacy barrier test unchanged;
    // enabled by default in backend executor with env fallback switches for A/B ablation):
    bool direct_gather = false;             // Hardware GDMA_gather directly from latent_in (skips Stage 1!)
    bool cross_bucket_zero_bubble = false;  // LMEM-fused Up+ReluSqr & Down cross-bucket ping-pong micro-templates
    bool vectorize_scatter_64lane = false;  // 64-lane batched double-buffered scatter-reduce
};

void estimate_latent_moe_prefill_bytes(const LatentMoePrefillConfig& cfg,
                                       const MoeRouteResult& route,
                                       std::array<size_t, kCoreNum>& out_bdc_cap,
                                       std::array<size_t, kCoreNum>& out_gdma_cap,
                                       uint32_t num_cores);

uint32_t emit_latent_moe_prefill_4core(
    MultiCoreCmdBuffer& cmd_buf,
    const LatentMoePrefillConfig& cfg,
    const MoeRouteResult& route,
    uint16_t& msg,
    bool finalize_in_workers = false,
    const std::function<void(uint32_t, size_t, size_t)>& on_core_finalized = nullptr);

// ----------------------------------------------------------------------------
// Pure C++17 FP32 CPU References for Unit Testing
// ----------------------------------------------------------------------------

void linear_hc_read_rmsnorm_ref_f32(const float* streams, const float* w_read, const float* norm_w,
                                    uint32_t M, uint32_t n_stream, uint32_t hidden, float eps,
                                    float* out);

void linear_hc_write_ref_f32(const float* streams_in, const float* update,
                             const float* mix, const float* w_write,
                             uint32_t M, uint32_t n_stream, uint32_t hidden,
                             float* streams_out);

void relu_sqr_ref_f32(const float* in, uint32_t count, float cap_limit, float* out);

void weighted_indexer_score_ref_f32(const float* q_idx, const float* k_cache,
                                    const float* w_idx, const float* mask,
                                    uint32_t M, uint32_t n_kv, uint32_t idx_n_heads,
                                    uint32_t idx_head_dim, float w_scale, float* out_scores);

void gdp_core_ref_f32(const float* q_in, const float* k_in, const float* v_in,
                      const float* g_out, const float* alpha, const float* beta,
                      const float* conv_w, const float* ssm_a, const float* dt_bias,
                      const float* ssm_norm, float* conv_state, float* rec_state,
                      uint32_t M, uint32_t n_seqs, uint32_t num_heads, uint32_t head_k_dim,
                      uint32_t head_v_dim, uint32_t r_steps, float rms_eps, float l2_eps,
                      bool has_decay_clamp, float decay_min, float* out);

} // namespace cv84x6
