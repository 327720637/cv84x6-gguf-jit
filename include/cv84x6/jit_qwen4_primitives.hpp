#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core Generic Frontier Architecture Primitives for CV84X6
// Reusable across Qwen4 (qwen4exp), DeepSeek-V3.2/V4, and Gemma 4:
//   1. Hyper-Connections (wide multi-stream residual init / mix / combine)
//   2. QSA Compressed Indexer (k-pool Lightning Indexer + sparse KV gather)
//   3. PLE N-gram Hash Per-Layer Embeddings + Dilated Causal Depthwise Conv1d
//
// All emitters obey cmd_buf.num_cores() (1/2/4-core) & cmd_buf.map_msg_id().
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Hyper-Connections (HC) Primitives
// ----------------------------------------------------------------------------

// Broadcast input embeddings [M, hidden] BF16 -> wide residual [M, hc * hidden] BF16
struct HcInitConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of 16
    uint32_t hc_mult = 4;        // >= 2

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;   // [M, hidden_size] BF16
    uint64_t offset_output = 0;  // [M, hc_mult * hidden_size] BF16

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Hyper-Connections Pre-Mixer (attn_mix / ffn_mix / head_mix):
//   xn      = grouped_rmsnorm(res_hc, w_norm, eps)            [M, hc * hidden] BF16
//   lo      = silu((xn @ w_down^T) * (1 / hc))                [M, hc_lr]       BF16
//   inject  = xn @ w_inject^T   (optional, scaled in combine) [M, hc]          BF16
//   gate    = lo @ w_up^T                                     [M, hc * hidden] BF16
//   mixed   = (1 / hc) * sum_{s=0}^{hc-1} xn[s] * sigmoid(gate[s])  [M, hidden] BF16
struct HcMixConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of (num_cores * 16)
    uint32_t hc_mult = 4;        // >= 2
    uint32_t hc_low_rank = 256;  // Multiple of 16
    float rms_eps = 1e-6f;

    // Weight quantization metadata (supports merged w_down_inject via offset_w_inject = down + hc_lr*row)
    uint32_t down_bits = 8;
    uint32_t up_bits = 8;
    uint32_t inject_bits = 8;
    uint32_t group_size = 32;
    uint16_t up_sym_zp = 0, down_sym_zp = 0, inject_sym_zp = 0;
    bool has_inject = true;          // False for final head_mix
    bool skip_grouped_rmsnorm = false; // True when previous HcCombine fused next_rmsnorm into offset_xn

    // Activation buffers (all in tag_act, BF16)
    uint8_t tag_act = 4;
    uint64_t offset_res_hc = 0;  // Input [M, hc * hidden] BF16
    uint64_t offset_xn = 0;      // Scratch/input [M, hc * hidden] BF16
    uint64_t offset_lo = 0;      // Scratch [M, hc_lr] BF16
    uint64_t offset_gate = 0;    // Scratch [M, hc * hidden] BF16
    uint64_t offset_mixed = 0;   // Output [M, hidden] BF16
    uint64_t offset_inject = 0;  // Output [M, hc] BF16 (when has_inject)

    // Weights (in tag_weights)
    uint8_t tag_weights = 9;
    uint64_t offset_w_norm = 0;     // [hc, hidden] F32
    uint64_t offset_w_down = 0;     // dq2 [hc_lr, hc * hidden]
    uint64_t offset_w_down_hi = 0;  // Optional split-plane Plane-1 base for merged W5/W6
    uint64_t offset_q_down = 0;
    uint64_t offset_w_inject = 0;   // dq2 [hc, hc * hidden] (when has_inject)
    uint64_t offset_w_inject_hi = 0; // Optional split-plane Plane-1 base for merged W5/W6
    uint64_t offset_q_inject = 0;
    uint64_t offset_w_up = 0;       // dq2 [hc * hidden, hc_lr]
    uint64_t offset_q_up = 0;

    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
    bool group_streams = true;
};

// Hyper-Connections Post-Combiner (dsv4_hc_post, identity comb) + optional fused next Grouped RMSNorm:
//   w_s        = 2.0 * sigmoid(inject_raw[m, s] * (1 / hc))
//   res_out[s] = res_in[s] + block_out * w_s
//   (optional) next_xn[s] = grouped_rmsnorm(res_out[s], next_w_norm[s], next_eps)
struct HcCombineConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048; // Multiple of 16
    uint32_t hc_mult = 4;        // >= 2

    uint8_t tag_act = 4;
    uint64_t offset_res_hc = 0;     // Input [M, hc * hidden] BF16
    uint64_t offset_block_out = 0;  // Input [M, hidden] BF16
    uint64_t offset_inject = 0;     // Input [M, hc] BF16 (pre-1/hc raw matmul output)
    uint64_t offset_res_out = 0;    // Output [M, hc * hidden] BF16 (may alias offset_res_hc)

    // Optional fused next Grouped RMSNorm (saves 1 full DDR read of res_hc + 1 barrier)
    bool fuse_next_rmsnorm = false;
    float next_rms_eps = 1e-6f;
    uint8_t tag_next_norm_w = 9;
    uint64_t offset_next_norm_w = 0; // [hc, hidden] F32
    uint64_t offset_next_xn = 0;     // Output [M, hc * hidden] BF16

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_hc_init_4core(MultiCoreCmdBuffer& cmd_buf, const HcInitConfig& cfg);
uint32_t emit_hc_mix_4core(MultiCoreCmdBuffer& cmd_buf, const HcMixConfig& cfg);
uint32_t emit_hc_combine_4core(MultiCoreCmdBuffer& cmd_buf, const HcCombineConfig& cfg);

// Pure C++17 FP32 CPU references for unit testing
void hc_mix_ref_f32(const float* res_hc, const float* w_norm,
                    const float* w_down, const float* w_up, const float* w_inject,
                    uint32_t M, uint32_t hidden, uint32_t hc, uint32_t hc_lr, float eps,
                    float* out_mixed, float* out_inject_raw);

void hc_combine_ref_f32(const float* res_hc, const float* block_out, const float* inject_raw,
                        uint32_t M, uint32_t hidden, uint32_t hc,
                        float* out_res_hc);

// ----------------------------------------------------------------------------
// 2. QSA Compressed Indexer + Sparse KV Gather Primitives
// ----------------------------------------------------------------------------

// QSA Indexer Q/K projection + Q RMSNorm + Q IMRoPE:
//   q_idx = IMRoPE(RMSNorm(cur @ index_q_proj^T, index_q_norm))  [M, n_idx_h, idx_dim] BF16
//   k_raw = cur @ index_k_proj^T                                 [M, idx_dim]          BF16
struct QsaIndexerPrepConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048;
    uint32_t idx_n_heads = 4;
    uint32_t idx_head_dim = 128;
    uint32_t rotary_dim = 64;
    bool rope_interleaved = false;
    float rms_eps = 1e-6f;

    // Weight storage mode: BF16 dense (default in Qwen4 GGUF) or dq2 quantized
    bool weights_are_bf16 = true;
    uint32_t q_bits = 8;
    uint32_t k_bits = 8;
    uint32_t group_size = 32;
    uint16_t q_sym_zp = 0, k_sym_zp = 0;

    uint8_t tag_act = 4;
    uint64_t offset_input = 0;   // [M, hidden_size] BF16
    uint64_t offset_q_idx = 0;   // Output [M, idx_n_heads * idx_head_dim] BF16
    uint64_t offset_k_raw = 0;   // Output [M, idx_head_dim] BF16

    uint8_t tag_weights = 9;
    uint64_t offset_q_proj_w = 0;
    uint64_t offset_q_proj_q = 0;
    uint64_t offset_k_proj_w = 0;
    uint64_t offset_k_proj_q = 0;
    uint64_t offset_q_norm_w = 0; // [idx_head_dim] F32

    uint8_t tag_rope = 10;
    uint64_t offset_rope_cos = 0; // [M, rotary_dim / 2] F32
    uint64_t offset_rope_sin = 0; // [M, rotary_dim / 2] F32

    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

// 1/2/4-Core Lightning Indexer Scoring:
//   scores[m, p] = (1 / sqrt(idx_head_dim)) * sum_{h=0}^{idx_n_heads-1}
//                  max(dot(q_idx[m, h, :], k_pool[p, :]), 0.0f) + pool_mask[m, p]
struct QsaIndexerScoreConfig {
    uint32_t M = 1;
    uint32_t n_pool = 64;
    uint32_t idx_n_heads = 4;
    uint32_t idx_head_dim = 128;

    uint8_t tag_q_idx = 4;
    uint64_t offset_q_idx = 0;    // [M, idx_n_heads, idx_head_dim] BF16

    uint8_t tag_k_pool = 12;
    uint64_t offset_k_pool = 0;   // [n_pool, idx_head_dim] BF16

    uint8_t tag_mask = 10;
    uint64_t offset_pool_mask = 0;// [M, n_pool] F32 (0.0f or -1e9f)

    uint8_t tag_scores = 11;
    uint64_t offset_scores = 0;   // Output [M, n_pool] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
    bool group_heads = true;
};

// Coalesced contiguous KV cell run for sparse NPU GDMA gather
struct QsaCellRun {
    uint32_t cell_start = 0; // Physical cell index in persistent KV cache
    uint32_t cell_len = 0;   // Contiguous cell count
    uint32_t dst_offset = 0; // Destination cell offset in compact sparse KV buffer
};

struct QsaGroupSelection {
    uint32_t tok_begin = 0;
    uint32_t tok_count = 0;
    uint32_t n_selected = 0;     // Exact number of unique selected cells
    uint32_t n_sel_aligned = 64; // Multiple of 64 for FlashAttention kv_bucket
    std::vector<uint32_t> cells; // Sorted unique physical cell indices
    std::vector<QsaCellRun> runs;// Coalesced contiguous runs covering `cells`
    // Local attention mask [tok_count, n_sel_aligned] F32 (0.0f or -1e9f)
    std::vector<float> local_mask;
};

// Exact GGML-compatible QSA Top-K pool selection + group union + contiguous cell-run coalescing
std::vector<QsaGroupSelection> qsa_select_top_k_groups(
    const float* scores_f32,       // [M, n_pool] F32 (invisible pools have <= -1e8 / -inf)
    const int32_t* pool_idxs,      // [n_pool, kpool] I32 member cells per pool
    const int32_t* tail_idxs,      // [M, kpool - 1] I32 tail cells per token (n_kv = sentinel)
    uint32_t M,
    uint32_t n_pool,
    uint32_t kpool,
    uint32_t top_k_tokens,         // indexer_top_k (e.g. 2048 -> top_k_pools = 512)
    uint32_t n_kv_sentinel,        // Sentinel cell value (>= valid cell range)
    uint32_t n_group);             // 1 for decode, 8 for prefill

// 1/2/4-Core Sparse KV Gather from persistent KV cache into compact contiguous buffer
struct QsaSparseGatherKvConfig {
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t src_max_seq = 8192;
    uint32_t dst_max_seq = 2112;   // Multiple of 64

    std::vector<QsaCellRun> runs;

    uint8_t tag_src_k = 5;
    uint8_t tag_src_v = 6;
    uint64_t offset_src_k = 0;
    uint64_t offset_src_v = 0;

    uint8_t tag_dst_k = 4;
    uint8_t tag_dst_v = 4;
    uint64_t offset_dst_k = 0;
    uint64_t offset_dst_v = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_qsa_indexer_prep_4core(MultiCoreCmdBuffer& cmd_buf, const QsaIndexerPrepConfig& cfg);
uint32_t emit_qsa_indexer_score_4core(MultiCoreCmdBuffer& cmd_buf, const QsaIndexerScoreConfig& cfg);
uint32_t emit_qsa_sparse_gather_kv_4core(MultiCoreCmdBuffer& cmd_buf, const QsaSparseGatherKvConfig& cfg);
// Head-major BF16 S2S gather. The caller supplies dst_max_seq physical
// uint32 row indices, padding with src_max_seq to request zero-filled rows.
void emit_qsa_indexed_gather_kv(MultiCoreCmdBuffer& cmd, const QsaSparseGatherKvConfig& cfg,
                               uint8_t index_tag, uint64_t index_offset);

// Pure C++17 CPU reference for Lightning Indexer scoring
void qsa_indexer_score_ref_f32(const float* q_idx, const float* k_pool, const float* pool_mask,
                               uint32_t M, uint32_t n_pool, uint32_t idx_n_heads, uint32_t idx_head_dim,
                               float* out_scores);

// ----------------------------------------------------------------------------
// 3. PLE N-gram Hash Per-Layer Embeddings + Dilated Causal Conv1d Primitives
// ----------------------------------------------------------------------------

// Host-side sparse lookup from TENSOR_READ_LAZY mmap table (0 B NPU ION!)
// Gathers `M * ple_n_heads` rows of width `ple_head_dim` into [M, ple_n_heads * ple_head_dim] BF16.
void ple_lookup_rows_to_bf16(const uint8_t* table_data,
                             GgmlType table_type,
                             uint64_t n_rows,
                             uint32_t ple_head_dim,
                             uint32_t ple_n_heads,
                             const int32_t* row_idxs, // [M * ple_n_heads]
                             uint32_t M,
                             float table_scale,
                             uint16_t* out_bf16);

// 1/2/4-Core NPU PLE Layer (Key/Value Proj + Grouped RMSNorm + Signed-Sqrt Gate
//   + Dilated Causal Depthwise Conv1d + SiLU + Residual Add to res_hc)
struct PleLayerConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 2048;   // Multiple of 16
    uint32_t hc_mult = 4;          // >= 2
    uint32_t ple_emb_dim = 2048;   // ple_n_heads * ple_head_dim (multiple of 16)
    uint32_t conv_kernel = 4;      // ple_conv_kernel (e.g. 4)
    uint32_t conv_dilation = 3;    // ple_ngram_size (e.g. 3 -> hist = (4-1)*3 = 9)
    float rms_eps = 1e-6f;

    // Multi-sequence continuous batching support (M == n_seqs * n_seq_tokens)
    uint32_t n_seqs = 1;
    uint64_t conv_state_slot_stride = 0; // Byte stride between sequence slots in tag_conv_state

    // Key/Value projection weight mode (BF16 dense in Qwen4 GGUF, or dq2 quantized)
    bool kv_weights_are_bf16 = true;
    uint32_t key_bits = 8;
    uint32_t val_bits = 8;
    uint32_t group_size = 32;
    uint16_t key_sym_zp = 0, val_sym_zp = 0;

    // Activations in tag_act (BF16 except conv_buf FP32)
    uint8_t tag_act = 4;
    uint64_t offset_ple_emb = 0;    // Input [M, ple_emb_dim] BF16 (from host lazy lookup)
    uint64_t offset_res_hc = 0;     // In/Out [M, hc * hidden] BF16
    uint64_t offset_key = 0;        // Scratch [M, hc * hidden] BF16
    uint64_t offset_value = 0;      // Scratch [M, hidden] BF16
    uint64_t offset_conv_buf = 0;   // Scratch [n_seqs, hist + n_seq_tokens, hc * hidden] BF16 (M > n_seqs)

    // Weights
    uint8_t tag_weights = 9;
    uint64_t offset_w_key = 0;      // [hc * hidden, ple_emb_dim] BF16 or dq2
    uint64_t offset_q_key = 0;
    uint64_t offset_w_value = 0;    // [hidden, ple_emb_dim] BF16 or dq2
    uint64_t offset_q_value = 0;
    uint64_t offset_norm_key = 0;   // [hc, hidden] F32
    uint64_t offset_norm_query = 0; // [hc, hidden] F32
    uint64_t offset_norm_conv = 0;  // [hc, hidden] F32

    // Transposed FP32 PLE conv weights [conv_kernel, hc * hidden] in tag_aux
    uint8_t tag_conv_w = 13;
    uint64_t offset_conv_w = 0;

    // Persistent PLE conv state [n_rows, hist, hc * hidden] FP32
    uint8_t tag_conv_state = 14;
    uint64_t offset_conv_state = 0;

    bool emit_end_barrier = true;
    uint16_t base_msg_id = 0x18;
};

uint32_t emit_ple_layer_4core(MultiCoreCmdBuffer& cmd_buf, const PleLayerConfig& cfg);

// Pure C++17 FP32 CPU reference for PLE layer (updates conv_state in-place)
void ple_layer_ref_f32(const float* ple_emb,
                       const float* res_hc_in,
                       const float* w_key,      // [hc * hidden, ple_emb_dim]
                       const float* w_value,    // [hidden, ple_emb_dim]
                       const float* norm_key,   // [hc, hidden]
                       const float* norm_query, // [hc, hidden]
                       const float* norm_conv,  // [hc, hidden]
                       const float* conv_w,     // [conv_kernel, hc * hidden]
                       float* conv_state,       // [n_seqs, hist, hc * hidden] in/out
                       uint32_t M,
                       uint32_t n_seqs,
                       uint32_t hidden,
                       uint32_t hc,
                       uint32_t ple_emb_dim,
                       uint32_t conv_kernel,
                       uint32_t conv_dilation,
                       float rms_eps,
                       float* res_hc_out);

} // namespace cv84x6
