#pragma once

#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"
#include "ggml.h"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure-DAG MTP (Multi-Token Prediction, LLM_GRAPH_TYPE_DECODER_MTP) Module
//   - Zero model-name hardcoding: matches any graph_mtp topology
//     (enorm + hnorm -> concat(dim=0) -> eh_proj -> Transformer layer(s)
//      -> shared_head_norm (t_h_nextn) -> [crop] -> [lm_head] -> [d2t] -> [sampling])
//   - 4-core CV84X6 NPU single-launch JIT for MTP Draft & Catch-up Prefill
//   - Compatible with external (-md mtp-*.gguf), embedded (blk.*.nextn.*),
//     shared/independent tok_embd & lm_head, optional d2t vocab trim,
//     device-resident h_nextn_dev and Host fallback paths.
// ============================================================================

struct MtpTopKTarget {
    uint32_t row_idx = 0;
    int32_t k = 0;
    const ggml_tensor* candidates_tensor = nullptr; // I32 [k] output of TOP_K
    const ggml_tensor* logits_tensor = nullptr;     // F32 [k] output of GET_ROWS(logits, candidates)
};

struct MatchedMtpGraph {
    // Token embedding branch (concat dim=0 first half: [0..H-1])
    const ggml_tensor* e_input = nullptr;       // [H, M] F32 (GET_ROWS output or direct inp_embd)
    bool has_fused_e_get_rows = false;
    const ggml_tensor* tok_embd_weight = nullptr;
    const ggml_tensor* tok_embd_ids = nullptr;  // [M] I32
    float tok_embd_scale = 1.0f;

    // Hidden state branch (concat dim=0 second half: [H..2*H-1])
    const ggml_tensor* h_input = nullptr;       // [H, M] F32 (GET_ROWS(h_nextn_src, h_rows) or mtp_h_input)
    bool has_dev_h_get_rows = false;
    const ggml_tensor* h_nextn_src = nullptr;   // Persistent h_nextn_dev [H, max_rows] F32 on device
    const ggml_tensor* h_rows_ids = nullptr;    // [M] I32 row indices inside h_nextn_src

    // MTP Prologue weights
    bool has_enorm_hnorm = true;                // False when concat(e, h) feeds eh_proj directly without norms
    const ggml_tensor* enorm_w = nullptr;       // [H_in] F32 (optional)
    float enorm_eps = 1e-6f;
    const ggml_tensor* hnorm_w = nullptr;       // [H_in] F32 (optional)
    float hnorm_eps = 1e-6f;
    const ggml_tensor* eh_proj_w = nullptr;     // [2*H_in, H] quantized or BF16/F16
    const ggml_tensor* eh_proj_b = nullptr;     // Optional [H] F32 bias

    // Core MTP Transformer layer(s) (Full Attention + SwiGLU/GEGLU, optional KV sharing)
    std::vector<MatchedLlmLayer> layers;
    bool crop_before_last_ffn = false;

    // Shared Head Norm -> produces t_h_nextn (or feeds optional post_proj -> t_h_nextn)
    const ggml_tensor* shared_head_norm_w = nullptr;
    float shared_head_norm_eps = 1e-6f;
    const ggml_tensor* post_proj_w = nullptr;   // Optional [H, H_in] projection producing t_h_nextn
    const ggml_tensor* post_proj_b = nullptr;
    const ggml_tensor* h_nextn_tensor = nullptr;   // res->t_h_nextn ([H_in, M/n_outputs] F32)
    const ggml_tensor* h_nextn_dev = nullptr;      // Persistent h_nextn_dev [H_in, max_rows] F32 (optional)
    const ggml_tensor* h_nextn_dev_idxs = nullptr; // I64 [M] batch_idxs for h_nextn_dev scatter

    // Optional output row crop (inp_out_ids)
    const ggml_tensor* inp_out_ids = nullptr;    // [n_outputs] I32

    // Optional LM Head (+ optional d2t draft-vocab mapping)
    bool has_lm_head = false;
    const ggml_tensor* lm_head_w = nullptr;      // [H, draft_vocab_size] quantized or BF16/F16
    const ggml_tensor* lm_head_b = nullptr;      // Optional [draft_vocab_size] F32
    const ggml_tensor* raw_logits_tensor = nullptr; // Pre-d2t MUL_MAT output [draft_vocab_size, n_outputs]
    const ggml_tensor* logits_tensor = nullptr;     // Final res->t_logits [full_vocab_size, n_outputs]

    bool has_d2t = false;
    const ggml_tensor* d2t_tensor = nullptr;     // [draft_vocab_size] I32 or I64
    uint32_t draft_vocab_size = 0;               // lm_head output dim (== full_vocab_size if !has_d2t)
    uint32_t full_vocab_size = 0;                // Final logits dim (vocab size of target model)

    // Optional --backend-sampling tails:
    //   - Single-row full sampling chain (greedy / stochastic)
    //   - Multi-row greedy argmax
    //   - TopK-only chains (used by llama.cpp common_speculative_impl_draft_mtp!)
    MatchedSamplingTail sampling_tail;
    std::vector<MatchedLlmGraph::SampledRowTarget> sampled_rows;
    std::vector<MtpTopKTarget> topk_rows;
    bool has_unhandled_tail = false;

    uint32_t hidden_size = 0;          // Draft layer hidden width (eh_proj output dim)
    uint32_t backbone_hidden_size = 0; // Input embedding / target state width (== hidden_size when non-bottleneck)
    uint32_t M = 0;
    uint32_t n_outputs = 0;

    int first_node_idx = 0;
    int h_nextn_write_idx = -1;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

// Pure-DAG structural matcher for LLM_GRAPH_TYPE_DECODER_MTP compute graphs.
bool match_mtp_graph(const ggml_cgraph* cgraph, MatchedMtpGraph& out);

// ============================================================================
// 4-Core NPU MTP Prologue & Full-Graph JIT Emitter
// ============================================================================

struct MtpPrologueConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 5120; // Output width (multiple of 64)
    uint32_t in_hidden_size = 0; // Per-branch input width (0 -> defaults to hidden_size)
    bool has_enorm_hnorm = true; // False: skip RMSNorms and read pre-concatenated [M, 2*in_hidden_size] at offset_eh_concat
    float enorm_eps = 1e-6f;
    float hnorm_eps = 1e-6f;

    // eh_proj weight format: either quantized dq2 (W4/W5/W6/W8) OR dense BF16
    bool eh_is_bf16 = false;
    uint32_t eh_bits = 4;
    uint32_t eh_group_size = 32;
    uint16_t eh_sym_zp = 0;
    bool has_eh_bias = false;

    uint8_t tag_act = kTagActNeuron;
    uint64_t offset_e_in = 0;       // Input [M, H] BF16
    uint64_t offset_h_in = 0;       // Input [M, H] BF16
    uint64_t offset_eh_concat = 0;  // Scratch [M, 2*H] BF16
    uint64_t offset_hidden_out = 0; // Output [M, H] BF16 (feeds directly into layer 0!)

    uint8_t tag_weights = kTagLayerWeights;
    uint64_t offset_enorm_w = 0;    // [H] F32
    uint64_t offset_hnorm_w = 0;    // [H] F32
    uint64_t offset_eh_w = 0;       // Quantized W or BF16 [H, 2*H]
    uint64_t offset_eh_q = 0;       // Quantized scale_zp (unused when eh_is_bf16)
    uint64_t offset_eh_b = 0;       // Optional [H] F32 bias

    bool emit_start_barrier = true;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct MtpNeuronLayout {
    NeuronLayout layer_neuron;      // Base Transformer layer layout (hidden, norm, q, k, v, attn_out, proj_tmp, swiglu)
    uint64_t e_in = 0;              // [M, H] BF16
    uint64_t h_in = 0;              // [M, H] BF16
    uint64_t eh_concat = 0;         // [M, 2*H] BF16
    uint64_t total_bytes = 0;
};

MtpNeuronLayout plan_mtp_neuron_layout(uint32_t max_M, uint32_t hidden_size, uint32_t ffn_size,
                                       uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                       bool attn_output_gate = true);

// Emit 4-core MTP Prologue:
//   eh_concat[:, 0:H]   = RMSNorm(e_in, enorm_w, enorm_eps)
//   eh_concat[:, H:2*H] = RMSNorm(h_in, hnorm_w, hnorm_eps)
//   hidden_out          = eh_concat @ eh_proj_w^T (+ eh_proj_b)
// Returns peak LMEM bytes/lane used by the prologue.
uint32_t emit_mtp_prologue_4core(MultiCoreCmdBuffer& cmd_buf,
                                 const MtpPrologueConfig& cfg,
                                 uint16_t& msg);

// Configuration for a complete single-launch 4-core MTP graph
// (Prologue + Transformer layer + shared_head_norm (writes h_nextn to neuron.norm) + optional lm_head)
struct MtpGraphConfig {
    MtpPrologueConfig prologue;
    TransformerLayerConfig layer;

    // Shared Head Norm -> outputs t_h_nextn [M, H] BF16 in layer.neuron.norm!
    float shared_head_norm_eps = 1e-6f;
    uint64_t offset_shared_head_norm_w = 0; // [H] F32 in tag_head_weights
    uint8_t tag_head_weights = kTagLayerWeights;

    // Optional fused lm_head (enabled when n_outputs == M and outids_identity, e.g. draft step!)
    bool fuse_lm_head = true;
    uint32_t lm_head_vocab = 0;             // draft_vocab_size (or full_vocab_size)
    bool lm_head_is_bf16 = false;
    uint32_t lm_head_bits = 4;
    uint32_t lm_head_group_size = 32;
    uint16_t lm_head_sym_zp = 0;
    bool has_lm_head_bias = false;
    uint64_t offset_lm_head_w = 0;
    uint64_t offset_lm_head_q = 0;
    uint64_t offset_lm_head_b = 0;
    uint8_t tag_logits = kTagLogitsOut;
    uint64_t offset_logits = 0;

    // Sparse drafts share the on-device route and scratch layout with target decode.
    bool is_moe = false;
    MoeRouterTopKConfig router;
    MoeFfnOnChipDecodeConfig experts;

    // Sharded projections accumulate before the residual and shared head.
    bool reduce_attention = false;
    bool reduce_ffn = false;
    // Optional 2-chip C2C broadcast of e_in, h_in, and rope_mask (rank 0 -> rank 1).
    bool c2c_bcast_inputs = false;
    uint32_t c2c_rank = 0;
    uint32_t rope_mask_bytes = 0;
};

// Pass host_parts to end a launch before each host-side AllReduce. The
// return value is the remaining program, including the shared head.
MultiCoreCmdBuffer jit_mtp_graph_4core(const MtpGraphConfig& cfg,
                                       uint32_t num_cores = kCoreNum,
                                       uint32_t core_start = 0,
                                       std::vector<MultiCoreCmdBuffer>* host_parts = nullptr);

// ============================================================================
// Optional d2t (Draft-to-Target Vocab Trim) Mapping Helpers
// ============================================================================

// Scatter [n_outputs, draft_vocab] BF16 logits into -INFINITY-filled [n_outputs, full_vocab] F32
// according to d2t[draft_vocab] I32 mapping (matches qwen35.cpp ggml_fill(-INF) + ggml_set_rows).
void apply_d2t_scatter_bf16_to_f32(const uint16_t* draft_logits_bf16,
                                   const int32_t* d2t,
                                   uint32_t n_outputs,
                                   uint32_t draft_vocab,
                                   uint32_t full_vocab,
                                   float* out_full_logits_f32);

// Map draft token IDs [count] through d2t[draft_vocab] -> target token IDs in-place.
void map_d2t_token_ids(int32_t* ids, size_t count, const int32_t* d2t, uint32_t draft_vocab);

// Pure CPU reference for MTP prologue (RMSNorm(e) || RMSNorm(h)) @ eh_proj^T (for unit tests)
void cpu_ref_mtp_prologue(const float* e_in, const float* h_in,
                          const float* enorm_w, const float* hnorm_w,
                          const float* eh_proj_w_f32, const float* eh_proj_b_f32,
                          uint32_t M, uint32_t H,
                          float enorm_eps, float hnorm_eps,
                          float* out_hidden);

} // namespace cv84x6
