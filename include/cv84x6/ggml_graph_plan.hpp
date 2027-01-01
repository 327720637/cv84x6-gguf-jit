#pragma once

#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "ggml.h"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure DAG Structural Pattern Matcher for GGML Compute Graphs
// ZERO model-name / architecture-name switches — matches generic Transformer,
// Hybrid Gated DeltaNet (GDN), and Vision Transformer (ViT) subgraphs solely
// by GGML op topology, dataflow edges, shapes, and op_params.
// ============================================================================

struct RopeOpSpec {
    int32_t n_dims = 0;
    int32_t mode = 0;       // GGML_ROPE_TYPE_NORMAL / NEOX / MROPE / VISION / IMROPE
    int32_t no_trunc = 0;
    int32_t n_ctx_orig = 0;
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int32_t sections[4] = {0, 0, 0, 0};
    const ggml_tensor* pos = nullptr;          // I32 positions input
    const ggml_tensor* freq_factors = nullptr; // Optional F32 rope_freqs
    const ggml_tensor* pos_prune_ids = nullptr;// Optional I32 row-prune indices applied to pos
};

struct MatchedMoeFfn {
    const ggml_tensor* gate_inp_w = nullptr;      // [hidden, n_experts] router weight
    const ggml_tensor* gate_inp_b = nullptr;      // Optional [n_experts] F32 router linear bias
    const ggml_tensor* exp_probs_b = nullptr;     // Optional [n_experts] F32 selection bias
    const ggml_tensor* gate_exps_w = nullptr;     // [hidden, ffn_exp, n_experts] (when separate)
    const ggml_tensor* gate_exps_b = nullptr;     // Optional [ffn_exp, n_experts] F32
    const ggml_tensor* up_exps_w = nullptr;       // [hidden, ffn_exp, n_experts] (when separate)
    const ggml_tensor* up_exps_b = nullptr;       // Optional [ffn_exp, n_experts] F32
    const ggml_tensor* gate_up_exps_w = nullptr;  // [hidden, 2*ffn_exp, n_experts] (when merged)
    const ggml_tensor* gate_up_exps_b = nullptr;  // Optional [2*ffn_exp, n_experts] F32
    const ggml_tensor* down_exps_w = nullptr;     // [ffn_exp, hidden, n_experts]
    const ggml_tensor* down_exps_b = nullptr;     // Optional [hidden, n_experts] F32
    const ggml_tensor* down_exps_scale = nullptr; // Optional [n_experts] or [1] F32 per-expert scale (src[3])

    uint32_t n_experts = 0;
    uint32_t top_k = 0;
    uint32_t ffn_exp_size = 0;
    GluAct glu_act = GluAct::Silu;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
    MoeGatingFunc gating_func = MoeGatingFunc::Softmax;
    bool normalize_weights = false;
    bool router_bias_on_logits = false;
    float norm_eps = 0.0f;
    float clamp_min = 6.103515625e-5f;
    float weights_scale = 1.0f;

    // Optional Latent Shortcut MoE projections & non-gated ReLU^2 activation
    const ggml_tensor* latent_down_w = nullptr; // [hidden, latent_dim]
    const ggml_tensor* routed_norm_w = nullptr; // [latent_dim] F32
    float routed_norm_eps = 1e-5f;
    const ggml_tensor* latent_up_w = nullptr;   // [latent_dim, hidden]
    uint32_t latent_dim = 0;
    bool is_non_gated_relu_sqr = false;         // Routed experts use non-gated ReLU^2
    float relu_cap_limit = 0.0f;                // > 0 when soft-capped: relu(limit*tanh(x/limit))^2

    // Optional separate router pre-norm: MUL(SCALE(RMS_NORM(res, eps), scale), router_scale_w)
    bool has_router_pre_norm = false;
    const ggml_tensor* router_pre_norm_w = nullptr;
    float router_pre_norm_eps = 1e-6f;
    float router_in_scale = 1.0f;

    // Optional Shared Expert (gated/ungated GLU FFN or non-gated ReLU^2 FFN)
    bool has_shared_expert = false;
    bool shexp_is_non_gated_relu_sqr = false;
    float shexp_relu_cap_limit = 0.0f;
    const ggml_tensor* shexp_gate_w = nullptr;
    const ggml_tensor* shexp_up_w = nullptr;
    const ggml_tensor* shexp_down_w = nullptr;
    const ggml_tensor* shexp_gate_inp_w = nullptr; // Optional [hidden] F32 scalar gate
    uint32_t ffn_shexp_size = 0;
};

// Parallel Dense + Sparse MoE Dual-Branch FFN acting on the same residual input
struct MatchedParallelDenseMoe {
    bool active = false;

    // Dense branch: [dense_pre_norm] -> GLU_FFN -> [dense_post_norm]
    const ggml_tensor* dense_pre_norm_w = nullptr;
    float dense_pre_norm_eps = 1e-6f;
    const ggml_tensor* dense_up_w = nullptr;
    const ggml_tensor* dense_gate_w = nullptr;
    const ggml_tensor* dense_down_w = nullptr;
    GluAct dense_glu_act = GluAct::GeluTanh;
    uint32_t dense_ffn_size = 0;
    const ggml_tensor* dense_post_norm_w = nullptr;
    float dense_post_norm_eps = 1e-6f;

    // Sparse MoE branch: [moe_pre_norm] -> SparseMoE -> [moe_post_norm]
    const ggml_tensor* moe_pre_norm_w = nullptr;
    float moe_pre_norm_eps = 1e-6f;
    MatchedMoeFfn moe;
    const ggml_tensor* moe_post_norm_w = nullptr;
    float moe_post_norm_eps = 1e-6f;

    // Optional combined post-norm after ADD(dense_out, moe_out)
    const ggml_tensor* combined_post_norm_w = nullptr;
    float combined_post_norm_eps = 1e-6f;
};

struct MatchedHcMix {
    bool active = false;
    const ggml_tensor* w_norm = nullptr;        // [n_embd, hc] F32
    const ggml_tensor* w_down = nullptr;        // [hc_dim, hc_lr] (when separate)
    const ggml_tensor* w_inject = nullptr;      // [hc_dim, hc]    (when separate)
    const ggml_tensor* w_down_inject = nullptr; // [hc_dim, hc_lr + hc] (when merged)
    const ggml_tensor* w_up = nullptr;          // [hc_lr, hc_dim]
    float rms_eps = 1e-6f;
    uint32_t hc_mult = 0;
    uint32_t hc_low_rank = 0;
};

// Linear multi-stream Hyper-Connection read: RMSNorm(w_read^T @ streams)
struct MatchedLinearHcRead {
    bool active = false;
    const ggml_tensor* w_read = nullptr; // [n_stream] F32
    const ggml_tensor* norm_w = nullptr; // [hidden] F32
    float norm_eps = 1e-5f;
    uint32_t n_stream = 0;
};

// Linear multi-stream Hyper-Connection write: w_mix @ streams + outer(w_write, update)
struct MatchedLinearHcWrite {
    bool active = false;
    const ggml_tensor* w_mix = nullptr;   // [n_stream, n_stream] F32
    const ggml_tensor* w_write = nullptr; // [n_stream] F32
    uint32_t n_stream = 0;
};

// Direct (non-pooled) per-token Lightning Indexer for sparse Full Attention
struct MatchedDirectIndexer {
    bool active = false;         // true whenever indexer K cache write is present
    bool sparse_active = false;  // true when n_kv > top_k (lightning_indexer + top_k active)
    const ggml_tensor* k_proj = nullptr;      // [hidden, idx_head_dim]
    const ggml_tensor* k_norm_w = nullptr;    // [idx_head_dim] F32 LayerNorm weight
    const ggml_tensor* k_norm_b = nullptr;    // [idx_head_dim] F32 LayerNorm bias
    float k_norm_eps = 1e-6f;
    const ggml_tensor* idx_cache = nullptr;   // Persistent [idx_head_dim, max_seq, n_streams]
    const ggml_tensor* idx_k_idxs = nullptr;  // I64 [M]
    // Present when sparse_active == true:
    const ggml_tensor* q_norm_w = nullptr;    // [hidden] F32 LayerNorm weight
    const ggml_tensor* q_norm_b = nullptr;    // [hidden] F32 LayerNorm bias
    float q_norm_eps = 1e-6f;
    const ggml_tensor* q_proj = nullptr;      // [hidden, idx_n_heads * idx_head_dim]
    const ggml_tensor* w_proj = nullptr;      // [hidden, idx_n_heads]
    float w_scale = 1.0f;
    const ggml_tensor* raw_mask = nullptr;    // Underlying causal mask before top-k masking
    uint32_t idx_n_heads = 0;
    uint32_t idx_head_dim = 0;
    uint32_t top_k_tokens = 0;
};

// Multi-step Householder Gated DeltaProduct (GDP) recurrent attention branch
struct MatchedGdpAttn {
    const ggml_tensor* wq = nullptr;          // [hidden, h * d]
    const ggml_tensor* wk = nullptr;          // [hidden, h * d * r]
    const ggml_tensor* wv = nullptr;          // [hidden, h * v * r]
    const ggml_tensor* wg = nullptr;          // [hidden, h * v]
    const ggml_tensor* wo = nullptr;          // [h * v, hidden]
    const ggml_tensor* conv_w = nullptr;      // [k_conv, h * (d + r * (d + v))] F32
    const ggml_tensor* walpha = nullptr;      // [hidden, h]
    const ggml_tensor* wbeta = nullptr;       // [hidden, h * r]
    const ggml_tensor* ssm_a = nullptr;       // [h] F32
    const ggml_tensor* dt_bias = nullptr;     // [h] F32
    const ggml_tensor* ssm_norm = nullptr;    // [h * v] F32
    const ggml_tensor* conv_states_all = nullptr;
    const ggml_tensor* ssm_states_all = nullptr;
    const ggml_tensor* s_copy = nullptr;
    uint32_t num_heads = 0;
    uint32_t state_dim = 0;
    uint32_t val_dim = 0;
    uint32_t householder = 0;
    uint32_t conv_kernel = 0;
    uint32_t n_seqs = 1;
    uint32_t n_seq_tokens = 1;
    uint32_t rs_head = 0;
    int32_t rs_zero = -1;
    bool rs_in_place = true;
    float norm_eps = 1e-5f;
    float l2_eps = 1e-6f;
    float decay_min = 0.0f;
};

struct MatchedQsaIndexer {
    bool active = false;
    const ggml_tensor* index_q_proj = nullptr;
    const ggml_tensor* index_q_norm = nullptr;
    const ggml_tensor* index_k_proj = nullptr;
    const ggml_tensor* index_k_norm = nullptr;
    const ggml_tensor* idx_cache = nullptr;     // Persistent indexer K cache base tensor
    const ggml_tensor* idx_k_idxs = nullptr;    // I64 [M]
    const ggml_tensor* pool_cells = nullptr;    // I32 [n_pool]
    const ggml_tensor* pool_idxs = nullptr;     // I32 [kpool, n_pool]
    const ggml_tensor* pool_mask = nullptr;     // F16 [n_pool, M]
    const ggml_tensor* tail_idxs = nullptr;     // I32 [kpool - 1, M]
    const ggml_tensor* new_pool_idxs = nullptr; // I32 [kpool, n_new] or [kpool*n_new]
    const ggml_tensor* new_pool_rep = nullptr;  // I64 [n_new]
    const ggml_tensor* new_pool_pos = nullptr;  // I32 [4*n_new]
    uint32_t idx_n_heads = 0;
    uint32_t idx_head_dim = 0;
    uint32_t kpool = 0;
    uint32_t top_k_tokens = 0;
    float qk_norm_eps = 1e-6f;
    RopeOpSpec rope;
};

struct MatchedPleLayer {
    bool active = false;
    const ggml_tensor* ple_key = nullptr;
    const ggml_tensor* ple_value = nullptr;
    const ggml_tensor* ple_norm_key = nullptr;
    const ggml_tensor* ple_norm_query = nullptr;
    const ggml_tensor* ple_norm_conv = nullptr;
    const ggml_tensor* ple_conv1d = nullptr;
    const ggml_tensor* ple_conv_states_all = nullptr;
    uint32_t conv_kernel = 0;
    uint32_t conv_dilation = 0;
    float rms_eps = 1e-6f;
};

struct MatchedLlmLayer {
    bool is_gdn = false;
    bool is_gdp = false;
    bool is_shortconv = false;
    bool has_parallel_shortconv = false; // Parallel ShortConv + Attention mixed by local_mix_w
    bool is_moe = false;
    bool is_parallel_dense_moe = false;
    bool is_hc = false;
    bool is_linear_hc = false;
    bool has_ffn = true;           // false for attention-only layers (no FFN sub-block)
    bool ffn_is_non_gated_relu_sqr = false;
    float ffn_relu_cap_limit = 0.0f;
    bool has_full_qk_norm = false; // Full-width [q_dim]/[kv_dim] QK-Norm before head split
    bool qk_norm_post_rope = false; // Per-head QK-Norm applied after RoPE (RMSNorm(RoPE(x)))
    bool is_value_residual_anchor = false; // Layer's raw V projection feeds downstream value residuals
    bool has_value_residual = false;       // Layer blends raw V with gated anchor-layer V residual

    // Pre-attention RMSNorm (standard Pre-Norm) OR Hyper-Connections Mixers (when is_hc / is_linear_hc)
    const ggml_tensor* attn_norm_w = nullptr;
    float attn_norm_eps = 1e-6f;
    MatchedHcMix hc_attn;
    MatchedHcMix hc_ffn;
    MatchedLinearHcRead lhc_attn_read;
    MatchedLinearHcRead lhc_moe_read; // Optional parallel shortcut read from pre-attn streams
    MatchedLinearHcRead lhc_ffn_read;
    MatchedLinearHcWrite lhc_attn_write;
    MatchedLinearHcWrite lhc_ffn_write;
    MatchedPleLayer ple;
    MatchedGdpAttn gdp;
    MatchedDirectIndexer direct_idx;

    // Full Attention fields (when !is_gdn)
    const ggml_tensor* wq = nullptr;
    const ggml_tensor* wq_b = nullptr;
    const ggml_tensor* wk = nullptr;
    const ggml_tensor* wk_b = nullptr;
    const ggml_tensor* wv = nullptr;
    const ggml_tensor* wv_b = nullptr;
    const ggml_tensor* wqkv = nullptr;   // Optional fused QKV weight
    const ggml_tensor* wqkv_b = nullptr; // Optional fused QKV bias
    const ggml_tensor* q_norm_w = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    float qk_norm_eps = 1e-6f;
    bool has_v_norm = false;       // Unweighted per-head RMSNorm on V
    float v_norm_eps = 1e-6f;
    bool k_eq_v = false;           // V shares K projection output (wv == nullptr)
    bool kv_shared = false;        // Layer reads upstream KV cache without own K/V projection or SET_ROWS
    int32_t kv_owner_layer = -1;   // Upstream layer index owning k_cache/v_cache when kv_shared == true
    bool attn_output_gate = false;
    bool attn_output_gate_per_head = false;   // True when attn_gate_w is [hidden, n_heads] scalar per-head broadcast
    const ggml_tensor* attn_gate_w = nullptr; // Optional separate attention output gate weight [hidden, q_dim or n_heads]
    const ggml_tensor* attn_gate_b = nullptr; // Optional separate attention output gate bias [q_dim or n_heads]
    bool has_rope = true;                     // false when Q/K skip rotary positional embedding (NoPE)
    RopeOpSpec rope;
    const ggml_tensor* k_cache = nullptr; // Persistent KV cache K tensor
    const ggml_tensor* v_cache = nullptr; // Persistent KV cache V tensor
    const ggml_tensor* k_cache_view = nullptr; // Optional view into k_cache (carries stream s0 offset)
    const ggml_tensor* k_idxs = nullptr;  // I64 KV write indices
    const ggml_tensor* v_idxs = nullptr;  // I64 KV write indices
    const ggml_tensor* kq_mask = nullptr; // F16 attention mask
    const ggml_tensor* kv_rows = nullptr; // Optional I32 [n_kv_rows, n_slices] cell row list
    const ggml_tensor* attn_sinks = nullptr; // Optional F32 [n_heads] learnable softmax sinks
    uint32_t fa_n_streams = 1;            // Active FA streams / slices (q->ne[3])
    uint32_t fa_n_tps = 1;                // Tokens per stream (q->ne[1])
    float attn_scale = 0.0f;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    const ggml_tensor* wo = nullptr;
    const ggml_tensor* wo_b = nullptr;
    const ggml_tensor* attn_post_norm_w = nullptr; // Optional post-attention RMSNorm (4-Norm sandwich)
    float attn_post_norm_eps = 1e-6f;
    float attn_res_scale = 1.0f;                   // Optional scale on residual stream before attn ADD
    float attn_branch_scale = 1.0f;                // Optional scale on attn branch before attn ADD
    const ggml_tensor* local_mix_w = nullptr;      // Optional [hidden] F32 lerp(y_conv, y_attn, local_mix_w)
    const ggml_tensor* v_proj_tensor = nullptr;    // Raw V linear node (for value-residual anchor resolution)
    const ggml_tensor* value_res_z_w = nullptr;    // [hidden, n_kv * (1 + n_kv_0)] F32/F16/BF16
    const ggml_tensor* value_res_lambda_w = nullptr; // [n_kv_0, n_kv] F32
    const ggml_tensor* value_res_v0_src = nullptr; // Anchor V source tensor before owner resolution
    float value_res_z_scale = 1.0f;
    float value_res_gate_scale = 2.0f;
    int32_t value_res_owner_layer = -1;
    uint32_t value_res_n_kv_0 = 0;
    MatchedQsaIndexer qsa;

    // GDN Linear Attention fields (when is_gdn)
    const ggml_tensor* gdn_wqkv = nullptr;
    const ggml_tensor* gdn_wz = nullptr;
    const ggml_tensor* gdn_wqkv_z = nullptr;     // Optional merged [hidden, conv_dim + val_dim]
    const ggml_tensor* gdn_walpha = nullptr;
    const ggml_tensor* gdn_wbeta = nullptr;
    const ggml_tensor* gdn_wbeta_alpha = nullptr;// Optional merged [hidden, 2 * num_v_heads]
    bool gdn_output_gate_sigmoid = false;        // False = silu(z), True = sigmoid(z)
    const ggml_tensor* gdn_conv_w = nullptr;
    const ggml_tensor* gdn_dt_bias = nullptr;
    const ggml_tensor* gdn_ssm_a = nullptr;
    const ggml_tensor* gdn_ssm_norm = nullptr;
    const ggml_tensor* gdn_wout = nullptr;
    const ggml_tensor* gdn_conv_states_all = nullptr;
    const ggml_tensor* gdn_ssm_states_all = nullptr;
    const ggml_tensor* gdn_s_copy = nullptr; // Optional I32 [n_rs] rs_s_copy source-slot gather indices
    uint32_t gdn_n_seqs = 1;                 // Active sequences in this ubatch (q->ne[3])
    uint32_t gdn_n_seq_tokens = 1;           // Tokens per sequence (q->ne[2])
    uint32_t gdn_rs_head = 0;                // Starting slot index in conv/ssm_states_all
    int32_t gdn_rs_zero = -1;                // Slot index to zero before s_copy (-1 = none)
    bool gdn_rs_in_place = true;             // True when active slots already live at [rs_head..+n_seqs)
    uint32_t gdn_num_k_heads = 0;
    uint32_t gdn_num_v_heads = 0;
    uint32_t gdn_head_dim = 0;
    uint32_t gdn_conv_kernel = 0;
    float gdn_norm_eps = 1e-6f;

    // Native llama.cpp rs_replay speculative rollback tensors (when gdn_is_replay == true)
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    const ggml_tensor* gdn_spk = nullptr;      // Persistent spk_l [S_k*H_k*n_pend, n_cells]
    const ggml_tensor* gdn_spv = nullptr;      // Persistent spv_l [S_v*H_v*n_pend, n_cells]
    const ggml_tensor* gdn_spgb = nullptr;     // Persistent spgb_l [H_v*2*n_pend, n_cells]
    const ggml_tensor* gdn_rep_n = nullptr;    // Input I32 [n_seqs] pending tokens to replay
    const ggml_tensor* gdn_rep_cols = nullptr; // Input I32 [3, n_seqs] conv hist window cols

    // Post-attention / Pre-FFN RMSNorm
    const ggml_tensor* ffn_norm_w = nullptr;
    float ffn_norm_eps = 1e-6f;

    // Dense GLU FFN (when !is_moe)
    const ggml_tensor* w_up = nullptr;
    const ggml_tensor* w_gate = nullptr;
    const ggml_tensor* w_down = nullptr;
    GluAct ffn_glu_act = GluAct::Silu;
    uint32_t ffn_size = 0;
    const ggml_tensor* ffn_post_norm_w = nullptr; // Optional post-FFN RMSNorm (4-Norm sandwich)
    float ffn_post_norm_eps = 1e-6f;
    float ffn_res_scale = 1.0f;                   // Optional scale on residual stream before FFN ADD
    float ffn_branch_scale = 1.0f;                // Optional scale on FFN branch before FFN ADD

    // Optional Gated Per-Layer Residual Input block
    bool has_gated_ple = false;
    const ggml_tensor* gated_ple_gate_w = nullptr;
    const ggml_tensor* gated_ple_proj_w = nullptr;
    const ggml_tensor* gated_ple_post_norm_w = nullptr;
    float gated_ple_post_norm_eps = 1e-6f;
    GluAct gated_ple_glu_act = GluAct::GeluTanh;
    uint32_t gated_ple_slice_idx = 0;

    // Optional layer-end F32 scalar [1] multiplier
    const ggml_tensor* out_scale = nullptr;

    // Optional post-FFN residual injection from a strided view of a wider multimodal input embedding
    const ggml_tensor* deepstack_add = nullptr;

    // Gated Short Convolution fields (when is_shortconv)
    const ggml_tensor* shortconv_in_proj = nullptr;    // [hidden, 3 * hidden]
    const ggml_tensor* shortconv_conv_w = nullptr;     // [L_cache, hidden] F32
    const ggml_tensor* shortconv_out_proj = nullptr;   // [hidden, hidden]
    const ggml_tensor* shortconv_states_all = nullptr; // Persistent [d_conv * hidden, n_cells] F32 (nullptr if stateless)
    const ggml_tensor* shortconv_s_copy = nullptr;     // Optional I32 [n_rs] source-slot gather indices
    uint32_t shortconv_kernel = 0;                     // L_cache (d_conv = L_cache - 1)
    uint32_t shortconv_n_seqs = 1;
    uint32_t shortconv_n_seq_tokens = 1;
    uint32_t shortconv_rs_head = 0;
    int32_t shortconv_rs_zero = -1;
    bool shortconv_rs_in_place = true;

    // Sparse MoE FFN (when is_moe)
    MatchedMoeFfn moe;

    // Parallel Dense + Sparse MoE Dual-Branch FFN (when is_parallel_dense_moe)
    MatchedParallelDenseMoe parallel_moe;

    // Output tensor of this layer (after Residual Add 2)
    const ggml_tensor* layer_out = nullptr;
};

struct SamplingStage {
    enum class Kind : uint8_t {
        TopK = 0,
        TopP = 1,
        MinP = 2,
        Temp = 3,
        TempZeroGreedy = 4,
        Greedy = 5,
        Dist = 6,
    };
    Kind kind = Kind::Greedy;
    int32_t k = 0;                       // TopK: k
    float param = 1.0f;                  // TopP: p | MinP: log(p) | Temp: 1/temp
    const ggml_tensor* inp_uniform = nullptr; // Dist: [1] F32 uniform random draw
};

struct MatchedSamplingTail {
    bool valid = false;
    std::vector<SamplingStage> stages;   // Ordered from logits -> sampled_token
    const ggml_tensor* sampled_token = nullptr;
    const ggml_tensor* sampled_probs = nullptr;
    const ggml_tensor* sampled_logits = nullptr;
    const ggml_tensor* sampled_candidates = nullptr;
    int32_t logits_row = 0;              // Row inside logits_tensor selected for sampling
};

struct MatchedLlmGraph {
    const ggml_tensor* input_embd = nullptr;    // [hidden, M] F32 (input to layer 0)
    // Optional fused input GET_ROWS(tok_embd_weight, tok_embd_ids) [* tok_embd_scale] [-> weightless RMSNorm]
    bool has_fused_get_rows = false;
    const ggml_tensor* tok_embd_weight = nullptr;
    const ggml_tensor* tok_embd_ids = nullptr;
    float tok_embd_scale = 1.0f;
    bool has_embd_norm = false;
    const ggml_tensor* embd_norm_w = nullptr; // Optional [hidden] F32 weight when embd_norm is weighted
    float embd_norm_eps = 1e-6f;
    bool has_value_residual = false;
    bool has_scaled_residual = false;
    bool has_deepstack = false;
    bool deepstack_zero_padded = false;

    const ggml_tensor* inp_out_ids = nullptr;   // Optional I32 row indices selected for output head
    const ggml_tensor* prune_ids = nullptr;     // Optional mid-graph I32 row-prune indices before first KV-shared layer
    const ggml_tensor* inp_prune_keep = nullptr;// Optional pre-output_norm I32 row-keep indices after mid-graph prune
    int32_t prune_before_layer = -1;            // Layer index where prune_ids is applied (-1 = none)
    uint32_t post_prune_M = 0;                  // Token rows after mid-graph prune (0 = unpruned == M)
    bool crop_before_last_ffn = false;          // True when graph crops before last residual+FFN
    bool has_moe = false;                       // True when any layer is Sparse MoE
    bool has_shortconv = false;                 // True when any layer is Gated shortconv
    bool has_parallel_dense_moe = false;        // True when any layer is parallel Dense+MoE dual-branch FFN
    bool has_hc = false;                        // True when layers use Hyper-Connections wide residuals
    bool has_linear_hc = false;                 // True when layers use linear multi-stream Hyper-Connections
    uint32_t hc_mult = 1;
    uint32_t hc_low_rank = 0;
    MatchedHcMix hc_head;                       // Final Hyper-Connections mixer (replaces output_norm)
    MatchedLinearHcRead lhc_head_read;          // Final linear multi-stream read + output_norm
    bool has_ple = false;                       // True when any layer has PLE N-gram embeddings
    const ggml_tensor* ple_table_w = nullptr;   // Host lazy-mmap per_layer_tok_embd table
    const ggml_tensor* ple_rows_ids = nullptr;  // I32 [ple_n_heads * M] row indices
    float ple_table_scale = 1.0f;
    uint32_t ple_head_dim = 0;
    uint32_t ple_n_heads = 0;
    // Optional Gated Per-Layer Residual Input prologue (model_proj + proj_norm + host tok_embd)
    bool has_gated_ple = false;
    uint32_t gated_ple_dim = 0;
    const ggml_tensor* gated_ple_tok_embd_w = nullptr;
    const ggml_tensor* gated_ple_tok_embd_ids = nullptr;
    float gated_ple_tok_embd_scale = 1.0f;
    const ggml_tensor* gated_ple_model_proj_w = nullptr;
    const ggml_tensor* gated_ple_proj_norm_w = nullptr;
    float gated_ple_proj_norm_eps = 1e-6f;
    float gated_ple_proj_norm_scale = 1.0f;
    uint32_t hidden_size = 0;
    uint32_t M = 0;                             // Number of input tokens in this cgraph
    uint32_t n_outputs = 0;                     // Number of output tokens produced by output head

    std::vector<MatchedLlmLayer> layers;

    // Optional Output Head
    bool has_output_norm = false;
    bool embedding_output = false; // terminal normalized embeddings, no generation head or draft
    const ggml_tensor* final_hidden_tensor = nullptr; // Pipeline stage output [hidden, M] F32 when !has_output_norm && !has_lm_head
    const ggml_tensor* output_norm_w = nullptr;
    float output_norm_eps = 1e-6f;
    const ggml_tensor* output_norm_tensor = nullptr; // res->t_embd / result_norm / t_h_nextn

    // Optional MTP hidden-state capture (build_h_nextn_dev or Host embeddings_nextn)
    const ggml_tensor* h_nextn_tensor = nullptr;     // Pre-crop output_norm tensor (res->t_h_nextn)
    const ggml_tensor* h_nextn_dev = nullptr;        // Persistent h_nextn_dev [H, n_batch+n_seq_max] F32 on device
    const ggml_tensor* h_nextn_dev_idxs = nullptr;   // I64 [M] batch_idxs for h_nextn_dev scatter
    int h_nextn_write_idx = -1; // SET_ROWS already executed by the fused target, even with a sampler tail

    bool has_lm_head = false;
    const ggml_tensor* lm_head_w = nullptr;
    const ggml_tensor* lm_head_b = nullptr;
    const ggml_tensor* logits_tensor = nullptr; // res->t_logits / result_output
    float logit_scale = 1.0f;                   // Optional scalar scale after lm_head (before softcap)
    float logit_softcap = 0.0f;                 // > 0.0 when final logit softcapping c * tanh(x / c) is matched
    uint32_t vocab_size = 0;

    // Optional upstream --backend-sampling tail:
    //   - Single-row full-stack greedy & stochastic (top_k/top_p/min_p/temp/dist) via sampling_tail
    //   - Multi-row continuous batching (M=1..N) parallel greedy argmax via sampled_rows
    struct SampledRowTarget {
        uint32_t row_idx = 0;
        const ggml_tensor* token_tensor = nullptr;
        const ggml_tensor* candidates = nullptr;
        const ggml_tensor* logits_tensor = nullptr;
        bool is_temp0_greedy = false;
    };
    std::vector<SampledRowTarget> sampled_rows;
    bool has_unhandled_tail = false;

    const ggml_tensor* sampled_token_tensor = nullptr;
    const ggml_tensor* sampled_candidates = nullptr;
    const ggml_tensor* sampled_logits_tensor = nullptr;
    bool sampled_is_temp0_greedy = false;
    MatchedSamplingTail sampling_tail;

    // Index range in cgraph->nodes covered by this matched plan (all matched nodes)
    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

struct MatchedVitClamp {
    bool has_in = false;
    float in_min = 0.0f;
    float in_max = 0.0f;
    bool has_out = false;
    float out_min = 0.0f;
    float out_max = 0.0f;
    bool any() const { return has_in || has_out; }
};

struct MatchedVitLayer {
    bool is_rmsnorm = false;          // false = LayerNorm, true = RMSNorm
    bool is_conv2d_layer = false;     // true = gated spatial depthwise Conv2D block (instead of Attention)
    const ggml_tensor* ln1_w = nullptr;
    const ggml_tensor* ln1_b = nullptr;
    float ln1_eps = 1e-6f;

    // Gated spatial Conv2D operator fields (when is_conv2d_layer == true)
    const ggml_tensor* conv2d_in_proj_w = nullptr;   // [H, 3*H]
    const ggml_tensor* conv2d_spatial_w = nullptr;   // optional [kw, kh, 1, H] F32/F16/BF16
    const ggml_tensor* conv2d_out_proj_w = nullptr;  // [H, H]
    uint32_t conv2d_grid_w = 0;
    uint32_t conv2d_grid_h = 0;
    uint32_t conv2d_kw = 0;
    uint32_t conv2d_kh = 0;

    bool has_rope = true;
    bool rope_split_2d = false;       // true = split-half 2D NeoX RoPE (pos_x [0..D/2), pos_y [D/2..D))
    const ggml_tensor* rope_pos_y = nullptr;
    bool separate_qkv = false;
    const ggml_tensor* qkv_w = nullptr;
    const ggml_tensor* qkv_b = nullptr;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* q_norm_w = nullptr;
    float q_norm_eps = 1e-6f;
    const ggml_tensor* k_norm_w = nullptr;
    float k_norm_eps = 1e-6f;
    bool has_v_norm = false;
    float v_norm_eps = 1e-6f;
    RopeOpSpec rope;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;          // 0 or == n_heads for MHA; < n_heads for GQA
    uint32_t head_dim = 0;
    float attn_scale = 0.0f;
    const ggml_tensor* kq_mask = nullptr;    // Optional explicit 2D [S, S] F16/F32 block-diagonal attention mask
    std::vector<uint32_t> attn_chunk_lens;   // Optional structural grouped block-diagonal segment lengths (sum == S)

    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    const ggml_tensor* attn_post_norm_w = nullptr;
    float attn_post_norm_eps = 1e-6f;

    const ggml_tensor* ln2_w = nullptr;
    const ggml_tensor* ln2_b = nullptr;
    float ln2_eps = 1e-6f;

    bool is_glu_ffn = false;          // true = gated GLU FFN (gate + up -> GLU -> down)
    GluAct ffn_glu_act = GluAct::GeluTanh;
    const ggml_tensor* ffn_gate_w = nullptr;
    const ggml_tensor* ffn_gate_b = nullptr;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    bool fc1_gelu_erf = false; // false = GELU tanh, true = GELU erf
    uint32_t ffn_size = 0;

    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;
    const ggml_tensor* ffn_post_norm_w = nullptr;
    float ffn_post_norm_eps = 1e-6f;

    MatchedVitClamp q_clamp;
    MatchedVitClamp k_clamp;
    MatchedVitClamp v_clamp;
    MatchedVitClamp o_clamp;
    MatchedVitClamp gate_clamp;
    MatchedVitClamp up_clamp;
    MatchedVitClamp down_clamp;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedVitGraph {
    const ggml_tensor* input_patches = nullptr; // [hidden, n_patches, 1] F32 (or raw_image when has_patch_embed)
    uint32_t hidden_size = 0;
    uint32_t n_patches = 0;

    // Optional fused Patch-Embed (conv2d + bias) + Bilinear or Split-2D Lookup Pos-Embd prologue
    bool has_patch_embed = false;
    const ggml_tensor* raw_image = nullptr;        // [img_w, img_h, 3] F32 planar CHW
    float patch_in_scale = 1.0f;                   // Optional pre-conv affine scale (e.g. 2.0)
    float patch_in_bias = 0.0f;                    // Optional pre-conv affine bias (e.g. -1.0)
    const ggml_tensor* patch_embd_0 = nullptr;     // [P, P, 3, H] F32/F16/BF16
    const ggml_tensor* patch_embd_1 = nullptr;     // optional temporal frame 2 [P, P, 3, H]
    const ggml_tensor* patch_bias = nullptr;       // optional [H] F32
    const ggml_tensor* pos_embd = nullptr;         // optional [H, N*N] or [H, pos_size, 2] F32
    bool pos_embd_get_rows = false;                // true = get_rows(pos_embd, pos_embd_ids)
    const ggml_tensor* pos_embd_ids = nullptr;     // I32 [S] (when pos_embd_get_rows)
    bool pos_embd_split_2d = false;                // true = get_rows(tbl_x, ids_x) + get_rows(tbl_y, ids_y)
    const ggml_tensor* pos_embd_ids_x = nullptr;   // I32 [S] (when pos_embd_split_2d)
    const ggml_tensor* pos_embd_ids_y = nullptr;   // I32 [S] (when pos_embd_split_2d)
    uint32_t patch_size = 16;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    bool patch_spatial_merge_2x2 = false;
    bool pos_embd_align_corners = true;
    bool pos_embd_antialias = false;

    // Optional post-patchifier embedding RMSNorm (before layer 0)
    bool has_pre_embd_norm = false;
    const ggml_tensor* pre_embd_norm_w = nullptr;
    float pre_embd_norm_eps = 1e-6f;

    std::vector<MatchedVitLayer> layers;

    // Optional Post-LayerNorm(s) + 2x2 Spatial Merger (mm_0 + GELU + mm_1)
    bool has_post_ln = false;
    const ggml_tensor* post_ln_w = nullptr;
    const ggml_tensor* post_ln_b = nullptr;
    float post_ln_eps = 1e-6f;

    bool has_post_ln2 = false;
    const ggml_tensor* post_ln2_w = nullptr;
    const ggml_tensor* post_ln2_b = nullptr;
    float post_ln2_eps = 1e-6f;

    bool has_merger = false;
    bool merger_interleave_2x2 = false; // True when 2x2 spatial interleave happens right before mm_0
    uint32_t merger_grid_w = 0;
    uint32_t merger_grid_h = 0;
    uint32_t merge_factor = 4; // 2x2 = 4
    const ggml_tensor* mm0_w = nullptr;
    const ggml_tensor* mm0_b = nullptr;
    bool mm0_gelu_erf = false;
    const ggml_tensor* mm1_w = nullptr;
    const ggml_tensor* mm1_b = nullptr;
    uint32_t projection_dim = 0;

    // Optional Spatial AvgPool2D + Scale + Optional (x - std_bias)*std_scale + Unweighted RMSNorm + Linear Proj tail
    bool has_pool_proj = false;
    uint32_t pool_grid_w = 0;
    uint32_t pool_grid_h = 0;
    uint32_t pool_kernel = 1;
    float pool_scale = 1.0f;
    const ggml_tensor* std_bias = nullptr;         // optional [H] F32
    const ggml_tensor* std_scale = nullptr;        // optional [H] F32
    bool pool_rms_norm = false;
    float pool_rms_eps = 1e-6f;
    const ggml_tensor* mm_proj_w = nullptr;
    const ggml_tensor* mm_proj_b = nullptr;
    MatchedVitClamp mm_proj_clamp;

    const ggml_tensor* output_tensor = nullptr;
    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

// Generic Pre-LN BF16/F16 Vision MLP block:
//   [optional LayerNorm(in)] -> FC1(+b) -> GELU(tanh/erf) -> FC2(+b) [+ optional residual]
struct MatchedVisionMlp {
    const ggml_tensor* input_tensor = nullptr;
    const ggml_tensor* residual_tensor = nullptr; // Optional residual add after FC2
    bool has_gather_concat = false;               // true = 4-way GET_ROWS(input_tensor, gather_idx[0..3]) + CONCAT(dim=0)
    const ggml_tensor* gather_idx[4] = {};        // I32 [M] row indices into input_tensor (when has_gather_concat)
    uint32_t gather_sub_dim = 0;                  // input_tensor->ne[0] == in_dim / 4
    bool has_mean_residual = false;               // true = residual is mean_res_scale * (p0 + p1 + p2 + p3)
    float mean_res_scale = 0.25f;
    const ggml_tensor* ln_w = nullptr;
    const ggml_tensor* ln_b = nullptr;
    float ln_eps = 1e-6f;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    bool gelu_erf = false;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;
    const ggml_tensor* output_tensor = nullptr;
    uint32_t M = 0;
    uint32_t in_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t out_dim = 0;
    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

// Generic BF16/F16 Cross-Attention Resampler or Masked Window Self-Attention block:
//   [optional pre_ln] -> [optional GET_ROWS(gather_in_idx)]
//   -> Q = linear(q_in)+b, K = linear(k_in)+b, V = linear(v_in)+b
//   -> Attn(Q, K, V, [optional attn_mask]) -> O = linear(attn)+b
//   -> [optional GET_ROWS(gather_out_idx)] -> [optional + residual]
//   -> [optional LayerNorm] -> [optional final proj]
struct MatchedVisionResampler {
    const ggml_tensor* q_in = nullptr;
    const ggml_tensor* k_in = nullptr;
    const ggml_tensor* v_in = nullptr;
    const ggml_tensor* pre_ln_w = nullptr;
    const ggml_tensor* pre_ln_b = nullptr;
    float pre_ln_eps = 1e-6f;
    const ggml_tensor* gather_in_idx = nullptr;
    const ggml_tensor* gather_out_idx = nullptr;
    const ggml_tensor* attn_mask = nullptr;
    const ggml_tensor* residual_tensor = nullptr;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    const ggml_tensor* post_ln_w = nullptr;
    const ggml_tensor* post_ln_b = nullptr;
    float post_ln_eps = 1e-6f;
    const ggml_tensor* proj_w = nullptr;
    const ggml_tensor* proj_b = nullptr;
    const ggml_tensor* output_tensor = nullptr;
    uint32_t num_queries = 0;
    uint32_t num_kv = 0;
    uint32_t embed_dim = 0;
    uint32_t out_dim = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t window_size = 0; // Structural batched window self-attention size (0 = none or infer from attn_mask)
    float attn_scale = 0.0f;
    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

struct VisionGraphSegment {
    enum class Kind : uint8_t {
        VitStack = 0,
        VisionMlp = 1,
        VisionResampler = 2,
    };
    Kind kind = Kind::VitStack;
    int first_node_idx = 0;
    int last_node_idx = -1;
    std::vector<int> owned_nodes; // Exact cgraph node indices absorbed by this segment (ascending, ends at last_node_idx)
    MatchedVitGraph vit;
    MatchedVisionMlp mlp;
    MatchedVisionResampler resampler;
};

// Generic Bidirectional Transformer Encoder (BERT / RoBERTa / BGE / ModernBERT / Nomic / Jina / Gemma-Emb)
enum class BidirPoolKind : uint8_t {
    None = 0,
    ClsOrLast = 1, // GET_ROWS(t_embd, pool_ids)
    Mean = 2,      // MUL_MAT(CONT(TRANSPOSE(t_embd)), pool_mean_w)
    Rank = 3,      // CLS/MEAN -> [cls (+b) -> act -> cls_norm] -> [cls_out (+b)] -> [softmax]
};

enum class BidirFfnKind : uint8_t {
    PlainMlp = 0, // up (+b) -> UnaryAct (GELU/GELU_ERF/RELU/SILU) -> down (+b)
    Glu = 1,      // gate (+b), up (+b) -> GLU (Silu/GeluTanh/GeluErf) -> down (+b)
    SplitGlu = 2, // up_2x (+b) -> unary split-GLU (Silu/GeluTanh/GeluErf) -> down (+b)
};

struct MatchedBidirLayer {
    bool is_post_norm = false; // true = Post-Norm (BERT/RoBERTa/BGE/Nomic); false = Pre-Norm / 4-Norm Sandwich

    // Pre-attention norm (Pre-Norm / Sandwich; may be nullptr on layer 0)
    BidirNormKind attn_pre_norm_kind = BidirNormKind::None;
    const ggml_tensor* attn_pre_norm_w = nullptr;
    const ggml_tensor* attn_pre_norm_b = nullptr;
    float attn_pre_norm_eps = 1e-6f;

    // Attention projections (either fused wqkv or separate wq/wk/wv)
    const ggml_tensor* wqkv = nullptr;
    const ggml_tensor* wqkv_b = nullptr;
    const ggml_tensor* wq = nullptr;
    const ggml_tensor* wq_b = nullptr;
    const ggml_tensor* wk = nullptr;
    const ggml_tensor* wk_b = nullptr;
    const ggml_tensor* wv = nullptr;
    const ggml_tensor* wv_b = nullptr;

    // Optional QK-Norm & V-Norm
    BidirNormKind qk_norm_kind = BidirNormKind::None;
    const ggml_tensor* q_norm_w = nullptr;
    const ggml_tensor* q_norm_b = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    const ggml_tensor* k_norm_b = nullptr;
    float qk_norm_eps = 1e-6f;
    bool has_v_norm = false;
    float v_norm_eps = 1e-6f;

    // Optional Bidirectional RoPE (supports per-layer SWA dual freq_base!)
    bool has_rope = false;
    RopeOpSpec rope;

    // Attention kernel parameters (non-causal 2D mask!)
    const ggml_tensor* kq_mask = nullptr;
    float attn_scale = 0.0f;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;

    // Output projection
    const ggml_tensor* wo = nullptr;
    const ggml_tensor* wo_b = nullptr;

    // Post-attention norm (Post-Norm: applied AFTER residual add; Sandwich: applied BEFORE residual add)
    BidirNormKind attn_post_norm_kind = BidirNormKind::None;
    const ggml_tensor* attn_post_norm_w = nullptr;
    const ggml_tensor* attn_post_norm_b = nullptr;
    float attn_post_norm_eps = 1e-6f;
    bool attn_post_norm_before_res = false;

    // Pre-FFN norm (Pre-Norm / Sandwich)
    BidirNormKind ffn_pre_norm_kind = BidirNormKind::None;
    const ggml_tensor* ffn_pre_norm_w = nullptr;
    const ggml_tensor* ffn_pre_norm_b = nullptr;
    float ffn_pre_norm_eps = 1e-6f;

    // FFN weights & activation
    BidirFfnKind ffn_kind = BidirFfnKind::PlainMlp;
    UnaryActKind plain_act = UnaryActKind::GeluTanh;
    GluAct glu_act = GluAct::Silu;
    bool split_glu_swapped = false;
    const ggml_tensor* ffn_gate_w = nullptr;
    const ggml_tensor* ffn_gate_b = nullptr;
    const ggml_tensor* ffn_up_w = nullptr;
    const ggml_tensor* ffn_up_b = nullptr;
    const ggml_tensor* ffn_down_w = nullptr;
    const ggml_tensor* ffn_down_b = nullptr;
    uint32_t ffn_size = 0;

    // Post-FFN norm (Post-Norm: applied AFTER residual add; Sandwich: applied BEFORE residual add)
    BidirNormKind ffn_post_norm_kind = BidirNormKind::None;
    const ggml_tensor* ffn_post_norm_w = nullptr;
    const ggml_tensor* ffn_post_norm_b = nullptr;
    float ffn_post_norm_eps = 1e-6f;
    bool ffn_post_norm_before_res = false;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedBidirEncoderGraph {
    // Input prologue
    const ggml_tensor* input_tensor = nullptr;     // Layer 0 input [hidden, S] F32
    bool has_fused_prologue = false;               // True when tok_embd/type/pos/tok_norm are absorbed
    const ggml_tensor* tok_embd_w = nullptr;
    const ggml_tensor* tok_embd_ids = nullptr;     // I32 [S]
    float tok_embd_scale = 1.0f;
    const ggml_tensor* type_embd_w = nullptr;      // Optional [hidden] or [hidden, n_types] row 0
    const ggml_tensor* pos_embd_w = nullptr;       // Optional [hidden, max_pos]
    const ggml_tensor* pos_embd_ids = nullptr;     // Optional I32 [S]
    BidirNormKind tok_norm_kind = BidirNormKind::None;
    const ggml_tensor* tok_norm_w = nullptr;
    const ggml_tensor* tok_norm_b = nullptr;
    float tok_norm_eps = 1e-6f;

    uint32_t hidden_size = 0;
    uint32_t S = 0; // Total sequence tokens in batch (B=1..8 concatenated)

    std::vector<MatchedBidirLayer> layers;

    // Optional final output norm (Pre-Norm encoders like ModernBERT / Gemma-Embedding)
    BidirNormKind output_norm_kind = BidirNormKind::None;
    const ggml_tensor* output_norm_w = nullptr;
    const ggml_tensor* output_norm_b = nullptr;
    float output_norm_eps = 1e-6f;
    const ggml_tensor* embd_tensor = nullptr; // Unpooled [hidden, S] F32

    // Pooling / Classification / Ranking / L2-Normalize tail
    BidirPoolKind pool_kind = BidirPoolKind::None;
    bool rank_uses_mean = false;
    const ggml_tensor* pool_ids = nullptr;     // I32 [n_seqs] for CLS/LAST
    const ggml_tensor* pool_mean_w = nullptr;  // F32 [S, n_seqs] for MEAN
    const ggml_tensor* pool_tensor = nullptr;  // Intermediate pooled tensor

    // Optional Rank / Classification head
    const ggml_tensor* cls_w = nullptr;
    const ggml_tensor* cls_b = nullptr;
    bool has_cls_act = false;
    UnaryActKind cls_act = UnaryActKind::Tanh;
    BidirNormKind cls_norm_kind = BidirNormKind::None;
    const ggml_tensor* cls_norm_w = nullptr;
    const ggml_tensor* cls_norm_b = nullptr;
    float cls_norm_eps = 1e-6f;
    const ggml_tensor* cls_out_w = nullptr;
    const ggml_tensor* cls_out_b = nullptr;
    bool has_cls_softmax = false;

    // Optional trailing L2 Normalize
    bool has_l2_norm = false;
    float l2_norm_eps = 1e-12f;

    const ggml_tensor* output_tensor = nullptr; // Final graph output tensor
    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

// Match a contiguous Transformer / Hybrid-GDN / Gated-ShortConv LLM subgraph from a GGML cgraph.
// Returns true iff the entire cgraph (from first_node_idx to max_node_idx) is
// cleanly covered by matched Transformer layers + optional output head.
bool match_transformer_llm_graph(const ggml_cgraph* cgraph, MatchedLlmGraph& out, int max_node_idx = -1);

// Match a contiguous Bidirectional Transformer Encoder (Post-Norm / Pre-Norm / Sandwich,
// non-causal 2D mask, LayerNorm/RMSNorm, optional RoPE/pos_embd, CLS/MEAN/LAST/RANK pooling).
bool match_bidir_encoder_graph(const ggml_cgraph* cgraph, MatchedBidirEncoderGraph& out);

// Match a contiguous Pre-LayerNorm BF16/F16 Vision Transformer (ViT + optional Merger) subgraph
// ending at `max_node_idx` (default: last node of cgraph).
bool match_vision_vit_graph(const ggml_cgraph* cgraph, MatchedVitGraph& out, int max_node_idx = -1);

// Match a multi-stage Vision cgraph (e.g. ViT stages + mid/tail spatial-merge MLPs + Cross-Attention Resampler)
// into non-overlapping, DAG-sound 4-core NPU segments. Returns true iff at least one ViT stack is matched.
bool plan_vision_graph_segments(const ggml_cgraph* cgraph, std::vector<VisionGraphSegment>& out_segments);

// ============================================================================
// Pure-DAG Audio / Encoder-Decoder Subgraph Plans
// (Generic 1D Conv Stem, Bidirectional Encoder, Cross-KV Precompute, and
//  Autoregressive Encoder-Decoder Decoder — zero architecture hardcoding.)
// ============================================================================

struct MatchedConv1dStage {
    const ggml_tensor* weight = nullptr; // [K_w, C_in, C_out] F16/F32/BF16
    const ggml_tensor* bias = nullptr;   // Optional [1, C_out] or [C_out] F32
    uint32_t kernel_size = 0;
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t in_len = 0;
    uint32_t out_len = 0;
    uint32_t stride = 1;
    uint32_t padding = 0;
    uint32_t dilation = 1;
    bool has_gelu = false;
    bool gelu_erf = false;
    const ggml_tensor* stage_out = nullptr;
};

struct MatchedConv1dStemGraph {
    const ggml_tensor* input_tensor = nullptr;  // [L_in, C_in] F32
    const ggml_tensor* output_tensor = nullptr; // [L_out, C_out] F32
    std::vector<MatchedConv1dStage> stages;
    uint64_t structural_hash = 0;
};

struct MatchedAudioEncoderLayer {
    const ggml_tensor* ln1_w = nullptr;
    const ggml_tensor* ln1_b = nullptr;
    float ln1_eps = 1e-5f;

    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    float q_scale = 1.0f;
    float k_scale = 1.0f;
    float attn_scale = 0.0f;

    const ggml_tensor* ln2_w = nullptr;
    const ggml_tensor* ln2_b = nullptr;
    float ln2_eps = 1e-5f;

    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    bool gelu_erf = false;
    uint32_t ffn_size = 0;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedConv2dStemStage {
    const ggml_tensor* weight = nullptr; // [KW, KH, IC, OC] F16/F32/BF16
    const ggml_tensor* bias = nullptr;   // Optional [OC] or [1,1,OC] F32
    uint32_t kw = 0;
    uint32_t kh = 0;
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    uint32_t stride_w = 1;
    uint32_t stride_h = 1;
    uint32_t pad_w = 0;
    uint32_t pad_h = 0;
    uint32_t dil_w = 1;
    uint32_t dil_h = 1;
    bool has_gelu = false;
    bool gelu_erf = false;
};

struct MatchedChunkedConv2dStem {
    bool valid = false;
    uint32_t raw_frames = 0;       // Input width before chunk padding (ne[0])
    uint32_t n_mel = 0;            // Input height (ne[1])
    uint32_t chunk_size = 0;       // Chunk width along time
    uint32_t n_chunks = 0;         // Number of padded chunks
    uint32_t tokens_per_chunk = 0; // Conv output width per chunk
    std::vector<MatchedConv2dStemStage> stages;
    const ggml_tensor* proj_w = nullptr; // [OH*OC, H]
    const ggml_tensor* proj_b = nullptr; // Optional [H]
    bool pos_repeated_per_chunk = false;
};

enum class EncoderMlpAct : uint8_t {
    GeluTanh = 0,
    GeluErf = 1,
    Relu = 2,
};

struct MatchedEncoderMlpHead {
    bool valid = false;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    bool gelu_erf = false;
    EncoderMlpAct act = EncoderMlpAct::GeluTanh;
    uint32_t mid_size = 0;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;
    uint32_t out_size = 0;
};

struct MatchedAudioAvgPool {
    bool valid = false;
    uint32_t kernel = 0;
    uint32_t stride = 0;
    uint32_t out_tokens = 0;
};

struct MatchedAudioEncoderGraph {
    const ggml_tensor* input_tensor = nullptr; // Pre-transpose [S, H], [H, S], or [raw_frames, n_mel] F32
    bool input_transposed = false;             // True when input_tensor is [S, H] (ne[0]=S, ne[1]=H) transposed to [H, S]
    const ggml_tensor* pos_embd = nullptr;     // Optional [H, S_max] F32 leaf
    size_t pos_embd_byte_offset = 0;

    std::vector<MatchedConv1dStage> conv1d_stem; // Optional inline 1D conv stem prologue
    MatchedChunkedConv2dStem conv2d_stem;        // Optional chunked 2D conv stem prologue

    uint32_t S = 0;
    uint32_t hidden_size = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    bool uses_flash_attn = true;

    std::vector<MatchedAudioEncoderLayer> layers;

    const ggml_tensor* final_ln_w = nullptr;
    const ggml_tensor* final_ln_b = nullptr;
    float final_ln_eps = 1e-5f;

    MatchedEncoderMlpHead mlp_head;            // Optional 2-layer MLP projector tail
    MatchedAudioAvgPool avg_pool;              // Optional trailing 1D average pool along token dim

    const ggml_tensor* output_tensor = nullptr;
    uint64_t structural_hash = 0;
};

struct MatchedCrossKvLayer {
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    float k_scale = 1.0f;
    size_t k_dst_byte_offset = 0;
    size_t v_dst_byte_offset = 0;
};

struct MatchedCrossKvGraph {
    const ggml_tensor* input_enc = nullptr;  // [H, S_enc] F32
    const ggml_tensor* kv_cross_k = nullptr; // Persistent base tensor
    const ggml_tensor* kv_cross_v = nullptr; // Persistent base tensor
    uint32_t S_enc = 0;
    uint32_t hidden_size = 0;
    bool is_flash_attn_layout = true;
    std::vector<MatchedCrossKvLayer> layers;
    uint64_t structural_hash = 0;
};

struct MatchedEncDecDecoderLayer {
    // Self-Attention
    const ggml_tensor* self_ln_w = nullptr;
    const ggml_tensor* self_ln_b = nullptr;
    float self_ln_eps = 1e-5f;
    const ggml_tensor* self_q_w = nullptr;
    const ggml_tensor* self_q_b = nullptr;
    const ggml_tensor* self_k_w = nullptr;
    const ggml_tensor* self_k_b = nullptr;
    const ggml_tensor* self_v_w = nullptr;
    const ggml_tensor* self_v_b = nullptr;
    const ggml_tensor* self_o_w = nullptr;
    const ggml_tensor* self_o_b = nullptr;
    float self_q_scale = 1.0f;
    float self_k_scale = 1.0f;
    float self_attn_scale = 1.0f;

    // Cross-Attention
    const ggml_tensor* cross_ln_w = nullptr;
    const ggml_tensor* cross_ln_b = nullptr;
    float cross_ln_eps = 1e-5f;
    const ggml_tensor* cross_q_w = nullptr;
    const ggml_tensor* cross_q_b = nullptr;
    const ggml_tensor* cross_o_w = nullptr;
    const ggml_tensor* cross_o_b = nullptr;
    float cross_attn_scale = 1.0f;
    size_t cross_k_byte_offset = 0;
    size_t cross_v_byte_offset = 0;

    // FFN
    const ggml_tensor* ffn_ln_w = nullptr;
    const ggml_tensor* ffn_ln_b = nullptr;
    float ffn_ln_eps = 1e-5f;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    bool gelu_erf = false;
    uint32_t ffn_size = 0;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedEncDecDecoderGraph {
    // Token + Position Embedding prologue
    const ggml_tensor* tok_embd_w = nullptr;
    const ggml_tensor* tok_ids = nullptr;
    const ggml_tensor* pos_embd_w = nullptr;
    const ggml_tensor* pos_ids = nullptr;

    // Attention masks and persistent KV caches
    const ggml_tensor* kq_mask = nullptr;    // F32 [n_kv, n_tokens, 1]
    const ggml_tensor* kv_self_k = nullptr;  // Persistent self KV K
    const ggml_tensor* kv_self_v = nullptr;  // Persistent self KV V
    const ggml_tensor* kv_cross_k = nullptr; // Persistent cross KV K
    const ggml_tensor* kv_cross_v = nullptr; // Persistent cross KV V

    uint32_t n_tokens = 0;
    uint32_t n_kv = 0;
    uint32_t kv_head = 0;
    uint32_t n_ctx = 0;
    uint32_t n_audio_ctx = 0;
    uint32_t hidden_size = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    bool uses_flash_attn = true;

    std::vector<MatchedEncDecDecoderLayer> layers;

    // Final LayerNorm + Vocabulary Projection
    const ggml_tensor* final_ln_w = nullptr;
    const ggml_tensor* final_ln_b = nullptr;
    float final_ln_eps = 1e-5f;
    const ggml_tensor* lm_head_w = nullptr;
    const ggml_tensor* lm_head_b = nullptr;
    const ggml_tensor* logits_tensor = nullptr;

    uint64_t structural_hash = 0;
};

bool match_conv1d_stem_graph(const ggml_cgraph* cgraph, MatchedConv1dStemGraph& out);
bool match_audio_encoder_graph(const ggml_cgraph* cgraph, MatchedAudioEncoderGraph& out);
bool match_cross_kv_graph(const ggml_cgraph* cgraph, MatchedCrossKvGraph& out);
bool match_encdec_decoder_graph(const ggml_cgraph* cgraph, MatchedEncDecDecoderGraph& out);

// ============================================================================
// Pure-DAG Macaron Conformer Audio Encoder Plan
// (Conv2D/DW Subsampling Stem -> N x [Half-FFN1 + QK-Norm/RoPE Self-Attn
//  + GLU-DepthwiseConv1D-Affine-SiLU + Half-FFN2] -> RMSNorm -> Linear Bridge)
// ============================================================================

struct MatchedConformerStemStage {
    const ggml_tensor* weight = nullptr; // [KW, KH, IC, OC] or [KW, KH, 1, C] (DW)
    const ggml_tensor* bias = nullptr;   // Optional [OC] or [1, 1, OC, 1] F32
    bool is_depthwise = false;
    uint32_t kw = 0;
    uint32_t kh = 0;
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    uint32_t stride_w = 1;
    uint32_t stride_h = 1;
    uint32_t pad_w = 0;
    uint32_t pad_h = 0;
    uint32_t dil_w = 1;
    uint32_t dil_h = 1;
    bool has_silu = false;
    bool has_relu = false;
};

struct MatchedConformerFfn {
    const ggml_tensor* norm_w = nullptr;
    float norm_eps = 1e-6f;
    const ggml_tensor* gate_w = nullptr;
    const ggml_tensor* gate_b = nullptr;
    const ggml_tensor* up_w = nullptr;
    const ggml_tensor* up_b = nullptr;
    const ggml_tensor* down_w = nullptr;
    const ggml_tensor* down_b = nullptr;
    uint32_t ffn_size = 0;
    float res_scale = 0.5f;
};

struct MatchedConformerLayer {
    MatchedConformerFfn ffn1;

    // Self-Attention (optional QK-Norm + RoPE)
    const ggml_tensor* attn_norm_w = nullptr;
    float attn_norm_eps = 1e-6f;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    const ggml_tensor* q_norm_w = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    float qk_norm_eps = 1e-6f;
    bool has_rope = false;
    RopeOpSpec rope;
    float attn_scale = 0.0f;

    // Conformer Conv Module: RMSNorm -> PW1 -> SplitGLU(sigmoid) -> DWConv1D -> Affine -> SiLU -> PW2
    const ggml_tensor* conv_norm_pre_w = nullptr;
    float conv_norm_pre_eps = 1e-6f;
    const ggml_tensor* conv_pw1_w = nullptr;
    const ggml_tensor* conv_pw1_b = nullptr;
    const ggml_tensor* conv_dw_w = nullptr;   // [kernel_size, H] F32
    const ggml_tensor* conv_dw_b = nullptr;   // [H] F32
    uint32_t conv_kernel_size = 9;
    uint32_t conv_pad_left = 4;
    uint32_t conv_pad_right = 4;
    const ggml_tensor* conv_bn_w = nullptr;   // [H] F32
    const ggml_tensor* conv_bn_b = nullptr;   // [H] F32
    const ggml_tensor* conv_pw2_w = nullptr;
    const ggml_tensor* conv_pw2_b = nullptr;

    MatchedConformerFfn ffn2;
    const ggml_tensor* layer_out = nullptr;
};

struct MatchedConformerEncoderGraph {
    const ggml_tensor* input_tensor = nullptr; // [T_mel, n_mel] F32 (before transpose)
    const ggml_tensor* pos_tensor = nullptr;   // [S] I32 (RoPE positions)
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;

    std::vector<MatchedConformerStemStage> stem_stages;
    const ggml_tensor* pre_enc_out_w = nullptr;
    const ggml_tensor* pre_enc_out_b = nullptr;

    uint32_t S = 0;
    uint32_t hidden_size = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    bool uses_flash_attn = true;

    std::vector<MatchedConformerLayer> layers;

    const ggml_tensor* post_norm_w = nullptr;
    float post_norm_eps = 1e-6f;
    const ggml_tensor* out_proj_w = nullptr;
    const ggml_tensor* out_proj_b = nullptr;
    uint32_t out_dim = 0;

    const ggml_tensor* output_tensor = nullptr;
    uint64_t structural_hash = 0;
};

// Pure-DAG Streaming Chunked-RPE Macaron Conformer Encoder (with optional input/output clamps,
// non-gated SiLU half-step FFNs, blocked RPE + softcap local self-attention, causal streaming
// DW Conv1D, and explicit state_in_* / state_out_* tensors).
struct MatchedStreamConfStemStage {
    const ggml_tensor* state_in = nullptr;  // [freq, in_ch] F32
    const ggml_tensor* state_out = nullptr; // [freq, in_ch] F32
    const ggml_tensor* conv_w = nullptr;    // [kw, kh, in_ch, out_ch]
    const ggml_tensor* conv_b = nullptr;    // optional [out_ch] F32
    const ggml_tensor* norm_w = nullptr;    // optional [out_ch] F32 (channel LayerNorm weight)
    float norm_eps = 1e-6f;
    bool has_relu = true;
    uint32_t in_w = 0, in_h = 0, in_ch = 0; // in_h = T_in (before state_in concat)
    uint32_t out_w = 0, out_h = 0, out_ch = 0;
    uint32_t kw = 3, kh = 3;
    uint32_t stride_w = 2, stride_h = 2;
    uint32_t pad_left = 1, pad_right = 1, pad_top = 0, pad_bottom = 1;
};

struct MatchedStreamConfFfn {
    const ggml_tensor* norm_w = nullptr;
    float norm_eps = 1e-6f;
    const ggml_tensor* up_w = nullptr;
    const ggml_tensor* up_b = nullptr;
    MatchedVitClamp up_clamp;
    const ggml_tensor* down_w = nullptr;
    const ggml_tensor* down_b = nullptr;
    MatchedVitClamp down_clamp;
    const ggml_tensor* post_norm_w = nullptr;
    float post_norm_eps = 1e-6f;
    uint32_t ffn_size = 0;
    float res_scale = 0.5f;
};

struct MatchedStreamConfLayer {
    MatchedStreamConfFfn ffn1;

    // Chunked Local RPE Self-Attention + streaming KV state
    const ggml_tensor* attn_norm_w = nullptr;
    float attn_norm_eps = 1e-6f;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    MatchedVitClamp q_clamp;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    MatchedVitClamp k_clamp;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    MatchedVitClamp v_clamp;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    MatchedVitClamp o_clamp;
    const ggml_tensor* attn_post_norm_w = nullptr;
    float attn_post_norm_eps = 1e-6f;
    const ggml_tensor* per_dim_q_scale_w = nullptr; // optional [D] F32
    const ggml_tensor* per_dim_k_scale_w = nullptr; // optional [D] F32
    const ggml_tensor* attn_k_rel_w = nullptr;      // optional [H, H]
    float q_scale = 1.0f;
    float k_scale = 1.0f;
    float softcap = 50.0f;
    const ggml_tensor* state_in_k = nullptr;  // [H, P] F32
    const ggml_tensor* state_out_k = nullptr; // [H, P] F32
    const ggml_tensor* state_in_v = nullptr;  // [H, P] F32
    const ggml_tensor* state_out_v = nullptr; // [H, P] F32

    // Causal Streaming Depthwise Conv1D Module
    const ggml_tensor* conv_norm_pre_w = nullptr;
    float conv_norm_pre_eps = 1e-6f;
    const ggml_tensor* conv_pw1_w = nullptr;
    const ggml_tensor* conv_pw1_b = nullptr;
    MatchedVitClamp conv_pw1_clamp;
    const ggml_tensor* conv_dw_w = nullptr;   // [K, H] F32
    const ggml_tensor* conv_dw_b = nullptr;   // optional [H] F32
    uint32_t conv_kernel_size = 5;
    const ggml_tensor* conv_norm_w = nullptr; // optional [H] F32 (RMSNorm)
    float conv_norm_eps = 1e-6f;
    const ggml_tensor* conv_pw2_w = nullptr;
    const ggml_tensor* conv_pw2_b = nullptr;
    MatchedVitClamp conv_pw2_clamp;
    const ggml_tensor* state_in_conv = nullptr;  // [K-1, H] F32
    const ggml_tensor* state_out_conv = nullptr; // [K-1, H] F32

    MatchedStreamConfFfn ffn2;

    const ggml_tensor* ln2_w = nullptr; // optional layer-end RMSNorm
    float ln2_eps = 1e-6f;
    const ggml_tensor* layer_out = nullptr;
};

struct MatchedStreamingConformerGraph {
    const ggml_tensor* input_tensor = nullptr;  // [T_raw, n_mel] F32
    const ggml_tensor* state_in_pos = nullptr;  // optional [1, 1] F32
    const ggml_tensor* state_out_pos = nullptr; // optional [1, 1] F32
    const ggml_tensor* pos_emb = nullptr;       // [H, R] F32
    const ggml_tensor* kq_mask = nullptr;       // [S_ctx, C, B] F32
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;

    std::vector<MatchedStreamConfStemStage> stem_stages;
    const ggml_tensor* sscp_inp_proj_w = nullptr;
    const ggml_tensor* sscp_inp_proj_b = nullptr;
    MatchedVitClamp sscp_inp_proj_clamp;

    uint32_t S = 0;          // n_pos after stem
    uint32_t hidden_size = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t chunk_size = 0; // C
    uint32_t max_past = 0;   // P (S_ctx = C + P, R = P + 1)

    std::vector<MatchedStreamConfLayer> layers;

    // Optional output projection + RMSNorm + multimodal projection
    const ggml_tensor* audio_out_proj_w = nullptr;
    const ggml_tensor* audio_out_proj_b = nullptr;
    MatchedVitClamp audio_out_proj_clamp;
    bool has_final_rms_norm = false;
    float final_rms_eps = 1e-6f;
    const ggml_tensor* final_rms_w = nullptr; // optional mm_soft_emb_norm_w
    const ggml_tensor* mm_input_proj_w = nullptr;
    const ggml_tensor* mm_input_proj_b = nullptr;
    MatchedVitClamp mm_input_proj_clamp;
    uint32_t out_dim = 0;

    const ggml_tensor* output_tensor = nullptr;
    uint64_t structural_hash = 0;
};

// ============================================================================
// Pure-DAG RMSNorm + RoPE + QK-Norm Cross-Attention Enc-Dec Decoder Plan
// (GQA Self-Attention with SET_ROWS KV cache + Inline-Cross-KV MHA/GQA
//  Cross-Attention with optional QK-Norm + SwiGLU FFN + Output Head)
// ============================================================================

struct MatchedRopeEncDecLayer {
    // Self-Attention
    const ggml_tensor* self_norm_w = nullptr;
    float self_norm_eps = 1e-6f;
    const ggml_tensor* self_q_w = nullptr;
    const ggml_tensor* self_q_b = nullptr;
    const ggml_tensor* self_k_w = nullptr;
    const ggml_tensor* self_k_b = nullptr;
    const ggml_tensor* self_v_w = nullptr;
    const ggml_tensor* self_v_b = nullptr;
    const ggml_tensor* self_o_w = nullptr;
    const ggml_tensor* self_o_b = nullptr;
    const ggml_tensor* self_q_norm_w = nullptr;
    const ggml_tensor* self_k_norm_w = nullptr;
    float self_qk_norm_eps = 1e-6f;
    bool self_has_rope = true;
    RopeOpSpec self_rope;
    float self_attn_scale = 0.0f;
    const ggml_tensor* self_k_cache = nullptr;
    const ggml_tensor* self_v_cache = nullptr;
    const ggml_tensor* self_k_cache_view = nullptr;
    const ggml_tensor* self_k_idxs = nullptr;
    const ggml_tensor* self_v_idxs = nullptr;
    const ggml_tensor* self_kq_mask = nullptr;

    // Cross-Attention (inline K/V from embd_enc, optional QK-Norm, no RoPE)
    const ggml_tensor* cross_norm_w = nullptr;
    float cross_norm_eps = 1e-6f;
    const ggml_tensor* cross_q_w = nullptr;
    const ggml_tensor* cross_q_b = nullptr;
    const ggml_tensor* cross_k_w = nullptr;
    const ggml_tensor* cross_k_b = nullptr;
    const ggml_tensor* cross_v_w = nullptr;
    const ggml_tensor* cross_v_b = nullptr;
    const ggml_tensor* cross_o_w = nullptr;
    const ggml_tensor* cross_o_b = nullptr;
    const ggml_tensor* cross_q_norm_w = nullptr;
    const ggml_tensor* cross_k_norm_w = nullptr;
    float cross_qk_norm_eps = 1e-6f;
    float cross_attn_scale = 0.0f;
    const ggml_tensor* cross_kq_mask = nullptr;

    // SwiGLU FFN
    const ggml_tensor* ffn_norm_w = nullptr;
    float ffn_norm_eps = 1e-6f;
    const ggml_tensor* ffn_gate_w = nullptr;
    const ggml_tensor* ffn_gate_b = nullptr;
    const ggml_tensor* ffn_up_w = nullptr;
    const ggml_tensor* ffn_up_b = nullptr;
    const ggml_tensor* ffn_down_w = nullptr;
    const ggml_tensor* ffn_down_b = nullptr;
    uint32_t ffn_size = 0;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedRopeEncDecDecoderGraph {
    const ggml_tensor* tok_embd_w = nullptr;
    const ggml_tensor* tok_ids = nullptr;        // Optional I32 [M]
    const ggml_tensor* input_embd = nullptr;     // Layer 0 input [H, M] F32
    const ggml_tensor* embd_enc = nullptr;       // Encoder hidden [H, n_enc] F32
    const ggml_tensor* inp_pos = nullptr;        // I32 [M]
    const ggml_tensor* inp_out_ids = nullptr;    // Optional I32 [n_outputs]

    uint32_t M = 0;
    uint32_t n_outputs = 0;
    uint32_t n_enc = 0;
    uint32_t n_kv = 0;
    uint32_t max_seq = 0;
    uint32_t hidden_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t n_cross_heads = 0;
    uint32_t n_cross_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    bool uses_flash_attn = true;

    std::vector<MatchedRopeEncDecLayer> layers;

    const ggml_tensor* output_norm_w = nullptr;
    float output_norm_eps = 1e-6f;
    const ggml_tensor* result_norm_tensor = nullptr;
    const ggml_tensor* lm_head_w = nullptr;
    const ggml_tensor* lm_head_b = nullptr;
    const ggml_tensor* logits_tensor = nullptr;

    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

struct MatchedStftMelGraph {
    const ggml_tensor* inp_samples = nullptr; // [N_samples] F32 (or strided view base)
    const ggml_tensor* frames_view = nullptr; // VIEW [frame_size, n_frames] with hop stride
    const ggml_tensor* inp_dft = nullptr;     // [frame_size, 2 * n_fft_bins] F32
    const ggml_tensor* inp_filters = nullptr; // [n_fft_bins, n_mel] F32
    const ggml_tensor* output_tensor = nullptr;

    uint32_t frame_size = 0;
    uint32_t n_frames = 0;
    uint32_t hop_length = 0;
    uint32_t n_fft_bins = 0;
    uint32_t n_mel = 0;
    float scale = 1.0f;
    float bias = 0.0f;
    bool use_magnitude = false;
    bool has_clamp = false;
    float clamp_min = 0.0f;
    float clamp_max = 0.0f;

    uint64_t structural_hash = 0;
};

bool match_stft_mel_graph(const ggml_cgraph* cgraph, MatchedStftMelGraph& out);
bool match_conformer_encoder_graph(const ggml_cgraph* cgraph, MatchedConformerEncoderGraph& out);
bool match_streaming_conformer_graph(const ggml_cgraph* cgraph, MatchedStreamingConformerGraph& out);
bool match_rope_encdec_decoder_graph(const ggml_cgraph* cgraph, MatchedRopeEncDecDecoderGraph& out);

// ============================================================================
// Pure-DAG 2D-BN-ResNet + Context-Gated Dense TDNN + StatsPool Encoder Plan
// (Generic 2D-BN-ResNet frontend -> Strided Conv1D -> Dense Context-Gated
//  Dilated TDNN blocks -> Mean/Std StatsPool -> Linear+BN1D head)
// ============================================================================

struct MatchedFrozenBn {
    const ggml_tensor* mean = nullptr; // [C] F32
    const ggml_tensor* var = nullptr;  // [C] F32
    const ggml_tensor* w = nullptr;    // Optional [C] F32 (null when affine=false)
    const ggml_tensor* b = nullptr;    // Optional [C] F32 (null when affine=false)
    float eps = 1e-5f;
};

struct MatchedBnConv2dOp {
    const ggml_tensor* weight = nullptr; // [KW, KH, IC, OC] F16/F32/BF16
    MatchedFrozenBn bn;
    uint32_t kw = 0;
    uint32_t kh = 0;
    uint32_t ic = 0;
    uint32_t oc = 0;
    uint32_t stride_w = 1;
    uint32_t stride_h = 1;
    uint32_t pad_w = 0;
    uint32_t pad_h = 0;
    uint32_t dil_w = 1;
    uint32_t dil_h = 1;
};

struct MatchedBnRes2dBlock {
    MatchedBnConv2dOp conv1;
    MatchedBnConv2dOp conv2;
    bool has_shortcut = false;
    MatchedBnConv2dOp shortcut;
};

struct MatchedContextGatedTdnnLayer {
    MatchedFrozenBn nl1_bn;
    const ggml_tensor* linear1_w = nullptr; // [1, C_in, C_bn]
    MatchedFrozenBn nl2_bn;
    const ggml_tensor* local_w = nullptr;   // [K, C_bn, C_growth]
    uint32_t local_pad = 0;
    uint32_t local_dil = 1;
    uint32_t seg_len = 100;
    const ggml_tensor* ctx1_w = nullptr;    // [1, C_bn, C_ctx]
    const ggml_tensor* ctx1_b = nullptr;    // [C_ctx] F32
    const ggml_tensor* ctx2_w = nullptr;    // [1, C_ctx, C_growth]
    const ggml_tensor* ctx2_b = nullptr;    // [C_growth] F32
    uint32_t in_channels = 0;
    uint32_t bn_channels = 0;
    uint32_t ctx_channels = 0;
    uint32_t growth_channels = 0;
};

struct MatchedDenseTdnnBlock {
    std::vector<MatchedContextGatedTdnnLayer> layers;
    MatchedFrozenBn transit_bn;
    const ggml_tensor* transit_w = nullptr; // [1, C_total, C_out]
    uint32_t out_channels = 0;
};

struct MatchedConvTdnnPoolGraph {
    const ggml_tensor* input_tensor = nullptr;  // [T, F] F32
    const ggml_tensor* segfix_tensor = nullptr; // [S] F32 ceil-mode segment rescale input
    const ggml_tensor* output_tensor = nullptr; // [out_dim] F32

    uint32_t T = 0;
    uint32_t F = 0;
    uint32_t T1 = 0;
    uint32_t S = 0;
    uint32_t seg_len = 100;

    MatchedBnConv2dOp stem_conv1;
    std::vector<MatchedBnRes2dBlock> res2d_blocks;
    MatchedBnConv2dOp stem_conv2;
    uint32_t fcm_out_h = 0;
    uint32_t fcm_out_c = 0;

    const ggml_tensor* tdnn_w = nullptr;
    uint32_t tdnn_stride = 2;
    uint32_t tdnn_pad_l = 2;
    uint32_t tdnn_pad_r = 2;
    uint32_t tdnn_out_c = 0;
    MatchedFrozenBn tdnn_bn;

    std::vector<MatchedDenseTdnnBlock> blocks;

    MatchedFrozenBn out_bn;
    uint32_t pool_channels = 0;
    bool unbiased_std = true;
    const ggml_tensor* dense_w = nullptr;
    MatchedFrozenBn dense_bn;
    uint32_t out_dim = 0;

    uint64_t structural_hash = 0;
};

bool match_conv_tdnn_pool_graph(const ggml_cgraph* cgraph, MatchedConvTdnnPoolGraph& out);

// ============================================================================
// Pure-DAG Loop Transformer with Depth-Attention Residuals, ShortConv,
// Indexed Relative-Position Bias Attention, and SiTU Sparse MoE
// (Zero model-name hardcoding — matched strictly by op topology & dataflow)
// ============================================================================

struct MatchedDepthMix {
    bool active = false;
    std::vector<int32_t> state_slots;   // Physical activation slot IDs in exact concat order
    const ggml_tensor* query = nullptr; // [hidden, n_queries] F32
    uint32_t n_queries = 0;
    float rms_eps = 1e-6f;
    float score_scale = 0.0f;
};

struct MatchedLoopControl {
    bool active = false;
    const ggml_tensor* ctrl_down = nullptr;   // [2 * hidden, gate_rank]
    const ggml_tensor* ctrl_gain = nullptr;   // [gate_rank, hidden]
    const ggml_tensor* ctrl_forget = nullptr; // [gate_rank, hidden]
    uint32_t gate_rank = 0;
    float rms_eps = 1e-6f;
};

struct MatchedResidualConv {
    const ggml_tensor* conv_w = nullptr;     // [l_cache, channels] F32
    const ggml_tensor* dyn_proj_w = nullptr; // Optional [hidden, l_cache * n_dyn_heads]
    uint32_t channels = 0;
    uint32_t conv_kernel = 0;
    uint32_t n_dyn_heads = 0;
    float out_scale = 0.0f;
    size_t state_slice_bytes = 0;
};

struct MatchedLoopVisit {
    int32_t inp_slot = -1;       // Slot holding inpSA
    int32_t out_slot = -1;       // Slot written with visit output l_out
    bool is_swa = true;
    bool has_tau = false;
    bool attn_has_residual = true;

    // Recurrent conv state for this visit's cache slot
    const ggml_tensor* conv_states_all = nullptr;
    const ggml_tensor* conv_s_copy = nullptr;
    uint32_t conv_n_seqs = 1;
    uint32_t conv_n_seq_tokens = 1;
    uint32_t conv_rs_head = 0;
    int32_t conv_rs_zero = -1;
    bool conv_rs_in_place = true;

    // Cross-pass loop messages & 4 low-rank controllers (0=Q, 1=K, 2=V, 3=FFN)
    MatchedDepthMix loop_msg_mix;
    std::array<MatchedLoopControl, 4> loop_ctrl;

    // Pre-attention depth mix (inactive on visit 0)
    MatchedDepthMix attn_res_mix;

    // Pre-attention RMSNorms (SWA: all 3 point to attn_norm; Full: q/k/v_inp_norm)
    const ggml_tensor* attn_norm_w[3] = {nullptr, nullptr, nullptr};
    float attn_norm_eps = 1e-6f;

    // Attention projections, L2 clips, sink projection, relative bias
    const ggml_tensor* wq = nullptr;
    const ggml_tensor* wk = nullptr;
    const ggml_tensor* wv = nullptr;
    const ggml_tensor* wo = nullptr;
    const ggml_tensor* wqkv_gate = nullptr;
    const ggml_tensor* attn_q_clip = nullptr;
    const ggml_tensor* attn_sink_proj = nullptr;
    const ggml_tensor* attn_rel = nullptr;
    const ggml_tensor* attn_rel_bias = nullptr;
    const ggml_tensor* attn_rel_clip = nullptr;
    float qk_clip = 22.6274166f;
    float rel_clip = 8.0f;
    float v_norm_eps = 1e-6f;

    // 4 residual causal short convolutions
    MatchedResidualConv k_conv;
    MatchedResidualConv v_conv;
    MatchedResidualConv attn_post_conv;
    MatchedResidualConv ffn_post_conv;

    // Attention KV cache, mask, indexed relative bias
    const ggml_tensor* k_cache = nullptr;
    const ggml_tensor* v_cache = nullptr;
    const ggml_tensor* k_cache_view = nullptr;
    const ggml_tensor* k_idxs = nullptr;
    const ggml_tensor* v_idxs = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    const ggml_tensor* bias_idxs = nullptr;
    const ggml_tensor* kv_rows = nullptr;
    uint32_t fa_n_streams = 1;
    uint32_t fa_n_tps = 1;
    float attn_scale = 0.0f;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t n_rel = 0;
    uint32_t rel_extent = 0;

    // Pre-FFN depth mix, RMSNorm, SiTU Sparse MoE
    MatchedDepthMix ffn_res_mix;
    const ggml_tensor* ffn_norm_w = nullptr;
    float ffn_norm_eps = 1e-6f;
    const ggml_tensor* ffn_gate_inp = nullptr;
    const ggml_tensor* ffn_exp_probs_b = nullptr;
    const ggml_tensor* ffn_gate_up_exps = nullptr;
    const ggml_tensor* ffn_gate_up_scale = nullptr;
    const ggml_tensor* ffn_down_exps = nullptr;
    const ggml_tensor* ffn_down_scale = nullptr;
    uint32_t n_experts = 0;
    uint32_t top_k = 0;
    uint32_t ffn_exp_size = 0;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 1.0f;
    float expert_norm_eps = 1e-20f;

    const ggml_tensor* layer_out = nullptr;
};

struct MatchedLoopGraph {
    const ggml_tensor* input_embd = nullptr;
    bool has_fused_get_rows = false;
    const ggml_tensor* tok_embd_weight = nullptr;
    const ggml_tensor* tok_embd_ids = nullptr;
    const ggml_tensor* tok_norm_w = nullptr;
    float tok_norm_eps = 1e-6f;

    const ggml_tensor* inp_pos = nullptr;
    float log_scale_floor = 8192.0f;
    float log_scale_alpha = 0.1f;

    uint32_t hidden_size = 0;
    uint32_t M = 0;
    uint32_t n_outputs = 0;
    uint32_t n_slots = 0;

    std::vector<MatchedLoopVisit> visits;

    MatchedDepthMix output_res_mix;
    const ggml_tensor* output_norm_w = nullptr;
    float output_norm_eps = 1e-6f;
    const ggml_tensor* output_norm_tensor = nullptr;
    const ggml_tensor* inp_out_ids = nullptr;
    const ggml_tensor* lm_head_w = nullptr;
    const ggml_tensor* logits_tensor = nullptr;
    float logit_softcap = 0.0f;
    uint32_t vocab_padded = 0;
    uint32_t vocab_unpadded = 0;

    int first_node_idx = 0;
    int last_node_idx = -1;
    uint64_t structural_hash = 0;
};

bool match_loop_transformer_graph(const ggml_cgraph* cgraph, MatchedLoopGraph& out, int max_node_idx = -1);

// Precomputed RoPE inverse frequencies (eliminates per-step std::pow & yarn_corr_dims!)
struct RopeFreqTable {
    bool valid = false;
    int32_t n_dims = 0;
    int32_t mode = 0;
    int32_t no_trunc = 0;
    int32_t n_ctx_orig = 0;
    float freq_base = 0.0f;
    float freq_scale = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast = 0.0f;
    float beta_slow = 0.0f;
    int32_t sections[4] = {0, 0, 0, 0};
    uint32_t head_dim = 0;
    const void* freq_factors_ptr = nullptr;
    uint32_t out_pairs = 0;
    float eff_mscale = 1.0f;
    std::vector<float> inv_freq; // [out_pairs]: effective angle multiplier per position!
    std::vector<uint8_t> mrope_axis; // [out_pairs]: 0=T, 1=H, 2=W, 3=E

    bool matches(const RopeOpSpec& s, uint32_t hd, const float* ff) const;
};

void build_rope_freq_table(const RopeOpSpec& spec, const float* freq_factors,
                           uint32_t head_dim, RopeFreqTable& table);

// Compute exact GGML-compatible RoPE cos/sin [M, rotary_dim/2] F32 using cached RopeFreqTable
void compute_ggml_rope_cos_sin_fast(const RopeFreqTable& table,
                                    const int32_t* pos_data,
                                    uint32_t M,
                                    float* out_cos,
                                    float* out_sin);

// Compute exact GGML-compatible RoPE cos/sin [M, rotary_dim/2] F32 for any RopeOpSpec
// (NORMAL, NEOX, MROPE, IMROPE, VISION, optional freq_factors, YaRN/NTK scaling).
void compute_ggml_rope_cos_sin(const RopeOpSpec& spec,
                               const int32_t* pos_data,
                               const float* freq_factors,
                               uint32_t M,
                               uint32_t head_dim,
                               float* out_cos,
                               float* out_sin);

} // namespace cv84x6
