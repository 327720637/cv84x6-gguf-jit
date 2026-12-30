#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// Fixed Tag assignment for full-model single-launch execution (Tags 4..12)
constexpr uint8_t kTagActNeuron = 4;     // Activation scratch buffer (H, Q, K, V, Gate, Up, ...)
constexpr uint8_t kTagKvKRead = 5;       // Persistent K Cache base (pos=0)
constexpr uint8_t kTagKvVRead = 6;       // Persistent V Cache base (pos=0)
constexpr uint8_t kTagKvKWrite = 7;      // Persistent K Cache shifted by +pos*head_dim*2
constexpr uint8_t kTagKvVWrite = 8;      // Persistent V Cache shifted by +pos*head_dim*2
constexpr uint8_t kTagLayerWeights = 9;  // All 28 layers' weights + scale_zp + F32 norms
constexpr uint8_t kTagRopeMask = 10;     // Per-step dynamic RoPE cos/sin + Attention mask
constexpr uint8_t kTagHeadWeights = 11;  // output_norm F32 + lm_head W8 + scale_zp
constexpr uint8_t kTagLogitsOut = 12;    // [1, vocab_size] BF16 logits output
constexpr uint8_t kTagGdnConvState = 14; // Persistent GDN conv1d state [n_gdn_layers, 4, conv_dim] F32
constexpr uint8_t kTagGdnRecState = 15;  // Persistent GDN recurrent state [n_gdn_layers, 32, 128, 128] F32
constexpr uint8_t kTagGdnSpk = 19;       // Native rs_replay pending K [n_pend, num_k_heads, head_dim] F32
constexpr uint8_t kTagGdnSpv = 20;       // Native rs_replay pending V [n_pend, num_v_heads, head_dim] F32
constexpr uint8_t kTagGdnSpgb = 21;      // Native rs_replay pending g/beta [2*n_pend, num_v_heads] F32

// PatchTable slot IDs inside a single-layer template
enum LayerPatchSlot : uint32_t {
    kSlotAttnNormW = 1,
    kSlotQProj = 2,
    kSlotKProj = 3,
    kSlotVProj = 4,
    kSlotQNormW = 5,
    kSlotKNormW = 6,
    kSlotKvKRead = 7,
    kSlotKvVRead = 8,
    kSlotKvKWrite = 9,
    kSlotKvVWrite = 10,
    kSlotOProj = 11,
    kSlotFfnNormW = 12,
    kSlotGateProj = 13,
    kSlotUpProj = 14,
    kSlotDownProj = 15,
    // GDN-specific slots (Qwen3.5 linear attention layers)
    kSlotGdnQkvProj = 16,
    kSlotGdnZProj = 17,
    kSlotGdnAlphaProj = 18,
    kSlotGdnBetaProj = 19,
    kSlotGdnConvW = 20,
    kSlotGdnNegA = 21,
    kSlotGdnDtBias = 22,
    kSlotGdnSsmNorm = 23,
    kSlotGdnConvState = 24,
    kSlotGdnRecState = 25,
    kSlotGdnOutProj = 26,
    // Optional linear bias slots (e.g. Qwen2/Qwen2.5 Q/K/V biases, generic O/FFN biases)
    kSlotQBias = 27,
    kSlotKBias = 28,
    kSlotVBias = 29,
    kSlotOBias = 30,
    // Native rs_replay pending state buffer slots (MTP / speculative GDN rollback)
    kSlotGdnSpk = 31,
    kSlotGdnSpv = 32,
    kSlotGdnSpgb = 33,
    // Separate attention output gate projection slots
    kSlotAttnGateProj = 34,
    kSlotAttnGateBias = 35,
    // 4-Norm sandwich & layer-end scalar scaling
    kSlotAttnPostNormW = 36,
    kSlotFfnPostNormW = 37,
    kSlotLayerOutScale = 38,
    // Gated per-layer residual input projection slots
    kSlotGatedPleGateProj = 39,
    kSlotGatedPleProj = 40,
    kSlotGatedPlePostNormW = 41,
    kSlotGatedPleInp = 42,
    // Gated ShortConv projection & state slots
    kSlotScInProj = 43,
    kSlotScOutProj = 44,
    kSlotScConvW = 45,
    kSlotScConvState = 46,
    // Per-head learnable attention sinks
    kSlotAttnSinks = 47,
    kSlotMax = kSlotAttnSinks,
};

struct LayerQuantSpec {
    uint32_t q_bits = 4;
    uint32_t k_bits = 4;
    uint32_t v_bits = 4;
    uint32_t o_bits = 4;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 4;
    uint32_t group_size = 32;
    bool is_gdn = false;
    // GDN linear projections
    uint32_t qkv_bits = 8;
    uint32_t z_bits = 4;
    uint32_t alpha_bits = 8;
    uint32_t beta_bits = 8;
    uint32_t ssm_out_bits = 8;
    // Optional 2B symmetric scale zero-point (0 = 4B scale_zp; 0x4100=Q4_0, 0x4300=Q8_0)
    uint16_t q_sym_zp = 0;
    uint16_t k_sym_zp = 0;
    uint16_t v_sym_zp = 0;
    uint16_t o_sym_zp = 0;
    uint16_t gate_sym_zp = 0;
    uint16_t up_sym_zp = 0;
    uint16_t down_sym_zp = 0;
    uint16_t qkv_sym_zp = 0;
    uint16_t z_sym_zp = 0;
    uint16_t alpha_sym_zp = 0;
    uint16_t beta_sym_zp = 0;
    uint16_t ssm_out_sym_zp = 0;
    // Native embedding projections with two BF16 terms per FP16 weight.
    uint64_t half_pair_slots = 0;
    // Separate attention output gate projection (appended to keep aggregate init compatible)
    uint32_t attn_gate_bits = 4;
    uint16_t attn_gate_sym_zp = 0;
    // Gated per-layer residual input projections (appended to keep aggregate init compatible)
    uint32_t ple_gate_bits = 4;
    uint32_t ple_proj_bits = 4;
    uint16_t ple_gate_sym_zp = 0;
    uint16_t ple_proj_sym_zp = 0;
    // Gated ShortConv projections
    bool is_shortconv = false;
    uint32_t sc_in_bits = 4;
    uint32_t sc_out_bits = 4;
    uint16_t sc_in_sym_zp = 0;
    uint16_t sc_out_sym_zp = 0;

    bool operator==(const LayerQuantSpec& o) const {
        return half_pair_slots == o.half_pair_slots &&
               is_gdn == o.is_gdn && is_shortconv == o.is_shortconv &&
               q_bits == o.q_bits && attn_gate_bits == o.attn_gate_bits &&
               k_bits == o.k_bits &&
               v_bits == o.v_bits && o_bits == o.o_bits && gate_bits == o.gate_bits &&
               up_bits == o.up_bits && down_bits == o.down_bits &&
               qkv_bits == o.qkv_bits && z_bits == o.z_bits &&
               alpha_bits == o.alpha_bits && beta_bits == o.beta_bits &&
               ssm_out_bits == o.ssm_out_bits && group_size == o.group_size &&
               q_sym_zp == o.q_sym_zp && attn_gate_sym_zp == o.attn_gate_sym_zp &&
               k_sym_zp == o.k_sym_zp &&
               v_sym_zp == o.v_sym_zp && o_sym_zp == o.o_sym_zp &&
               gate_sym_zp == o.gate_sym_zp && up_sym_zp == o.up_sym_zp &&
               down_sym_zp == o.down_sym_zp && qkv_sym_zp == o.qkv_sym_zp &&
               z_sym_zp == o.z_sym_zp && alpha_sym_zp == o.alpha_sym_zp &&
               beta_sym_zp == o.beta_sym_zp && ssm_out_sym_zp == o.ssm_out_sym_zp &&
               ple_gate_bits == o.ple_gate_bits && ple_proj_bits == o.ple_proj_bits &&
               ple_gate_sym_zp == o.ple_gate_sym_zp && ple_proj_sym_zp == o.ple_proj_sym_zp &&
               sc_in_bits == o.sc_in_bits && sc_out_bits == o.sc_out_bits &&
               sc_in_sym_zp == o.sc_in_sym_zp && sc_out_sym_zp == o.sc_out_sym_zp;
    }
};

// Offsets of all weights for one Transformer (FA or GDN) layer inside kTagLayerWeights ION buffer
struct LayerWeightOffsets {
    uint64_t attn_norm_w = 0; // F32 [hidden]
    // Full Attention weights
    uint64_t q_w = 0, q_q = 0, q_b = 0;
    uint64_t attn_gate_w = 0, attn_gate_q = 0, attn_gate_b = 0;
    uint64_t k_w = 0, k_q = 0, k_b = 0;
    uint64_t v_w = 0, v_q = 0, v_b = 0;
    uint64_t q_norm_w = 0;    // F32 [head_dim]
    uint64_t k_norm_w = 0;    // F32 [head_dim]
    uint64_t attn_sinks = 0;  // F32 [n_heads]
    uint64_t o_w = 0, o_q = 0, o_b = 0;
    // GDN weights
    uint64_t qkv_w = 0, qkv_q = 0;
    uint64_t z_w = 0, z_q = 0;
    uint64_t alpha_w = 0, alpha_q = 0;
    uint64_t beta_w = 0, beta_q = 0;
    uint64_t conv_w = 0;      // F32 [4, conv_dim] (time-major)
    uint64_t neg_a = 0;       // F32 [num_v_heads] (-exp(A_log))
    uint64_t dt_bias = 0;     // F32 [num_v_heads]
    uint64_t ssm_norm_w = 0;  // F32 [head_dim]
    uint64_t ssm_out_w = 0, ssm_out_q = 0;
    // Shared FFN weights
    uint64_t ffn_norm_w = 0;  // F32 [hidden]
    uint64_t gate_w = 0, gate_q = 0;
    uint64_t up_w = 0, up_q = 0;
    uint64_t down_w = 0, down_q = 0;
    // 4-Norm sandwich & layer-end scalar scaling
    uint64_t attn_post_norm_w = 0; // F32 [hidden]
    uint64_t ffn_post_norm_w = 0;  // F32 [hidden]
    uint64_t prev_ffn_post_norm_w = 0; // F32 [hidden] (for deferred TP post-AllReduce FFN norm)
    uint64_t out_scale = 0;        // F32 [1]
    // Gated per-layer residual input projection
    uint64_t ple_gate_w = 0, ple_gate_q = 0;
    uint64_t ple_proj_w = 0, ple_proj_q = 0;
    uint64_t ple_post_norm_w = 0;  // F32 [hidden]
    uint64_t ple_inp_off = 0;      // Byte offset of layer slice inside kTagActNeuron
    // Gated ShortConv weights
    uint64_t sc_in_w = 0, sc_in_q = 0;
    uint64_t sc_out_w = 0, sc_out_q = 0;
    uint64_t sc_conv_w = 0;        // F32 [L_cache, hidden] (time-major in aux tag)
};

// Activation scratch offsets inside kTagActNeuron ION buffer (4096B aligned)
struct NeuronLayout {
    uint64_t hidden = 0;      // [M, hidden_size] BF16 (in-place input & output of each layer!)
    uint64_t norm = 0;        // [M, hidden_size] BF16
    uint64_t q = 0;           // [M, q_proj_dim] BF16 (2*q_dim when interleaved attn_output_gate)
    uint64_t attn_gate = 0;   // [M, q_dim] BF16 (when separate attn_output_gate)
    uint64_t k = 0;           // [M, n_kv_heads * head_dim] BF16
    uint64_t v = 0;           // [M, n_kv_heads * head_dim] BF16
    uint64_t attn_out = 0;    // [M, max(q_dim, gdn_val_dim)] BF16
    uint64_t proj_tmp = 0;    // [M, hidden_size] BF16
    uint64_t gate = 0;        // [M, ffn_size] BF16
    uint64_t up = 0;          // [M, ffn_size] BF16
    uint64_t swiglu = 0;      // [M, ffn_size] BF16
    // GDN scratch buffers (allocated only when gdn_conv_dim > 0)
    uint64_t gdn_qkv = 0;      // [M, conv_dim] BF16
    uint64_t gdn_z = 0;        // [M, val_dim] BF16
    uint64_t gdn_alpha = 0;    // [M, num_v_heads] BF16
    uint64_t gdn_beta = 0;     // [M, num_v_heads] BF16
    uint64_t gdn_conv_buf = 0; // [3 + M, conv_dim] BF16, row 3 aliases gdn_qkv
    uint64_t gdn_qkv_act = 0;  // [M, conv_dim] FP32
    uint64_t gdn_gb_buf = 0;   // [2 * M, num_v_heads] FP32
    uint64_t gdn_o_buf = 0;    // [M, val_dim] FP32
    uint64_t gdn_wy_const = 0; // Static Chunkwise WY masks (FP32, uploaded once at load)
    // Gated per-layer residual input scratch (allocated only when ple_dim > 0)
    uint64_t ple_tok_embd = 0; // [M, n_layers * ple_dim] BF16 (host-gathered + scaled token embd)
    uint64_t ple_inp = 0;      // [M, n_layers * ple_dim] BF16 (projected + normed + ple_tok_embd)
    uint64_t ple_gate = 0;     // [M, ple_dim] BF16 (per-layer gated projection scratch)
    // Gated ShortConv scratch (allocated only when allocate_shortconv == true)
    uint64_t shortconv_bcx = 0; // [M, 3 * hidden_size] BF16
    // Decode Split-K FlashAttention partial scratch (allocated only when max_M <= 8 && n_kv_heads < 4)
    uint64_t fa_splitk = UINT64_MAX;
    uint64_t total_bytes = 0;
};

// Dynamic per-step RoPE + Attention Mask layout inside kTagRopeMask ION buffer (all F32)
struct RopeMaskLayout {
    uint64_t cos_off = 0;     // [M, head_dim / 2] F32
    uint64_t sin_off = 0;     // [M, head_dim / 2] F32
    uint64_t mask_off = 0;    // [M, kv_bucket] F32 or one lower triangle
    uint64_t total_bytes = 0;
    bool diagonal_mask = false;
    uint64_t kv_rows_off = 0; // Nonzero for compacted unified cache
};

struct TransformerLayerConfig {
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_seq = 2048;

    uint32_t hidden_size = 1024;
    uint32_t ffn_size = 3072;
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t rotary_dim = 0; // 0 = full head_dim; Qwen3.5 = 64
    bool has_rope = true;    // false = NoPE (skip Q/K rotary embedding)
    bool rope_interleaved = false; // false = NEOX half-split (Qwen); true = adjacent pairs (Llama)
    float attn_scale = 0.0f; // 0.0 = 1/sqrt(head_dim)
    float rms_eps = 1e-6f;
    bool has_qk_norm = true;
    bool has_full_qk_norm = false; // Full-width [q_dim]/[kv_dim] QK-Norm before head split
    bool qk_norm_post_rope = false; // Per-head QK-Norm applied after RoPE (RMSNorm(RoPE(x)))
    bool has_v_norm = false;       // Unweighted per-head RMSNorm on V before KV cache write
    float v_norm_eps = 0.0f;       // 0.0 = use rms_eps
    bool fused_qkv = false;        // Single packed QKV projection [hidden, q_dim + 2*kv_dim] stored in q_w/q_q/q_b
    bool k_eq_v = false;           // Reuse K projection output as V input (wv == nullptr)
    bool fa_skip_kv_write = false; // KV-shared layer: read existing KV cache without K/V proj or write
    bool has_attn_post_norm = false;
    float attn_post_norm_eps = 0.0f; // 0.0 = use rms_eps
    bool has_ffn_post_norm = false;
    float ffn_post_norm_eps = 0.0f;  // 0.0 = use rms_eps
    bool has_out_scale = false;
    GluAct ffn_glu_act = GluAct::Silu;
    bool has_q_bias = false;
    bool has_k_bias = false;
    bool has_v_bias = false;
    bool has_o_bias = false;
    bool has_attn_sinks = false;
    bool attn_output_gate = false;
    bool attn_output_gate_separate = false;
    bool attn_output_gate_per_head = false;
    bool has_attn_gate_bias = false;

    // Optional explicit KV read/write tags (defaults preserve legacy Tags 5..8)
    uint8_t fa_tag_kv_k_read = kTagKvKRead;
    uint8_t fa_tag_kv_v_read = kTagKvVRead;
    uint8_t fa_tag_kv_k_write = kTagKvKWrite;
    uint8_t fa_tag_kv_v_write = kTagKvVWrite;

    // Gated per-layer residual input projection
    bool has_gated_ple = false;
    uint32_t ple_dim = 0;
    uint32_t ple_total_dim = 0;
    GluAct ple_glu_act = GluAct::GeluTanh;
    uint8_t ple_gate_tag = kTagLayerWeights;
    uint8_t ple_proj_tag = kTagLayerWeights;

    // GDN layer configuration (when is_gdn == true)
    bool is_gdn = false;
    bool gdn_chunkwise_wy = true;
    bool gdn_serial_short = false;
    bool gdn_alpha_is_bf16 = false; // True when ssm_alpha.weight is BF16/F32 (converted to BF16)
    bool gdn_beta_is_bf16 = false;  // True when ssm_beta.weight is BF16/F32 (converted to BF16)
    uint8_t gdn_aux_bf16_tag = 16;  // Tag for BF16-converted GDN aux weights (alpha/beta/conv_w)
    uint8_t gdn_conv_w_tag = 0;     // 0 = kTagLayerWeights (legacy); non-zero = explicit tag (e.g. Tag 13)
    uint32_t gdn_num_k_heads = 16;
    uint32_t gdn_num_v_heads = 32;
    uint32_t gdn_head_dim = 128;
    uint32_t gdn_conv_kernel = 4;

    // Continuous Batching / Multi-Sequence configuration (backward compatible defaults = single stream)
    uint32_t fa_n_streams = 1;
    bool fa_per_token_kv_write = false;
    bool fa_causal_suffix = false;
    bool fa_per_stream_kv_read = false;
    uint64_t fa_kv_read_stream_stride = 0;
    uint8_t fa_kv_read_tags[GqaAttentionConfig::kMaxTagStreams] = {5, 5, 5, 5, 5, 5, 5, 5};
    uint8_t fa_kv_write_tags[GqaAttentionConfig::kMaxTagStreams] = {7, 7, 7, 7, 7, 7, 7, 7};
    uint16_t fa_kv_write_sub256_offs[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<KvWriteRun> fa_kv_write_runs;
    // Gated ShortConv layer configuration (when is_shortconv == true)
    bool is_shortconv = false;
    bool shortconv_has_state = true;
    uint32_t shortconv_kernel = 3;
    uint32_t shortconv_n_seqs = 1;
    uint8_t shortconv_conv_w_tag = 13;
    uint64_t shortconv_state_layer_offset = 0;
    uint64_t shortconv_state_slot_stride = 0;
    uint32_t gdn_n_seqs = 1;
    uint64_t gdn_conv_slot_stride = 0;
    uint64_t gdn_rec_slot_stride = 0;
    bool gdn_rec_state_bf16 = false;

    // Native rs_replay GDN rollback config (for speculative decoding / MTP)
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t gdn_spk_layer_offset = 0;
    uint64_t gdn_spv_layer_offset = 0;
    uint64_t gdn_spgb_layer_offset = 0;
    uint64_t gdn_spk_slot_stride = 0;
    uint64_t gdn_spv_slot_stride = 0;
    uint64_t gdn_spgb_slot_stride = 0;

    // Generic cross-architecture optimization flags (all enabled by default; toggleable for A/B ablation)
    bool use_multi_proj = true;          // Shared-input fused Q+K+V and GDN QKV+Z+alpha+beta
    bool use_fused_swiglu = true;        // In-LMEM fused gate+up+SwiGLU (zero gate/up DDR traffic)
    bool use_fused_res_norm = true;      // Fused ResidualAdd + RMSNorm
    bool use_k_outer_resident_y = true;  // K-outer resident-Y multi-K tiling (down_proj 1x weight pass)

    // Inter-layer fusion controls (fuse ResidualAdd 2 of layer i with Input RMSNorm of layer i+1
    // and eliminate redundant layer-start barrier; default false for standalone single-layer callers)
    bool skip_start_barrier = false;
    bool fuse_input_res_norm = false;
    bool skip_end_residual = false;

    // Tensor-parallel split boundaries (default false; zero effect on single-chip plans):
    // - skip_post_attn_res_norm: stop attention sub-block right after partial O/ssm_out -> proj_tmp
    // - ffn_starts_with_res_norm: emit optional attn_post_norm + fused ResidualAdd1 + FFN RMSNorm before SwiGLU
    // - defer_ffn_post_norm: skip ffn_post_norm before returning partial FFN output in proj_tmp for AllReduce
    // - has_prev_ffn_post_norm: apply previous layer's deferred ffn_post_norm to proj_tmp before fused input ResNorm
    bool skip_post_attn_res_norm = false;
    bool ffn_starts_with_res_norm = false;
    bool defer_ffn_post_norm = false;
    bool has_prev_ffn_post_norm = false;
    float prev_ffn_post_norm_eps = 0.0f;

    LayerQuantSpec quant;
    NeuronLayout neuron;
    RopeMaskLayout rope_mask;
    LayerWeightOffsets weights; // Base offsets (0 for patchable template!)
    uint64_t kv_k_layer_offset = 0;
    uint64_t kv_v_layer_offset = 0;
    uint64_t gdn_conv_layer_offset = 0;
    uint64_t gdn_rec_layer_offset = 0;
};

struct OutputHeadConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 1024;
    uint32_t vocab_size = 151936;
    uint32_t lm_head_bits = 8;
    uint32_t group_size = 32;
    uint16_t lm_head_sym_zp = 0;
    float rms_eps = 1e-6f;
    bool has_output_bias = false;

    uint8_t tag_input = kTagActNeuron;
    uint64_t offset_input = 0; // Points to token hidden state [M, hidden_size] BF16
    uint8_t tag_norm_tmp = kTagActNeuron;
    uint64_t offset_norm_tmp = 0;

    // Optional inter-layer fusion with last layer's down_proj output (proj_tmp)
    bool skip_start_barrier = false;
    bool fuse_input_res_norm = false;
    bool has_prev_ffn_post_norm = false;
    float prev_ffn_post_norm_eps = 0.0f;
    uint64_t offset_res_b = 0; // Points to last layer's proj_tmp [M, hidden_size] BF16
    uint64_t offset_prev_ffn_post_norm_w = 0; // Optional F32 [hidden_size] (deferred TP post-AR norm)

    uint8_t tag_head_weights = kTagHeadWeights;
    uint8_t tag_lm_head_w = 0;         // 0 = tag_head_weights; non-zero = separate packed lm_head weight tag
    uint64_t offset_output_norm_w = 0; // F32 [hidden_size]
    uint64_t offset_lm_head_w = 0;
    uint64_t offset_lm_head_q = 0;
    uint64_t offset_output_b = 0;      // Optional F32 [vocab_size]

    uint8_t tag_logits = kTagLogitsOut;
    uint64_t offset_logits = 0; // [M, vocab_size] BF16
    float logit_scale = 1.0f;   // Optional linear logit scale (folded into softcap or output_norm)
    float logit_softcap = 0.0f; // > 0.0: emit cap * tanh(logits / cap) in-place after lm_head
};

struct GatedPlePrologueConfig {
    uint32_t M = 1;
    uint32_t hidden_size = 1536;
    uint32_t ple_dim = 256;
    uint32_t n_layers = 35;
    uint32_t proj_bits = 16; // 16 = BF16, or 4/5/6/8 = DQ2
    uint32_t group_size = 32;
    uint16_t proj_sym_zp = 0;
    float proj_eps = 1e-6f;
    float proj_norm_scale = 1.0f;

    uint8_t tag_act = kTagActNeuron;
    uint64_t offset_hidden = 0;       // [M, hidden_size] BF16
    uint64_t offset_ple_tok_embd = 0; // [M, n_layers * ple_dim] BF16 (host-uploaded, already scaled)
    uint64_t offset_ple_inp = 0;      // [M, n_layers * ple_dim] BF16 (output)

    uint8_t tag_proj_w = kTagLayerWeights;
    uint8_t tag_proj_q = kTagLayerWeights;
    uint8_t tag_norm_w = kTagLayerWeights;
    uint64_t offset_proj_w = 0;
    uint64_t offset_proj_q = 0;
    uint64_t offset_norm_w = 0;       // F32 [ple_dim]

    bool skip_start_barrier = false;
};

NeuronLayout plan_neuron_layout(uint32_t max_M, uint32_t hidden_size, uint32_t ffn_size,
                                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                bool attn_output_gate = false,
                                uint32_t gdn_num_k_heads = 0, uint32_t gdn_num_v_heads = 0,
                                uint32_t gdn_head_dim = 0,
                                bool allocate_gate_up = true,
                                bool separate_attn_gate = false,
                                uint32_t ple_dim = 0,
                                uint32_t ple_n_layers = 0,
                                bool allocate_shortconv = false,
                                bool fused_qkv = false);

RopeMaskLayout plan_rope_mask_layout(uint32_t M, uint32_t head_dim, uint32_t kv_bucket,
                                     bool causal_suffix = false, uint32_t index_streams = 0);

// Generate a complete finalized single-layer 1/2/4-core command buffer (1 cmd_group)
// Dispatches automatically between Full Attention and GDN based on cfg.is_gdn!
MultiCoreCmdBuffer jit_transformer_layer_4core(const TransformerLayerConfig& cfg,
                                               uint32_t num_cores = kCoreNum,
                                               uint32_t core_start = 0);

// Update the terminal attention cache when no hidden row is observed.
MultiCoreCmdBuffer jit_transformer_kv_update_4core(const TransformerLayerConfig& cfg,
                                                   uint32_t num_cores = kCoreNum,
                                                   uint32_t core_start = 0);

// Emit Attention (FA or GDN) + ResidualAdd1 + Post-Attention RMSNorm (without FFN or finalize).
// Shared cleanly by Dense layers and MoE Attention+Router fusion!
void emit_transformer_attn_and_resnorm_4core(MultiCoreCmdBuffer& cmd,
                                             const TransformerLayerConfig& cfg,
                                             uint16_t& msg);
void emit_transformer_attn_and_resnorm_4core(MultiCoreCmdBuffer& cmd,
                                             const TransformerLayerConfig& cfg,
                                             uint16_t& msg,
                                             C2cProjection* exchange);

// Emit Dense SwiGLU FFN + DownProj + ResidualAdd2 (without finalize).
// Shared cleanly by standalone Dense layers and leading/mixed Dense layers in MoE graphs!
void emit_transformer_ffn_4core(MultiCoreCmdBuffer& cmd,
                                const TransformerLayerConfig& cfg,
                                uint16_t& msg);
void emit_transformer_ffn_4core(MultiCoreCmdBuffer& cmd,
                                const TransformerLayerConfig& cfg,
                                uint16_t& msg,
                                C2cProjection* exchange);

// Patch a template FA layer command buffer (generated with weights=0, kv_layer_offset=0)
size_t patch_layer_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                              const LayerWeightOffsets& w,
                              uint64_t kv_k_layer_off,
                              uint64_t kv_v_layer_off);

// Patch a template GDN layer command buffer (generated with weights=0, state_offset=0)
size_t patch_gdn_layer_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                                  const LayerWeightOffsets& w,
                                  uint64_t conv_state_layer_off,
                                  uint64_t rec_state_layer_off);

// Emit output_norm + lm_head (+ optional output bias + optional logit softcap) into an existing MultiCoreCmdBuffer
void emit_output_head_4core(MultiCoreCmdBuffer& cmd, const OutputHeadConfig& cfg, uint16_t& msg);

// Emit gated per-layer residual input prologue (model_proj + rmsnorm + add host-gathered token embd)
void emit_gated_ple_prologue_4core(MultiCoreCmdBuffer& cmd, const GatedPlePrologueConfig& cfg, uint16_t& msg);

// Generate finalized 1/2/4-core output_norm + lm_head command buffer (M=1)
MultiCoreCmdBuffer jit_output_head_4core(const OutputHeadConfig& cfg,
                                         uint32_t num_cores = kCoreNum,
                                         uint32_t core_start = 0);

// Fill host buffer with NEOX RoPE cos/sin [M, rotary_dim/2] F32 and causal/decode mask [M, kv_bucket] F32
void fill_rope_and_mask_buffer(std::vector<uint8_t>& out_buf,
                               const RopeMaskLayout& layout,
                               uint32_t start_pos, uint32_t M,
                               uint32_t head_dim, uint32_t kv_bucket,
                               float rope_theta);

// Fill host buffer with 3D Interleaved M-RoPE cos/sin [M, rotary_dim/2] F32 and causal mask [M, kv_bucket] F32.
// pos3 has layout [3, M] (row 0 = T, row 1 = H, row 2 = W); kv_start_pos is physical KV index for causal mask.
void fill_mrope_and_mask_buffer(std::vector<uint8_t>& out_buf,
                                const RopeMaskLayout& layout,
                                const int32_t* pos3, uint32_t kv_start_pos, uint32_t M,
                                uint32_t rotary_dim, uint32_t kv_bucket,
                                float rope_theta,
                                const uint32_t mrope_section[3],
                                bool mrope_interleaved = true);

} // namespace cv84x6
