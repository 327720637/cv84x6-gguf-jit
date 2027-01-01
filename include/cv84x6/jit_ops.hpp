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

enum class GluAct : uint8_t {
    Silu = 0,
    GeluTanh = 1,
    GeluErf = 2,
    SwigluOai = 3,
    ReluSqr = 4,
};

struct RmsNormConfig {
    uint32_t M = 1;           // Number of tokens (rows)
    uint32_t hidden = 1024;   // Hidden size (cols, multiple of 16)
    float eps = 1e-6f;
    bool has_weight = true;   // False = unweighted RMSNorm (x * rsqrt(mean(x^2) + eps))
    float weight_scale = 1.0f;// Optional scalar factor folded into gamma (or norm output)

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;   // F32 gamma [hidden]
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_output = 0;
    uint32_t out_row_stride_elems = 0; // 0 = hidden; >0 = custom row stride (e.g. 2*H for fused MTP concat)

    PatchRole input_role = PatchRole::None;
    PatchRole weight_role = PatchRole::Weight;
    PatchRole output_role = PatchRole::None;
    uint32_t patch_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct LayerNormConfig {
    uint32_t M = 1;           // Number of rows (tokens/patches)
    uint32_t hidden = 1024;   // Hidden size (cols, multiple of 16)
    float eps = 1e-6f;
    bool has_bias = true;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;   // F32 gamma [hidden]
    uint8_t tag_bias = 9;     // F32 beta [hidden] (optional)
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;
    uint64_t offset_output = 0;

    PatchRole input_role = PatchRole::None;
    PatchRole weight_role = PatchRole::Weight;
    PatchRole bias_role = PatchRole::Bias;
    PatchRole output_role = PatchRole::None;
    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic Fused ResidualAdd + RMSNorm:
//   hidden_out = bf16(fp32(a) + fp32(b))
//   norm_out   = rmsnorm(hidden_out, gamma, eps)
// Eliminates 1 full DDR read of hidden + 1 4-core barrier per layer across all Pre-Norm LLMs.
struct ResidualRmsNormConfig {
    uint32_t M = 1;
    uint32_t hidden = 1024;   // Multiple of 16
    float eps = 1e-6f;
    float scale_a = 1.0f;     // Optional pre-add scalar multiplier on input A
    float scale_b = 1.0f;     // Optional pre-add scalar multiplier on input B

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_weight = 9;   // F32 gamma [hidden]
    uint8_t tag_hidden_out = 4;
    uint8_t tag_norm_out = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_hidden_out = 0;
    uint64_t offset_norm_out = 0;

    PatchRole weight_role = PatchRole::Weight;
    uint32_t patch_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic Fused ResidualAdd + LayerNorm (for Pre-LayerNorm ViT / Whisper / Encoder blocks)
struct ResidualLayerNormConfig {
    uint32_t M = 1;
    uint32_t hidden = 1024;   // Multiple of 16
    float eps = 1e-6f;
    float scale_a = 1.0f;     // Optional pre-add scalar multiplier on input A
    float scale_b = 1.0f;     // Optional pre-add scalar multiplier on input B
    bool has_bias = true;

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;
    uint8_t tag_hidden_out = 4;
    uint8_t tag_norm_out = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;
    uint64_t offset_hidden_out = 0;
    uint64_t offset_norm_out = 0;

    PatchRole weight_role = PatchRole::Weight;
    PatchRole bias_role = PatchRole::Bias;
    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core 2D Learned Position Embedding Bilinear Interpolation + Residual Add
// Computes separable bilinear interpolation from learned table [side, side, hidden] BF16
// to target grid [grid_h, grid_w, hidden] in (spatial_merge_size=2) 2x2 merge-block order,
// and adds it in-place into patch_emb [grid_h * grid_w, hidden] BF16.
struct PosEmbedBilinearConfig {
    uint32_t side = 48;         // Learned pos table grid per side (48 for 2304 embeddings)
    uint32_t grid_h = 14;       // Target patch grid height (multiple of spatial_merge_size)
    uint32_t grid_w = 14;       // Target patch grid width  (multiple of spatial_merge_size)
    uint32_t hidden = 1024;     // Multiple of 64 (4 cores * 16)
    uint32_t spatial_merge = 2; // 2x2 spatial merge block order

    uint8_t tag_pos_table = 9;  // Learned [side, side, hidden] BF16
    uint8_t tag_weights_hw = 10;// Dynamic B_h [grid_h, side], B_w_even/odd [grid_w/2, side] BF16
    uint8_t tag_scratch = 4;    // Scratch T_h [grid_h, side, hidden] BF16
    uint8_t tag_patch_emb = 4;  // In-place [grid_h * grid_w, hidden] BF16

    uint64_t offset_pos_table = 0;
    uint64_t offset_bh = 0;     // [grid_h, side] BF16
    uint64_t offset_bw_even = 0;// [grid_w/2, side] BF16 (j = 0, 2, 4, ...)
    uint64_t offset_bw_odd = 0; // [grid_w/2, side] BF16 (j = 1, 3, 5, ...)
    uint64_t offset_th_scratch = 0;
    uint64_t offset_patch_emb = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core Bidirectional Multi-Head Vision Attention (2D NEOX RoPE + Double-Buffered Online FlashAttention)
// Supports arbitrary dynamic sequence length S (even non-multiples of 64) via exact tail masking.
// Input QKV: [S, 3 * n_heads * head_dim] BF16 (Q at +0, K at +H, V at +2H)
// Output:    [S, n_heads * head_dim] BF16
struct VisionAttentionConfig {
    uint32_t S = 196;           // Query sequence length (>= 1)
    uint32_t S_kv = 0;          // KV sequence length (0 = self-attention == S; >0 = cross-attention)
    uint32_t n_heads = 16;      // Multiple of num_cores
    uint32_t n_kv_heads = 0;    // 0 = MHA (== n_heads); >0 = GQA (divides n_heads, requires qkv_planar)
    uint32_t head_dim = 64;     // Multiple of 8
    bool apply_rope = true;     // False skips 2D Vision RoPE (discrete pos embd / cross-attention)
    bool rope_split_2d = false; // True = split-half 2D NEOX RoPE (pairs [0..D/4)+D/4 and [D/2..3D/4)+D/4)
    bool qkv_planar = false;    // True when Q/K/V are 3 contiguous planar slabs [S, H], [S_kv, H], [S_kv, H]
    float attn_scale = 0.0f;    // 0.0 = 1/sqrt(head_dim)
    bool has_qk_norm = false;   // Optional per-head RMSNorm on Q and K before RoPE
    bool has_v_norm = false;    // Optional unweighted per-head RMSNorm on V
    float rms_eps = 1e-6f;

    uint8_t tag_act = 4;
    uint64_t offset_qkv = 0;      // [S, 3*H] BF16 (interleaved) or Q [S, H] BF16 (when qkv_planar)
    uint64_t offset_k_in = 0;     // K [S_kv, H] BF16 when qkv_planar (0 -> offset_qkv + S*H*2)
    uint64_t offset_v_in = 0;     // V [S_kv, H] BF16 when qkv_planar (0 -> offset_k_in + S_kv*H*2)
    uint64_t offset_k_rot = 0;    // Scratch [n_heads, S_pad, head_dim] BF16
    uint64_t offset_v_pad = 0;    // Scratch [n_heads, S_pad, head_dim] BF16
    uint64_t offset_out = 0;      // [S, H] BF16

    uint8_t tag_qk_norm_w = 9;
    uint8_t tag_k_norm_w = 0;     // 0 = inherit tag_qk_norm_w
    uint64_t offset_q_norm_w = 0; // F32 [head_dim] (when has_qk_norm)
    uint64_t offset_k_norm_w = 0; // F32 [head_dim] (when has_qk_norm)
    uint32_t slot_q_norm_w = 0;
    uint32_t slot_k_norm_w = 0;

    uint8_t tag_rope_mask = 10;
    uint64_t offset_rope_cos = 0;   // [S, head_dim / 2] F32 (used when apply_rope == true)
    uint64_t offset_rope_sin = 0;   // [S, head_dim / 2] F32 (used when apply_rope == true)
    uint64_t offset_tail_mask = 0;  // [n_unique_tails, B_kv_align] F32 (0 for valid tail slots, -1e9 for padded)

    // Optional contiguous block-diagonal attention chunk lengths (sum == S).
    // Empty => standard global attention over [0..S).
    // Non-empty => each chunk c attends strictly within its own contiguous token span.
    std::vector<uint32_t> chunk_lens;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core Spatial 2D AvgPool + Scale + Optional Affine (x - bias) * scale + Optional Unweighted RMSNorm + Clamp.
// Input: [grid_h * grid_w, hidden] BF16 -> Output: [(grid_h / kernel) * (grid_w / kernel), hidden] BF16.
struct VitSpatialAvgPoolNormConfig {
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    uint32_t kernel = 1;       // Square pooling window k x k (stride == kernel)
    uint32_t hidden = 0;       // Multiple of 16
    float post_scale = 1.0f;   // Scalar multiplier applied after average pooling (e.g. sqrt(hidden))

    bool has_std_affine = false; // Optional (x - std_bias) * std_scale (F32 [hidden])
    bool has_rms_norm = false;   // Optional weightless RMSNorm(eps)
    float rms_eps = 1e-6f;
    bool has_out_clamp = false;
    float out_clamp_min = -1e9f;
    float out_clamp_max = 1e9f;

    uint8_t tag_input = 4;
    uint64_t offset_input = 0;
    uint8_t tag_output = 4;
    uint64_t offset_output = 0;
    uint8_t tag_params = 9;
    uint64_t offset_std_bias = 0;
    uint64_t offset_std_scale = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct SwiGluConfig {
    uint32_t M = 1;
    uint32_t ffn_size = 3072; // Multiple of (num_cores * 16)
    GluAct act = GluAct::Silu;

    uint8_t tag_gate = 4;
    uint8_t tag_up = 4;
    uint8_t tag_output = 4;

    uint64_t offset_gate = 0;
    uint64_t offset_up = 0;
    uint64_t offset_output = 0;
    uint32_t up_row_stride = 0; // 0 = ffn_size; >0 = custom DDR row stride in elements for `up`
    PatchRole up_role = PatchRole::None;
    uint32_t up_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct ResidualAddConfig {
    uint32_t M = 1;
    uint32_t hidden = 1024;   // Multiple of (num_cores * 16)
    float scale_a = 1.0f;     // Optional pre-add scalar multiplier on input A
    float scale_b = 1.0f;     // Optional pre-add scalar multiplier on input B

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_output = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_output = 0;

    // Optional fused scalar multiply: out = (a + b) * (*out_scale_f32)
    bool has_out_scale = false;
    uint8_t tag_out_scale = 9;
    uint64_t offset_out_scale = 0;
    PatchRole out_scale_role = PatchRole::Weight;
    uint32_t out_scale_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core Logit Softcapping: out = cap * tanh(in / cap) (FP32 internal, BF16 I/O)
struct LogitSoftcapConfig {
    uint32_t M = 1;
    uint32_t N = 1024;
    float cap = 30.0f;
    float pre_scale = 1.0f; // Optional linear logit_scale applied before tanh softcapping

    uint8_t tag_input = 12;
    uint8_t tag_output = 12;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core Elementwise Clamp: out = clamp(in, min_val, max_val) (FP32 internal, BF16 I/O)
struct ClampConfig {
    uint32_t M = 1;
    uint32_t N = 1024;
    float min_val = -1e9f;
    float max_val = 1e9f;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 4-Core 1D F32 Bias Add: out[m, n] = bf16(fp32(in[m, n]) + bias_f32[n])
// Supports in-place (offset_input == offset_output) and arbitrary N > 0.
struct BiasAddConfig {
    uint32_t M = 1;
    uint32_t N = 1024;
    uint32_t row_stride = 0; // 0 = N; >0 = full DDR row stride (for sliced MoE groups)

    uint8_t tag_input = 4;
    uint8_t tag_bias = 9;
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;
    uint64_t offset_bias = 0;
    uint64_t offset_output = 0;

    PatchRole bias_role = PatchRole::Bias;
    uint32_t bias_slot_id = 0;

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
struct KvWriteRun {
    uint32_t tok_start = 0;   // Starting token index in [0..M-1]
    uint32_t tok_len = 0;     // Contiguous token count
    uint64_t cell_offset = 0; // Starting physical cell index inside KV buffer (0-based from k_cache base)
};

struct GqaAttentionConfig {
    static constexpr uint32_t kMaxTagStreams = 8;

    uint32_t M = 1;
    uint32_t kv_bucket = 64;   // Active KV window to attend over (multiple of 64)
    uint32_t max_seq = 2048;   // Stride between KV heads in persistent KV cache
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t rotary_dim = 0;   // 0 = full head_dim; Qwen3.5 = 64 (Partial RoPE on [0..63])
    bool has_rope = true;      // false = NoPE (skip Q/K rotary embedding & cos/sin loads)
    bool rope_interleaved = false; // false = NEOX half-split (Qwen2/3/3.5); true = adjacent pairs (Llama 3)
    float attn_scale = 0.0f;   // 0.0 = 1/sqrt(head_dim)
    bool has_qk_norm = true;
    bool qk_norm_post_rope = false;         // Apply per-head QK-Norm after RoPE instead of before
    bool has_v_norm = false;                // Unweighted per-head RMSNorm on V before KV cache write
    float v_norm_eps = 0.0f;                // 0.0 = use rms_eps
    bool attn_output_gate = false;          // out *= sigmoid(Gate) (interleaved in Q or separate attn_gate buffer)
    bool attn_output_gate_separate = false; // True when Gate lives in offset_attn_gate [M, q_dim or n_heads] instead of interleaved in Q
    bool attn_output_gate_per_head = false; // True when Gate is [M, n_heads] scalar broadcast across head_dim
    float rms_eps = 1e-6f;

    // Continuous Batching / Multi-Sequence support (100% backward compatible when n_streams==1)
    uint32_t n_streams = 1;            // Number of active query streams/slices (M % n_streams == 0)
    bool per_token_kv_write = false;   // Use kv_write_tags[s] for stream/token s in [0..n_streams-1]
    bool per_stream_kv_read = false;   // Use kv_read_tags[s] for stream s in [0..n_streams-1]
    uint64_t kv_read_stream_stride = 0; // Optional byte stride per stream when !per_stream_kv_read (1 read tag)
    uint8_t kv_read_tags[kMaxTagStreams] = {5, 5, 5, 5, 5, 5, 5, 5};
    uint8_t kv_write_tags[kMaxTagStreams] = {7, 7, 7, 7, 7, 7, 7, 7};
    // Optional per-stream sub-256B KV write offset (for head_dim=64 odd cells where Tag base is 256B-aligned down)
    uint16_t kv_write_sub256_offs[kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    // Optional explicit scatter runs (for arbitrary mixed Prefill+Decode or B > 8 batches)
    std::vector<KvWriteRun> kv_write_runs;
    // QSA sparse attention support: allow splitting KV-cache write from sparse-KV attention read
    bool skip_kv_write = false;
    bool kv_write_only = false;
    // Nonzero reserves a separate fence between a single writer for each KV
    // head and all of its query readers. Read-only attention needs no fence.
    uint16_t kv_ready_msg_id = 0;
    // Decode Split-K across idle cores (when n_kv_heads < num_cores):
    // Shards KV blocks across k_shards = num_cores / n_kv_heads cores with exact
    // FP32 log-sum-exp reduction in tag_out at offset_splitk_scratch.
    uint64_t offset_splitk_scratch = UINT64_MAX;
    uint16_t splitk_ready_msg_id = 0;

    bool can_shard_splitk(uint32_t cores) const {
        return !kv_write_only && M == 1u && n_streams == 1u && kv_write_runs.empty() &&
               offset_splitk_scratch != UINT64_MAX &&
               n_kv_heads && n_kv_heads < cores && (cores % n_kv_heads) == 0u &&
               kv_bucket >= (cores / n_kv_heads) * 256u;
    }

    bool can_shard_streams(uint32_t cores) const {
        return (skip_kv_write || per_token_kv_write) && !kv_write_only &&
               M == n_streams && n_streams > 1 && kv_write_runs.empty() &&
               n_kv_heads && n_kv_heads < cores && cores % n_kv_heads == 0 &&
               n_streams >= cores / n_kv_heads;
    }
    // Verified on every invocation: row r sees [0, kv_bucket - M + r].
    bool causal_suffix = false;
    // For an aligned causal suffix, every partially visible tile lies
    // on the block diagonal. All diagonal blocks share this same mask.
    static constexpr uint32_t kMaskTile = 256u;
    bool diagonal_mask = false;

    static bool can_tile_mask(uint32_t rows, uint32_t bucket) {
        return rows && rows <= bucket && rows % kMaskTile == 0 && bucket % kMaskTile == 0;
    }
    // Maximum number of independent query rows to process per KV load.
    // 64 uses the original layout. Does not change the reduction tile.
    uint32_t prefill_query_tile = 256;
    // Fold independent query heads into the row dimension on short
    // prompts. Set to 1 to compare with the one-head-per-tile schedule.
    uint32_t prefill_head_tile = 8;

    bool can_shard_queries(uint32_t cores) const {
        return !kv_write_only && n_streams && M / n_streams > 1u &&
               n_kv_heads && n_kv_heads < cores && cores % n_kv_heads == 0u &&
               n_heads >= cores;
    }

    // Activation buffers (BF16)
    uint8_t tag_q = 4;
    uint8_t tag_k = 4;
    uint8_t tag_v = 4;
    uint8_t tag_out = 4;
    uint64_t offset_q = 0;
    uint64_t offset_attn_gate = 0; // [M, q_dim] or [M, n_heads] BF16 in tag_q when attn_output_gate_separate
    uint64_t offset_k = 0;
    uint64_t offset_v = 0;
    uint64_t offset_out = 0;
    uint32_t q_row_stride_elems = 0;  // 0 = default q_proj_total_dim; >0 for fused QKV [M, q_dim + 2*kv_dim]
    uint32_t kv_row_stride_elems = 0; // 0 = default kv_total_dim; >0 for fused QKV [M, q_dim + 2*kv_dim]

    // QK-Norm F32 weights
    uint8_t tag_qk_norm_w = 9;
    uint64_t offset_q_norm_w = 0;
    uint64_t offset_k_norm_w = 0;
    uint32_t slot_q_norm_w = 0;
    uint32_t slot_k_norm_w = 0;

    // Optional per-head learnable attention sinks [n_heads] F32
    bool has_attn_sinks = false;
    uint8_t tag_attn_sinks = 9;
    uint64_t offset_attn_sinks = 0;
    uint32_t slot_attn_sinks = 0;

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
    uint64_t offset_kv_rows = 0;   // Optional U32 [streams, lanes, kv_bucket/lanes]
    uint8_t tag_attn_mask = 0;     // Zero shares the RoPE binding.
    uint8_t tag_kv_rows = 0;       // Optional separate index buffer, including offset zero.

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Full 4-core GDN (Gated DeltaNet) core:
//   Causal depthwise Conv1d (k=4) + persistent ION conv_state + SiLU
//   + exp(g) = exp(neg_a * softplus(alpha + dt_bias)) + beta = sigmoid(beta_in)
//   + L2-Norm Q (scaled by 1/sqrt(head_dim)) & K
//   + Pure-FP32 LMEM-resident Gated Delta Rule with persistent ION recurrent_state [32, 128, 128]
//   + RMSNormGated(o) * silu(z) -> BF16 attn_out [M, num_v_heads * head_dim]
struct GdnCoreConfig {
    uint32_t M = 1;
    uint32_t num_k_heads = 16;
    uint32_t num_v_heads = 32;
    uint32_t head_dim = 128;
    uint32_t conv_kernel = 4;
    float rms_eps = 1e-6f;

    // Activation buffers in kTagActNeuron
    uint8_t tag_act = 4;
    uint64_t offset_qkv = 0;      // Input [M, conv_dim] BF16 (conv_dim = 2*key_dim + val_dim)
    uint64_t offset_z = 0;        // Input [M, val_dim] BF16
    uint64_t offset_alpha = 0;    // Input [M, num_v_heads] BF16
    uint64_t offset_beta = 0;     // Input [M, num_v_heads] BF16
    uint64_t offset_conv_buf = 0; // [3 + M, conv_dim] BF16. Row 3 may alias QKV (consumed in stream order).
    uint64_t offset_qkv_act = 0;  // Scratch [M, conv_dim] FP32
    uint64_t offset_gb_buf = 0;   // Scratch [2 * M, num_v_heads] FP32 (exp_g, beta)
    uint64_t offset_o_buf = 0;    // Scratch [M, val_dim] FP32
    uint64_t offset_out = 0;      // Output [M, val_dim] BF16

    // Weights in kTagLayerWeights (all FP32, patchable via PatchTable)
    uint8_t tag_weights = 9;
    uint8_t tag_conv_w = 0;       // 0 = use tag_weights; non-zero overrides tag for conv_w (e.g. Tag 13 aux)
    uint64_t offset_conv_w = 0;   // [conv_kernel, conv_dim] FP32 (time-major)
    uint64_t offset_neg_a = 0;    // [num_v_heads] FP32 (-exp(A_log))
    uint64_t offset_dt_bias = 0;  // [num_v_heads] FP32
    uint64_t offset_ssm_norm = 0; // [head_dim] FP32
    uint32_t slot_conv_w = 0;
    uint32_t slot_neg_a = 0;
    uint32_t slot_dt_bias = 0;
    uint32_t slot_ssm_norm = 0;

    // Persistent ION states (FP32, patchable per GDN layer)
    uint8_t tag_conv_state = 14;
    uint8_t tag_rec_state = 15;
    uint64_t offset_conv_state = 0; // [conv_kernel, conv_dim] FP32
    uint64_t offset_rec_state = 0;  // [num_v_heads, head_dim, head_dim] FP32 (S_T[v, k])
    uint32_t slot_conv_state = 0;
    uint32_t slot_rec_state = 0;

    // Chunkwise WY prefill constants (uploaded once into tag_act at offset_wy_const)
    uint64_t offset_wy_const = 0;
    bool use_chunkwise_wy = true;   // Enabled automatically when use_chunkwise_wy && n_seq_tokens > 8
    bool serial_short = false;      // Match single-token recurrence on short interactive tails

    // Continuous Batching / Multi-Slot persistent state indexing (M == n_seqs * n_seq_tokens)
    uint32_t n_seqs = 1;
    uint64_t conv_state_slot_stride = 0; // Byte stride between sequence slots in tag_conv_state
    uint64_t rec_state_slot_stride = 0;  // Byte stride between sequence slots in tag_rec_state
    bool rec_state_bf16 = false;         // Store recurrent_state S_T in DDR as BF16 (compute stays pure FP32 in LMEM!)
    bool output_gate_sigmoid = false;    // False = silu(z) (Qwen3.5/3.6); True = sigmoid(z) (Qwen4/qwen4exp)

    // Native llama.cpp rs_replay speculative rollback support (zero checkpoint copy!)
    // When gdn_is_replay == true:
    //   - tag_conv_state points to native r_l [n_hist, conv_dim] F32 (n_hist = 3 + n_pend)
    //   - tag_replay_spk/spv/spgb point to native spk_l/spv_l/spgb_l F32 pending buffers
    //   - Replays gdn_replay_n_rep[s] pending tokens into S_T before running new tokens;
    //     if gdn_replay_keep == true, saves committed S_T (post-replay, pre-new) + new pending k/v/g/b + conv_hist!
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t tag_replay_spk = 19;
    uint8_t tag_replay_spv = 20;
    uint8_t tag_replay_spgb = 21;
    uint64_t offset_spk = 0;
    uint64_t offset_spv = 0;
    uint64_t offset_spgb = 0;
    uint64_t spk_slot_stride = 0;
    uint64_t spv_slot_stride = 0;
    uint64_t spgb_slot_stride = 0;
    uint32_t slot_spk = 0;
    uint32_t slot_spv = 0;
    uint32_t slot_spgb = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

constexpr uint32_t kGdnWyChunkSize = 64u;

struct GdnWyConstLayout {
    uint64_t tril_off = 0;      // [C, C] FP32: 1 if i >= j else 0
    uint64_t stril_off = 0;     // [C, C] FP32: 1 if i > j else 0
    uint64_t eye_off = 0;       // [C, C] FP32: 1 if i == j else 0
    uint64_t mb_off[6] = {0};   // 6 x [C, C] FP32: block-doubling masks for b = 1,2,4,8,16,32
    uint64_t last_mask_off = 0; // [1, C] FP32: 1 at index C-1, 0 elsewhere
    uint64_t total_bytes = 0;
};

GdnWyConstLayout plan_gdn_wy_const_layout(uint32_t C = kGdnWyChunkSize);
void fill_gdn_wy_constants(std::vector<uint8_t>& out_buf, uint32_t C = kGdnWyChunkSize);

// Low-level FP32 exp(x) emitted directly on a single core's LMEM
// Range-clamped to [-87, +87] for guaranteed 0 NaN/Inf and ~1.9e-6 max error.
void emit_lmem_fp32_exp(CoreCmdStream& st, uint32_t c, uint32_t w,
                        uint32_t x_addr, uint32_t out_addr,
                        uint32_t tmp0, uint32_t tmp1, uint32_t tmp2);

// Low-level FP32 sigmoid(x) = 1 / (1 + exp(-x))
void emit_lmem_fp32_sigmoid(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t x_addr, uint32_t out_addr,
                            uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3);

// Low-level FP32 tanh(x) = 2 * sigmoid(2 * x) - 1 (~2e-6 max error, 0 NaN/Inf)
void emit_lmem_fp32_tanh(CoreCmdStream& st, uint32_t c, uint32_t w,
                         uint32_t x_addr, uint32_t out_addr,
                         uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3);

// Low-level FP32 softplus(x) = max(x, 0) + ln(1 + exp(-|x|)) (~2e-6 max error, 0 NaN/Inf, zero LUT)
void emit_lmem_fp32_softplus(CoreCmdStream& st, uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp2,
                             uint32_t tmp3, uint32_t tmp4);

// Low-level FP32 GELU(tanh) = x * sigmoid(sqrt(8/pi) * (x + 0.044715 * x^3)) (~2e-6 max error, 0 NaN/Inf)
void emit_lmem_fp32_gelu_tanh(CoreCmdStream& st, uint32_t c, uint32_t w,
                              uint32_t x_addr, uint32_t out_addr,
                              uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3);

// Low-level FP32 exact GELU(erf) = max(x, 0) - 0.5 * |x| * erfc(|x|/sqrt(2)) (~1.5e-7 max error, 0 NaN/Inf)
void emit_lmem_fp32_gelu_erf(CoreCmdStream& st, uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp2,
                             uint32_t tmp3, uint32_t tmp4);

// Emit 4-core RMSNorm (FP32 internal reduction & scale, BF16 I/O)
uint32_t emit_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const RmsNormConfig& cfg);

// Emit 4-core LayerNorm (FP32 internal mean/var/scale/bias, BF16 I/O)
uint32_t emit_layernorm_4core(MultiCoreCmdBuffer& cmd_buf, const LayerNormConfig& cfg);

// Emit 4-core Fused ResidualAdd + RMSNorm
uint32_t emit_residual_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualRmsNormConfig& cfg);

// Emit 4-core Fused ResidualAdd + LayerNorm
uint32_t emit_residual_layernorm_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualLayerNormConfig& cfg);

// Emit 4-core 2D Learned Position Embedding Bilinear Interpolation + Residual Add
uint32_t emit_pos_embed_bilinear_4core(MultiCoreCmdBuffer& cmd_buf, const PosEmbedBilinearConfig& cfg);

// Helper: query the padded KV stride S_pad and tail_mask length used by emit_vision_attention_4core
void plan_vision_attention_scratch(uint32_t S, uint32_t head_dim,
                                   uint32_t& out_s_pad, uint32_t& out_b_kv);

// Helper: query the padded KV scratch stride, B_kv tile, and sorted unique non-zero tail lengths
// for chunked block-diagonal vision attention (empty chunk_lens falls back to single chunk [S]).
void plan_vision_attention_chunked_scratch(uint32_t S, const std::vector<uint32_t>& chunk_lens,
                                           uint32_t head_dim,
                                           uint32_t& out_max_chunk_pad, uint32_t& out_b_kv,
                                           std::vector<uint32_t>& out_unique_tails);

// Emit 4-core 2D Vision RoPE + Bidirectional Multi-Head Online FlashAttention
uint32_t emit_vision_attention_4core(MultiCoreCmdBuffer& cmd_buf, const VisionAttentionConfig& cfg);

// Emit 4-core Fused Spatial 2D AvgPool + Scale + Optional Affine + Unweighted RMSNorm + Clamp
uint32_t emit_vit_spatial_avg_pool_norm_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const VitSpatialAvgPoolNormConfig& cfg);

// Emit 4-core SwiGLU: out = silu(gate) * up (FP32 internal, BF16 I/O)
uint32_t emit_swiglu_4core(MultiCoreCmdBuffer& cmd_buf, const SwiGluConfig& cfg);

// Emit 4-core Residual Add: out = a + b (with optional fused scalar multiply)
uint32_t emit_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualAddConfig& cfg);

// Emit 4-core Logit Softcapping: out = cap * tanh(in / cap) (FP32 internal, BF16 I/O)
uint32_t emit_logit_softcap_4core(MultiCoreCmdBuffer& cmd_buf, const LogitSoftcapConfig& cfg);

// Emit 4-core Elementwise Clamp: out = clamp(in, min_val, max_val) (FP32 internal, BF16 I/O)
uint32_t emit_clamp_4core(MultiCoreCmdBuffer& cmd_buf, const ClampConfig& cfg);

// Emit 4-core 1D F32 Bias Add: out[m, n] = bf16(fp32(in[m, n]) + bias_f32[n])
uint32_t emit_bias_add_4core(MultiCoreCmdBuffer& cmd_buf, const BiasAddConfig& cfg);

// Emit fused 4-core QK-Norm + (Partial) NEOX RoPE + KV Cache Write + GQA Online FlashAttention (+ Output Gate)
uint32_t emit_gqa_attention_4core(MultiCoreCmdBuffer& cmd_buf, const GqaAttentionConfig& cfg);

// Emit full 4-core GDN (Gated DeltaNet) core (Conv1d + SiLU + L2Norm + Delta Rule + RMSNormGated)
uint32_t emit_gdn_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdnCoreConfig& cfg);

} // namespace cv84x6
