#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Cross-Frontend 1/2/4-Core NPU Audio & Encoder-Decoder JIT Primitives
// Reusable across ASR (1D Conv + Bidirectional Encoder + Cross-Attention
// Decoder), Multimodal Audio Projectors, and Seq2Seq Encoder-Decoder graphs.
// ============================================================================

// kSymZpQ5_0 is defined in cv84x6/gguf.hpp (0x4180u = bf16(16.0f)).

// Compute exact output length for 1D convolution:
//   L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1
uint32_t conv1d_output_length(uint32_t L_in, uint32_t kernel_size,
                              uint32_t stride, uint32_t padding, uint32_t dilation = 1);

// Compute exact padded input length required in DDR for zero-im2col strided GDMA:
//   X_pad has `padding` leading zero rows, `L_in` data rows, and `pad_right` trailing zero rows.
void plan_conv1d_input_padding(uint32_t L_in, uint32_t kernel_size,
                               uint32_t stride, uint32_t padding, uint32_t dilation,
                               uint32_t& out_l_out, uint32_t& out_pad_right, uint32_t& out_l_pad);

// Generic 1/2/4-Core 1D Convolution with optional F32 bias and fused GELU(tanh/erf).
//
// Operates directly on token-major BF16 tensors without materializing an im2col DDR buffer:
//   - Input X_pad: [L_pad, C_in] BF16 at (tag_input, offset_input), where data rows live at
//     row indices [padding .. padding + L_in - 1]. If auto_zero_pad_rows == true, the NPU
//     zeroes the leading `padding` rows and trailing `pad_right` rows before convolution.
//   - Weight W_packed: [kernel_size, C_out, C_in] BF16 at (tag_weight, offset_weight),
//     where tap k occupies [C_out, C_in] row-major (packed via pack_conv1d_weight_*).
//   - Bias (optional): [C_out] F32 at (tag_bias, offset_bias).
//   - Output Y: [L_out, C_out] BF16 written starting at row `out_row_offset` inside
//     (tag_output, offset_output), allowing Conv1 to write directly into Conv2's padded buffer.
struct Conv1dConfig {
    uint32_t L_in = 3000;
    uint32_t C_in = 80;        // Positive multiple of 16
    uint32_t C_out = 384;      // Positive multiple of 16
    uint32_t kernel_size = 3;  // >= 1
    uint32_t stride = 1;       // >= 1
    uint32_t padding = 1;      // >= 0
    uint32_t dilation = 1;     // >= 1

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;

    uint32_t out_row_offset = 0; // Row offset in destination buffer (e.g. next layer's padding)
    bool auto_zero_pad_rows = true;
    bool has_bias = true;
    MatMulPostAct post_act = MatMulPostAct::GeluTanh;

    bool emit_barriers = false;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;
};

// Generic 1/2/4-Core 2D BF16 Transpose with optional BF16 additive bias:
//   out[c, r] = in[r, c] (+ add[c, r])
// Input:  [rows, cols] BF16
// Output: [cols, rows] BF16
struct Transpose2dBf16Config {
    uint32_t rows = 1;
    uint32_t cols = 1;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint8_t tag_add = 9;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_add = 0;
    bool has_add = false;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Multi-Head Attention supporting:
//   1. Non-causal Bidirectional Self-Attention (arbitrary S_q == S_kv, e.g. 1500)
//   2. Encoder-Decoder Cross-Attention reusing persistent head-major ION Cross-KV
//   3. Autoregressive Masked Self-Attention with persistent Self-KV cache write (Greedy + Beam)
// Supports ANY n_heads >= 1 on 1/2/4 cores (even when n_heads is not divisible by num_cores, e.g. 6).
struct AudioAttentionConfig {
    uint32_t S_q = 1;            // Query sequence length (>= 1)
    uint32_t S_kv = 1;           // Valid KV length to attend over (>= 1)
    uint32_t kv_stride_seq = 0;  // Head stride in sequence rows for persistent KV (0 -> S_kv_pad)
    uint32_t n_heads = 6;        // Any positive head count (>= 1)
    uint32_t head_dim = 64;      // Multiple of 8

    float attn_scale = 0.0f;     // Softmax score scale (0.0 -> 1/sqrt(head_dim))
    float q_scale = 1.0f;        // Optional pre-attention scalar applied to Q
    float k_scale = 1.0f;        // Optional pre-write scalar applied to K (when writing K)

    // Mode switches
    bool kv_already_head_major = false; // True: read K/V directly from [n_heads, kv_stride_seq, D] ION
    bool write_kv_to_cache = false;     // True: write planar K_in/V_in [S_q, H] to cache at kv_write_pos
    uint32_t kv_write_pos = 0;          // Starting row inside [n_heads, kv_stride_seq, D] when writing
    bool has_attn_mask = false;         // True: add per-block F32 mask [S_q, S_kv_pad] (causal/beam)

    // Planar Q / K / V / Out activations [S, n_heads * head_dim] BF16
    uint8_t tag_act = 4;
    uint64_t offset_q = 0;
    uint64_t offset_k_in = 0;    // Used when !kv_already_head_major || write_kv_to_cache
    uint64_t offset_v_in = 0;
    uint64_t offset_out = 0;

    // Head-major KV scratch or persistent KV cache [n_heads, kv_stride_seq, head_dim] BF16
    uint8_t tag_kv_k = 4;
    uint8_t tag_kv_v = 4;
    uint64_t offset_kv_k = 0;
    uint64_t offset_kv_v = 0;

    // Optional separate write tags + sub-256B byte remainder for static-program KV cache writes
    // (0 -> reuse tag_kv_k / tag_kv_v and kv_write_pos * head_dim * 2)
    uint8_t tag_kv_k_write = 0;
    uint8_t tag_kv_v_write = 0;
    uint64_t offset_kv_k_write = 0;
    uint64_t offset_kv_v_write = 0;
    uint32_t kv_write_rem_bytes = 0;

    // Optional F32 tail mask [1, B_kv] (when !has_attn_mask && S_kv_pad > S_kv)
    // OR full F32 attention mask [S_q, S_kv_pad] (when has_attn_mask == true)
    uint8_t tag_mask = 10;
    uint64_t offset_mask = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Elementwise GELU(tanh/erf) (FP32 internal, BF16 I/O, supports in-place)
struct GeluConfig {
    uint32_t M = 1;
    uint32_t N = 1024; // Multiple of 16
    bool gelu_erf = false;

    uint8_t tag_input = 4;
    uint8_t tag_output = 4;
    uint64_t offset_input = 0;
    uint64_t offset_output = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Post-activation kind for depthwise conv / Conformer primitives
enum class AudioConvAct : uint8_t {
    None = 0,
    Silu = 1,
    GeluTanh = 2,
    GeluErf = 3,
    Relu = 4,
};

// Generic 1/2/4-Core NHWC Depthwise 2D Convolution:
//   Input:  [IH, IW, C] BF16 (C multiple of 16)
//   Weight: [KH, KW, C] F32 (tap-major: (ky * KW + kx) * C + c)
//   Bias:   optional [C] F32
//   Output: [OH, OW, C] BF16
struct Conv2dDwConfig {
    uint32_t IH = 32;
    uint32_t IW = 32;
    uint32_t C = 256;          // Positive multiple of 16
    uint32_t KH = 3;
    uint32_t KW = 3;
    uint32_t stride_h = 2;
    uint32_t stride_w = 2;
    uint32_t pad_h = 1;
    uint32_t pad_w = 1;
    // Optional asymmetric padding (-1 falls back to symmetric pad_h / pad_w)
    int32_t pad_top = -1;
    int32_t pad_bottom = -1;
    int32_t pad_left = -1;
    int32_t pad_right = -1;
    uint32_t dil_h = 1;
    uint32_t dil_w = 1;

    bool has_bias = true;
    AudioConvAct post_act = AudioConvAct::None;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_scratch = 4;   // Holds [tile_ih_max, IW + 2*pad_w, C] BF16
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_scratch = 0;
    uint64_t offset_weight = 0;
    uint64_t offset_bias = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct Conv2dDwScratchPlan {
    uint32_t OH = 0;
    uint32_t OW = 0;
    uint32_t tile_oh = 0;
    uint32_t tile_ih_max = 0;
    uint32_t iw_pad = 0;
    uint64_t scratch_bytes = 0;
};

// Generic 1/2/4-Core Conformer Depthwise Conv1D Module Core:
//   Optional fused Split-GLU(sigmoid) on [S, 2*C] -> [S, C]
//   -> zero-padded depthwise 1D conv along time (kernel_size >= 1, pad_left, pad_right)
//   -> optional dw_bias [C] F32
//   -> optional channel affine (norm_w [C] F32, norm_b [C] F32)
//   -> optional post_act (SiLU / GELU / ReLU / None) -> [S, C] BF16
//   Weight dw_w: [kernel_size, C] F32 (time-major: k * C + c)
struct ConformerDwConvConfig {
    uint32_t S = 64;           // Sequence length (>= 1)
    uint32_t C = 1280;         // Channels (positive multiple of 16)
    uint32_t kernel_size = 9;  // >= 1
    uint32_t pad_left = 4;
    uint32_t pad_right = 4;

    bool fused_glu_sigmoid = true; // Input is [S, 2*C] BF16: val=[0..C), gate=[C..2C)
    bool has_dw_bias = true;
    bool has_affine = true;
    AudioConvAct post_act = AudioConvAct::Silu;

    // Optional streaming left-context state:
    //   has_left_state:   copy [pad_left, C] BF16 from (tag_state_in, offset_state_in) into scratch[0..pad_left)
    //   write_left_state: copy scratch[S..S+pad_left) to (tag_state_out, offset_state_out)
    bool has_left_state = false;
    bool write_left_state = false;

    // Optional per-timestep F32 row mask [S] applied right after Split-GLU before depthwise conv
    bool has_row_mask = false;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_scratch = 4;   // Holds [(pad_left + S + pad_right), C] BF16
    uint8_t tag_dw_w = 9;      // [kernel_size, C] F32 time-major
    uint8_t tag_params = 9;    // F32 dw_bias / norm_w / norm_b
    uint8_t tag_state_in = 4;
    uint8_t tag_state_out = 4;
    uint8_t tag_row_mask = 10;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_scratch = 0;
    uint64_t offset_dw_w = 0;
    uint64_t offset_dw_b = 0;
    uint64_t offset_norm_w = 0;
    uint64_t offset_norm_b = 0;
    uint64_t offset_state_in = 0;
    uint64_t offset_state_out = 0;
    uint64_t offset_row_mask = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Row-Wise Scalar Mask Multiply:
//   out[r, c] = bf16(fp32(in[r, c]) * mask_f32[r])
// Supports in-place (offset_out == offset_in). cols must be a positive multiple of 16.
struct RowScaleMaskConfig {
    uint32_t rows = 1;
    uint32_t cols = 16;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_mask = 10;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_mask = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Batched 2D BF16 Transpose:
//   out[b, c, r] = in[b, r, c] for b in [0, batch)
struct BatchedTranspose2dBf16Config {
    uint32_t batch = 1;
    uint32_t rows = 1;
    uint32_t cols = 1;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Per-Channel Affine Modulation:
//   out[m, c] = bf16(fp32(in[m, c]) * scale_f32[c] + bias_f32[c])
// Supports in-place (offset_out == offset_in). N must be a positive multiple of 16.
struct ChannelAffineConfig {
    uint32_t M = 1;
    uint32_t N = 512;
    bool has_scale = true;
    bool has_bias = true;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_params = 10;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_scale = 0; // [N] F32
    uint64_t offset_bias = 0;  // [N] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core WaveNet Gated Activation with Per-Channel Conditioning Bias:
//   Input: [M, 2*C] BF16 (first half tanh branch, second half sigmoid branch)
//   Optional cond_bias: [2*C] F32 added before tanh/sigmoid
//   Output: [M, C] BF16 = tanh(in[:, 0..C) + g[0..C)) * sigmoid(in[:, C..2C) + g[C..2C))
struct WaveNetGatedActConfig {
    uint32_t M = 1;
    uint32_t C = 512; // Positive multiple of 16
    bool has_cond_bias = true;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_cond = 10;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_cond = 0; // [2*C] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Full-Sequence Transformer-XL Relative-Position Multi-Head Self-Attention:
//   AC[h, i, j] = (Q[h, i] + pos_bias_u[h]) . K[h, j]
//   BD[h, i, j] = (Q[h, i] + pos_bias_v[h]) . P_rel[h, (S - 1) - i + j]
//   scores[h, i, j] = (AC + BD) * attn_scale + key_mask[j]
//   out[h, i] = softmax(scores[h, i, :]) @ V[h, :]
// Uses O(B_q + B_kv) LMEM sliding window over P_rel and double-buffered online FlashAttention.
struct RelPosSelfAttnConfig {
    uint32_t S = 1;              // Query sequence length (>= 1)
    uint32_t S_kv = 0;           // Key/Value sequence length (0 -> S; > S for prefix KV cache)
    uint32_t n_heads = 8;        // Number of attention heads (>= 1)
    uint32_t head_dim = 128;     // Multiple of 8
    float attn_scale = 0.0f;     // 0.0 -> 1/sqrt(head_dim)

    // Optional row stride in elements for Q, K, V (0 -> n_heads * head_dim; e.g. 3*H for packed QKV)
    uint32_t q_row_stride = 0;
    uint32_t k_row_stride = 0;
    uint32_t v_row_stride = 0;

    bool has_pos_bias = true;     // Add pos_bias_u / pos_bias_v [n_heads, head_dim] F32 to Q
    bool has_key_mask = false;    // Add [S_pad] F32 per-key mask (0 or -1e9f) to scores
    bool has_attn_mask_2d = false;// Add [S, S_pad] F32 2D mask (at offset_key_mask) to scores
    bool has_kv_prefix = false;   // Prepend [n_heads, S_kv - S, D] prefix K/V before current K/V
    bool write_kv_prefix = false; // Write tail [n_heads, S_kv - S, D] of [prefix|curr] to next prefix
    bool kv_prefix_is_f32 = false;// True: prefix K/V in/out are F32 (cast on-chip); False: BF16

    uint8_t tag_act = 4;
    uint64_t offset_q = 0;       // [S, H] BF16 (with q_row_stride)
    uint64_t offset_k = 0;       // [S, H] BF16 (with k_row_stride)
    uint64_t offset_v = 0;       // [S, H] BF16 (with v_row_stride)
    uint64_t offset_p_rel = 0;   // [2*S_kv - 1, H] BF16 (stride H)
    uint64_t offset_k_hm = 0;    // Scratch [n_heads, S_pad, head_dim] BF16
    uint64_t offset_v_hm = 0;    // Scratch [n_heads, S_pad, head_dim] BF16
    uint64_t offset_p_hm = 0;    // Scratch [n_heads, P_pad, head_dim] BF16
    uint64_t offset_out = 0;     // [S, H] BF16 (stride H)

    uint8_t tag_p_rel = 4;       // Allows P_rel to live in a separate ION tag if desired
    uint8_t tag_kv_prefix_in = 4;
    uint8_t tag_kv_prefix_out = 4;
    uint64_t offset_kv_k_prefix_in = 0;  // [n_heads, S_prefix, head_dim] BF16 or F32
    uint64_t offset_kv_v_prefix_in = 0;  // [n_heads, S_prefix, head_dim] BF16 or F32
    uint64_t offset_kv_k_prefix_out = 0; // [n_heads, S_prefix, head_dim] BF16 or F32
    uint64_t offset_kv_v_prefix_out = 0; // [n_heads, S_prefix, head_dim] BF16 or F32

    uint8_t tag_weights = 9;
    uint64_t offset_pos_bias_u = 0; // [n_heads, head_dim] F32
    uint64_t offset_pos_bias_v = 0; // [n_heads, head_dim] F32

    uint8_t tag_dynamic = 10;
    uint64_t offset_key_mask = 0;   // [S_pad] F32 when has_key_mask, [S, S_pad] F32 when has_attn_mask_2d, or [1, B_kv] tail mask

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct RelPosSelfAttnScratchPlan {
    uint32_t s_pad = 0;
    uint32_t p_pad = 0;
    uint32_t b_q = 0;
    uint32_t b_kv = 0;
    uint64_t kv_bytes = 0;
    uint64_t p_bytes = 0;
};

// Generic 1/2/4-Core Chunked Local Self-Attention with Blocked Relative Position Encoding,
// Optional Softcap, Per-Dim Q/K Scales, and Streaming Past-KV State Update.
//   C = chunk_size, P = max_past, S_ctx = C + P, R = P + 1, B = ceil(S_pos / C).
struct ChunkedLocalRpeAttnConfig {
    uint32_t S_pos = 1;
    uint32_t n_heads = 8;
    uint32_t head_dim = 128;      // Multiple of 8
    uint32_t chunk_size = 12;     // C
    uint32_t max_past = 12;       // P
    float q_scale = 1.0f;
    float k_scale = 1.0f;
    float softcap = 50.0f;        // > 0 applies softcap * tanh(score / softcap)
    bool has_q_dim_scale = false; // Optional [head_dim] F32 multiplier on Q
    bool has_k_dim_scale = false; // Optional [head_dim] F32 multiplier on K
    bool has_rpe = true;          // Optional blocked RPE scores from P_rel [R, H] BF16
    bool has_kv_state = true;     // Prepend state_in_{k,v} [P, H] and write state_out_{k,v} [P, H]

    uint8_t tag_act = 4;
    uint64_t offset_q = 0;          // [S_pos, H] BF16
    uint64_t offset_k = 0;          // [S_pos, H] BF16
    uint64_t offset_v = 0;          // [S_pos, H] BF16
    uint64_t offset_p_rel = 0;      // [R, H] BF16 (when has_rpe)
    uint64_t offset_k_hm = 0;       // Scratch [n_heads, B*C + P, head_dim] BF16
    uint64_t offset_v_hm = 0;       // Scratch [n_heads, B*C + P, head_dim] BF16
    uint64_t offset_out = 0;        // [S_pos, H] BF16
    uint64_t offset_state_in_k = 0; // [P, H] BF16
    uint64_t offset_state_in_v = 0; // [P, H] BF16
    uint64_t offset_state_out_k = 0;// [P, H] BF16
    uint64_t offset_state_out_v = 0;// [P, H] BF16

    uint8_t tag_weights = 9;
    uint64_t offset_q_dim_scale = 0;// [head_dim] F32
    uint64_t offset_k_dim_scale = 0;// [head_dim] F32

    uint8_t tag_dynamic = 10;
    uint64_t offset_kq_mask = 0;    // [B, C, S_ctx] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Scaled Residual Add:
//   out[m, n] = bf16(scale_a * fp32(a[m, n]) + scale_b * fp32(b[m, n]))
// Supports in-place (offset_out == offset_a).
struct ScaledResidualAddConfig {
    uint32_t M = 1;
    uint32_t N = 1280;         // Positive multiple of 16
    float scale_a = 1.0f;
    float scale_b = 0.5f;

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_out = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core [C, H, W] -> [H, C, W] BF16 Permute (for flattening [C, T, F] -> [T, C*F])
struct PermuteChwToHcwConfig {
    uint32_t C = 256;
    uint32_t H = 64;
    uint32_t W = 16;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Generic 1/2/4-Core Exact-FP32 STFT Power Spectrum + Mel Filterbank Projection:
//   re  = frames[n_frames, frame_pad] @ w_re[n_fft_pad, frame_pad]^T
//   im  = frames[n_frames, frame_pad] @ w_im[n_fft_pad, frame_pad]^T
//   pow = re^2 + im^2
//   mel = pow @ w_mel[n_mel_pad, n_fft_pad]^T * scale + bias
struct StftMelF32Config {
    uint32_t n_frames = 1;
    uint32_t frame_size_pad = 512;
    uint32_t n_fft_pad = 320;
    uint32_t n_mel_pad = 128;
    float scale = 1.0f;
    float bias = 0.0f;
    bool use_magnitude = false; // true: sqrt(re^2 + im^2) magnitude spectrum before Mel filterbank

    uint8_t tag_in = 4;
    uint8_t tag_w = 9;
    uint8_t tag_out = 4;

    uint64_t offset_in = 0;
    uint64_t offset_w_re = 0;
    uint64_t offset_w_im = 0;
    uint64_t offset_w_mel = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Pack planar K [S_kv, H] (with optional k_scale) and V [S_kv, H] into persistent head-major
// ION Cross-KV [n_heads, S_kv_pad, head_dim] BF16, zero-filling padded tail rows [S_kv..S_kv_pad).
struct CrossKvPackConfig {
    uint32_t S_kv = 1500;
    uint32_t n_heads = 6;
    uint32_t head_dim = 64;
    float k_scale = 1.0f;

    uint8_t tag_in = 4;
    uint64_t offset_k_in = 0;
    uint64_t offset_v_in = 0;

    uint8_t tag_kv_k = 5;
    uint8_t tag_kv_v = 6;
    uint64_t offset_kv_k = 0;
    uint64_t offset_kv_v = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Plan padded KV sequence length and KV tile block size for AudioAttentionConfig / CrossKvPackConfig.
void plan_audio_attn_scratch(uint32_t S_kv, uint32_t head_dim,
                             uint32_t& out_s_pad, uint32_t& out_b_kv);

// Emit 1/2/4-core 1D Convolution into cmd_buf (returns peak LMEM bytes/lane).
uint32_t emit_conv1d_4core(MultiCoreCmdBuffer& cmd_buf, const Conv1dConfig& cfg);

// Emit 1/2/4-core 2D BF16 Transpose (+ optional BF16 add) into cmd_buf (returns peak LMEM bytes/lane).
uint32_t emit_transpose_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Transpose2dBf16Config& cfg);

// Emit 1/2/4-core Bidirectional / Masked Self-Attention or Cross-Attention (returns peak LMEM bytes/lane).
uint32_t emit_audio_attn_4core(MultiCoreCmdBuffer& cmd_buf, const AudioAttentionConfig& cfg);

// Emit 1/2/4-core persistent Cross-KV Head-Major Packer + Tail Zero-Fill (returns peak LMEM bytes/lane).
uint32_t emit_cross_kv_pack_4core(MultiCoreCmdBuffer& cmd_buf, const CrossKvPackConfig& cfg);

// Emit 1/2/4-core elementwise GELU(tanh/erf) (returns peak LMEM bytes/lane).
uint32_t emit_gelu_4core(MultiCoreCmdBuffer& cmd_buf, const GeluConfig& cfg);

// Plan & emit 1/2/4-core NHWC Depthwise 2D Convolution (returns peak LMEM bytes/lane).
Conv2dDwScratchPlan plan_conv2d_dw_scratch(const Conv2dDwConfig& cfg);
uint32_t emit_conv2d_dw_4core(MultiCoreCmdBuffer& cmd_buf, const Conv2dDwConfig& cfg);

// Plan & emit 1/2/4-core Conformer Depthwise Conv1D Module Core (returns peak LMEM bytes/lane).
uint64_t plan_conformer_dw_conv_scratch(const ConformerDwConvConfig& cfg);
uint32_t emit_conformer_dw_conv_4core(MultiCoreCmdBuffer& cmd_buf, const ConformerDwConvConfig& cfg);

// Plan & emit 1/2/4-core Chunked Local RPE Self-Attention with streaming KV state.
uint64_t plan_chunked_local_rpe_attn_kv_bytes(uint32_t S_pos, uint32_t n_heads, uint32_t head_dim,
                                              uint32_t chunk_size, uint32_t max_past);
uint32_t emit_chunked_local_rpe_attn_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const ChunkedLocalRpeAttnConfig& cfg);

// Emit 1/2/4-core Scaled Residual Add (returns peak LMEM bytes/lane).
uint32_t emit_scaled_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ScaledResidualAddConfig& cfg);

// Emit 1/2/4-core [C, H, W] -> [H, C, W] BF16 Permute (returns peak LMEM bytes/lane).
uint32_t emit_permute_chw_to_hcw_4core(MultiCoreCmdBuffer& cmd_buf, const PermuteChwToHcwConfig& cfg);

// Emit 1/2/4-core Row-Wise Scalar Mask Multiply (returns peak LMEM bytes/lane).
uint32_t emit_row_scale_mask_4core(MultiCoreCmdBuffer& cmd_buf, const RowScaleMaskConfig& cfg);

// Emit 1/2/4-core Batched 2D BF16 Transpose (returns peak LMEM bytes/lane).
uint32_t emit_batched_transpose_2d_4core(MultiCoreCmdBuffer& cmd_buf, const BatchedTranspose2dBf16Config& cfg);

// Emit 1/2/4-core Per-Channel Affine Modulation (returns peak LMEM bytes/lane).
uint32_t emit_channel_affine_4core(MultiCoreCmdBuffer& cmd_buf, const ChannelAffineConfig& cfg);

// Emit 1/2/4-core WaveNet Gated tanh*sigmoid Activation (returns peak LMEM bytes/lane).
uint32_t emit_wavenet_gated_act_4core(MultiCoreCmdBuffer& cmd_buf, const WaveNetGatedActConfig& cfg);

// ----------------------------------------------------------------------------
// 13. AttnRes Weighted Source Mix (1/2/4-Core, M >= 1, S <= 32)
//     w[m, 0..S-1] = softmax_s(scores[s][m, query_idx])
//     out[m, h]    = sum_{s=0}^{S-1} w[m, s] * sources[s][m, h]
// ----------------------------------------------------------------------------
struct AttnResMixConfig {
    uint32_t M = 1;
    uint32_t H = 1024;            // Multiple of 16
    uint32_t n_sources = 1;       // 1 .. 32
    uint32_t n_queries = 23;      // Row stride of each scores[s] matrix [M, n_queries]
    uint32_t query_idx = 0;       // Column index in [0, n_queries)

    uint8_t tag_act = 4;
    uint64_t offset_scores_base = 0;    // n_sources blocks, stride scores_src_stride ([M, n_queries] BF16)
    uint64_t scores_src_stride = 0;     // Byte stride between consecutive score blocks
    uint64_t offset_sources_base = 0;   // n_sources blocks, stride sources_src_stride ([M, H] BF16)
    uint64_t sources_src_stride = 0;    // Byte stride between consecutive source blocks
    uint64_t offset_out = 0;            // [M, H] BF16

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 14. Fused Unrolled LSTM Sequence (1/2/4-Core, BF16 W_hh, 1 Launch for T steps)
//     Given pre-projected proj_x[T, 4*H] BF16 = X @ W_ih^T + b, initial (h, c),
//     runs T recurrent steps (forward or reverse) completely on-chip in FP32:
//       g = proj_x[t] + h @ W_hh^T
//       i = sig(g[0..H]), f = sig(g[H..2H]), cand = tanh(g[2H..3H]), o = sig(g[3H..4H])
//       c = f * c + i * cand;  h = o * tanh(c)
//     Optional valid_mask[T] F32 (zero-out or preserve inactive state).
// ----------------------------------------------------------------------------
struct LstmSeqBf16Config {
    uint32_t T = 1;               // Sequence length
    uint32_t H = 256;             // Hidden size (multiple of 16)
    bool reverse = false;
    bool has_valid_mask = false;
    bool preserve_inactive_state = false;

    uint8_t tag_act = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_mask = 10;

    uint64_t offset_proj_x = 0;   // [T, 4*H] BF16
    uint64_t offset_w_hh = 0;     // [4*H, H] BF16 (row-major [gate*H + h_out, h_in])
    uint64_t offset_h_state = 0;  // [1, H] BF16 (in/out)
    uint64_t offset_c_state = 0;  // [1, H] BF16 (in/out)
    uint64_t offset_out_seq = 0;  // [T, out_row_stride] BF16
    uint32_t out_row_stride = 0;  // 0 => H; set 2*H for direct BiLSTM concat
    uint32_t out_col_offset = 0;  // 0 for fwd, H for rev
    uint64_t offset_valid_mask = 0; // [T] F32 when has_valid_mask

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 15. 1D InstanceNorm + Per-Channel Affine (AdaIN, 1/2/4-Core, [C, T] BF16)
//     Optional masked normalization with keep[T], norm[T] F32 masks:
//       mean_c = mean_t(x[c,t] * norm[t])  (or mean_t(x[c,t]) when !has_mask)
//       var_c  = mean_t((x[c,t] - mean_c)^2 * norm[t])
//       y[c,t] = ((x[c,t] - mean_c) / sqrt(var_c + eps) * keep[t]) * gamma[c] + beta[c]
//       (and * keep[t] when has_mask)
// ----------------------------------------------------------------------------
struct InstanceNorm1dAffineConfig {
    uint32_t C = 512;             // Channels
    uint32_t T = 256;             // Time frames
    float eps = 1e-5f;
    bool has_mask = false;
    bool gamma_beta_bf16 = false; // False: F32 [C], True: BF16 [C]

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_params = 10;      // gamma [C], beta [C], optional keep [T], norm [T]
    uint64_t offset_in = 0;       // [C, T] BF16
    uint64_t offset_out = 0;      // [C, T] BF16
    uint64_t offset_gamma = 0;    // [C] F32 or BF16
    uint64_t offset_beta = 0;     // [C] F32 or BF16
    uint64_t offset_keep = 0;     // [T] F32 (when has_mask)
    uint64_t offset_norm = 0;     // [T] F32 (when has_mask)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 16. Elementwise LeakyReLU (1/2/4-Core, [M, N] BF16, FP32 internal)
//     out = max(x, 0) + negative_slope * min(x, 0). Supports in-place.
// ----------------------------------------------------------------------------
struct LeakyReluConfig {
    uint32_t M = 1;
    uint32_t N = 16;
    float negative_slope = 0.01f;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 17. Elementwise AudioConvAct (SiLU / GELU / ReLU, 1/2/4-Core, [M, N] BF16)
// ----------------------------------------------------------------------------
struct AudioActConfig {
    uint32_t M = 1;
    uint32_t N = 16;
    AudioConvAct act = AudioConvAct::Silu;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 18. Generic 1/2/4-Core Strided 2D Copy / F32<->BF16 Cast / Zero-Fill
//     Copies [rows, cols] with independent src/dst row strides and optional
//     on-chip FP32 <-> BF16 conversion (or zero-fill when zero_fill == true).
// ----------------------------------------------------------------------------
struct CastCopy2dConfig {
    uint32_t rows = 1;
    uint32_t cols = 1;
    uint32_t src_stride = 0; // 0 -> cols (in elements)
    uint32_t dst_stride = 0; // 0 -> cols (in elements)
    bool src_is_f32 = false;
    bool dst_is_f32 = false;
    bool zero_fill = false;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// Plan & emit 1/2/4-core Full-Sequence or Prefix-Cached Transformer-XL RelPos Self-Attention (returns peak LMEM bytes/lane).
RelPosSelfAttnScratchPlan plan_relpos_self_attn_scratch(uint32_t S, uint32_t n_heads, uint32_t head_dim,
                                                        uint32_t S_kv = 0);
uint32_t emit_relpos_self_attn_4core(MultiCoreCmdBuffer& cmd_buf, const RelPosSelfAttnConfig& cfg);

// Emit 1/2/4-core elementwise AudioConvAct (SiLU/ReLU/GELU, returns peak LMEM bytes/lane).
uint32_t emit_audio_act_4core(MultiCoreCmdBuffer& cmd_buf, const AudioActConfig& cfg);

// Emit 1/2/4-core strided 2D copy / F32<->BF16 cast / zero-fill (returns peak LMEM bytes/lane).
uint32_t emit_cast_copy_2d_4core(MultiCoreCmdBuffer& cmd_buf, const CastCopy2dConfig& cfg);

// Emit 1/2/4-core AttnRes Weighted Source Mix (returns peak LMEM bytes/lane).
uint32_t emit_attnres_mix_4core(MultiCoreCmdBuffer& cmd_buf, const AttnResMixConfig& cfg);

// Emit 1/2/4-core Fused Unrolled LSTM Sequence (returns peak LMEM bytes/lane).
uint32_t emit_lstm_seq_bf16_4core(MultiCoreCmdBuffer& cmd_buf, const LstmSeqBf16Config& cfg);

// Emit 1/2/4-core 1D InstanceNorm + Per-Channel Affine (AdaIN, returns peak LMEM bytes/lane).
uint32_t emit_instance_norm_1d_4core(MultiCoreCmdBuffer& cmd_buf, const InstanceNorm1dAffineConfig& cfg);

// Emit 1/2/4-core Elementwise LeakyReLU (returns peak LMEM bytes/lane).
uint32_t emit_leaky_relu_4core(MultiCoreCmdBuffer& cmd_buf, const LeakyReluConfig& cfg);

// Emit 1/2/4-core exact-FP32 STFT power spectrum + Mel filterbank projection.
void emit_stft_mel_f32_4core(MultiCoreCmdBuffer& cmd_buf, const StftMelF32Config& cfg);

// Pack GGML conv_2d_dw weight [KW, KH, 1, C] F32 into tap-major [KH, KW, C] F32.
std::vector<float> pack_conv2d_dw_weight_to_f32(const float* src_kwkhc,
                                                uint32_t KW, uint32_t KH, uint32_t C);

// Pack GGML ssm_conv / conv_dw weight [K, C] F32 (ne[0]=K, ne[1]=C) into time-major [K, C] F32.
std::vector<float> pack_dw_conv1d_weight_kc_to_time_major(const float* src_ck,
                                                          uint32_t K, uint32_t C);

// ============================================================================
// Weight Packing & Lossless Q5_0 Repacking Helpers
// ============================================================================

// Pack GGML conv1d kernel [K_w, C_in, C_out] (where element (oc, ic, k) is at
// (oc * C_in + ic) * K_w + k) into tap-major [K_w, C_out_pad, C_in_pad] BF16.
std::vector<uint16_t> pack_conv1d_weight_f16_to_bf16(const uint16_t* src_f16,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad = 0, uint32_t C_out_pad = 0);
std::vector<uint16_t> pack_conv1d_weight_f32_to_bf16(const float* src_f32,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad = 0, uint32_t C_out_pad = 0);

// Exact GGML Q5_0 dequantization & lossless DQ2 repacking (0 requantization error):
//   - When compact_w5 && (K % 256 == 0): 5-bit split-plane W5-g32 (4B scale_zp, zp=bf16(16.0f))
//   - Otherwise (K % 32 == 0):           8-bit W8-g32 (optional 2B sym_zp_bf16=0x4180)
//   - Optional N_pad >= N appends zeroed trailing rows for non-multiple-of-16 vocab projections.
std::vector<float> dequantize_q5_0_to_f32(const uint8_t* raw, size_t numel);
void dequantize_q5_0_to_bf16(const uint8_t* raw, size_t numel, uint16_t* dst, float scale = 1.0f);
Dq2PackedWeight repack_q5_0_to_dq2(const uint8_t* raw, uint32_t N, uint32_t K,
                                   bool compact_w5 = true, bool compact_sym_scale = true,
                                   uint32_t N_pad = 0);

// ============================================================================
// Pure FP32 CPU Reference Helpers (for Host/G3/Board Verification)
// ============================================================================

std::vector<float> cpu_ref_conv1d(const float* x_lc, uint32_t L_in, uint32_t C_in,
                                  const float* w_kocic, uint32_t C_out,
                                  uint32_t K_w, uint32_t stride, uint32_t padding, uint32_t dilation,
                                  const float* bias, MatMulPostAct post_act);

std::vector<float> cpu_ref_audio_attn(const float* q, const float* k, const float* v,
                                      uint32_t S_q, uint32_t S_kv, uint32_t n_heads, uint32_t head_dim,
                                      float attn_scale, const float* attn_mask = nullptr,
                                      float q_scale = 1.0f, float k_scale = 1.0f);

std::vector<float> cpu_ref_conv2d_dw(const float* x_nhwc, uint32_t IH, uint32_t IW, uint32_t C,
                                     const float* w_khkwc, uint32_t KH, uint32_t KW,
                                     uint32_t stride_h, uint32_t stride_w,
                                     uint32_t pad_h, uint32_t pad_w,
                                     uint32_t dil_h, uint32_t dil_w,
                                     const float* bias, AudioConvAct post_act);

std::vector<float> cpu_ref_conformer_dw_conv(const float* x_in, uint32_t S, uint32_t C,
                                             const float* dw_w_kc, uint32_t K,
                                             uint32_t pad_left, uint32_t pad_right,
                                             bool fused_glu_sigmoid,
                                             const float* dw_b,
                                             const float* norm_w, const float* norm_b,
                                             AudioConvAct post_act);

std::vector<float> cpu_ref_chunked_local_rpe_attn(
    const float* q, const float* k, const float* v,
    const float* p_rel, const float* kq_mask,
    const float* state_in_k, const float* state_in_v,
    const float* q_dim_scale, const float* k_dim_scale,
    uint32_t S_pos, uint32_t n_heads, uint32_t head_dim,
    uint32_t chunk_size, uint32_t max_past,
    float q_scale, float k_scale, float softcap,
    std::vector<float>* out_state_k = nullptr,
    std::vector<float>* out_state_v = nullptr);

std::vector<float> cpu_ref_relpos_self_attn(
    const float* q, const float* k, const float* v,
    const float* p_rel, const float* pos_bias_u, const float* pos_bias_v,
    const float* key_mask, uint32_t S, uint32_t n_heads, uint32_t head_dim,
    float attn_scale = 0.0f);

std::vector<float> cpu_ref_stft_mel_f32(const float* frames, uint32_t n_frames, uint32_t frame_size_pad,
                                        const float* w_re, const float* w_im, uint32_t n_fft_pad,
                                        const float* w_mel, uint32_t n_mel_pad,
                                        float scale, float bias, bool use_magnitude = false);

} // namespace cv84x6
