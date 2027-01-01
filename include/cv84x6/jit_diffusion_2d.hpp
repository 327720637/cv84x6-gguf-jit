#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 1/2/4-Core NPU Diffusion (DiT) & 2D Vision (VAE / UNet) JIT
//
// Zero external dependencies, pure CV84X6 ISA descriptor generation:
//   P2-A (DiT Transformer):
//     - AdaLN-Zero (LayerNorm / RMSNorm + timestep scale/shift modulation)
//     - Gated Residual Add (residual + x * gate or residual + x * tanh(gate))
//     - 2D / 3D Multi-Axis RoPE (interleaved & NeoX half-split, partial rot_dim)
//     - Bidirectional Joint / Cross Multi-Head & GQA Online FlashAttention
//       (supports arbitrary n_heads >= 1, including n_heads=1 VAE AttnBlock
//        and n_heads=30 DiT, uneven 4-core sharding, QK-Norm, RoPE, mask)
//   P2-B (VAE Decoder & Classic UNet 2D Visual Primitives):
//     - 4-Core GroupNorm + optional Affine + fused SiLU / GELU (NCHW)
//     - 4-Core NCHW <-> NHWC Layout Transform (with optional channel pad/crop)
//     - 4-Core Hardware-DMA Tiled 2D IM2COL (1x1 / 3x3 / arbitrary KHxKW,
//       stride 1/2, asymmetric padding, dilation, bounded ION scratch)
//     - 4-Core Generic 2D Convolution (IM2COL + BF16/DQ2 4-core GEMM + bias
//       + optional residual add + optional SiLU/GELU; 1x1 bypasses IM2COL)
//     - 4-Core 2D Nearest & Bilinear Upsample (NCHW)
//     - 4-Core Fused 2D ResNet Block (GN+SiLU -> Conv1 [+ temb] -> GN+SiLU
//       -> Conv2 + Shortcut/Skip)
// ============================================================================

enum class DiffusionNormKind : uint8_t {
    LayerNorm = 0,
    RmsNorm = 1,
};

enum class DiffusionActKind : uint8_t {
    None = 0,
    Silu = 1,
    GeluTanh = 2,
    GeluErf = 3,
    Relu = 4,
};

// ----------------------------------------------------------------------------
// 1. AdaLN-Zero: y = norm(x) * (1 + scale) + shift
//    - Supports LayerNorm or RMSNorm, optional static affine weight/bias,
//      optional shift, per-batch [1, H] or per-token [M, H] scale/shift.
//    - Internal math in FP32, DDR activations in BF16.
// ----------------------------------------------------------------------------
struct AdaLnZeroConfig {
    uint32_t M = 1;                  // Sequence / token count (>= 1)
    uint32_t hidden = 1024;          // Hidden dimension (multiple of 16)
    float eps = 1e-6f;
    DiffusionNormKind norm_kind = DiffusionNormKind::LayerNorm;

    bool has_weight = false;         // Static affine gamma [hidden] F32
    bool has_bias = false;           // Static affine beta  [hidden] F32 (LayerNorm only)
    bool has_scale = true;           // Modulate by (1 + scale) (if false, scale=0)
    bool has_shift = true;           // Add shift after scaling
    bool per_token_mod = false;      // False: [1, hidden]; True: [M, hidden]
    bool dual_mask_mod = false;      // True: per-token masked blend of two 1D vectors: v(t) = v0 + mask[t]*(v1 - v0)
    bool mod_is_fp32 = true;         // True: scale/shift stored as F32; False: BF16
    uint32_t mod_row_stride = 0;     // 0 -> contiguous (hidden); >0 -> element stride per token row (e.g. coeff*hidden)

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;
    uint8_t tag_mod = 10;            // Dynamic per-step timestep modulation buffer (scale)
    uint8_t tag_shift = 0;           // 0 -> reuse tag_mod; non-zero -> separate resident shift tag
    uint8_t tag_mask = 0;            // Tag holding [M] F32 mask when dual_mask_mod == true
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;       // [M, hidden] BF16
    uint64_t offset_weight = 0;      // [hidden] F32
    uint64_t offset_bias = 0;        // [hidden] F32
    uint64_t offset_scale = 0;       // [1 or M, hidden] F32 or BF16 (or branch-0 when dual_mask_mod)
    uint64_t offset_shift = 0;       // [1 or M, hidden] F32 or BF16 (or branch-0 when dual_mask_mod)
    uint64_t offset_scale1 = 0;      // [1, hidden] F32 or BF16 branch-1 (same tag_mod as offset_scale)
    uint64_t offset_shift1 = 0;      // [1, hidden] F32 or BF16 branch-1 (same tag_shift as offset_shift)
    uint64_t offset_mask = 0;        // [M] F32 per-token blend mask when dual_mask_mod == true
    uint64_t offset_output = 0;      // [M, hidden] BF16

    PatchRole weight_role = PatchRole::Weight;
    PatchRole bias_role = PatchRole::Bias;
    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 2. Gated Residual Add:
//      out = residual + x * gate             (apply_tanh == false, Flux/SD3.5)
//      out = residual + x * tanh(gate)       (apply_tanh == true,  Z-Image)
//    Optional pre-gate RMSNorm/LayerNorm on x can be fused beforehand or inline.
// ----------------------------------------------------------------------------
struct GatedResidualConfig {
    uint32_t M = 1;
    uint32_t hidden = 1024;          // Multiple of 16
    bool apply_tanh = false;
    bool per_token_gate = false;     // False: [1, hidden]; True: [M, hidden]
    bool dual_mask_gate = false;     // True: gate(t) = gate0 + mask[t] * (gate1 - gate0), mask is [M] F32
    bool gate_is_fp32 = true;        // True: gate in F32; False: BF16
    uint32_t gate_row_stride = 0;    // 0 -> contiguous (hidden); >0 -> element stride per token row (e.g. coeff*hidden)

    uint8_t tag_residual = 4;
    uint8_t tag_x = 4;
    uint8_t tag_gate = 10;
    uint8_t tag_mask = 0;            // Tag holding [M] F32 mask when dual_mask_gate == true
    uint8_t tag_output = 4;

    uint64_t offset_residual = 0;    // [M, hidden] BF16
    uint64_t offset_x = 0;           // [M, hidden] BF16
    uint64_t offset_gate = 0;        // [1 or M, hidden] F32 or BF16 (or branch-0 when dual_mask_gate)
    uint64_t offset_gate1 = 0;       // [1, hidden] F32 or BF16 branch-1 (same tag_gate as offset_gate)
    uint64_t offset_mask = 0;        // [M] F32 per-token blend mask when dual_mask_gate == true
    uint64_t offset_output = 0;      // [M, hidden] BF16 (may alias residual)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 3. 2D / 3D Multi-Axis RoPE (standalone or fused inside JointAttention)
//    Input/Output: [S, n_heads * head_dim] BF16
//    cos/sin:      [S, rot_dim / 2] F32 (rot_dim <= head_dim, even)
//    Supports interleaved pairs (2i, 2i+1) and NeoX half-split (i, i+rot_dim/2).
// ----------------------------------------------------------------------------
struct MultiAxisRopeConfig {
    uint32_t S = 1;
    uint32_t n_heads = 8;
    uint32_t head_dim = 64;          // Multiple of 8
    uint32_t rot_dim = 0;            // 0 = head_dim; >0 = partial rotary dim (multiple of 8)
    bool interleaved = true;         // True: (2i, 2i+1); False: NeoX half-split
    uint32_t row_stride_elems = 0;   // 0 = n_heads * head_dim

    uint8_t tag_act = 4;
    uint8_t tag_out = 0;             // 0 -> reuse tag_act
    uint8_t tag_rope = 10;

    uint64_t offset_in = 0;          // [S, row_stride_elems] BF16
    uint64_t offset_out = 0;         // [S, row_stride_elems] BF16 (may alias offset_in)
    uint64_t offset_cos = 0;         // [S, rot_dim / 2] F32
    uint64_t offset_sin = 0;         // [S, rot_dim / 2] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 4. Generic 1/2/4-Core Bidirectional Joint / Cross Multi-Head & GQA Attention
//    Covers DiT Joint/MMDiT Attention, UNet Self/Cross Attention, VAE AttnBlock.
//    - Arbitrary n_heads >= 1 (uneven head split across cores; query-tile split
//      when n_heads < num_cores, e.g. VAE n_heads=1!)
//    - Supports GQA (n_kv_heads <= n_heads, n_heads % n_kv_heads == 0)
//    - Optional per-head QK-RMSNorm, optional 2D/3D Multi-Axis RoPE (interleaved
//      or NeoX half-split), optional additive attention mask [S_q, S_kv_pad] F32
//    - Exact tail zero-fill + tail masking -> 0 NaN under 1024 MiB ION poison!
// ----------------------------------------------------------------------------
struct JointAttentionConfig {
    uint32_t S_q = 64;               // Query sequence length (>= 1)
    uint32_t S_kv = 64;              // Key/Value sequence length (>= 1)
    uint32_t n_heads = 8;            // Query heads (>= 1)
    uint32_t n_kv_heads = 0;         // 0 = n_heads; >0 = GQA KV heads (n_heads % n_kv_heads == 0)
    uint32_t head_dim = 64;          // Multiple of 8
    uint32_t rot_dim = 0;            // 0 = head_dim when apply_rope == true
    float attn_scale = 0.0f;         // 0.0 = 1 / sqrt(head_dim)

    bool has_qk_norm = false;        // Per-head RMSNorm on Q and K before RoPE
    bool has_qk_norm_weight = true;  // False -> unweighted per-head RMSNorm (gamma=1)
    float qk_norm_eps = 1e-6f;
    bool apply_rope = false;         // Apply 2D/3D RoPE to Q and K
    bool rope_interleaved = true;    // True: (2i, 2i+1); False: NeoX half-split
    bool has_attn_mask = false;      // Optional additive mask [S_q, S_kv_pad] F32

    uint32_t q_row_stride = 0;       // 0 = n_heads * head_dim
    uint32_t k_row_stride = 0;       // 0 = n_kv_heads * head_dim
    uint32_t v_row_stride = 0;       // 0 = n_kv_heads * head_dim
    uint32_t out_row_stride = 0;     // 0 = n_heads * head_dim
    uint32_t q_head_stride = 0;      // 0 = head_dim; >0 = element stride between adjacent Q heads (e.g. 3*D interleaved QKV)
    uint32_t k_head_stride = 0;      // 0 = head_dim
    uint32_t v_head_stride = 0;      // 0 = head_dim

    uint8_t tag_act = 4;
    uint8_t tag_q = 0;               // 0 -> reuse tag_act (enables address-independent Tag relocation)
    uint8_t tag_k = 0;               // 0 -> reuse tag_act
    uint8_t tag_v = 0;               // 0 -> reuse tag_act
    uint8_t tag_out = 0;             // 0 -> reuse tag_act
    uint64_t offset_q = 0;           // [S_q, q_row_stride] BF16
    uint64_t offset_k = 0;           // [S_kv, k_row_stride] BF16
    uint64_t offset_v = 0;           // [S_kv, v_row_stride] BF16
    uint64_t offset_k_scratch = 0;   // [n_kv_heads, S_kv_pad, head_dim] BF16
    uint64_t offset_v_scratch = 0;   // [n_kv_heads, S_kv_pad, head_dim] BF16
    uint64_t offset_out = 0;         // [S_q, out_row_stride] BF16

    uint8_t tag_weights = 9;
    uint64_t offset_q_norm_w = 0;    // [head_dim] F32
    uint64_t offset_k_norm_w = 0;    // [head_dim] F32
    uint32_t slot_q_norm_w = 0;
    uint32_t slot_k_norm_w = 0;

    uint8_t tag_dynamic = 10;
    uint8_t tag_rope = 0;            // 0 -> reuse tag_dynamic
    uint64_t offset_q_cos = 0;       // [S_q, rot_dim/2] F32
    uint64_t offset_q_sin = 0;       // [S_q, rot_dim/2] F32
    uint64_t offset_k_cos = 0;       // [S_kv, rot_dim/2] F32 (0 -> reuse offset_q_cos)
    uint64_t offset_k_sin = 0;       // [S_kv, rot_dim/2] F32 (0 -> reuse offset_q_sin)
    uint64_t offset_tail_mask = 0;   // [1, B_kv] F32 (0 valid, -1e9 padded)
    uint64_t offset_attn_mask = 0;   // [S_q, S_kv_pad] F32 or [n_heads, S_q, S_kv_pad] F32 (when has_attn_mask)
    uint64_t attn_mask_head_stride = 0; // Byte stride between adjacent heads' masks (0 = broadcast 2D mask across heads)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct JointAttentionScratchPlan {
    uint32_t s_kv_pad = 0;
    uint32_t b_kv = 0;
    uint64_t k_scratch_bytes = 0;
    uint64_t v_scratch_bytes = 0;
    uint64_t tail_mask_bytes = 0;
    uint64_t attn_mask_bytes = 0;
};

// ----------------------------------------------------------------------------
// 5. 4-Core GroupNorm + optional Affine + fused SiLU / GELU (NCHW BF16)
//    Input/Output: [N, C, H, W] BF16 (C % num_groups == 0)
// ----------------------------------------------------------------------------
struct GroupNorm2dConfig {
    uint32_t N = 1;
    uint32_t C = 32;                 // Channels (multiple of num_groups)
    uint32_t H = 32;
    uint32_t W = 32;
    uint32_t num_groups = 32;
    float eps = 1e-6f;
    bool has_affine = true;          // Optional per-channel gamma [C] & beta [C] F32
    DiffusionActKind post_act = DiffusionActKind::None;

    uint8_t tag_input = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_bias = 9;
    uint8_t tag_output = 4;

    uint64_t offset_input = 0;       // [N, C, H, W] BF16
    uint64_t offset_weight = 0;      // [C] F32
    uint64_t offset_bias = 0;        // [C] F32
    uint64_t offset_output = 0;      // [N, C, H, W] BF16 (may alias offset_input)

    PatchRole weight_role = PatchRole::Weight;
    PatchRole bias_role = PatchRole::Bias;
    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 6. 4-Core NCHW <-> NHWC Layout Transform (with optional channel pad / crop)
// ----------------------------------------------------------------------------
struct LayoutTransform2dConfig {
    uint32_t N = 1;
    uint32_t C = 64;                 // Logical channels
    uint32_t C_padded = 0;           // 0 = C; >= C for NHWC zero-padded channel stride
    uint32_t H = 32;
    uint32_t W = 32;
    bool nchw_to_nhwc = true;        // True: [N,C,H,W] -> [N,H,W,C_pad]; False: reverse
    uint32_t spatial_pad = 0;        // When >0 on nchw_to_nhwc: write [N, H+2p, W+2p, C_pad] with zero border
    DiffusionActKind post_act = DiffusionActKind::None; // Optional in-LMEM activation (on NHWC->NCHW)
    bool fuse_residual = false;      // Optional in-LMEM residual add on NHWC->NCHW (same NCHW shape)
    uint8_t tag_residual = 0;
    uint64_t offset_residual = 0;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 7. 4-Core Hardware-DMA Tiled 2D IM2COL (NHWC -> [tile_oh * OW, K_pad] BF16)
// ----------------------------------------------------------------------------
struct Im2Col2dConfig {
    uint32_t IH = 32;
    uint32_t IW = 32;
    uint32_t IC = 64;
    uint32_t IC_stride = 0;          // 0 = IC; >0 = NHWC input channel stride in elements
    uint32_t KH = 3;
    uint32_t KW = 3;
    uint32_t stride_h = 1;
    uint32_t stride_w = 1;
    uint32_t pad_top = 1;
    uint32_t pad_bottom = 1;
    uint32_t pad_left = 1;
    uint32_t pad_right = 1;
    uint32_t dil_h = 1;
    uint32_t dil_w = 1;

    uint32_t oh_start = 0;           // Starting output row in [0, OH)
    uint32_t oh_count = 0;           // 0 = full OH; >0 = tiled row count
    uint32_t k_pad = 0;              // 0 = align_up(KH*KW*IC, 16); >= KH*KW*IC

    uint8_t tag_in = 4;              // Input NHWC [IH, IW, IC_stride] BF16
    uint8_t tag_out = 4;             // Output [oh_count * OW, k_pad] BF16
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 8. 4-Core Generic 2D Convolution (1x1 / 3x3 / arbitrary KHxKW, stride 1/2,
//    asymmetric padding, tiled IM2COL + BF16 or DQ2 4-core GEMM, optional
//    bias + optional residual add + optional SiLU/GELU activation)
//
//    Input:  NHWC [N, IH, IW, IC_stride] BF16 (or NCHW when input_is_nchw=true)
//    Output: NHWC [N, OH, OW, OC_stride] BF16 (or NCHW when output_is_nchw=true)
//    Weight:
//      - Dense BF16: [OC_pad, K_pad] BF16 (tap-major (ky, kx, ic))
//      - Quantized DQ2: repacked [OC_pad, K_pad] (weight_bits in {4,5,6,8})
// ----------------------------------------------------------------------------
struct Conv2dConfig {
    uint32_t N = 1;
    uint32_t IH = 32;
    uint32_t IW = 32;
    uint32_t IC = 64;
    uint32_t OC = 64;
    uint32_t KH = 3;
    uint32_t KW = 3;
    uint32_t stride_h = 1;
    uint32_t stride_w = 1;
    uint32_t pad_top = 1;
    uint32_t pad_bottom = 1;
    uint32_t pad_left = 1;
    uint32_t pad_right = 1;
    uint32_t dil_h = 1;
    uint32_t dil_w = 1;

    // Input/output layout flags (when NCHW, automatically wraps with 4-core layout xform)
    bool input_is_nchw = true;
    bool output_is_nchw = true;
    uint32_t max_tile_pixels = 4096; // Bounds IM2COL scratch to <= ~16 MiB even at 512x512

    // Weight format (dense BF16 when !is_quantized; DQ2 when is_quantized)
    bool is_quantized = false;
    uint32_t weight_bits = 4;        // 4 / 5 / 6 / 8 (when is_quantized)
    uint32_t group_size = 32;        // 32 / 64 / 128 (when is_quantized)
    bool weight_signed = false;
    uint16_t sym_zp_bf16 = 0;        // 2B symmetric scale mode for Q4_0 / Q8_0
    uint32_t k_pad = 0;              // 0 = auto align_up(KH*KW*IC, is_quantized ? group_size : 16)
    uint32_t oc_pad = 0;             // 0 = auto align_up(OC, 16)

    bool has_bias = false;
    bool fuse_residual = false;      // Add residual tensor of same shape as output
    bool act_after_residual = false; // True: act(conv + res); False: act(conv) + res
    DiffusionActKind post_act = DiffusionActKind::None;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_scratch = 4;
    uint8_t tag_residual = 4;
    uint8_t tag_weight = 9;
    uint8_t tag_scale_zp = 9;
    uint8_t tag_bias = 9;

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_nhwc_in = 0;     // Scratch NHWC input (needed when input_is_nchw)
    uint64_t offset_im2col = 0;      // Scratch IM2COL [tile_oh*OW, K_pad] BF16
    uint64_t offset_nhwc_out = 0;    // Scratch NHWC output (needed when output_is_nchw or oc_pad != OC)
    uint64_t offset_residual = 0;    // Residual tensor (same layout as output)
    uint64_t offset_weight = 0;      // [OC_pad, K_pad] BF16 or DQ2 weights
    uint64_t offset_weight_hi = 0;   // Optional Plane-1 base for W5/W6
    uint64_t offset_scale_zp = 0;    // DQ2 scale_zp
    uint64_t offset_bias = 0;        // [OC_pad] F32

    uint32_t patch_slot_id = 0;
    uint32_t bias_slot_id = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct Conv2dScratchPlan {
    uint32_t OH = 0;
    uint32_t OW = 0;
    uint32_t k_raw = 0;
    uint32_t k_pad = 0;
    uint32_t oc_pad = 0;
    uint32_t tile_oh = 0;
    bool skip_im2col = false;
    bool use_direct_3x3 = false;
    uint64_t nhwc_in_bytes = 0;
    uint64_t im2col_bytes = 0;
    uint64_t nhwc_out_bytes = 0;
    uint64_t total_scratch_bytes = 0;
};

// ----------------------------------------------------------------------------
// 9. 4-Core 2D Nearest & Bilinear Upsample (NCHW BF16)
//    Input:  [N, C, IH, IW] BF16
//    Output: [N, C, OH, OW] BF16
// ----------------------------------------------------------------------------
enum class UpsampleMode2d : uint8_t {
    Nearest = 0,
    Bilinear = 1,
};

struct Upsample2dConfig {
    uint32_t N = 1;
    uint32_t C = 64;
    uint32_t IH = 32;
    uint32_t IW = 32;
    uint32_t OH = 64;
    uint32_t OW = 64;
    UpsampleMode2d mode = UpsampleMode2d::Nearest;
    bool align_corners = false;

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint8_t tag_weights = 10;        // Dynamic bilinear coeff matrices B_h [OH, IH] & B_w [OW, IW] BF16
    uint8_t tag_scratch = 4;         // Intermediate [N, C, OH, IW] BF16 for Bilinear

    uint64_t offset_in = 0;
    uint64_t offset_out = 0;
    uint64_t offset_bh = 0;          // [OH, IH] BF16 (when mode == Bilinear)
    uint64_t offset_bw = 0;          // [OW, IW] BF16 (when mode == Bilinear)
    uint64_t offset_scratch = 0;     // [N, C, OH, IW] BF16 (when mode == Bilinear)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 10. 4-Core Fused 2D ResNet Block (VAE Decoder & Classic UNet)
//     GroupNorm1+SiLU -> Conv1(3x3) [+ optional temb broadcast add]
//     -> GroupNorm2+SiLU -> Conv2(3x3) + (x or Shortcut 1x1)
// ----------------------------------------------------------------------------
struct ResNetBlock2dConfig {
    uint32_t N = 1;
    uint32_t H = 32;
    uint32_t W = 32;
    uint32_t IC = 64;
    uint32_t OC = 64;
    uint32_t num_groups = 32;
    float eps = 1e-6f;
    bool has_temb = false;           // Optional [N, OC] F32 timestep bias broadcast to [N, OC, H, W]
    bool has_shortcut = false;       // True when IC != OC (1x1 conv shortcut)

    GroupNorm2dConfig norm1;
    Conv2dConfig conv1;
    GroupNorm2dConfig norm2;
    Conv2dConfig conv2;
    Conv2dConfig shortcut;

    uint8_t tag_act = 4;
    uint8_t tag_in = 0;              // 0 = reuse tag_act
    uint8_t tag_out = 0;             // 0 = reuse tag_act
    uint8_t tag_temb = 10;
    uint64_t offset_in = 0;          // [N, IC, H, W] BF16
    uint64_t offset_h1 = 0;          // [N, IC, H, W] BF16 (GN1+SiLU out)
    uint64_t offset_h2 = 0;          // [N, OC, H, W] BF16 (Conv1 [+temb] out)
    uint64_t offset_h3 = 0;          // [N, OC, H, W] BF16 (GN2+SiLU out)
    uint64_t offset_skip = 0;        // [N, OC, H, W] BF16 (Shortcut out, when has_shortcut)
    uint64_t offset_temb = 0;        // [N, OC] F32 (when has_temb)
    uint64_t offset_out = 0;         // [N, OC, H, W] BF16

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 11. 4-Core Lightweight Elementwise Binary (Add / Mul, same-shape or row-bcast)
// ----------------------------------------------------------------------------
enum class DiffusionBinOp : uint8_t {
    Add = 0,
    Mul = 1,
    Sub = 2,
};

struct ElemwiseBin2dConfig {
    uint32_t M = 1;
    uint32_t N = 64;
    DiffusionBinOp op = DiffusionBinOp::Add;
    bool b_broadcast_row = false;    // True: B is [1, N]; False: B is [M, N] (unless col/scalar bcast)
    bool b_broadcast_col = false;    // True: B is [M, 1] (one scalar per row m)
    bool b_broadcast_scalar = false; // True: B is [1, 1] (single scalar for whole tensor)
    bool b_is_fp32 = false;          // True: B is F32 (e.g. aux weight/bias); False: BF16
    bool b_apply_sigmoid = false;    // True: compute b_post_scale * sigmoid(B) in FP32 before op
    float b_post_scale = 1.0f;

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_out = 4;

    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 12. 4-Core Elementwise Affine Scale: out = bf16(fp32(in) * scale + bias)
// ----------------------------------------------------------------------------
struct Scale2dConfig {
    uint32_t rows = 1;
    uint32_t cols = 64;
    float scale = 1.0f;
    float bias = 0.0f;
    bool apply_sigmoid = false;      // True: out = bf16(sigmoid(fp32(in)) * scale + bias)

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 13. 4-Core GDMA Transpose [B, H, S, D] <-> [B, S, H, D] (BF16, zero LMEM)
// ----------------------------------------------------------------------------
struct TransposeHsdConfig {
    uint32_t B = 1;
    uint32_t H = 8;
    uint32_t S = 64;
    uint32_t D = 64;
    bool hsd_to_shd = true; // True: [B,H,S,D]->[B,S,H,D]; False: [B,S,H,D]->[B,H,S,D]

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 14. 4-Core GDMA NCHW Channel Concat: [N, C1, H, W] + [N, C2, H, W] -> [N, C1+C2, H, W]
// ----------------------------------------------------------------------------
struct ConcatDim2Config {
    uint32_t N = 1;
    uint32_t C1 = 64;
    uint32_t C2 = 64;
    uint32_t H = 32;
    uint32_t W = 32;

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_out = 4;
    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 15. 4-Core GDMA Inner-Dim Concat: [rows, W1] + [rows, W2] -> [rows, W1+W2] (BF16)
// ----------------------------------------------------------------------------
struct ConcatDim0Config {
    uint32_t rows = 1;
    uint32_t W1 = 64;
    uint32_t W2 = 64;
    uint32_t src_stride_a = 0; // 0 -> contiguous (W1)
    uint32_t src_stride_b = 0; // 0 -> contiguous (W2)

    uint8_t tag_a = 4;
    uint8_t tag_b = 4;
    uint8_t tag_out = 4;
    uint64_t offset_a = 0;
    uint64_t offset_b = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct StridedCopy2dConfig {
    uint32_t rows = 1;
    uint32_t cols = 64;
    uint32_t src_row_stride = 64; // >= cols (in BF16 elements)

    uint8_t tag_in = 4;
    uint8_t tag_out = 4;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 16. 4-Core GDMA 4D Strided Copy (BF16 or FP32) & 4D Strided Cast (FP32 <-> BF16)
// ----------------------------------------------------------------------------
struct StridedCopy4dConfig {
    uint32_t N = 1;
    uint32_t C = 1;
    uint32_t H = 1;
    uint32_t W = 1;               // inner contiguous dim 0 (<= 65535)
    uint32_t src_nstride = 0;     // element strides (wstride == 1)
    uint32_t src_cstride = 0;
    uint32_t src_hstride = 0;
    uint32_t dst_nstride = 0;
    uint32_t dst_cstride = 0;
    uint32_t dst_hstride = 0;
    DmaFormat fmt = DmaFormat::Bf16;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint64_t offset_in = 0;       // byte offset
    uint64_t offset_out = 0;      // byte offset

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct CastStrided4dConfig {
    uint32_t N = 1;
    uint32_t C = 1;
    uint32_t H = 1;
    uint32_t W = 1;               // inner contiguous dim 0
    uint32_t src_nstride = 0;     // element strides (wstride == 1)
    uint32_t src_cstride = 0;
    uint32_t src_hstride = 0;
    uint32_t dst_nstride = 0;
    uint32_t dst_cstride = 0;
    uint32_t dst_hstride = 0;
    bool src_is_f32 = true;       // true: FP32 -> BF16; false: BF16 -> FP32

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint64_t offset_in = 0;       // byte offset
    uint64_t offset_out = 0;      // byte offset

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ============================================================================
// Planning & Helper Functions (Host / Pure C++17)
// ============================================================================

uint32_t calc_conv2d_out_dim(uint32_t in_size, uint32_t kernel,
                             uint32_t stride, uint32_t pad_before,
                             uint32_t pad_after, uint32_t dilation = 1);

JointAttentionScratchPlan plan_joint_attention_scratch(uint32_t S_q, uint32_t S_kv,
                                                       uint32_t n_kv_heads, uint32_t head_dim,
                                                       bool has_attn_mask = false);

Conv2dScratchPlan plan_conv2d_scratch(const Conv2dConfig& cfg);

// Convert GGML Conv2D kernel [KW, KH, IC, OC] (F32/F16/BF16) -> tap-major [OC_pad, K_pad] BF16
// where K_pad = align_up(KH * KW * IC, k_align), column idx = (ky * KW + kx) * IC + ic.
// ----------------------------------------------------------------------------
// 13. 1/2/4-Core Generic 1D Convolution (NCL [N, IC, L_in] -> [N, OC, L_out] BF16)
//     Arbitrary IC >= 1, OC >= 1, K >= 1, stride, pad_left/right, dilation,
//     arbitrary L_in/L_out (tiled <= 4096 so L > 65535 is safe!), optional F32 bias,
//     optional output clamp [clamp_min, clamp_max].
// ----------------------------------------------------------------------------
struct AudioConv1dConfig {
    uint32_t N = 1;
    uint32_t IC = 64;
    uint32_t L_in = 128;
    uint32_t OC = 64;
    uint32_t K = 7;
    uint32_t stride = 1;
    uint32_t pad_left = 3;
    uint32_t pad_right = 3;
    uint32_t dil = 1;
    bool has_bias = false;
    bool clamp_output = false;
    float clamp_min = -1.0f;
    float clamp_max = 1.0f;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint8_t tag_scratch = 17;
    uint8_t tag_weight = 19;
    uint8_t tag_bias = 18;

    uint64_t offset_in = 0;          // [N, IC, L_in] BF16
    uint64_t offset_out = 0;         // [N, OC, L_out] BF16
    uint64_t offset_nlc_in = 0;      // [N, L_in, IC_nhwc] BF16 scratch
    uint64_t offset_im2col = 0;      // [tile_ol, k_pad] BF16 scratch
    uint64_t offset_nlc_out = 0;     // [N, L_out, oc_pad] BF16 scratch
    uint64_t offset_weight = 0;      // [oc_pad, k_pad] BF16 repacked
    uint64_t offset_bias = 0;        // [oc_pad] F32

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct AudioConv1dScratchPlan {
    uint32_t L_out = 0;
    uint32_t k_raw = 0;
    uint32_t k_pad = 0;
    uint32_t oc_pad = 0;
    uint32_t tile_ol = 0;
    bool skip_im2col = false;
    uint64_t nlc_in_bytes = 0;
    uint64_t im2col_bytes = 0;
    uint64_t nlc_out_bytes = 0;
    uint64_t total_scratch_bytes = 0;
};

// ----------------------------------------------------------------------------
// 14. 1/2/4-Core Generic 1D Transposed Convolution via Polyphase Decomposition
//     Input:  [N, IC, L_in] BF16 -> Output: [N, OC, L_out] BF16
//     where L_raw = (L_in - 1) * stride + K, L_out = L_raw - crop_left - crop_right.
//     Repacks weight [K, OC, IC] -> [align_up(OC * stride, 16), align_up(M_sub * IC, 16)] BF16
//     (M_sub = ceil(K / stride)), executes ONE 4-core BF16 GEMM + 4-core polyphase rearrange+crop!
// ----------------------------------------------------------------------------
struct ConvTranspose1dConfig {
    uint32_t N = 1;
    uint32_t IC = 64;
    uint32_t L_in = 128;
    uint32_t OC = 32;
    uint32_t K = 4;
    uint32_t stride = 2;
    uint32_t crop_left = 1;
    uint32_t crop_right = 1;
    bool has_bias = false;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint8_t tag_scratch = 17;
    uint8_t tag_weight = 19;
    uint8_t tag_bias = 18;

    uint64_t offset_in = 0;          // [N, IC, L_in] BF16
    uint64_t offset_out = 0;         // [N, OC, L_out] BF16
    uint64_t offset_nlc_in = 0;      // [N, L_in, IC] BF16 scratch
    uint64_t offset_poly_in = 0;     // [tile_q, k_pad] BF16 scratch
    uint64_t offset_poly_out = 0;    // [tile_q, oc_total_pad] BF16 scratch
    uint64_t offset_weight = 0;      // [oc_total_pad, k_pad] BF16 repacked
    uint64_t offset_bias = 0;        // [oc_total_pad] F32 (bias[oc] repeated stride times)

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct ConvTranspose1dScratchPlan {
    uint32_t L_raw = 0;
    uint32_t L_out = 0;
    uint32_t M_sub = 0;
    uint32_t Q = 0;
    uint32_t k_pad = 0;
    uint32_t oc_total_pad = 0;
    uint32_t tile_q = 0;
    uint64_t nlc_in_bytes = 0;
    uint64_t poly_in_bytes = 0;
    uint64_t poly_out_bytes = 0;
    uint64_t total_scratch_bytes = 0;
};

// ----------------------------------------------------------------------------
// 15. 1/2/4-Core 1D Snake / SnakeBeta Activation (NCL [N, C, L] BF16):
//       out[n, c, l] = x[n, c, l] + sin(x[n, c, l] * alpha_eff[c])^2 * inv_beta_eff[c]
//     where alpha_eff/inv_beta_eff are precomputed FP32 per-channel vectors
//     (e.g., alpha_eff = exp(alpha), inv_beta_eff = 1/(exp(beta)+eps) for SnakeBeta1D,
//      or alpha_eff = alpha, inv_beta_eff = 1/(alpha+eps) for AudioSnake1D).
// ----------------------------------------------------------------------------
struct Snake1dConfig {
    uint32_t N = 1;
    uint32_t C = 64;
    uint32_t L = 256;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint8_t tag_aux = 18;

    uint64_t offset_in = 0;          // [N, C, L] BF16
    uint64_t offset_out = 0;         // [N, C, L] BF16
    uint64_t offset_alpha = 0;       // [C] F32 (effective alpha)
    uint64_t offset_inv_beta = 0;    // [C] F32 (effective 1/(beta+eps))

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

// ----------------------------------------------------------------------------
// 16. 1/2/4-Core Fused Anti-Aliased Activation1D (NCL [N, C, L] BF16):
//     Fuses replicate_pad(5,5) -> 2x polyphase up_filter[12] -> slice(15,-15)
//     -> FP32 SnakeBeta1D -> replicate_pad(5,6) -> stride-2 down_filter[12]
//     entirely in LMEM in a SINGLE launch with zero intermediate 2x DDR buffer!
//     aux slab contains:
//       offset_alpha:    [C] F32 (exp(alpha))
//       offset_inv_beta: [C] F32 (1/(exp(beta)+eps))
//       offset_filters:  [24] F32 = { 2*up[1], 2*up[3], 2*up[5], 2*up[7], 2*up[9], 2*up[11],
//                                     2*up[0], 2*up[2], 2*up[4], 2*up[6], 2*up[8], 2*up[10],
//                                     dn[0], dn[2], dn[4], dn[6], dn[8], dn[10],
//                                     dn[1], dn[3], dn[5], dn[7], dn[9], dn[11] }
// ----------------------------------------------------------------------------
struct Activation1dConfig {
    uint32_t N = 1;
    uint32_t C = 64;
    uint32_t L = 256;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint8_t tag_aux = 18;

    uint64_t offset_in = 0;          // [N, C, L] BF16
    uint64_t offset_out = 0;         // [N, C, L] BF16
    uint64_t offset_alpha = 0;       // [C] F32
    uint64_t offset_inv_beta = 0;    // [C] F32
    uint64_t offset_filters = 0;     // [24] F32 packed polyphase filter taps

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

AudioConv1dScratchPlan plan_audio_conv1d_scratch(const AudioConv1dConfig& cfg);
ConvTranspose1dScratchPlan plan_conv_transpose_1d_scratch(const ConvTranspose1dConfig& cfg);

void repack_conv_transpose_1d_weight_f32_to_bf16(const float* src_ggml, // [K, OC, IC]
                                                 uint32_t K, uint32_t OC, uint32_t IC,
                                                 uint32_t stride, uint32_t k_pad,
                                                 uint32_t oc_total_pad,
                                                 std::vector<uint16_t>& out_bf16);

void pack_activation_1d_filters_f32(const float* up_filter_12, const float* down_filter_12,
                                    std::vector<float>& out_24);

void repack_conv2d_weight_f32_to_bf16(const float* src_ggml,
                                      uint32_t KW, uint32_t KH, uint32_t IC, uint32_t OC,
                                      uint32_t k_pad, uint32_t oc_pad,
                                      std::vector<uint16_t>& out_bf16);

void repack_conv2d_weight_bf16_to_bf16(const uint16_t* src_ggml,
                                       uint32_t KW, uint32_t KH, uint32_t IC, uint32_t OC,
                                       uint32_t k_pad, uint32_t oc_pad,
                                       std::vector<uint16_t>& out_bf16);

// Build separable 2D bilinear interpolation matrices B_h [OH, IH] and B_w [OW, IW] in BF16
// matching GGML_SCALE_MODE_BILINEAR (align_corners or half-pixel centers).
void fill_upsample_2d_bilinear_weights(uint32_t IH, uint32_t IW,
                                       uint32_t OH, uint32_t OW,
                                       bool align_corners,
                                       std::vector<uint16_t>& out_bh_bf16,
                                       std::vector<uint16_t>& out_bw_bf16);

// Extract [S, rot_dim/2] cos & sin FP32 tables from stable-diffusion.cpp's
// PE matrix [2, 2, rot_dim/2, S] (where each 2x2 block is [[cos, -sin], [sin, cos]]).
void extract_sd_pe_cos_sin(const float* pe_f32, uint32_t S, uint32_t rot_dim_half,
                           std::vector<float>& out_cos, std::vector<float>& out_sin);

// Build general N-axis (2D/3D/4D) RoPE cos & sin [S, sum(axes_dims)/2] FP32 tables.
void build_multiaxis_rope_cos_sin(const std::vector<uint32_t>& axes_dims,
                                  const float* pos_ids, // [S, axes_dims.size()]
                                  uint32_t S,
                                  float theta,
                                  std::vector<float>& out_cos,
                                  std::vector<float>& out_sin);

// ============================================================================
// 1/2/4-Core NPU ISA Command Buffer Emitters (append without finalize)
// ============================================================================

uint32_t emit_adaln_zero_4core(MultiCoreCmdBuffer& cmd_buf, const AdaLnZeroConfig& cfg);
uint32_t emit_gated_residual_4core(MultiCoreCmdBuffer& cmd_buf, const GatedResidualConfig& cfg);
uint32_t emit_multiaxis_rope_4core(MultiCoreCmdBuffer& cmd_buf, const MultiAxisRopeConfig& cfg);
uint32_t emit_joint_attention_4core(MultiCoreCmdBuffer& cmd_buf, const JointAttentionConfig& cfg);
uint32_t emit_groupnorm_2d_4core(MultiCoreCmdBuffer& cmd_buf, const GroupNorm2dConfig& cfg);
uint32_t emit_layout_transform_2d_4core(MultiCoreCmdBuffer& cmd_buf, const LayoutTransform2dConfig& cfg);
uint32_t emit_im2col_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Im2Col2dConfig& cfg);
uint32_t emit_conv2d_4core(MultiCoreCmdBuffer& cmd_buf, const Conv2dConfig& cfg);
uint32_t emit_upsample_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Upsample2dConfig& cfg);
uint32_t emit_resnet_block_2d_4core(MultiCoreCmdBuffer& cmd_buf, const ResNetBlock2dConfig& cfg);
uint32_t emit_elemwise_bin_4core(MultiCoreCmdBuffer& cmd_buf, const ElemwiseBin2dConfig& cfg);
uint32_t emit_scale_4core(MultiCoreCmdBuffer& cmd_buf, const Scale2dConfig& cfg);
uint32_t emit_transpose_hsd_4core(MultiCoreCmdBuffer& cmd_buf, const TransposeHsdConfig& cfg);
uint32_t emit_concat_dim2_4core(MultiCoreCmdBuffer& cmd_buf, const ConcatDim2Config& cfg);
uint32_t emit_concat_dim0_4core(MultiCoreCmdBuffer& cmd_buf, const ConcatDim0Config& cfg);
uint32_t emit_strided_copy_2d_4core(MultiCoreCmdBuffer& cmd_buf, const StridedCopy2dConfig& cfg);
uint32_t emit_strided_copy_4d_4core(MultiCoreCmdBuffer& cmd_buf, const StridedCopy4dConfig& cfg);
uint32_t emit_cast_strided_4d_4core(MultiCoreCmdBuffer& cmd_buf, const CastStrided4dConfig& cfg);

struct PadReflect1dConfig {
    uint32_t rows = 1;
    uint32_t L_in = 1;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct AvgPool1dConfig {
    uint32_t C = 1;
    uint32_t L_in = 1;
    uint32_t kernel = 1;
    uint32_t stride = 1;

    uint8_t tag_in = 4;
    uint8_t tag_out = 8;
    uint64_t offset_in = 0;
    uint64_t offset_out = 0;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

struct DdrZeroRectConfig {
    uint32_t rows = 1;
    uint32_t cols = 1;
    uint32_t dst_row_stride = 0; // 0 -> cols
    DmaFormat fmt = DmaFormat::Bf16;
    uint8_t tag_out = 4;
    uint64_t offset_out = 0;
    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x18;
};

uint32_t emit_ddr_zero_rect_4core(MultiCoreCmdBuffer& cmd_buf, const DdrZeroRectConfig& cfg);
uint32_t emit_pad_reflect_1d_4core(MultiCoreCmdBuffer& cmd_buf, const PadReflect1dConfig& cfg);
uint32_t emit_avg_pool_1d_4core(MultiCoreCmdBuffer& cmd_buf, const AvgPool1dConfig& cfg);
struct RelPosBdPrepConfig {
    uint32_t S_q = 0;
    uint32_t S_kv = 0;
    uint32_t Tp = 0;       // S_kv (no shift) or 2*S_kv - 1 (rel_shift)
    uint32_t S_pad = 0;    // align_up(S_kv, b_kv)
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    float attn_scale = 1.0f;
    bool apply_rel_shift = false;
    bool has_pos_bias = true;
    bool has_key_mask = false;
    bool mask_is_2d = false;

    uint8_t tag_q = 4;
    uint8_t tag_p = 7;
    uint8_t tag_aux = 18;         // pos_u [H, D] F32 + pos_v [H, D] F32
    uint8_t tag_mask = 16;        // [S_pad] or [S_q, S_pad] F32 additive mask (0 / -1e9)
    uint8_t tag_scratch = 12;     // Q_u [S_q, H*D] BF16 + bd [H, S_q, S_pad] F32 + optional raw [num_cores, 64, Tp] F32

    uint64_t offset_q = 0;
    uint64_t offset_p = 0;
    uint64_t offset_pos_u = 0;
    uint64_t offset_pos_v = 0;
    uint64_t offset_mask = 0;
    uint64_t offset_out_qu = 0;
    uint64_t offset_out_bd = 0;
    uint64_t offset_raw_scratch = 0;
    uint64_t offset_zero_tmask = 0; // Optional [64] F32 zeroed in scratch for JointAttention tail_mask
    bool init_zero_tmask = false;

    bool emit_end_barrier = true;
    uint16_t barrier_msg_id = 0x19;
};

uint32_t emit_relpos_bd_prep_4core(MultiCoreCmdBuffer& cmd_buf, const RelPosBdPrepConfig& cfg);
uint32_t emit_audio_conv1d_4core(MultiCoreCmdBuffer& cmd_buf, const AudioConv1dConfig& cfg);
uint32_t emit_conv_transpose_1d_4core(MultiCoreCmdBuffer& cmd_buf, const ConvTranspose1dConfig& cfg);
uint32_t emit_snake_1d_4core(MultiCoreCmdBuffer& cmd_buf, const Snake1dConfig& cfg);
uint32_t emit_activation_1d_4core(MultiCoreCmdBuffer& cmd_buf, const Activation1dConfig& cfg);

// ============================================================================
// Pure FP32 CPU Reference Functions (for Host unit tests & G3 verification)
// ============================================================================

std::vector<float> cpu_ref_adaln_zero(const std::vector<float>& x,
                                      const float* weight, const float* bias,
                                      const float* scale, const float* shift,
                                      uint32_t M, uint32_t H,
                                      DiffusionNormKind norm_kind,
                                      float eps, bool per_token_mod);

std::vector<float> cpu_ref_gated_residual(const std::vector<float>& residual,
                                          const std::vector<float>& x,
                                          const float* gate,
                                          uint32_t M, uint32_t H,
                                          bool apply_tanh, bool per_token_gate);

std::vector<float> cpu_ref_multiaxis_rope(const std::vector<float>& x,
                                          const std::vector<float>& cos_tbl,
                                          const std::vector<float>& sin_tbl,
                                          uint32_t S, uint32_t n_heads,
                                          uint32_t head_dim, uint32_t rot_dim,
                                          bool interleaved);

std::vector<float> cpu_ref_joint_attention(const std::vector<float>& q,
                                           const std::vector<float>& k,
                                           const std::vector<float>& v,
                                           uint32_t S_q, uint32_t S_kv,
                                           uint32_t n_heads, uint32_t n_kv_heads,
                                           uint32_t head_dim, float scale,
                                           const float* q_norm_w = nullptr,
                                           const float* k_norm_w = nullptr,
                                           float qk_eps = 1e-6f,
                                           const float* q_cos = nullptr,
                                           const float* q_sin = nullptr,
                                           const float* k_cos = nullptr,
                                           const float* k_sin = nullptr,
                                           uint32_t rot_dim = 0,
                                           bool rope_interleaved = true,
                                           const float* attn_mask = nullptr,
                                           bool unweighted_qk_norm = false);

std::vector<float> cpu_ref_groupnorm_2d(const std::vector<float>& x_nchw,
                                        const float* weight, const float* bias,
                                        uint32_t N, uint32_t C, uint32_t H, uint32_t W,
                                        uint32_t num_groups, float eps,
                                        DiffusionActKind post_act = DiffusionActKind::None);

std::vector<float> cpu_ref_conv2d_nchw(const std::vector<float>& x_nchw,
                                       const std::vector<float>& w_ggml, // [KW, KH, IC, OC]
                                       const float* bias,
                                       uint32_t N, uint32_t IC, uint32_t IH, uint32_t IW,
                                       uint32_t OC, uint32_t KH, uint32_t KW,
                                       uint32_t stride_h, uint32_t stride_w,
                                       uint32_t pad_top, uint32_t pad_bottom,
                                       uint32_t pad_left, uint32_t pad_right,
                                       uint32_t dil_h = 1, uint32_t dil_w = 1,
                                       const float* residual_nchw = nullptr,
                                       DiffusionActKind post_act = DiffusionActKind::None);

std::vector<float> cpu_ref_upsample_2d_nchw(const std::vector<float>& x_nchw,
                                            uint32_t N, uint32_t C,
                                            uint32_t IH, uint32_t IW,
                                            uint32_t OH, uint32_t OW,
                                            UpsampleMode2d mode,
                                            bool align_corners = false);

std::vector<float> cpu_ref_conv1d_ncl(const std::vector<float>& x_ncl,
                                      const std::vector<float>& w_ggml, // [K, IC, OC]
                                      const float* bias,
                                      uint32_t N, uint32_t IC, uint32_t L_in,
                                      uint32_t OC, uint32_t K,
                                      uint32_t stride, uint32_t pad_left, uint32_t pad_right,
                                      uint32_t dil = 1,
                                      bool clamp_output = false,
                                      float clamp_min = -1.0f, float clamp_max = 1.0f);

std::vector<float> cpu_ref_conv_transpose_1d_ncl(const std::vector<float>& x_ncl,
                                                 const std::vector<float>& w_ggml, // [K, OC, IC]
                                                 const float* bias,
                                                 uint32_t N, uint32_t IC, uint32_t L_in,
                                                 uint32_t OC, uint32_t K,
                                                 uint32_t stride,
                                                 uint32_t crop_left, uint32_t crop_right);

std::vector<float> cpu_ref_snake_1d_ncl(const std::vector<float>& x_ncl,
                                        const float* alpha_eff, const float* inv_beta_eff,
                                        uint32_t N, uint32_t C, uint32_t L);

std::vector<float> cpu_ref_activation_1d_ncl(const std::vector<float>& x_ncl,
                                             const float* alpha_eff, const float* inv_beta_eff,
                                             const float* up_filter_12, const float* down_filter_12,
                                             uint32_t N, uint32_t C, uint32_t L);

} // namespace cv84x6
