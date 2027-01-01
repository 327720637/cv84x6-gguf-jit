#pragma once

#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace cv84x6::backend::sd_exec {

// ============================================================================
// Pure Topological Diffusion / 2D Vision Segment Descriptions
// ============================================================================

struct SdGraphSegment {
    enum class Kind {
        FusedConv2D,
        Conv1DGemm,
        FusedGroupNorm2D,
        FusedResNet2D,
        Upsample2D,
        AdaLNZero,
        GatedResidual,
        JointAttention,
        Linear2D,
        // P1 lightweight NPU primitives (zero CPU fallback inside diffusion blocks)
        MultiAxisRope,
        Norm2D,
        Glu2D,
        LayoutTransform2D,
        Elementwise2D,
        Concat2D,
        // P1 block-level fused composites (slash per-step launches & DDR traffic)
        FusedDualLinearGlu,       // Dual DQ2 (gate + up) + in-LMEM SwiGLU/GeGLU
        FusedAdaLnDualLinearGlu,  // AdaLNZero + Dual DQ2 (gate + up) + in-LMEM SwiGLU
        FusedLinearGlu,           // Linear2D (+bias) + Split-GLU (e.g. GEGLU)
        FusedLinearResidual,      // Linear2D (+bias) + Residual ADD
        FusedAdaLnLinear,         // AdaLNZero + Linear2D (e.g. QKV)
        FusedLinearNormGatedRes,  // Linear2D + RMSNorm + GatedResidual (tanh)
        // P2 block-level & multi-branch batched fusions (slash launches & 2x-3x weight traffic)
        FusedNormLinear,          // Norm2D + Linear2D (+bias)
        FusedNormLinearGlu,       // Norm2D + Linear2D (+bias) + Split-GLU
        FusedLinearGatedRes,      // Linear2D (+bias) + GatedResidual
        FusedAdaLnLinearGlu,      // AdaLNZero + Linear2D (+bias) + Split-GLU
        BatchedLinear2D,          // k>=2 independent same-weight Linear/AdaLN-Linear/Linear-GLU/Linear-GatedRes [+Concat]
        BatchedMlpBlock,          // k>=2 independent [GatedRes->]AdaLN->Linear(W1)+GLU->Linear(W2)->GatedRes [+Concat]
        FusedViTBlock,            // Full ViT block: Norm1+QKV -> JointAttn -> Out+Gres1 -> Norm2+FC1+GLU -> FC2+Gres2 (1 launch!)
        FusedCfgDitBlock,         // Full AdaLN-Zero DiT block (B>=1 CFG): AdaLN+QKV+QKNorm+Attn+Gres -> [Conv1D+LN+Mish+Conv1D+Gres] -> AdaLN+MLP+Gres (1 launch!)
        FusedPostLnEncoderBlock,  // Full Post-LN Encoder block: Q/K/V -> JointAttn(mask) -> OutProj+Res -> LN1 -> FC1+Act -> FC2+Res -> LN2 (1 launch!)
        FusedAdaLnMlpStack,       // Stack of 1..K AdaLN-MLP ResBlocks sharing cond: (cond->W_ada->AdaLN->FC1+Act->FC2->GatedRes) x K (1 launch!)
        FusedNormMlpRes,          // Norm2D -> Linear(W1,+b1) -> UnaryAct -> Linear(W2,+b2) -> ResidualAdd (1 launch!)
        RelPosSelfAttn,           // Multi-head Transformer-XL relative-position self-attention (1 launch!)
        // P2 1D Audio VAE NPU primitives (zero CPU IM2COL/MUL_MAT/SIN/CONV_TRANSPOSE_1D)
        AudioConv1D,              // 4-core NPU 1D Conv (claims IM2COL, arbitrary IC/OC/K/s/p/d, optional bias & clamp)
        ConvTranspose1D,          // 4-core NPU polyphase ConvTranspose1D (+ optional slice crop & bias)
        Snake1D,                  // 4-core NPU Snake1D / SnakeBeta1D
        Activation1D,             // 4-core LMEM-fused anti-aliased Activation1D (up2x + SnakeBeta1D + down2x)
        // P2 3D Video VAE NPU primitive (zero CPU IM2COL_3D/MUL_MAT)
        FusedConv3D,              // 4-core NPU 3D Causal/Standard Conv (temporal slice Conv2D + in-LMEM accumulation)
        // P2 4D strided GDMA CONT / direct ION CPY primitive
        DirectCopy4D,             // 4-core NPU 4D strided CONT or direct ION F32/BF16 CPY
    };

    struct Strided4dViewSpec {
        const ggml_tensor* base = nullptr;
        uint32_t ne[4] = {1, 1, 1, 1};
        uint32_t stride[4] = {1, 1, 1, 1}; // element strides (stride[0] == 1)
        uint64_t elem_off = 0;             // element offset from base
        bool valid = false;
    };

    struct BatchBranchSpec {
        const ggml_tensor* input = nullptr;
        const ggml_tensor* output = nullptr;
        bool has_pre_gres = false;
        const ggml_tensor* pre_gres_residual = nullptr;
        const ggml_tensor* pre_gres_gate = nullptr;
        bool pre_gres_tanh = false;
        uint32_t pre_gres_gate_row_stride = 0;
        uint64_t pre_gres_gate_elem_off = 0;
        bool has_adaln = false;
        bool adaln_rms = false;
        float adaln_eps = 1e-6f;
        const ggml_tensor* adaln_norm_w = nullptr;
        const ggml_tensor* adaln_norm_b = nullptr;
        const ggml_tensor* adaln_scale = nullptr;
        const ggml_tensor* adaln_shift = nullptr;
        uint32_t adaln_mod_row_stride = 0;
        uint64_t adaln_scale_elem_off = 0;
        uint64_t adaln_shift_elem_off = 0;
        bool has_post_gres = false;
        const ggml_tensor* post_gres_residual = nullptr;
        const ggml_tensor* post_gres_gate = nullptr;
        bool post_gres_tanh = false;
        uint32_t post_gres_gate_row_stride = 0;
        uint64_t post_gres_gate_elem_off = 0;
    };

    Kind kind = Kind::Linear2D;
    int last_node_idx = -1;
    std::vector<int> owned_nodes;

    const ggml_tensor* input = nullptr;
    const ggml_tensor* output = nullptr;
    const ggml_tensor* weight = nullptr;
    const ggml_tensor* bias = nullptr;
    DiffusionActKind act = DiffusionActKind::None;

    uint32_t sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
    uint32_t pt = 0, pb = 0, pl = 0, pr = 0;
    uint32_t sd = 1, pd_l = 0, pd_r = 0, dd = 1;
    uint32_t conv_ic = 0, conv_n = 0;

    uint32_t num_groups = 32;
    float eps = 1e-6f;
    const ggml_tensor* gn_gamma = nullptr;
    const ggml_tensor* gn_beta = nullptr;

    UpsampleMode2d up_mode = UpsampleMode2d::Nearest;
    bool up_align_corners = false;
    uint32_t up_1d_rate = 0; // >1 when matching 1D nearest REPEAT([1, L, C, N] -> [rate, L, C, N])

    bool adaln_rms = false;
    const ggml_tensor* adaln_norm_w = nullptr;
    const ggml_tensor* adaln_norm_b = nullptr;
    const ggml_tensor* adaln_scale = nullptr;
    const ggml_tensor* adaln_shift = nullptr;
    const ggml_tensor* adaln_scale1 = nullptr;    // Dual-branch masked AdaLN branch-1 scale [H]
    const ggml_tensor* adaln_shift1 = nullptr;    // Dual-branch masked AdaLN branch-1 shift [H]
    const ggml_tensor* adaln_mask = nullptr;      // Per-token F32 blend mask [M] (0 -> branch-0, 1 -> branch-1)
    const ggml_tensor* adaln_mask_rep = nullptr;  // Absorbed REPEAT_4D(RESHAPE(mask)) node (never read on NPU)
    uint32_t adaln_mod_frames = 1; // >1 when scale/shift are [H, 1, T, 1] per-frame broadcast
    uint32_t adaln_mod_row_stride = 0; // >0 when scale/shift are strided per-token views of a base tensor
    uint64_t adaln_scale_elem_off = 0;
    uint64_t adaln_shift_elem_off = 0;

    const ggml_tensor* gres_residual = nullptr;
    const ggml_tensor* gres_gate = nullptr;
    const ggml_tensor* gres_gate1 = nullptr;      // Dual-branch masked GatedResidual branch-1 gate [H]
    const ggml_tensor* gres_mask = nullptr;       // Per-token F32 blend mask [M]
    const ggml_tensor* gres_mask_rep = nullptr;   // Absorbed REPEAT_4D(RESHAPE(mask)) node (never read on NPU)
    bool gres_tanh = false;
    uint32_t gres_mod_frames = 1;  // >1 when gate is [H, 1, T, 1] per-frame broadcast
    uint32_t gres_gate_row_stride = 0; // >0 when gate is a strided per-token view of a base tensor
    uint64_t gres_gate_elem_off = 0;

    // JointAttention (supports raw head-major, direct token-major, or fused QKV+QKNorm+3DRoPE)
    const ggml_tensor* attn_q = nullptr;
    const ggml_tensor* attn_k = nullptr;
    const ggml_tensor* attn_v = nullptr;
    const ggml_tensor* attn_mask = nullptr;
    bool attn_mask_per_batch = false;                   // True when attn_mask is [S_kv, S_q, B, 1] per-batch mask
    const ggml_tensor* attn_rel_bias_table = nullptr;   // Optional T5 [n_heads, n_buckets] relative bias table
    const ggml_tensor* attn_rel_bias_buckets = nullptr; // Optional T5 [S_kv, S_q] I32 bucket indices
    const ggml_tensor* attn_p_rel = nullptr;            // Optional [H, 2*S-1, 1] F32 projected relative position embeddings
    const ggml_tensor* attn_pos_u = nullptr;            // Optional [D, H_q] F32 content bias
    const ggml_tensor* attn_pos_v = nullptr;            // Optional [D, H_q] F32 position bias
    bool attn_relpos_shift = true;                      // RelPosSelfAttn: true when Tp == 2*S_kv-1 (rel_shift), false when Tp == S_kv
    float attn_scale = 0.0f;
    bool attn_direct_token_major = false; // Q/K/V already [B, S, H, D] token-major
    bool attn_v_is_token_major = false;   // Raw head-major Q/K, but V already [B, S_kv, H_kv, D] token-major
    const ggml_tensor* attn_kv_k_cache = nullptr; // Persistent F16 token-major K cache [max_T * H]
    const ggml_tensor* attn_kv_v_cache = nullptr; // Persistent F16 channel-major V cache [max_T, H]
    uint32_t attn_kv_write_pos = 0;       // Token offset t_write for Kcur/Vcur append
    uint32_t attn_kv_max_tokens = 0;      // Cache capacity max_T
    uint32_t attn_batch = 1;
    uint32_t attn_n_heads = 0;
    uint32_t attn_n_kv_heads = 0;
    uint32_t attn_head_dim = 0;
    uint32_t attn_s_q = 0;
    uint32_t attn_s_kv = 0;
    uint32_t attn_q_row_stride = 0;       // Elements per token row (0 = n_heads * D)
    uint32_t attn_k_row_stride = 0;
    uint32_t attn_v_row_stride = 0;
    uint32_t attn_q_col_offset = 0;       // Element column offset inside attn_q row
    uint32_t attn_k_col_offset = 0;
    uint32_t attn_v_col_offset = 0;
    uint32_t attn_q_head_stride = 0;      // 0 = head_dim; >0 = stride between adjacent heads
    uint32_t attn_k_head_stride = 0;
    uint32_t attn_v_head_stride = 0;
    bool attn_has_qk_norm = false;
    bool attn_has_qk_norm_weight = true;
    float attn_qk_norm_eps = 1e-6f;
    const ggml_tensor* attn_q_norm_w = nullptr;
    const ggml_tensor* attn_k_norm_w = nullptr;
    bool attn_apply_rope = false;
    bool attn_rope_interleaved = true;
    uint32_t attn_rot_dim = 0;            // 0 = attn_head_dim
    const ggml_tensor* attn_pe = nullptr; // [2, 2, rot_dim/2, S_pe] F32 leaf or computed tensor
    uint32_t attn_pe_tok_offset = 0;      // Starting token index into attn_pe

    // MultiAxisRope (standalone 2D/3D PE RoPE, direct cos/sin interleaved RoPE, or native GGML_OP_ROPE)
    const ggml_tensor* rope_pe = nullptr;
    const ggml_tensor* rope_cos = nullptr;
    const ggml_tensor* rope_sin = nullptr;
    uint32_t rope_pe_tok_offset = 0;
    uint32_t rope_n_heads = 0;
    uint32_t rope_head_dim = 0;
    uint32_t rope_rot_dim = 0;            // 0 = rope_head_dim
    uint32_t rope_seq = 0;
    bool rope_interleaved = true;
    bool rope_head_major = false;         // True if input/output are [D, S, H, 1] head-major
    bool rope_is_ggml_op = false;         // True for native GGML_OP_ROPE (token-major in & out)
    const ggml_tensor* rope_node = nullptr;

    // Norm2D (standalone RMSNorm / LayerNorm)
    bool norm_rms = false;
    const ggml_tensor* norm_w = nullptr;
    const ggml_tensor* norm_b = nullptr;

    // Glu2D / FusedDualLinearGlu / FusedLinearGlu / BatchedLinear2D / BatchedMlpBlock
    const ggml_tensor* glu_up_input = nullptr; // Non-null for dual-input GLU
    const ggml_tensor* weight0 = nullptr;      // Optional pre-projection weight (W_out in BatchedMlpBlock)
    const ggml_tensor* bias0 = nullptr;        // Optional bias for weight0
    const ggml_tensor* weight2 = nullptr;      // Second weight (W_up in DualGlu, W_fc2 in BatchedMlpBlock)
    const ggml_tensor* bias2 = nullptr;        // Optional bias for weight2
    bool has_glu = false;                      // True when BatchedLinear2D includes Split-GLU
    GluAct glu_act = GluAct::Silu;
    bool glu_swapped = false;
    bool batch_concat_out = false;             // True when BatchedLinear2D/BatchedMlpBlock absorbs trailing Concat(dim=1)
    std::vector<BatchBranchSpec> batch_items;

    // LayoutTransform2D (NCHW <-> NHWC, 2D strided slice copy, PadReflect1D, or AvgPool1D)
    uint32_t lt_n = 1;
    uint32_t lt_c = 0;
    uint32_t lt_h = 0;
    uint32_t lt_w = 0;
    bool lt_nchw_to_nhwc = true;
    bool lt_strided_copy = false;
    bool lt_pad_reflect = false;
    bool lt_avg_pool_1d = false;
    bool lt_cpy_to_dst = false;
    uint64_t lt_src_elem_off = 0;

    // Elementwise2D (Add / Mul / Sub / Scale / Unary / Ext)
    enum class ElemKind : uint8_t {
        Add = 0,
        Mul = 1,
        Scale = 2,
        Unary = 3,
        Mish = 4,
        LeakyRelu = 5,
        Elu = 6,
        Sub = 7,
        Clamp = 8,
        Exp = 9,
        Abs = 10,
        Neg = 11,
        Relu = 12,
    };
    ElemKind elem_kind = ElemKind::Add;
    const ggml_tensor* elem_b = nullptr;
    uint32_t elem_m = 0;                  // Optional explicit M/N override (0 = infer from input)
    uint32_t elem_n = 0;
    bool elem_b_col_bcast = false;        // B is [M, 1] broadcast across N
    bool elem_b_scalar_bcast = false;     // B is [1] broadcast across [M, N]
    bool elem_b_sigmoid = false;          // Apply sigmoid(B) * elem_b_post_scale before Add/Mul
    float elem_b_post_scale = 1.0f;
    bool elem_scale_sigmoid = false;      // Apply sigmoid(in) before scale/bias (ElemKind::Scale)
    float elem_scale = 1.0f;
    float elem_bias = 0.0f;
    float elem_clamp_min = 0.0f;
    float elem_clamp_max = 0.0f;
    UnaryActKind elem_unary = UnaryActKind::Silu;
    uint32_t elem_a_stride = 0;           // >0 when input is a 2D strided VIEW of base
    uint64_t elem_a_elem_off = 0;
    uint32_t elem_b_stride = 0;           // >0 when elem_b is a 2D strided VIEW of base
    uint64_t elem_b_elem_off = 0;

    // Concat2D (dim=0 inner, dim=1 row/token, or dim=2 channel)
    const ggml_tensor* concat_b = nullptr;
    int32_t concat_dim = 2;
    uint32_t concat_rows = 0;             // Explicit dim=0 shape when strided VIEW operands are used
    uint32_t concat_w1 = 0;
    uint32_t concat_w2 = 0;
    uint32_t concat_a_stride = 0;
    uint64_t concat_a_elem_off = 0;
    uint32_t concat_b_stride = 0;
    uint64_t concat_b_elem_off = 0;
    Strided4dViewSpec concat_a_4d;
    Strided4dViewSpec concat_b_4d;

    // DirectCopy4D (4D strided CONT or direct ION CPY)
    Strided4dViewSpec copy_src_4d;
    Strided4dViewSpec copy_dst_4d;
    bool copy_is_cpy = false;

    // FusedLinearResidual
    const ggml_tensor* lin_residual = nullptr;

    // FusedResNet2D
    const ggml_tensor* rn_gn1_w = nullptr;
    const ggml_tensor* rn_gn1_b = nullptr;
    uint32_t rn_gn1_groups = 32;
    float rn_gn1_eps = 1e-6f;
    const ggml_tensor* rn_c1_w = nullptr;
    const ggml_tensor* rn_c1_b = nullptr;
    const ggml_tensor* rn_temb = nullptr;
    const ggml_tensor* rn_gn2_w = nullptr;
    const ggml_tensor* rn_gn2_b = nullptr;
    uint32_t rn_gn2_groups = 32;
    float rn_gn2_eps = 1e-6f;
    const ggml_tensor* rn_c2_w = nullptr;
    const ggml_tensor* rn_c2_b = nullptr;
    const ggml_tensor* rn_sc_w = nullptr;
    const ggml_tensor* rn_sc_b = nullptr;

    // AudioConv1D / ConvTranspose1D / Snake1D / Activation1D
    bool conv1d_clamp = false;
    float conv1d_clamp_min = -1.0f;
    float conv1d_clamp_max = 1.0f;
    bool conv1d_has_pad_right = false;
    uint32_t conv1d_pad_right = 0;
    bool conv1d_input_nlc = false;
    bool conv1d_output_nlc = false;
    bool conv1d_pre_snake = false; // Fuse preceding Snake1D (+ optional strided view) into AudioConv1D launch
    const ggml_tensor* conv1d_residual = nullptr; // Fuse trailing residual ADD (+ optional strided view) into AudioConv1D launch
    Strided4dViewSpec conv1d_res_4d;
    bool conv1d_has_post_elem = false; // Fuse trailing ELU / LeakyRelu into AudioConv1D launch
    ElemKind conv1d_post_elem = ElemKind::Elu;
    float conv1d_post_elem_param = 0.0f;
    uint32_t ct1d_stride = 1;
    uint32_t ct1d_crop_left = 0;
    uint32_t ct1d_crop_right = 0;
    bool ct1d_weight_ic_koc = false;
    uint32_t ct1d_kernel = 0;
    uint32_t ct1d_oc = 0;
    const ggml_tensor* snake_alpha = nullptr;
    const ggml_tensor* snake_beta = nullptr;
    bool snake_exp_params = true;
    bool snake_inv_beta = false;
    float snake_eps = 1e-9f;
    const ggml_tensor* act1d_up_filter = nullptr;
    const ggml_tensor* act1d_down_filter = nullptr;
    bool act1d_up_filter_reversed = false;

    // FusedViTBlock (reuses weight/bias for W_qkv, weight0/bias0 for W_out,
    // weight2/bias2 for W_fc1, norm_rms/eps/norm_w/norm_b for Norm1, attn_* for JointAttention,
    // glu_act/glu_swapped for Split-GLU, plus below for Norm2, FC2, and gates)
    bool vit_norm2_rms = false;
    float vit_norm2_eps = 1e-6f;
    const ggml_tensor* vit_norm2_w = nullptr;
    const ggml_tensor* vit_norm2_b = nullptr;
    const ggml_tensor* vit_fc2_w = nullptr;
    const ggml_tensor* vit_fc2_b = nullptr;
    const ggml_tensor* vit_gate1 = nullptr;
    bool vit_gate1_tanh = false;
    const ggml_tensor* vit_gate2 = nullptr;
    bool vit_gate2_tanh = false;

    // FusedCfgDitBlock (pure-topological multi-batch AdaLN-Zero DiT block)
    struct CfgDitSpec {
        const ggml_tensor* cond_in = nullptr;
        const ggml_tensor* ada_w = nullptr;
        const ggml_tensor* ada_b = nullptr;
        const ggml_tensor* ada_precomputed = nullptr; // Static precomputed [N_ada, 1, B] F32 when !(flags & COMPUTE)
        bool norm1_rms = false, norm2_rms = false, norm3_rms = false;
        float norm1_eps = 1e-6f, norm2_eps = 1e-6f, norm3_eps = 1e-6f;
        const ggml_tensor* norm1_w = nullptr; const ggml_tensor* norm1_b = nullptr;
        const ggml_tensor* norm2_w = nullptr; const ggml_tensor* norm2_b = nullptr;
        const ggml_tensor* norm3_w = nullptr; const ggml_tensor* norm3_b = nullptr;
        uint32_t msa_shift_idx = 0, msa_scale_idx = 1, msa_gate_idx = 2;
        uint32_t conv_shift_idx = 6, conv_scale_idx = 7, conv_gate_idx = 8;
        uint32_t mlp_shift_idx = 3, mlp_scale_idx = 4, mlp_gate_idx = 5;
        bool msa_gate_tanh = false, conv_gate_tanh = false, mlp_gate_tanh = false;
        const ggml_tensor* w_qkv = nullptr; const ggml_tensor* b_qkv = nullptr; // Optional fused [H, 3*H] QKV
        const ggml_tensor* w_q = nullptr; const ggml_tensor* b_q = nullptr;
        const ggml_tensor* w_k = nullptr; const ggml_tensor* b_k = nullptr;
        const ggml_tensor* w_v = nullptr; const ggml_tensor* b_v = nullptr;
        bool has_qk_norm = false, qk_norm_rms = false;
        float qk_norm_eps = 1e-5f;
        const ggml_tensor* q_norm_w = nullptr; const ggml_tensor* q_norm_b = nullptr;
        const ggml_tensor* k_norm_w = nullptr; const ggml_tensor* k_norm_b = nullptr;
        const ggml_tensor* w_proj = nullptr; const ggml_tensor* b_proj = nullptr;
        // Optional streaming external KV attention cache (direct ION F32 read & writeback)
        struct AttCacheWrite {
            bool is_v = false;
            uint32_t src_t_off = 0;
            uint32_t frames = 0;
            Strided4dViewSpec dst; // [D, frames, H_q, B] in external ION F32
        };
        bool has_att_cache = false;
        uint32_t att_t_cache = 0;
        Strided4dViewSpec att_k_in; // [D, t_cache, H_q, B] in external ION F32
        Strided4dViewSpec att_v_in; // [D, H_q, t_cache, B] (permuted) in external ION F32
        std::vector<AttCacheWrite> att_writes;
        bool has_conv = false;
        uint32_t conv_k = 3, conv_pad_l = 2, conv_pad_r = 0;
        const ggml_tensor* conv1_w = nullptr; const ggml_tensor* conv1_b = nullptr;
        bool conv_norm_rms = false;
        float conv_norm_eps = 1e-5f;
        const ggml_tensor* conv_norm_w = nullptr; const ggml_tensor* conv_norm_b = nullptr;
        const ggml_tensor* conv2_w = nullptr; const ggml_tensor* conv2_b = nullptr;
        // Optional streaming external causal-conv cache (direct ION F32 read & writeback)
        bool has_cnn_cache = false;
        uint32_t cnn_pad = 0;
        Strided4dViewSpec cnn_c1_in; // [H, pad, B, 1] in external ION F32
        Strided4dViewSpec cnn_c2_in; // [H, pad, B, 1] in external ION F32
        bool has_cnn_write = false;
        Strided4dViewSpec cnn_dst;   // [2*H, pad, B, 1] in external ION F32
        const ggml_tensor* fc1_w = nullptr; const ggml_tensor* fc1_b = nullptr;
        UnaryActKind mlp_act = UnaryActKind::GeluTanh;
        const ggml_tensor* fc2_w = nullptr; const ggml_tensor* fc2_b = nullptr;
    };
    std::shared_ptr<CfgDitSpec> cfg_dit;

    // FusedPostLnEncoderBlock (pure-topological Post-LN Transformer encoder block)
    struct PostLnEncSpec {
        const ggml_tensor* w_q = nullptr; const ggml_tensor* b_q = nullptr;
        const ggml_tensor* w_k = nullptr; const ggml_tensor* b_k = nullptr;
        const ggml_tensor* w_v = nullptr; const ggml_tensor* b_v = nullptr;
        const ggml_tensor* w_proj = nullptr; const ggml_tensor* b_proj = nullptr;
        bool norm1_rms = false;
        float norm1_eps = 1e-12f;
        const ggml_tensor* norm1_w = nullptr; const ggml_tensor* norm1_b = nullptr;
        const ggml_tensor* fc1_w = nullptr; const ggml_tensor* fc1_b = nullptr;
        UnaryActKind mlp_act = UnaryActKind::GeluErf;
        const ggml_tensor* fc2_w = nullptr; const ggml_tensor* fc2_b = nullptr;
        bool norm2_rms = false;
        float norm2_eps = 1e-12f;
        const ggml_tensor* norm2_w = nullptr; const ggml_tensor* norm2_b = nullptr;
    };
    std::shared_ptr<PostLnEncSpec> post_ln_enc;

    // FusedAdaLnMlpStack (1..K chained AdaLN-Zero MLP ResBlocks sharing cond)
    struct AdaLnMlpLayer {
        const ggml_tensor* ada_w = nullptr; const ggml_tensor* ada_b = nullptr;
        uint32_t shift_idx = 0, scale_idx = 1, gate_idx = 2;
        bool norm_rms = false;
        float norm_eps = 1e-6f;
        const ggml_tensor* norm_w = nullptr; const ggml_tensor* norm_b = nullptr;
        const ggml_tensor* fc1_w = nullptr; const ggml_tensor* fc1_b = nullptr;
        UnaryActKind mlp_act = UnaryActKind::Silu;
        const ggml_tensor* fc2_w = nullptr; const ggml_tensor* fc2_b = nullptr;
    };
    struct AdaLnMlpStackSpec {
        const ggml_tensor* cond_in = nullptr;
        std::vector<AdaLnMlpLayer> layers;
    };
    std::shared_ptr<AdaLnMlpStackSpec> adaln_mlp_stack;
};

bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out);

} // namespace cv84x6::backend::sd_exec
