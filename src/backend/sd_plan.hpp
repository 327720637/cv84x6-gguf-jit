#pragma once

#include "cv84x6/jit_diffusion_2d.hpp"
#include "ggml.h"

#include <vector>

namespace cv84x6::backend::sd_exec {

// ============================================================================
// Pure Topological Diffusion / 2D Vision Segment Descriptions
// ============================================================================

struct SdGraphSegment {
    enum class Kind {
        FusedConv2D,
        FusedGroupNorm2D,
        FusedResNet2D,
        Upsample2D,
        AdaLNZero,
        GatedResidual,
        JointAttention,
        Linear2D,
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

    uint32_t num_groups = 32;
    float eps = 1e-6f;
    const ggml_tensor* gn_gamma = nullptr;
    const ggml_tensor* gn_beta = nullptr;

    UpsampleMode2d up_mode = UpsampleMode2d::Nearest;
    bool up_align_corners = false;

    bool adaln_rms = false;
    const ggml_tensor* adaln_norm_w = nullptr;
    const ggml_tensor* adaln_norm_b = nullptr;
    const ggml_tensor* adaln_scale = nullptr;
    const ggml_tensor* adaln_shift = nullptr;

    const ggml_tensor* gres_residual = nullptr;
    const ggml_tensor* gres_gate = nullptr;
    bool gres_tanh = false;

    const ggml_tensor* attn_q = nullptr;
    const ggml_tensor* attn_k = nullptr;
    const ggml_tensor* attn_v = nullptr;
    const ggml_tensor* attn_mask = nullptr;
    float attn_scale = 0.0f;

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
};

bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out);

} // namespace cv84x6::backend::sd_exec
