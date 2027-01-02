#pragma once

#include "sd_state.hpp"
#include "sd_resident.hpp"
#include "buffer.hpp"
#include "tensor.hpp"

namespace cv84x6::backend::sd_exec {

inline uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

#ifdef CV84X6_ENABLE_BMLIB
inline uint64_t sd_tensor_static_key(const ggml_tensor* t) noexcept {
    if (!t) return 0ULL;
    const ggml_tensor* base = t;
    uint64_t voff = 0;
    while (base && base->view_src) {
        voff += static_cast<uint64_t>(base->view_offs);
        base = base->view_src;
    }
    ggml_backend_buffer_t buf = base ? base->buffer : nullptr;
    uint64_t k = reinterpret_cast<uintptr_t>(t->data);
    k = hash_mix(k, reinterpret_cast<uintptr_t>(buf));
    k = hash_mix(k, sd_buffer_version_key(buf));
    k = hash_mix(k, voff);
    k = hash_mix(k, static_cast<uint64_t>(t->type) | (static_cast<uint64_t>(t->op) << 16));
    for (int d = 0; d < 4; ++d) {
        k = hash_mix(k, static_cast<uint64_t>(t->ne[d]));
        k = hash_mix(k, static_cast<uint64_t>(t->nb[d]));
    }
    return k;
}
#endif

void upload_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void stage_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void upload_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void stage_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void download_bf16_from_ion(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap);
void upload_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap);
void stage_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap);
void download_bf16_to_tensor(IonBuffer& ion, uint64_t off, const ggml_tensor* dst, size_t n, bool mmap);
void emit_sd_ext_unary_4core(MultiCoreCmdBuffer& cmd_buf,
                             uint32_t M, uint32_t N,
                             uint8_t tag_in, uint64_t off_in,
                             uint8_t tag_out, uint64_t off_out,
                             SdGraphSegment::ElemKind kind,
                             float param,
                             float param2 = 0.0f);

struct SegmentRun {
    BackendContext& ctx;
    SdRuntimeState& st;
    ResidentBf16Pool& pool;
    const SdGraphSegment& seg;
    BareRuntime* rt;
    bool mmap;
    uint64_t topo_hash;

    // 2D/1D/3D Convolution / Spatial (sd_convolution.cpp)
    bool conv();
    bool conv3d();
    bool conv1d_gemm();
    bool audio_conv1d();
    bool conv_transpose_1d();
    bool snake_1d();
    bool activation_1d();
    bool group_norm();
    bool resnet();
    bool upsample();

    // Transformer / Attention / Linear (sd_transformer.cpp)
    bool adaln();
    bool gated_residual();
    bool attention();
    bool linear();

    // P1 lightweight & block-fused NPU executors (sd_ops.cpp)
    bool multiaxis_rope();
    bool norm();
    bool glu();
    bool layout_transform();
    bool elementwise();
    bool concat();
    bool direct_copy_4d();
    bool fused_dual_linear_glu(bool with_adaln);
    bool fused_linear_glu();
    bool fused_linear_residual();
    bool fused_adaln_linear();
    bool fused_linear_norm_gated_res();
    bool fused_norm_linear(bool with_glu);
    bool fused_linear_gated_res();
    bool fused_adaln_linear_glu();
    bool batched_linear();
    bool batched_mlp_block();
    bool fused_vit_block();
    bool fused_cfg_dit_block();
    bool fused_post_ln_encoder_block();
    bool fused_adaln_mlp_stack();
    bool fused_norm_mlp_res();
    bool relpos_self_attn();
};

} // namespace cv84x6::backend::sd_exec
