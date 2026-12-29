#pragma once

#include "context.hpp"
#include "cv84x6/vision.hpp"

namespace cv84x6::backend {

struct VitLayout {
    uint32_t s_pad = 0, b_kv = 0;
    uint64_t off_patch_in = 0, off_pos_res = 0;
    uint64_t off_hidden = 0, off_norm = 0, off_clamp_tmp = 0;
    uint64_t off_qkv = 0, off_k_rot = 0, off_v_pad = 0, off_attn_out = 0;
    uint64_t off_ffn_h = 0, off_ffn_up = 0, off_merge_h = 0;
    uint64_t act_total = 0;
    uint64_t off_cos = 0, off_sin = 0, off_tmask = 0;
    uint64_t dyn_total = 0;
};

inline constexpr uint32_t kVitSlotLn1W = 1u;
inline constexpr uint32_t kVitSlotLn1B = 2u;
inline constexpr uint32_t kVitSlotQkvW = 3u;
inline constexpr uint32_t kVitSlotQkvB = 4u;
inline constexpr uint32_t kVitSlotOW   = 5u;
inline constexpr uint32_t kVitSlotOB   = 6u;
inline constexpr uint32_t kVitSlotLn2W = 7u;
inline constexpr uint32_t kVitSlotLn2B = 8u;
inline constexpr uint32_t kVitSlotFc1W = 9u;
inline constexpr uint32_t kVitSlotFc1B = 10u;
inline constexpr uint32_t kVitSlotFc2W = 11u;
inline constexpr uint32_t kVitSlotFc2B = 12u;
inline constexpr uint32_t kVitSlotQW   = 13u;
inline constexpr uint32_t kVitSlotQB   = 14u;
inline constexpr uint32_t kVitSlotKW   = 15u;
inline constexpr uint32_t kVitSlotKB   = 16u;
inline constexpr uint32_t kVitSlotVW   = 17u;
inline constexpr uint32_t kVitSlotVB   = 18u;

struct VisionHalfPackHandle {
    uint64_t dev_addr = 0;
    std::shared_ptr<IonBuffer> owned{};
};

// Persistent per-segment F16->BF16 weight pack cache stored on BufferContext.
// Prevents single-slot pack_half thrashing when a multi-segment vision graph
// alternates across disjoint F16 projection groups in the same weight buffer.
VisionHalfPackHandle pack_vision_half_cached(BufferContext& wbuf, BareRuntime& rt,
                                             const std::vector<HalfProjection>& parts, bool mmap);

struct VitRequest {
    BackendContext& ctx;
    const MatchedVitGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf;
    bool prof;
    const MatchedVitLayer* first_attn = [] (const MatchedVitGraph& gr) -> const MatchedVitLayer* {
        for (const auto& l : gr.layers) {
            if (!l.is_conv2d_layer) return &l;
        }
        return nullptr;
    }(g);
    const uint32_t S = g.n_patches;
    const uint32_t H = g.hidden_size;
    const uint32_t D = first_attn ? first_attn->head_dim : 64u;
    const uint32_t n_heads = first_attn ? first_attn->n_heads : (H / 64u);
    const uint32_t ffn = [] (const MatchedVitGraph& gr) -> uint32_t {
        uint32_t mf = 0;
        for (const auto& l : gr.layers) mf = std::max(mf, l.ffn_size);
        return mf;
    }(g);
    const uint32_t out_tokens = g.has_merger
                                    ? (S / g.merge_factor)
                                    : (g.has_pool_proj
                                           ? ((g.pool_grid_w / g.pool_kernel) * (g.pool_grid_h / g.pool_kernel))
                                           : S);
    const uint32_t out_dim = (g.has_merger || g.has_pool_proj) ? g.projection_dim : H;
    const uint32_t patch_k_raw = g.has_patch_embed ? (3u * g.patch_size * g.patch_size) : 0u;
    const uint32_t patch_k = g.has_patch_embed ? ((patch_k_raw + 15u) & ~15u) : 0u;

    uint64_t patch_w_dev_addr = 0;
    uint64_t conv_w_dev_addr = 0;
    std::vector<uint64_t> conv_w_layer_offs{};
    std::vector<HalfProjection> vit_parts{};
    std::unordered_map<uint64_t, size_t> vit_indices{};
    std::unordered_map<uint64_t, RepackedTensorInfo> vit_dq2{};
    VisionHalfPackHandle vit_pack{};
    CachedVitPlan* vplan = nullptr;
    uint8_t* act_mapped = nullptr;

    bool pack_weights(const ggml_tensor* ref_w);
    bool stage_inputs();
    ggml_status launch();
    uint8_t vit_w_tag(const ggml_tensor* t) const;
    uint64_t vit_w_off(const ggml_tensor* t) const;
    const RepackedTensorInfo* find_vit_dq2(const ggml_tensor* t) const;
    void emit_vit_linear(MultiCoreCmdBuffer& cmd, uint32_t M, uint32_t K, uint32_t N,
                         uint64_t in_off, uint8_t out_tag, uint64_t out_off,
                         const ggml_tensor* w, const ggml_tensor* b,
                         const MatchedVitClamp& cl, MatMulPostAct post_act,
                         bool fuse_residual, uint64_t res_off,
                         bool as_template, uint32_t w_slot, uint32_t b_slot,
                         bool skip_in_clamp, uint16_t& msg) const;
    VitLayout scratch_layout() const;
    void lookup_plan();
    MultiCoreCmdBuffer build_vit_block_cmd(const VitLayout& layout, size_t layer_idx,
                                           const MatchedVitLayer& l, bool as_template,
                                           bool emit_start_barrier);
};

} // namespace cv84x6::backend
