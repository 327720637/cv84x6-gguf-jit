#pragma once

#include "static_program.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace cv84x6::backend {

// Pure topology/shape key for an immutable reusable ViT block (or attention-only) StaticProgram.
// Every field that can alter any emitted BDC or GDMA descriptor bit is compared by exact value.
struct VitReuseKey {
    static constexpr size_t kMaxTags = 23u;

    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    uint8_t kind = 0; // 0 = whole ViT block, 1 = standalone VisionAttention
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t D = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t ffn_size = 0;
    uint32_t s_pad = 0;
    uint32_t b_kv = 0;

    uint64_t off_hidden = 0;
    uint64_t off_norm = 0;
    uint64_t off_clamp_tmp = 0;
    uint64_t off_qkv = 0;
    uint64_t off_k_rot = 0;
    uint64_t off_v_pad = 0;
    uint64_t off_attn_out = 0;
    uint64_t off_ffn_h = 0;
    uint64_t off_ffn_up = 0;
    uint64_t off_cos = 0;
    uint64_t off_sin = 0;
    uint64_t off_tmask = 0;

    bool is_rmsnorm = false;
    bool has_rope = true;
    bool rope_split_2d = false;
    bool separate_qkv = false;
    bool has_v_norm = false;
    bool is_glu_ffn = false;
    uint8_t ffn_glu_act = 0;
    bool fc1_gelu_erf = false;

    uint32_t ln1_eps_bits = 0;
    uint32_t ln2_eps_bits = 0;
    uint32_t attn_scale_bits = 0;
    uint32_t q_norm_eps_bits = 0;
    uint32_t v_norm_eps_bits = 0;
    uint32_t attn_post_norm_eps_bits = 0;
    uint32_t ffn_post_norm_eps_bits = 0;

    // 7 clamps: q, k, v, o, gate, up, down -> (has_in, has_out, in_min_bits, in_max_bits, out_min_bits, out_max_bits)
    struct ClampBits {
        uint8_t flags = 0;
        uint32_t in_min = 0;
        uint32_t in_max = 0;
        uint32_t out_min = 0;
        uint32_t out_max = 0;
        bool operator==(const ClampBits& o) const {
            return flags == o.flags && in_min == o.in_min && in_max == o.in_max &&
                   out_min == o.out_min && out_max == o.out_max;
        }
    };
    std::array<ClampBits, 7> clamps{};

    // Quantization metadata for up to 7 matrices: (qkv/q, k, v, o, gate, fc1, fc2)
    struct QuantBits {
        uint8_t bits = 0; // 0 = BF16/F16, >0 = DQ2 weight_bits
        uint16_t group_size = 0;
        uint16_t sym_zp = 0;
        bool operator==(const QuantBits& o) const {
            return bits == o.bits && group_size == o.group_size && sym_zp == o.sym_zp;
        }
    };
    std::array<QuantBits, 7> quants{};

    // Packed (tag << 8) | rem_256 for every logical tensor slot in canonical order.
    static constexpr size_t kNumSlots = 32u;
    std::array<uint16_t, kNumSlots> slot_tag_rem{};

    // Optional contiguous block-diagonal attention chunk lengths (empty => global attention).
    std::vector<uint32_t> chunk_lens{};

    static uint32_t fbits(float v) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    }

    static ClampBits pack_clamp(const MatchedVitClamp& c) noexcept {
        ClampBits cb;
        cb.flags = (c.has_in ? 1u : 0u) | (c.has_out ? 2u : 0u);
        if (c.has_in) {
            cb.in_min = fbits(c.in_min);
            cb.in_max = fbits(c.in_max);
        }
        if (c.has_out) {
            cb.out_min = fbits(c.out_min);
            cb.out_max = fbits(c.out_max);
        }
        return cb;
    }

    bool operator==(const VitReuseKey& o) const {
        return num_cores == o.num_cores && core_start == o.core_start && kind == o.kind &&
               S == o.S && H == o.H && D == o.D && n_heads == o.n_heads &&
               n_kv_heads == o.n_kv_heads && ffn_size == o.ffn_size &&
               s_pad == o.s_pad && b_kv == o.b_kv &&
               off_hidden == o.off_hidden && off_norm == o.off_norm &&
               off_clamp_tmp == o.off_clamp_tmp && off_qkv == o.off_qkv &&
               off_k_rot == o.off_k_rot && off_v_pad == o.off_v_pad &&
               off_attn_out == o.off_attn_out && off_ffn_h == o.off_ffn_h &&
               off_ffn_up == o.off_ffn_up && off_cos == o.off_cos &&
               off_sin == o.off_sin && off_tmask == o.off_tmask &&
               is_rmsnorm == o.is_rmsnorm && has_rope == o.has_rope &&
               rope_split_2d == o.rope_split_2d && separate_qkv == o.separate_qkv &&
               has_v_norm == o.has_v_norm && is_glu_ffn == o.is_glu_ffn &&
               ffn_glu_act == o.ffn_glu_act && fc1_gelu_erf == o.fc1_gelu_erf &&
               ln1_eps_bits == o.ln1_eps_bits && ln2_eps_bits == o.ln2_eps_bits &&
               attn_scale_bits == o.attn_scale_bits && q_norm_eps_bits == o.q_norm_eps_bits &&
               v_norm_eps_bits == o.v_norm_eps_bits &&
               attn_post_norm_eps_bits == o.attn_post_norm_eps_bits &&
               ffn_post_norm_eps_bits == o.ffn_post_norm_eps_bits &&
               clamps == o.clamps && quants == o.quants && slot_tag_rem == o.slot_tag_rem &&
               chunk_lens == o.chunk_lens;
    }

    uint64_t hash64() const noexcept {
        uint64_t h = 0x5649545245555345ULL;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix((uint64_t(num_cores) << 32) | (uint64_t(core_start) << 8) | kind);
        mix((uint64_t(S) << 32) | H);
        mix((uint64_t(D) << 32) | (uint64_t(n_heads) << 16) | n_kv_heads);
        mix((uint64_t(ffn_size) << 32) | (uint64_t(s_pad) << 16) | b_kv);
        mix(off_hidden);
        mix(off_norm);
        mix(off_clamp_tmp);
        mix(off_qkv);
        mix(off_k_rot);
        mix(off_v_pad);
        mix(off_attn_out);
        mix(off_ffn_h);
        mix(off_ffn_up);
        mix(off_cos);
        mix(off_sin);
        mix(off_tmask);
        uint64_t flags = (is_rmsnorm ? 1ULL : 0ULL) | (has_rope ? 2ULL : 0ULL) |
                         (rope_split_2d ? 4ULL : 0ULL) | (separate_qkv ? 8ULL : 0ULL) |
                         (has_v_norm ? 16ULL : 0ULL) | (is_glu_ffn ? 32ULL : 0ULL) |
                         (fc1_gelu_erf ? 64ULL : 0ULL) | (uint64_t(ffn_glu_act) << 8);
        mix(flags);
        mix((uint64_t(ln1_eps_bits) << 32) | ln2_eps_bits);
        mix((uint64_t(attn_scale_bits) << 32) | q_norm_eps_bits);
        mix((uint64_t(v_norm_eps_bits) << 32) | attn_post_norm_eps_bits);
        mix(ffn_post_norm_eps_bits);
        for (const auto& c : clamps) {
            mix((uint64_t(c.flags) << 32) | c.in_min);
            mix((uint64_t(c.in_max) << 32) | c.out_min);
            mix(c.out_max);
        }
        for (const auto& q : quants) {
            mix((uint64_t(q.bits) << 32) | (uint64_t(q.group_size) << 16) | q.sym_zp);
        }
        for (uint16_t sr : slot_tag_rem) mix(sr);
        mix(static_cast<uint64_t>(chunk_lens.size()));
        for (uint32_t cl : chunk_lens) mix(cl);
        return h;
    }
};

#ifdef CV84X6_ENABLE_BMLIB
struct VitReusableStep {
    enum class Source : uint8_t {
        Weights = 0,
        HalfPack = 1,
        PatchWeight = 2,
        ConvWeight = 3,
    };
    struct TagBinding {
        uint8_t tag = 0;
        Source source = Source::Weights;
        uint64_t offset = 0; // 256-byte aligned base offset in source buffer
    };
    std::shared_ptr<const detail::StaticProgram> program;
    std::vector<TagBinding> bindings;
};

struct VitRunPlan {
    struct TailMaskFill {
        uint64_t off = 0;
        uint32_t b_kv = 0;
        uint32_t valid_tail = 0;
    };
    size_t act_bytes = 0;
    size_t dyn_bytes = 0;
    size_t out_bytes = 0;
    size_t unique_cmd_bytes = 0;
    std::vector<TailMaskFill> tail_masks;
    std::vector<VitReusableStep> steps;
};

struct VitSharedProgramEntry {
    VitReuseKey key;
    std::weak_ptr<const detail::StaticProgram> program;
};
#endif

} // namespace cv84x6::backend
