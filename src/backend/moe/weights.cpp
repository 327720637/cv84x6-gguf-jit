#include "weights.hpp"
#include "backend/conversion.hpp"
#include "backend/tensor.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

bool resolve_moe_layer_weights(const MatchedLlmLayer& l, BufferContext* wbuf0, ResolvedMoeWeights& out) {
    out = ResolvedMoeWeights{};
    // All projections are addressed relative to one weight tag. Resolve
    // their offsets under one lock without copying the packed metadata.
    std::lock_guard<std::mutex> lock(wbuf0->mu);
    auto lookup = [&](const ggml_tensor* t) -> const RepackedTensorInfo* {
        if (!t || t->buffer != l.attn_norm_w->buffer) return nullptr;
        auto it = wbuf0->repacked_map.find(wbuf0->offset_of(t));
        return it == wbuf0->repacked_map.end() ? nullptr : &it->second;
    };
    const MatchedMoeFfn& moe = l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
    const auto* dm = lookup(moe.down_exps_w);
    if (!dm) return false;
    out.down_w = dm->w_offset;
    out.down_q = dm->q_offset;
    out.stride_down = dm->expert_stride;
    out.down_bits = dm->weight_bits;
    out.down_sym_zp = dm->sym_zp_bf16;
    out.down_sliced = dm->moe_sliced;
    out.group_size = dm->group_size;

    if (moe.gate_up_exps_w != nullptr) {
        const auto* gum = lookup(moe.gate_up_exps_w);
        if (!gum || gum->group_size != dm->group_size) return false;
        const bool gum_sliced_ok =
            gum->moe_sliced.enabled() && (gum->moe_sliced.n_slices % 2u) == 0 &&
            ((gum->moe_sliced.n_slices / 2u) % kCoreNum) == 0;
        if ((gum->weight_bits == 5u || gum->weight_bits == 6u) && !gum_sliced_ok) return false;
        const uint32_t p0 = (gum->weight_bits == 8u) ? gum->K : (gum->K / 2u);
        const uint32_t ng = gum->K / gum->group_size;
        const uint64_t q_eb = (gum->sym_zp_bf16 != 0) ? 2ULL : 4ULL;
        out.gate_w = gum->w_offset;
        out.gate_q = gum->q_offset;
        out.stride_gate = gum->expert_stride;
        out.up_w = gum->w_offset + static_cast<uint64_t>(moe.ffn_exp_size) * p0;
        out.up_q = gum->q_offset + static_cast<uint64_t>(moe.ffn_exp_size) * ng * q_eb;
        out.stride_up = gum->expert_stride;
        out.gate_bits = gum->weight_bits;
        out.up_bits = gum->weight_bits;
        out.gate_sym_zp = gum->sym_zp_bf16;
        out.up_sym_zp = gum->sym_zp_bf16;
        if (gum_sliced_ok) {
            const uint32_t half_s = gum->moe_sliced.n_slices / 2u;
            out.gate_sliced = gum->moe_sliced;
            out.gate_sliced.n_slices = half_s;
            out.up_sliced = gum->moe_sliced;
            out.up_sliced.n_slices = half_s;
            out.up_sliced.w0_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.w0_slice_stride;
            if (gum->moe_sliced.p1_kb > 0) {
                out.up_sliced.w1_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.w1_slice_stride;
            }
            out.up_sliced.q_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.q_slice_stride;
        }
    } else {
        const auto* gm = lookup(moe.gate_exps_w);
        const auto* um = lookup(moe.up_exps_w);
        if (!gm || gm->group_size != dm->group_size || !um || um->group_size != dm->group_size) return false;
        out.gate_w = gm->w_offset;
        out.gate_q = gm->q_offset;
        out.stride_gate = gm->expert_stride;
        out.gate_bits = gm->weight_bits;
        out.gate_sym_zp = gm->sym_zp_bf16;
        out.gate_sliced = gm->moe_sliced;
        out.up_w = um->w_offset;
        out.up_q = um->q_offset;
        out.stride_up = um->expert_stride;
        out.up_bits = um->weight_bits;
        out.up_sym_zp = um->sym_zp_bf16;
        out.up_sliced = um->moe_sliced;
    }

    if (moe.has_shared_expert) {
        auto resolve_sh = [&](const ggml_tensor* t, uint64_t& w_off, uint64_t& q_off,
                              uint32_t& bits, uint16_t& sym_zp) -> bool {
            if (!t || t->buffer != l.attn_norm_w->buffer) return false;
            if (t->type == GGML_TYPE_BF16 && ggml_is_matrix(t) && ggml_is_contiguous(t)) {
                w_off = wbuf0->offset_of(t);
                q_off = 0;
                bits = 16u;
                sym_zp = 0;
                return true;
            }
            const auto* m = lookup(t);
            if (!m || m->group_size != dm->group_size) return false;
            w_off = m->w_offset;
            q_off = m->q_offset;
            bits = m->weight_bits;
            sym_zp = m->sym_zp_bf16;
            return true;
        };
        if (!resolve_sh(moe.shexp_gate_w, out.sh_gate_w, out.sh_gate_q, out.sh_gate_bits, out.sh_gate_sym_zp) ||
            !resolve_sh(moe.shexp_up_w, out.sh_up_w, out.sh_up_q, out.sh_up_bits, out.sh_up_sym_zp) ||
            !resolve_sh(moe.shexp_down_w, out.sh_down_w, out.sh_down_q, out.sh_down_bits, out.sh_down_sym_zp)) {
            return false;
        }
        out.has_shared = true;
        if (moe.shexp_gate_inp_w != nullptr) {
            if (moe.shexp_gate_inp_w->buffer != l.attn_norm_w->buffer) return false;
            out.has_shared_gate = true;
            out.sh_gate_bf16 = moe.shexp_gate_inp_w->type == GGML_TYPE_BF16;
            out.sh_gate_inp = wbuf0->offset_of(moe.shexp_gate_inp_w);
        }
    }
    return true;
}

// Pack all layers' transposed GDN conv_w + BF16-converted F32/F16/BF16 alpha/beta/router weights
// into ONE contiguous ION buffer (Tag 13) cached once per model (invariant across M/kv_bucket/n_ctx)!
const MoeAuxPack& ensure_moe_aux_pack(BufferContext* wbuf0, BareRuntime& rt, const MatchedLlmGraph& g) {
    uint64_t key = 0x4D4F454100000000ULL ^
                   (static_cast<uint64_t>(g.layers.size()) * 0x9e3779b97f4a7c15ULL) ^
                   (static_cast<uint64_t>(g.hc_mult) << 32) ^
                   static_cast<uint64_t>(g.hidden_size);
    auto mix = [&](uint64_t v) {
        key ^= v + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
    };
    auto mix_t = [&](const ggml_tensor* t) {
        if (!t) { mix(0u); return; }
        mix(reinterpret_cast<uintptr_t>(t->data));
        mix((static_cast<uint64_t>(t->ne[0]) << 32) | static_cast<uint32_t>(t->ne[1]));
        mix(static_cast<uint64_t>(t->type));
    };
    for (const auto& l : g.layers) {
        mix((l.is_gdn ? 1u : 0u) | (l.is_moe ? 2u : 0u) | (l.ple.active ? 4u : 0u) |
            (l.is_parallel_dense_moe ? 8u : 0u) | (l.is_shortconv ? 16u : 0u));
        if (l.is_gdn) {
            mix_t(l.gdn_conv_w);
            mix_t(l.gdn_wbeta_alpha);
            mix_t(l.gdn_walpha);
            mix_t(l.gdn_wbeta);
        }
        if (l.is_shortconv) {
            mix_t(l.shortconv_conv_w);
            mix(l.shortconv_kernel);
        }
        if (l.ple.active) {
            mix_t(l.ple.ple_conv1d);
            mix(l.ple.conv_kernel);
        }
        if (l.is_moe || l.is_parallel_dense_moe) {
            const auto& moe = l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
            mix(moe.n_experts);
            mix_t(moe.gate_inp_w);
            mix_t(moe.gate_inp_b);
            mix_t(moe.exp_probs_b);
            mix_t(moe.down_exps_scale);
        }
    }
    {
        std::lock_guard<std::mutex> lk(wbuf0->mu);
        auto it = wbuf0->moe_aux_packs.find(key);
        if (it != wbuf0->moe_aux_packs.end()) {
            return it->second;
        }
    }

    auto is_float_w = [](const ggml_tensor* t) {
        return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
    };

    std::vector<MoeAuxLayerOffsets> lay_offs(g.layers.size());
    size_t total_bytes = 0;
    auto reserve = [&](size_t bytes) -> uint64_t {
        uint64_t off = total_bytes;
        total_bytes += align_up_sz(bytes, 4096u);
        return off;
    };

    uint32_t max_experts = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& o = lay_offs[i];
        if (l.is_gdn) {
            const uint32_t conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            o.gdn_conv_w_off = reserve(4ULL * conv_dim * sizeof(float));
            if (l.gdn_wbeta_alpha == nullptr) {
                if (is_float_w(l.gdn_walpha)) {
                    o.gdn_alpha_is_bf16 = true;
                    o.gdn_alpha_bf16_off = reserve(static_cast<size_t>(l.gdn_walpha->ne[0]) *
                                                   static_cast<size_t>(l.gdn_walpha->ne[1]) * sizeof(uint16_t));
                }
                if (is_float_w(l.gdn_wbeta)) {
                    o.gdn_beta_is_bf16 = true;
                    o.gdn_beta_bf16_off = reserve(static_cast<size_t>(l.gdn_wbeta->ne[0]) *
                                                  static_cast<size_t>(l.gdn_wbeta->ne[1]) * sizeof(uint16_t));
                }
            }
        }
        if (l.ple.active && l.ple.ple_conv1d != nullptr) {
            const size_t hc_dim = static_cast<size_t>(g.hc_mult) * g.hidden_size;
            o.ple_conv_w_off = reserve(static_cast<size_t>(l.ple.conv_kernel) * hc_dim * sizeof(float));
        }
        if (l.is_shortconv && l.shortconv_conv_w != nullptr) {
            o.sc_conv_w_off = reserve(static_cast<size_t>(l.shortconv_kernel) * g.hidden_size * sizeof(float));
        }
        if (l.is_moe || l.is_parallel_dense_moe) {
            const auto& moe = l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
            max_experts = std::max(max_experts, moe.n_experts);
            if (is_float_w(moe.gate_inp_w)) {
                o.router_is_bf16 = true;
                o.router_w_bf16_off = reserve(static_cast<size_t>(moe.gate_inp_w->ne[0]) *
                                              static_cast<size_t>(moe.gate_inp_w->ne[1]) * sizeof(uint16_t));
            }
            if (moe.gate_inp_b != nullptr) {
                o.has_router_bias = true;
                o.router_bias_off = reserve(static_cast<size_t>(moe.n_experts) * sizeof(float));
            }
            if (moe.exp_probs_b != nullptr) {
                o.has_exp_probs_b = true;
                o.exp_probs_b_off = reserve(static_cast<size_t>(moe.n_experts) * sizeof(float));
            }
            if (moe.down_exps_scale != nullptr) {
                o.has_down_exps_scale = true;
                o.down_exps_scale_off = reserve(static_cast<size_t>(moe.n_experts) * sizeof(float));
            }
        }
    }
    const uint64_t iota_off = (max_experts > 0) ? reserve(static_cast<size_t>(max_experts) * sizeof(uint32_t)) : 0ULL;

    IonBuffer aux_ion = rt.alloc_ion(std::max<size_t>(total_bytes, 4096u));
    if (max_experts > 0) {
        std::vector<uint32_t> iota(max_experts);
        for (uint32_t e = 0; e < max_experts; ++e) iota[e] = e;
        aux_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), static_cast<size_t>(iota_off));
    }
    std::vector<uint16_t> bf_tmp;
    auto upload_float_as_bf16 = [&](const ggml_tensor* t, uint64_t dst_off) {
        auto f32 = fetch_tensor_as_f32_flat(t);
        bf_tmp.resize(f32.size());
        f32_to_bf16_vec(f32.data(), bf_tmp.data(), f32.size());
        aux_ion.upload(bf_tmp.data(), bf_tmp.size() * sizeof(uint16_t), static_cast<size_t>(dst_off));
    };

    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& o = lay_offs[i];
        if (l.is_gdn) {
            const uint32_t conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            std::vector<float> raw(4ULL * conv_dim);
            std::vector<float> tmaj(4ULL * conv_dim);
            wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
            for (uint32_t c = 0; c < conv_dim; ++c) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    tmaj[static_cast<size_t>(k) * conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                }
            }
            aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(o.gdn_conv_w_off));
            if (o.gdn_alpha_is_bf16) upload_float_as_bf16(l.gdn_walpha, o.gdn_alpha_bf16_off);
            if (o.gdn_beta_is_bf16) upload_float_as_bf16(l.gdn_wbeta, o.gdn_beta_bf16_off);
        }
        if (l.ple.active && l.ple.ple_conv1d != nullptr) {
            const uint32_t K = l.ple.conv_kernel;
            const size_t hc_dim = static_cast<size_t>(g.hc_mult) * g.hidden_size;
            auto raw = fetch_tensor_as_f32_flat(l.ple.ple_conv1d);
            std::vector<float> tmaj(static_cast<size_t>(K) * hc_dim, 0.0f);
            for (size_t c = 0; c < hc_dim; ++c) {
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t src_idx = c * K + k;
                    if (src_idx < raw.size()) {
                        tmaj[static_cast<size_t>(k) * hc_dim + c] = raw[src_idx];
                    }
                }
            }
            aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(o.ple_conv_w_off));
        }
        if (l.is_shortconv && l.shortconv_conv_w != nullptr) {
            const uint32_t K = l.shortconv_kernel;
            const uint32_t H = g.hidden_size;
            auto raw = fetch_tensor_as_f32_flat(l.shortconv_conv_w);
            std::vector<float> tmaj(static_cast<size_t>(K) * H, 0.0f);
            for (uint32_t c = 0; c < H; ++c) {
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t src_idx = static_cast<size_t>(c) * K + k;
                    if (src_idx < raw.size()) {
                        tmaj[static_cast<size_t>(k) * H + c] = raw[src_idx];
                    }
                }
            }
            aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(o.sc_conv_w_off));
        }
        if (l.is_moe || l.is_parallel_dense_moe) {
            const auto& moe = l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
            if (o.router_is_bf16) upload_float_as_bf16(moe.gate_inp_w, o.router_w_bf16_off);
            if (moe.gate_inp_b != nullptr) {
                o.router_bias_host = fetch_tensor_as_f32_flat(moe.gate_inp_b);
                if (o.router_bias_host.size() < moe.n_experts ||
                    !std::all_of(o.router_bias_host.begin(), o.router_bias_host.end(),
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("invalid MoE gate_inp bias");
                }
                if (o.has_router_bias) {
                    aux_ion.upload(o.router_bias_host.data(),
                                   static_cast<size_t>(moe.n_experts) * sizeof(float),
                                   static_cast<size_t>(o.router_bias_off));
                }
            }
            if (moe.exp_probs_b != nullptr) {
                o.exp_probs_b_host = fetch_tensor_as_f32_flat(moe.exp_probs_b);
                if (o.exp_probs_b_host.size() < moe.n_experts ||
                    !std::all_of(o.exp_probs_b_host.begin(), o.exp_probs_b_host.end(),
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("invalid MoE router bias");
                }
                if (o.has_exp_probs_b) {
                    aux_ion.upload(o.exp_probs_b_host.data(),
                                   static_cast<size_t>(moe.n_experts) * sizeof(float),
                                   static_cast<size_t>(o.exp_probs_b_off));
                }
            }
            if (moe.down_exps_scale != nullptr) {
                auto raw_s = fetch_tensor_as_f32_flat(moe.down_exps_scale);
                if (raw_s.size() == 1u) {
                    o.down_exps_scale_host.assign(moe.n_experts, raw_s[0]);
                } else if (raw_s.size() >= moe.n_experts) {
                    o.down_exps_scale_host.assign(raw_s.begin(), raw_s.begin() + moe.n_experts);
                } else {
                    throw std::domain_error("invalid MoE down_exps_scale size");
                }
                if (!std::all_of(o.down_exps_scale_host.begin(), o.down_exps_scale_host.end(),
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("non-finite MoE down_exps_scale");
                }
                if (o.has_down_exps_scale) {
                    aux_ion.upload(o.down_exps_scale_host.data(),
                                   static_cast<size_t>(moe.n_experts) * sizeof(float),
                                   static_cast<size_t>(o.down_exps_scale_off));
                }
            }
        }
    }

    MoeAuxPack pack;
    pack.aux_ion = std::move(aux_ion);
    pack.iota_u32_off = iota_off;
    pack.max_experts = max_experts;
    pack.layers = std::move(lay_offs);
    std::lock_guard<std::mutex> lk(wbuf0->mu);
    auto [it, ins] = wbuf0->moe_aux_packs.try_emplace(key, std::move(pack));
    return it->second;
}

} // namespace cv84x6::backend
