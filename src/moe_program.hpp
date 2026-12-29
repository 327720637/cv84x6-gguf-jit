#pragma once

#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace cv84x6::detail {

// Each prefill submission can bind its own ION bases. Split addresses into
// a common displacement per tag and invariant offsets in the command stream.
// The displacement is never folded into a cached command or an input tensor.
struct MoeProgramBases {
    std::array<uint64_t, kTagGdnSpgb + 1> shift{};

    void bind(MultiFullnetRequest& req) const {
        for (auto& in : req.inputs) {
            const auto tag = extract_tag(in.compiled_addr);
            if (tag < shift.size()) in.user_addr += shift[tag];
        }
    }
};

// Keys are compared only within ONE plan build. The scratch layout, stream
// partition, mask, KV capacity, topology, GDN strides and global optimizations
// are common to all layers in that build. No hash or struct padding comparison.
struct MoeProgramKey {
    LayerQuantSpec quant;
    std::vector<uint64_t> fields;

    bool operator==(const MoeProgramKey& other) const {
        return quant == other.quant && fields == other.fields;
    }

    // Rebase only references actually used by this projection (offset zero
    // is a valid weight). Preserve 256-byte alignment required by TPU Tag bases.
    uint64_t relative(const std::vector<uint64_t*>& offsets) {
        fields.push_back(offsets.size());
        if (offsets.empty()) return 0;
        uint64_t base = *offsets.front();
        for (auto* off : offsets) base = std::min(base, *off);
        base &= ~uint64_t{255};
        for (auto* off : offsets) {
            *off -= base;
            fields.push_back(*off);
        }
        return base;
    }

    static MoeProgramKey attention(TransformerLayerConfig& cfg, MoeRouterConfig& router,
                                   uint64_t& conv, MoeProgramBases& bases) {
        MoeProgramKey k;
        k.quant = cfg.quant;
        k.fields = {
            cfg.is_gdn, cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_head_dim,
            cfg.gdn_conv_kernel, cfg.gdn_alpha_is_bf16, cfg.gdn_beta_is_bf16,
            cfg.is_shortconv, cfg.shortconv_has_state, cfg.shortconv_kernel,
            cfg.shortconv_n_seqs, cfg.shortconv_conv_w_tag, cfg.shortconv_state_slot_stride,
            cfg.attn_output_gate, cfg.attn_output_gate_separate, cfg.has_attn_gate_bias,
            cfg.has_qk_norm, cfg.has_full_qk_norm, cfg.qk_norm_post_rope, cfg.rope_interleaved,
            cfg.has_q_bias, cfg.has_k_bias, cfg.has_v_bias, cfg.has_o_bias, cfg.has_attn_sinks,
            router.n_experts, router.weight_is_quantized, router.weight_bits,
            router.group_size, router.sym_zp_bf16, router.apply_gating_on_npu,
            router.has_router_bias,
            static_cast<uint64_t>(router.gating_func), router.tag_weight, router.tag_scale_zp,
            router.select_k, router.offset_iota_u32,
        };
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            k.fields.push_back(cfg.fa_kv_write_sub256_offs[s]);
        }
        k.fields.push_back(float_bits(cfg.rms_eps));
        k.fields.push_back(float_bits(cfg.attn_scale));
        auto& w = cfg.weights;
        std::vector<uint64_t*> weights, aux;
        weights.reserve(22);
        weights.push_back(&w.attn_norm_w);
        weights.push_back(&w.ffn_norm_w);
        if (router.weight_is_quantized) {
            weights.insert(weights.end(), {&router.offset_weight, &router.offset_scale_zp});
        } else {
            aux.push_back(&router.offset_weight);
        }
        if (router.has_router_bias) {
            aux.push_back(&router.offset_router_bias);
        }
        if (cfg.is_gdn) {
            weights.insert(weights.end(), {&w.qkv_w, &w.qkv_q, &w.z_w, &w.z_q, &w.neg_a,
                                            &w.dt_bias, &w.ssm_norm_w, &w.ssm_out_w, &w.ssm_out_q});
            aux.push_back(&conv);
            if (cfg.gdn_alpha_is_bf16) aux.push_back(&w.alpha_w);
            else weights.insert(weights.end(), {&w.alpha_w, &w.alpha_q});
            if (cfg.gdn_beta_is_bf16) aux.push_back(&w.beta_w);
            else weights.insert(weights.end(), {&w.beta_w, &w.beta_q});
            bases.shift[kTagGdnConvState] = k.relative({&cfg.gdn_conv_layer_offset});
            bases.shift[kTagGdnRecState] = k.relative({&cfg.gdn_rec_layer_offset});
            if (cfg.gdn_is_replay) {
                bases.shift[kTagGdnSpk] = k.relative({&cfg.gdn_spk_layer_offset});
                bases.shift[kTagGdnSpv] = k.relative({&cfg.gdn_spv_layer_offset});
                bases.shift[kTagGdnSpgb] = k.relative({&cfg.gdn_spgb_layer_offset});
            }
        } else if (cfg.is_shortconv) {
            weights.push_back(&w.sc_in_w);
            if (cfg.quant.sc_in_bits != 16u) weights.push_back(&w.sc_in_q);
            weights.push_back(&w.sc_out_w);
            if (cfg.quant.sc_out_bits != 16u) weights.push_back(&w.sc_out_q);
            aux.push_back(&w.sc_conv_w);
            if (cfg.shortconv_has_state) {
                bases.shift[kTagGdnConvState] = k.relative({&cfg.shortconv_state_layer_offset});
            }
        } else {
            weights.insert(weights.end(), {&w.q_w, &w.q_q, &w.k_w, &w.k_q, &w.v_w, &w.v_q, &w.o_w, &w.o_q});
            if (cfg.attn_output_gate && cfg.attn_output_gate_separate) {
                weights.insert(weights.end(), {&w.attn_gate_w, &w.attn_gate_q});
                if (cfg.has_attn_gate_bias) weights.push_back(&w.attn_gate_b);
            }
            if (cfg.has_qk_norm) weights.insert(weights.end(), {&w.q_norm_w, &w.k_norm_w});
            if (cfg.has_q_bias) weights.push_back(&w.q_b);
            if (cfg.has_k_bias) weights.push_back(&w.k_b);
            if (cfg.has_v_bias) weights.push_back(&w.v_b);
            if (cfg.has_o_bias) weights.push_back(&w.o_b);
            if (cfg.has_attn_sinks) weights.push_back(&w.attn_sinks);
            if (cfg.fa_per_stream_kv_read || cfg.fa_per_token_kv_write) {
                // Stream tags multiplex K and V. Keep layer offsets explicit.
                k.fields.insert(k.fields.end(), {cfg.kv_k_layer_offset, cfg.kv_v_layer_offset});
            } else {
                bases.shift[kTagKvKRead] = bases.shift[kTagKvKWrite] = k.relative({&cfg.kv_k_layer_offset});
                bases.shift[kTagKvVRead] = bases.shift[kTagKvVWrite] = k.relative({&cfg.kv_v_layer_offset});
            }
        }
        bases.shift[kTagLayerWeights] = k.relative(weights);
        bases.shift[13] = k.relative(aux);
        return k;
    }

    static MoeProgramKey shared(MoeFfnPrefillConfig& c, uint64_t& shift) {
        MoeProgramKey k;
        k.fields = {c.ffn_exp_size, c.group_size, c.has_shared_gate, c.shared_gate_bf16, c.ffn_shexp_size,
                    c.shexp_gate_bits, c.shexp_up_bits, c.shexp_down_bits,
                    c.shexp_gate_sym_zp, c.shexp_up_sym_zp, c.shexp_down_sym_zp};
        std::vector<uint64_t*> w{&c.offset_shexp_gate_w, &c.offset_shexp_gate_q, &c.offset_shexp_up_w,
                                 &c.offset_shexp_up_q, &c.offset_shexp_down_w, &c.offset_shexp_down_q};
        if (c.has_shared_gate) w.push_back(&c.offset_shexp_gate_inp);
        shift = k.relative(w);
        return k;
    }
private:
    static uint32_t float_bits(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }
};

} // namespace cv84x6::detail
