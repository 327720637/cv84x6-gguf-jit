// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/moe/ops.hpp"
#include "backend/multidomain.hpp"
#include "backend/multidomain_request.hpp"
#include "backend/sequence.hpp"
#include "backend/workers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

inline uint16_t adv_tp_pmoe_msg(uint16_t& msg) {
    uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
    msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
    return m;
}

void bind_tp_pmoe_w(BufferContext* wbuf, const ggml_tensor* t,
                    uint64_t& ow, uint64_t& oq, uint32_t& bits, uint32_t& gs, uint16_t& sym_zp) {
    if (!t) throw std::runtime_error("cv84x6-tp-pmoe: null linear weight");
    if (t->type == GGML_TYPE_BF16) {
        ow = wbuf->offset_of(t);
        oq = 0;
        bits = 16u;
        gs = 32u;
        sym_zp = 0;
        return;
    }
    BufferContext* tb = nullptr;
    RepackedTensorInfo mi;
    if (!resolve_weight_meta(t, tb, mi)) {
        throw std::runtime_error("cv84x6-tp-pmoe: missing repacked weight meta");
    }
    ow = mi.w_offset;
    oq = mi.q_offset;
    bits = mi.weight_bits;
    gs = mi.group_size;
    sym_zp = mi.sym_zp_bf16;
}

inline const MatchedMoeFfn& tp_layer_moe_ref(const MatchedLlmLayer& l) {
    return l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
}

template <typename MoeCfg>
void bind_tp_pmoe_exps_bias(BufferContext* wbuf, const MatchedMoeFfn& moe, size_t rank, MoeCfg& cfg) {
    cfg.glu_act = moe.glu_act;
    cfg.glu_alpha = moe.glu_alpha;
    cfg.glu_limit = moe.glu_limit;
    if (moe.gate_up_exps_b) {
        cfg.has_gate_exps_bias = true;
        cfg.has_up_exps_bias = true;
        cfg.tag_exps_bias = kTagLayerWeights;
        cfg.offset_gate_exps_bias = wbuf->offset_of(moe.gate_up_exps_b);
        cfg.offset_up_exps_bias = cfg.offset_gate_exps_bias + static_cast<uint64_t>(moe.ffn_exp_size) * 4ULL;
        cfg.gate_exps_bias_stride = static_cast<uint64_t>(moe.ffn_exp_size) * 8ULL;
        cfg.up_exps_bias_stride = static_cast<uint64_t>(moe.ffn_exp_size) * 8ULL;
    } else {
        if (moe.gate_exps_b) {
            cfg.has_gate_exps_bias = true;
            cfg.tag_exps_bias = kTagLayerWeights;
            cfg.offset_gate_exps_bias = wbuf->offset_of(moe.gate_exps_b);
        }
        if (moe.up_exps_b) {
            cfg.has_up_exps_bias = true;
            cfg.tag_exps_bias = kTagLayerWeights;
            cfg.offset_up_exps_bias = wbuf->offset_of(moe.up_exps_b);
        }
    }
    if (rank == 0u && moe.down_exps_b) {
        cfg.has_down_exps_bias = true;
        cfg.tag_exps_bias = kTagLayerWeights;
        cfg.offset_down_exps_bias = wbuf->offset_of(moe.down_exps_b);
    }
}

using TpDomSub256Vec = std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>>;

struct TpPmoeLayout {
    NeuronLayout neuron;
    MoeScratchLayout moe_scratch;
    uint64_t off_dense_act = 0;
    uint64_t off_dense_out = 0;
    uint64_t off_moe_out = 0;
    uint64_t off_moe_norm = 0;
    uint64_t off_router_in = 0;
    uint64_t total_act_bytes = 0;
    bool dense_fused_glu = false;
    bool contiguous_ar_pair = false;
};

// Shared across all TP ranks using rank 0's (largest) local dims so proj_tmp / off_dense_out /
// off_moe_out sit at identical offsets across every rank for single-shot AllReduce.
TpPmoeLayout plan_tp_pmoe_layout(const MultiDomainRequest& md0, uint32_t M, bool is_prefill) {
    TpPmoeLayout out;
    out.dense_fused_glu = md0.ctx.opt_fused_swiglu &&
        std::all_of(md0.g.layers.begin(), md0.g.layers.end(), [](const auto& l) {
            if (l.is_parallel_dense_moe) {
                return l.parallel_moe.dense_gate_w && l.parallel_moe.dense_up_w &&
                       ggml_is_quantized(l.parallel_moe.dense_gate_w->type) &&
                       ggml_is_quantized(l.parallel_moe.dense_up_w->type);
            }
            if (l.is_moe) return true;
            return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) && ggml_is_quantized(l.w_up->type);
        });
    const uint32_t eff_max_ffn = std::max<uint32_t>(md0.max_ffn, 64u);
    out.neuron = plan_neuron_layout(
        M, md0.g.hidden_size, eff_max_ffn,
        md0.max_n_heads ? md0.max_n_heads : 8u,
        md0.max_n_kv_heads ? md0.max_n_kv_heads : 1u,
        md0.max_head_dim ? md0.max_head_dim : 256u,
        md0.any_attn_gate,
        /*gdn=*/0u, 0u, 0u,
        /*allocate_gate_up=*/!out.dense_fused_glu,
        md0.any_sep_attn_gate,
        0u, 0u, false, md0.any_fused_qkv);
    out.moe_scratch = plan_moe_scratch_layout(
        M, md0.g.hidden_size, md0.max_ffn_exp, md0.max_top_k, 0u,
        /*reuse_input_rows=*/is_prefill);

    uint64_t cur = align_up_sz(static_cast<size_t>(out.neuron.total_bytes + out.moe_scratch.total_bytes), 4096u);
    const size_t raw_h_bytes = static_cast<size_t>(M) * md0.g.hidden_size * sizeof(uint16_t);
    const size_t h_bytes = align_up_sz(raw_h_bytes, 256u);
    if (md0.g.has_parallel_dense_moe) {
        const size_t ffn_bytes = align_up_sz(static_cast<size_t>(M) * eff_max_ffn * sizeof(uint16_t), 4096u);
        out.off_dense_act = cur;
        cur += ffn_bytes;
        out.off_dense_out = cur;
        cur += h_bytes;
        out.off_moe_out = cur;
        cur += h_bytes;
        out.off_moe_norm = cur;
        cur += h_bytes;
        out.off_router_in = cur;
        cur += h_bytes;
    } else {
        out.off_moe_out = cur;
        cur += h_bytes;
    }
    out.total_act_bytes = align_up_sz(static_cast<size_t>(cur), 4096u);
    out.contiguous_ar_pair = md0.g.has_parallel_dense_moe && (h_bytes == raw_h_bytes);
    return out;
}

void fill_tp_pmoe_attn_cfg(const MultiDomainRequest& md, size_t rank, bool ffn_only,
                           size_t i, uint32_t M,
                           const NeuronLayout& nl, const std::vector<RopeMaskLayout>& dom_ropes,
                           const std::vector<uint32_t>& dom_bkts,
                           const std::vector<bool>& dom_causal, uint32_t fa_n_streams,
                           bool per_token_write, bool per_stream_read, bool use_stride_read,
                           const std::vector<std::vector<KvWriteRun>>& dom_write_runs,
                           const TpDomSub256Vec& dom_sub256,
                           bool skip_start_barrier, bool skip_post_attn_res_norm,
                           TransformerLayerConfig& tcfg) {
    const auto& l = md.g.layers[i];
    const uint32_t d = md.layer_domain[i];
    const auto& dom = md.domains[d];
    const bool is_any_moe = l.is_parallel_dense_moe || l.is_moe;

    LayerQuantSpec qs;
    LayerWeightOffsets woff;
    woff.attn_norm_w = md.wbuf0->offset_of(l.attn_norm_w);
    if (l.attn_post_norm_w) woff.attn_post_norm_w = md.wbuf0->offset_of(l.attn_post_norm_w);
    const ggml_tensor* ffn_pre_w = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_w : l.ffn_norm_w;
    if (ffn_pre_w) woff.ffn_norm_w = md.wbuf0->offset_of(ffn_pre_w);
    if (!is_any_moe) {
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = md.wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = md.wbuf0->offset_of(l.out_scale);
    }

    if (l.wqkv != nullptr) {
        bind_tp_pmoe_w(md.wbuf0, l.wqkv, woff.q_w, woff.q_q, qs.q_bits, qs.group_size, qs.q_sym_zp);
        if (l.wqkv_b) woff.q_b = md.wbuf0->offset_of(l.wqkv_b);
    } else {
        bind_tp_pmoe_w(md.wbuf0, l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.group_size, qs.q_sym_zp);
        if (!l.kv_shared) {
            bind_tp_pmoe_w(md.wbuf0, l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.group_size, qs.k_sym_zp);
            if (!l.k_eq_v) {
                bind_tp_pmoe_w(md.wbuf0, l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.group_size, qs.v_sym_zp);
            }
        }
    }
    if (l.attn_output_gate && l.attn_gate_w != nullptr) {
        bind_tp_pmoe_w(md.wbuf0, l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                       qs.attn_gate_bits, qs.group_size, qs.attn_gate_sym_zp);
        if (l.attn_gate_b) woff.attn_gate_b = md.wbuf0->offset_of(l.attn_gate_b);
    }
    bind_tp_pmoe_w(md.wbuf0, l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.group_size, qs.o_sym_zp);
    if (!is_any_moe) {
        bind_tp_pmoe_w(md.wbuf0, l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.group_size, qs.gate_sym_zp);
        bind_tp_pmoe_w(md.wbuf0, l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.group_size, qs.up_sym_zp);
        bind_tp_pmoe_w(md.wbuf0, l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.group_size, qs.down_sym_zp);
    }
    if (l.q_norm_w) woff.q_norm_w = md.wbuf0->offset_of(l.q_norm_w);
    if (l.k_norm_w) woff.k_norm_w = md.wbuf0->offset_of(l.k_norm_w);
    if (l.wqkv == nullptr) {
        if (l.wq_b) woff.q_b = md.wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = md.wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = md.wbuf0->offset_of(l.wv_b);
    }
    if (l.wo_b) woff.o_b = md.wbuf0->offset_of(l.wo_b);
    if (l.attn_sinks) woff.attn_sinks = md.wbuf0->offset_of(l.attn_sinks);

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = dom_bkts[d];
    tcfg.max_seq = dom.max_seq;
    tcfg.hidden_size = md.g.hidden_size;
    tcfg.ffn_size = l.ffn_size;
    tcfg.n_heads = l.n_heads;
    tcfg.n_kv_heads = l.n_kv_heads;
    tcfg.head_dim = l.head_dim;
    tcfg.rotary_dim = dom.rotary_dim;
    tcfg.has_rope = l.has_rope;
    tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
    tcfg.attn_scale = l.attn_scale;
    tcfg.rms_eps = l.attn_norm_eps;
    tcfg.has_qk_norm = (l.q_norm_w != nullptr);
    tcfg.has_full_qk_norm = l.has_full_qk_norm;
    tcfg.has_v_norm = l.has_v_norm;
    tcfg.v_norm_eps = l.v_norm_eps;
    tcfg.fused_qkv = (l.wqkv != nullptr);
    tcfg.k_eq_v = l.k_eq_v;
    tcfg.fa_skip_kv_write = l.kv_shared;
    tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
    tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
    tcfg.has_ffn_post_norm = !is_any_moe && (l.ffn_post_norm_w != nullptr);
    tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
    tcfg.has_out_scale = !is_any_moe && (l.out_scale != nullptr);
    tcfg.ffn_glu_act = l.ffn_glu_act;
    tcfg.has_q_bias = (l.wqkv != nullptr) ? (l.wqkv_b != nullptr) : (l.wq_b != nullptr);
    tcfg.has_k_bias = (l.wqkv == nullptr) && (l.wk_b != nullptr);
    tcfg.has_v_bias = (l.wqkv == nullptr) && (l.wv_b != nullptr);
    tcfg.has_o_bias = (l.wo_b != nullptr) && (ffn_only || rank == 0u);
    tcfg.has_attn_sinks = (l.attn_sinks != nullptr);
    tcfg.attn_output_gate = l.attn_output_gate;
    tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
    tcfg.attn_output_gate_per_head = (l.attn_output_gate && l.attn_output_gate_per_head);
    tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
    tcfg.skip_start_barrier = skip_start_barrier;
    tcfg.skip_post_attn_res_norm = skip_post_attn_res_norm;

    tcfg.fa_n_streams = fa_n_streams;
    tcfg.fa_per_token_kv_write = per_token_write && !l.kv_shared;
    tcfg.fa_per_stream_kv_read = per_stream_read;
    tcfg.fa_causal_suffix = (d < dom_causal.size()) ? dom_causal[d] : false;
    tcfg.fa_kv_read_stream_stride = (use_stride_read && dom.n_kv_streams > 1u) ? dom.kv_stream_bytes : 0ULL;
    tcfg.fa_tag_kv_k_read = MultiDomainRequest::kDomReadTags[d];
    tcfg.fa_tag_kv_v_read = MultiDomainRequest::kDomReadTags[d];
    tcfg.fa_tag_kv_k_write = MultiDomainRequest::kDomSingleWriteTags[d];
    tcfg.fa_tag_kv_v_write = MultiDomainRequest::kDomSingleWriteTags[d];
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.fa_kv_read_tags[s] = (per_stream_read && s < 4u)
                                      ? MultiDomainRequest::kDomMsReadTags[d][s]
                                      : MultiDomainRequest::kDomReadTags[d];
        tcfg.fa_kv_write_tags[s] = per_stream_read
                                       ? ((s < 4u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                   : MultiDomainRequest::kDomSingleWriteTags[d])
                                       : MultiDomainRequest::kDomUnifiedWriteTags[d][s];
        if (d < dom_sub256.size()) {
            tcfg.fa_kv_write_sub256_offs[s] = dom_sub256[d][s];
        }
    }
    if (!l.kv_shared && d < dom_write_runs.size()) {
        tcfg.fa_kv_write_runs = dom_write_runs[d];
    }
    tcfg.use_multi_proj = md.ctx.opt_multi_proj;
    tcfg.use_fused_swiglu = md.ctx.opt_fused_swiglu;
    tcfg.use_fused_res_norm = md.ctx.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = md.ctx.opt_k_outer;
    tcfg.quant = qs;
    tcfg.neuron = nl;
    tcfg.rope_mask = dom_ropes[d];
    tcfg.weights = woff;
    tcfg.kv_k_layer_offset = dom.kv_buf->offset_of(l.k_cache);
    tcfg.kv_v_layer_offset = dom.kv_buf->offset_of(l.v_cache);
}

void emit_tp_post_attn_and_norms(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& md, size_t i, uint32_t M,
                                 const TpPmoeLayout& pl, bool need_router_norm, uint16_t& msg,
                                 uint64_t& out_moe_in_off, uint64_t& out_router_in_off) {
    const auto& l = md.g.layers[i];
    const ggml_tensor* ffn_pre_w = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_w : l.ffn_norm_w;
    const float ffn_pre_eps = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_eps : l.ffn_norm_eps;

    if (l.attn_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = md.g.hidden_size;
        rn.eps = (l.attn_post_norm_eps > 0.0f) ? l.attn_post_norm_eps : l.attn_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.proj_tmp;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = md.wbuf0->offset_of(l.attn_post_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = pl.neuron.proj_tmp;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }

    if (ffn_pre_w) {
        ResidualRmsNormConfig rrn;
        rrn.M = M;
        rrn.hidden = md.g.hidden_size;
        rrn.eps = ffn_pre_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = pl.neuron.hidden;
        rrn.offset_b = pl.neuron.proj_tmp;
        rrn.offset_weight = md.wbuf0->offset_of(ffn_pre_w);
        rrn.offset_hidden_out = pl.neuron.hidden;
        rrn.offset_norm_out = pl.neuron.norm;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        ResidualAddConfig add;
        add.M = M;
        add.hidden = md.g.hidden_size;
        add.tag_a = kTagActNeuron;
        add.tag_b = kTagActNeuron;
        add.tag_output = kTagActNeuron;
        add.offset_a = pl.neuron.hidden;
        add.offset_b = pl.neuron.proj_tmp;
        add.offset_output = pl.neuron.hidden;
        add.emit_end_barrier = true;
        add.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }

    if (!l.is_parallel_dense_moe) {
        out_moe_in_off = ffn_pre_w ? pl.neuron.norm : pl.neuron.hidden;
        out_router_in_off = out_moe_in_off;
        return;
    }

    const auto& pm = l.parallel_moe;
    const bool do_router_norm = need_router_norm && pm.moe.has_router_pre_norm;
    if (pm.moe_pre_norm_w == nullptr) {
        out_moe_in_off = pl.neuron.hidden;
    } else if (pm.moe_pre_norm_w == pm.dense_pre_norm_w && pm.moe_pre_norm_eps == pm.dense_pre_norm_eps) {
        out_moe_in_off = pl.neuron.norm;
    } else {
        out_moe_in_off = pl.off_moe_norm;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = md.g.hidden_size;
        rn.eps = pm.moe_pre_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = md.wbuf0->offset_of(pm.moe_pre_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = out_moe_in_off;
        // Disjoint output from router_pre_norm (both read immutable hidden); share trailing barrier!
        rn.emit_end_barrier = !do_router_norm;
        if (rn.emit_end_barrier) rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }

    if (do_router_norm) {
        out_router_in_off = pl.off_router_in;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = md.g.hidden_size;
        rn.eps = pm.moe.router_pre_norm_eps;
        rn.has_weight = (pm.moe.router_pre_norm_w != nullptr);
        rn.weight_scale = pm.moe.router_in_scale;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = pm.moe.router_pre_norm_w ? md.wbuf0->offset_of(pm.moe.router_pre_norm_w) : 0ULL;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = out_router_in_off;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    } else {
        out_router_in_off = out_moe_in_off;
    }
}

// Emits partial dense branch output into pl.off_dense_out WITHOUT dense_post_norm
// (dense_post_norm runs AFTER AllReduce across TP ranks!).
void emit_tp_pmoe_dense_partial(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& md, size_t i, uint32_t M,
                                const TpPmoeLayout& pl, uint16_t& msg) {
    const auto& pm = md.g.layers[i].parallel_moe;
    const uint64_t dense_in = pm.dense_pre_norm_w ? pl.neuron.norm : pl.neuron.hidden;

    uint64_t gw = 0, gq = 0, uw = 0, uq = 0, dw = 0, dq = 0;
    uint32_t gbits = 4, ubits = 4, dbits = 4, ggs = 32, ugs = 32, dgs = 32;
    uint16_t gzp = 0, uzp = 0, dzp = 0;
    bind_tp_pmoe_w(md.wbuf0, pm.dense_gate_w, gw, gq, gbits, ggs, gzp);
    bind_tp_pmoe_w(md.wbuf0, pm.dense_up_w, uw, uq, ubits, ugs, uzp);
    bind_tp_pmoe_w(md.wbuf0, pm.dense_down_w, dw, dq, dbits, dgs, dzp);

    if (pl.dense_fused_glu && gbits < 16u && ubits < 16u && ggs == ugs) {
        Dq2FusedSwiGluConfig fsg;
        fsg.M = M;
        fsg.K = md.g.hidden_size;
        fsg.N = pm.dense_ffn_size;
        fsg.group_size = ggs;
        fsg.gate_bits = gbits;
        fsg.up_bits = ubits;
        fsg.act = pm.dense_glu_act;
        fsg.gate_sym_zp_bf16 = gzp;
        fsg.up_sym_zp_bf16 = uzp;
        fsg.tag_input = kTagActNeuron;
        fsg.tag_output = kTagActNeuron;
        fsg.tag_weight = kTagLayerWeights;
        fsg.tag_scale_zp = kTagLayerWeights;
        fsg.offset_input = dense_in;
        fsg.offset_output = pl.off_dense_act;
        fsg.offset_gate_w = gw;
        fsg.offset_gate_q = gq;
        fsg.offset_up_w = uw;
        fsg.offset_up_q = uq;
        fsg.emit_barriers = false;
        emit_dq2_fused_swiglu_4core(cmd, fsg);
        cmd.emit_all_cores_barrier(adv_tp_pmoe_msg(msg));
    } else {
        auto emit_p = [&](uint64_t ow, uint64_t oq, uint32_t bits, uint32_t gs, uint16_t zp, uint64_t out_off) {
            if (bits == 16u) {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = md.g.hidden_size; mm.N = pm.dense_ffn_size;
                mm.tag_input = kTagActNeuron; mm.tag_output = kTagActNeuron; mm.tag_weight = kTagLayerWeights;
                mm.offset_input = dense_in; mm.offset_output = out_off; mm.offset_weight = ow;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
            } else {
                Dq2MatMulConfig mm;
                mm.M = M; mm.K = md.g.hidden_size; mm.N = pm.dense_ffn_size;
                mm.group_size = gs; mm.weight_bits = bits; mm.sym_zp_bf16 = zp;
                mm.tag_input = kTagActNeuron; mm.tag_output = kTagActNeuron;
                mm.tag_scale_zp = kTagLayerWeights; mm.tag_weight = kTagLayerWeights;
                mm.offset_input = dense_in; mm.offset_output = out_off;
                mm.offset_scale_zp = oq; mm.offset_weight = ow;
                mm.allow_k_outer_resident_y = md.ctx.opt_k_outer;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
            }
        };
        emit_p(gw, gq, gbits, ggs, gzp, pl.neuron.gate);
        emit_p(uw, uq, ubits, ugs, uzp, pl.neuron.up);
        cmd.emit_all_cores_barrier(adv_tp_pmoe_msg(msg));

        SwiGluConfig sg;
        sg.M = M; sg.ffn_size = pm.dense_ffn_size; sg.act = pm.dense_glu_act;
        sg.tag_gate = kTagActNeuron; sg.tag_up = kTagActNeuron; sg.tag_output = kTagActNeuron;
        sg.offset_gate = pl.neuron.gate; sg.offset_up = pl.neuron.up; sg.offset_output = pl.off_dense_act;
        sg.emit_end_barrier = true;
        sg.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_swiglu_4core(cmd, sg);
    }

    if (dbits == 16u) {
        Bf16MatMulConfig mm;
        mm.M = M; mm.K = pm.dense_ffn_size; mm.N = md.g.hidden_size;
        mm.tag_input = kTagActNeuron; mm.tag_output = kTagActNeuron; mm.tag_weight = kTagLayerWeights;
        mm.offset_input = pl.off_dense_act; mm.offset_output = pl.off_dense_out; mm.offset_weight = dw;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = M; mm.K = pm.dense_ffn_size; mm.N = md.g.hidden_size;
        mm.group_size = dgs; mm.weight_bits = dbits; mm.sym_zp_bf16 = dzp;
        mm.tag_input = kTagActNeuron; mm.tag_output = kTagActNeuron;
        mm.tag_scale_zp = kTagLayerWeights; mm.tag_weight = kTagLayerWeights;
        mm.offset_input = pl.off_dense_act; mm.offset_output = pl.off_dense_out;
        mm.offset_scale_zp = dq; mm.offset_weight = dw;
        mm.allow_k_outer_resident_y = md.ctx.opt_k_outer;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    cmd.emit_all_cores_barrier(adv_tp_pmoe_msg(msg));
}

// Runs AFTER AllReduce(off_dense_out, off_moe_out): applies dense_post_norm, moe_post_norm,
// fused add+combined_post_norm, and residual add into hidden!
void emit_tp_pmoe_post_ar_combine(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& md, size_t i, uint32_t M,
                                  const TpPmoeLayout& pl, uint16_t& msg) {
    const auto& l = md.g.layers[i];
    if (!l.is_parallel_dense_moe) {
        ResidualAddConfig add;
        add.M = M; add.hidden = md.g.hidden_size;
        add.tag_a = kTagActNeuron; add.tag_b = kTagActNeuron; add.tag_output = kTagActNeuron;
        add.offset_a = pl.neuron.hidden; add.offset_b = pl.off_moe_out; add.offset_output = pl.neuron.hidden;
        add.has_out_scale = (l.out_scale != nullptr);
        if (l.out_scale) {
            add.tag_out_scale = kTagLayerWeights;
            add.offset_out_scale = md.wbuf0->offset_of(l.out_scale);
        }
        add.emit_end_barrier = true;
        add.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
        return;
    }
    const auto& pm = l.parallel_moe;

    if (pm.dense_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M; rn.hidden = md.g.hidden_size; rn.eps = pm.dense_post_norm_eps;
        rn.tag_input = kTagActNeuron; rn.offset_input = pl.off_dense_out;
        rn.tag_weight = kTagLayerWeights; rn.offset_weight = md.wbuf0->offset_of(pm.dense_post_norm_w);
        rn.tag_output = kTagActNeuron; rn.offset_output = pl.off_dense_out;
        // Disjoint buffer from moe_post_norm (off_dense_out vs off_moe_out); share trailing barrier!
        rn.emit_end_barrier = (pm.moe_post_norm_w == nullptr);
        if (rn.emit_end_barrier) rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }
    if (pm.moe_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M; rn.hidden = md.g.hidden_size; rn.eps = pm.moe_post_norm_eps;
        rn.tag_input = kTagActNeuron; rn.offset_input = pl.off_moe_out;
        rn.tag_weight = kTagLayerWeights; rn.offset_weight = md.wbuf0->offset_of(pm.moe_post_norm_w);
        rn.tag_output = kTagActNeuron; rn.offset_output = pl.off_moe_out;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }
    if (pm.combined_post_norm_w) {
        ResidualRmsNormConfig rrn;
        rrn.M = M; rrn.hidden = md.g.hidden_size; rrn.eps = pm.combined_post_norm_eps;
        rrn.tag_a = kTagActNeuron; rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron; rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = pl.off_dense_out; rrn.offset_b = pl.off_moe_out;
        rrn.offset_weight = md.wbuf0->offset_of(pm.combined_post_norm_w);
        rrn.offset_hidden_out = pl.off_moe_out;
        rrn.offset_norm_out = pl.off_dense_out;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        ResidualAddConfig add;
        add.M = M; add.hidden = md.g.hidden_size;
        add.tag_a = kTagActNeuron; add.tag_b = kTagActNeuron; add.tag_output = kTagActNeuron;
        add.offset_a = pl.off_dense_out; add.offset_b = pl.off_moe_out; add.offset_output = pl.off_dense_out;
        add.emit_end_barrier = true;
        add.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }
    {
        ResidualAddConfig add;
        add.M = M; add.hidden = md.g.hidden_size;
        add.tag_a = kTagActNeuron; add.tag_b = kTagActNeuron; add.tag_output = kTagActNeuron;
        add.offset_a = pl.neuron.hidden; add.offset_b = pl.off_dense_out; add.offset_output = pl.neuron.hidden;
        add.has_out_scale = (l.out_scale != nullptr);
        if (l.out_scale) {
            add.tag_out_scale = kTagLayerWeights;
            add.offset_out_scale = md.wbuf0->offset_of(l.out_scale);
        }
        add.emit_end_barrier = true;
        add.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }
}

void write_tp_pmoe_hidden(const MatchedLlmGraph& g, const MultiDomainRequest& md0, BackendContext& sc,
                          IonBuffer& neuron_ion, uint64_t hidden_off,
                          const std::vector<uint32_t>& tok_list) {
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const uint32_t H = g.hidden_size;
    const size_t bytes = static_cast<size_t>(cur_M) * H * sizeof(uint16_t);
    std::vector<int32_t> gids;
    if (md0.input.use_fused_get_rows) {
        gids.resize(cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            gids[idx] = md0.input.tok_ids_ptr[tok_list[idx]];
        }
    }
    auto fill_into = [&](uint16_t* dst) {
        if (md0.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, md0.input.embd_gt, gids.data(),
                                      cur_M, H, g.tok_embd_scale, dst);
        } else {
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(dst + static_cast<size_t>(idx) * H,
                            md0.ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * H,
                            H * sizeof(uint16_t));
            }
        }
    };
    uint8_t* m = sc.opt_mmap_ion ? static_cast<uint8_t*>(neuron_ion.map()) : nullptr;
    if (m) {
        fill_into(reinterpret_cast<uint16_t*>(m + hidden_off));
        neuron_ion.flush(hidden_off, bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * H);
        fill_into(tmp.data());
        neuron_ion.upload(tmp.data(), bytes, hidden_off);
    }
}

void fill_tp_pmoe_rope_mask(const MultiDomainRequest& md,
                            const std::vector<RopeMaskLayout>& dom_ropes, uint64_t total_rope_bytes,
                            const int32_t* pos_ptr, const std::vector<uint32_t>& tok_list,
                            uint32_t cur_M, const std::vector<uint32_t>& dom_bkts,
                            const std::vector<uint32_t>& dom_r_shifts,
                            int swa_sub_domain = -1,
                            uint32_t swa_sub_M = 0,
                            const std::vector<RopeMaskLayout>* swa_sub_ropes = nullptr,
                            const std::vector<uint32_t>* swa_sub_bkts = nullptr,
                            const std::vector<uint32_t>* swa_sub_r_shifts = nullptr) {
    auto& sc = md.ctx;
    auto fill_one_mask = [&](const KvDomain& dom, const RopeMaskLayout& rl, uint8_t* base,
                             const int32_t* sub_pos, uint32_t sub_off, uint32_t sub_len,
                             uint32_t bkt, uint32_t r_shift) {
        auto* cos_p = reinterpret_cast<float*>(base + rl.cos_off);
        auto* sin_p = reinterpret_cast<float*>(base + rl.sin_off);
        auto* mask_p = reinterpret_cast<float*>(base + rl.mask_off);
        if (dom.has_rope) {
            if (sc.opt_incr_rope && !md.mrope_used) {
                compute_ggml_rope_cos_sin_fast(dom.rope_table, sub_pos, sub_len, cos_p, sin_p);
            } else {
                const float* ff = dom.freq_factors.empty() ? nullptr : dom.freq_factors.data();
                compute_ggml_rope_cos_sin(dom.rope, sub_pos, ff, sub_len, dom.head_dim, cos_p, sin_p);
            }
        }
        if (rl.diagonal_mask) {
            detail::fill_diagonal_mask(mask_p);
            return;
        }
        const uint32_t src_cols = dom.full_mask_cols;
        const auto& m_f16 = dom.full_mask_f16;
        const bool has_kvr = dom.has_full_kv_rows;
        const auto& kvr = dom.full_kv_rows;
        const uint32_t kvr_slices = dom.full_kv_rows_slices;
        if (!m_f16.empty() && src_cols > 0) {
            const uint32_t avail_cols = (r_shift < src_cols) ? (src_cols - r_shift) : 0u;
            const uint32_t copy_n = std::min(bkt, avail_cols);
            auto fill_rows = [&](size_t mb, size_t me) {
                for (size_t idx = mb; idx < me; ++idx) {
                    const uint32_t src_row = tok_list[sub_off + idx];
                    float* dst = mask_p + idx * bkt;
                    const uint16_t* src = m_f16.data() + static_cast<size_t>(src_row) * src_cols + r_shift;
                    for (uint32_t c = 0; c < copy_n; ++c) dst[c] = f16_to_f32(src[c]);
                    for (uint32_t c = copy_n; c < bkt; ++c) dst[c] = -1e9f;
                }
            };
            if (sub_len >= 64u && bkt >= 256u) {
                g_thread_pool().parallel_for(sub_len, 32u, fill_rows);
            } else {
                fill_rows(0, sub_len);
            }
            if (has_kvr && rl.kv_rows_off) {
                auto* dst_r = reinterpret_cast<uint32_t*>(base + rl.kv_rows_off);
                for (uint32_t s = 0; s < kvr_slices; ++s) {
                    for (uint32_t c = 0; c < bkt; ++c) {
                        dst_r[static_cast<size_t>(s) * bkt + c] =
                            (c < src_cols) ? static_cast<uint32_t>(kvr[static_cast<size_t>(s) * src_cols + c])
                                           : 0u;
                    }
                }
            }
        } else {
            for (uint32_t idx = 0; idx < sub_len; ++idx) {
                const int32_t kp = (dom.has_owner
                                        ? static_cast<int32_t>(dom.k_idxs[tok_list[sub_off + idx]] % dom.max_seq)
                                        : sub_pos[idx]) -
                                   static_cast<int32_t>(r_shift);
                float* dst = mask_p + static_cast<size_t>(idx) * bkt;
                for (uint32_t c = 0; c < bkt; ++c) {
                    dst[c] = (static_cast<int32_t>(c) <= kp) ? 0.0f : -1e9f;
                }
            }
        }
    };
    auto fill_into = [&](uint8_t* base) {
        for (size_t d = 0; d < md.domains.size(); ++d) {
            const auto& dom = md.domains[d];
            if (static_cast<int>(d) == swa_sub_domain && swa_sub_M > 0u && swa_sub_ropes &&
                swa_sub_bkts && swa_sub_r_shifts && !swa_sub_ropes->empty()) {
                const size_t n_sub = swa_sub_ropes->size();
                for (size_t s = 0; s < n_sub; ++s) {
                    const uint32_t sub_off = static_cast<uint32_t>(s) * swa_sub_M;
                    const int32_t* sp = md.mrope_used ? pos_ptr : (pos_ptr + sub_off);
                    fill_one_mask(dom, (*swa_sub_ropes)[s], base, sp, sub_off, swa_sub_M,
                                  (*swa_sub_bkts)[s], (*swa_sub_r_shifts)[s]);
                }
            } else {
                const uint32_t r_shift = (d < dom_r_shifts.size()) ? dom_r_shifts[d] : 0u;
                fill_one_mask(dom, dom_ropes[d], base, pos_ptr, 0u, cur_M, dom_bkts[d], r_shift);
            }
        }
    };
    uint8_t* m_rope = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
    if (m_rope) {
        fill_into(m_rope);
        sc.rope_mask_ion.flush(0, total_rope_bytes);
    } else {
        sc.host_rope_buf.resize(total_rope_bytes);
        fill_into(sc.host_rope_buf.data());
        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), total_rope_bytes, 0);
    }
    sc.last_mask_kv_bucket = 0;
}

void emit_tp_pmoe_router(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& md, size_t i, uint32_t M,
                         uint64_t router_in_off, uint32_t select_k, size_t iota_off, uint16_t& msg) {
    const auto& l = md.g.layers[i];
    const auto& moe = tp_layer_moe_ref(l);
    const auto& ao = md.pmoe_aux->layers[i];
    MoeRouterConfig rc;
    rc.M = M;
    rc.hidden_size = md.g.hidden_size;
    rc.n_experts = moe.n_experts;
    rc.gating_func = moe.gating_func;
    rc.apply_gating_on_npu = (moe.gating_func == MoeGatingFunc::Softmax ||
                              moe.gating_func == MoeGatingFunc::Sigmoid);
    rc.tag_input = kTagActNeuron;
    rc.offset_input = router_in_off;
    rc.tag_output = MultiDomainRequest::kTagPmoeRouter;
    rc.offset_output = 0;
    if (ao.router_is_bf16) {
        rc.weight_is_quantized = false;
        rc.tag_weight = MultiDomainRequest::kTagPmoeAux;
        rc.offset_weight = ao.router_w_bf16_off;
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo rm;
        if (!resolve_weight_meta(moe.gate_inp_w, tb, rm)) {
            throw std::runtime_error("cv84x6-tp-pmoe: missing router weight meta");
        }
        rc.weight_is_quantized = true;
        rc.weight_bits = rm.weight_bits;
        rc.group_size = rm.group_size;
        rc.sym_zp_bf16 = rm.sym_zp_bf16;
        rc.tag_weight = kTagLayerWeights;
        rc.tag_scale_zp = kTagLayerWeights;
        rc.offset_weight = rm.w_offset;
        rc.offset_scale_zp = rm.q_offset;
    }
    rc.has_router_bias = ao.has_router_bias;
    rc.tag_bias = MultiDomainRequest::kTagPmoeAux;
    rc.offset_router_bias = ao.router_bias_off;
    rc.select_k = select_k;
    rc.offset_iota_u32 = iota_off;
    rc.emit_end_barrier = true;
    rc.barrier_msg_id = adv_tp_pmoe_msg(msg);
    emit_moe_router_4core(cmd, rc);
}

void emit_tp_pmoe_c2c_branch_ar(MultiCoreCmdBuffer& cmd, size_t n_ranks, uint32_t rank,
                                C2cTopologyKind c2c_topo, const MatchedLlmLayer& l,
                                const TpPmoeLayout& pl, uint32_t ar_elems,
                                uint16_t& msg, uint32_t& c2c_seq, bool skip_start_barrier,
                                bool dense_already_reduced = false) {
    if (l.is_parallel_dense_moe && !dense_already_reduced) {
        if (pl.contiguous_ar_pair) {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo,
                                          kTagActNeuron, pl.off_dense_out, pl.off_dense_out,
                                          2u * ar_elems, msg, c2c_seq, skip_start_barrier);
        } else {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo,
                                          kTagActNeuron, pl.off_dense_out, pl.off_dense_out,
                                          ar_elems, msg, c2c_seq, skip_start_barrier);
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo,
                                          kTagActNeuron, pl.off_moe_out, pl.off_moe_out,
                                          ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
        }
    } else {
        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo,
                                      kTagActNeuron, pl.off_moe_out, pl.off_moe_out,
                                      ar_elems, msg, c2c_seq, skip_start_barrier);
    }
    msg = 0x18;
}

void assemble_tp_pmoe_wave(BackendContext& sc, BareRuntime* rt, BufferContext* wbuf,
                           MultiDeviceGroup& group, size_t rank, int buf_slot,
                           IonBuffer& cdma_ion,
                           const MoeFfnPrefillConfig& pc, const MoeRouteResult& route,
                           MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req) {
    const bool use_direct_mmap = sc.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
    const uint32_t nc = rt->num_cores();
    auto& bdc_pool = sc.moe_prefill_bdc[buf_slot];
    auto& gdma_pool = sc.moe_prefill_gdma[buf_slot];

    out_req = MultiFullnetRequest{};
    out_req.num_cores = nc;
    out_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    out_req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    cmd_tmp.cdma().reset();

    if (use_direct_mmap) {
        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
        for (uint32_t c = 0; c < nc; ++c) {
            sc.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
            sc.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
            cmd_tmp.core(c).bind_external_buffers(static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                                                  static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
        }
        emit_moe_ffn_prefill_4core(
            cmd_tmp, pc, route, /*finalize_in_workers=*/true,
            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            });
        for (uint32_t c = 0; c < nc; ++c) {
            out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(cmd_tmp.core(c).bdc_size()),
                static_cast<uint32_t>(cmd_tmp.core(c).gdma_size()),
            });
            cmd_tmp.core(c).unbind_external_buffers();
        }
    } else {
        for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
        cmd_tmp.reset();
        emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);
        std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
        size_t total_pack = 0;
        for (uint32_t c = 0; c < nc; ++c) {
            total_pack = align_up_sz(total_pack, 256u);
            bdc_off[c] = total_pack;
            total_pack += cmd_tmp.core(c).bdc_size();
            total_pack = align_up_sz(total_pack, 256u);
            gdma_off[c] = total_pack;
            total_pack += cmd_tmp.core(c).gdma_size();
        }
        total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
        if (sc.host_cmd_pack_buf.size() < total_pack) sc.host_cmd_pack_buf.resize(total_pack);
        uint8_t* dst = sc.host_cmd_pack_buf.data();
        for (uint32_t c = 0; c < nc; ++c) {
            std::memcpy(dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), cmd_tmp.core(c).bdc_size());
            std::memcpy(dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), cmd_tmp.core(c).gdma_size());
        }
        auto& packed_ion = sc.moe_prefill_cmd_packed[buf_slot];
        sc.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
        packed_ion.upload(dst, total_pack, 0);
        const uint64_t base_addr = packed_ion.device_addr();
        for (uint32_t c = 0; c < nc; ++c) {
            out_req.bdc_cmd_addrs[c] = base_addr + bdc_off[c];
            out_req.gdma_cmd_addrs[c] = base_addr + gdma_off[c];
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(cmd_tmp.core(c).bdc_size()),
                static_cast<uint32_t>(cmd_tmp.core(c).gdma_size()),
            });
        }
    }
    if (cmd_tmp.cdma().cmd_count() > 0u) {
        if (!cmd_tmp.cdma().finalized()) cmd_tmp.cdma().finalize();
        const size_t csz = cmd_tmp.cdma().size();
        sc.ensure_ion(cdma_ion, std::max<size_t>(csz, 4096u));
        cdma_ion.upload(cmd_tmp.cdma().data(), csz, 0);
        out_req.cdma_cmd_addrs[0] = cdma_ion.device_addr();
        out_req.cdma_cmd_nums[0] = cmd_tmp.cdma().cmd_count();
        out_req.sccl = group.sccl_info(rank);
    }
}

void do_tp_pmoe_branch_allreduce(DeviceLink& link, const std::vector<IonBuffer*>& ar_bufs,
                                 const TpPmoeLayout& pl, uint32_t cur_M, uint32_t H) {
    const size_t one_elems = static_cast<size_t>(cur_M) * H;
    if (pl.contiguous_ar_pair) {
        allreduce_same_off(link, ar_bufs, static_cast<size_t>(pl.off_dense_out), 2u * one_elems);
    } else {
        allreduce_same_off(link, ar_bufs, static_cast<size_t>(pl.off_dense_out), one_elems);
        allreduce_same_off(link, ar_bufs, static_cast<size_t>(pl.off_moe_out), one_elems);
    }
}

} // namespace

ggml_status execute_tp_pmoe(BackendContext& ctx,
                            MultiDeviceGroup& group,
                            const MatchedLlmGraph& g,
                            const std::vector<MatchedLlmGraph>& rank_g,
                            bool ffn_only) {
    if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) {
        return GGML_STATUS_FAILED;
    }
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    const size_t n_layers = g.layers.size();

    std::vector<std::unique_ptr<MultiDomainRequest>> rs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        if (!rt) return GGML_STATUS_FAILED;
        BufferContext* wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
        if (!wbuf) return GGML_STATUS_FAILED;
        auto req = std::make_unique<MultiDomainRequest>(MultiDomainRequest{sc, rg, rt, wbuf});
        const bool saved_stage_in = sc.use_stage_in_ion;
        if (r > 0u) sc.use_stage_in_ion = true;
        const bool ok = req->discover() && req->prepare_masks() && req->stage_inputs();
        sc.use_stage_in_ion = saved_stage_in;
        if (!ok || !req->pmoe_aux || !req->all_pmoe_sliced) return GGML_STATUS_FAILED;
        rs[r] = std::move(req);
    }
    ctx.begin_logits_generation();

    auto& md0 = *rs[0];
    const bool include_embd_norm = g.has_embd_norm && md0.input.use_fused_get_rows;

    // ------------------------------------------------------------------------
    // Fast Path 1: M == 1 C2C Fused 1-Launch TP Decode (dual_c2c / quad_c2c)
    // ------------------------------------------------------------------------
    const bool use_c2c = group.c2c_allreduce_ready();
    const bool eligible_c2c_m1 =
        use_c2c && g.M == 1u &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == 1u && md0.outids_identity;

    if (eligible_c2c_m1) {
        std::vector<uint32_t> all_toks{0u};
        const auto dom_bkts = md0.compute_dom_buckets(all_toks, false, /*use_256_align=*/false);
        TpDomSub256Vec dom_sub256(md0.domains.size());
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            const auto& dom = md0.domains[d];
            if (!dom.has_owner) continue;
            const uint32_t strm = (dom.n_kv_streams > 1u)
                                      ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                      : 0u;
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
            const uint64_t wb = dom.kv_buf->base_addr +
                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            dom_sub256[d][0] = static_cast<uint16_t>(wb & 255ULL);
        }
        const TpPmoeLayout pl = plan_tp_pmoe_layout(md0, 1u, /*is_prefill=*/false);
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const C2cTopologyKind c2c_topo = group.c2c_status().topology_kind;

        std::vector<RopeMaskLayout> dom_ropes(md0.domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(1u, md0.domains[d].rotary_dim, dom_bkts[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            dom_ropes[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }

        const size_t score_bytes = align_up_sz(static_cast<size_t>(md0.max_experts) * sizeof(float), 64u);
        const size_t guard_stride = score_bytes + align_up_sz(static_cast<size_t>(md0.max_top_k) * kEuBytes, 64u);
        const size_t guard_bytes = n_layers * guard_stride;
        const std::vector<std::vector<KvWriteRun>> no_runs;

        uint64_t plan_key = g.structural_hash ^ 0x5450504DULL; // "TPPM"
        plan_key ^= (static_cast<uint64_t>(p2_tn) << 40);
        plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 51);
        plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 52);
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            if (dom_sub256[d][0] != 0u) {
                plan_key = (plan_key ^ dom_sub256[d][0]) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        auto& cache = ensure_tp_cache(ctx);
        auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& md = *rs[r];
                TpDenseRankPlan rp;
                rp.M = 1u;
                rp.c2c_fused = true;
                rp.ffn_only = ffn_only;
                rp.includes_head = true;
                rp.vocab_rank = md.g.vocab_size;
                rp.neuron_layout = pl.neuron;
                rp.domain_rope_layouts = dom_ropes;
                rp.total_rope_bytes = rope_cursor;

                const uint64_t moe_base = pl.neuron.total_bytes;
                const uint32_t ar_elems = g.hidden_size;
                MultiCoreCmdBuffer cmd(md.rt->topology());
                uint16_t msg = 0x18;
                uint32_t c2c_seq = 0;

                if (include_embd_norm) {
                    RmsNormConfig en;
                    en.M = 1u; en.hidden = g.hidden_size; en.eps = g.embd_norm_eps; en.has_weight = false;
                    en.tag_input = kTagActNeuron; en.tag_output = kTagActNeuron;
                    en.offset_input = pl.neuron.hidden; en.offset_output = pl.neuron.hidden;
                    en.emit_end_barrier = true; en.barrier_msg_id = adv_tp_pmoe_msg(msg);
                    emit_rmsnorm_4core(cmd, en);
                }

                const std::vector<bool> no_causal(md.domains.size(), false);
                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& l = md.g.layers[i];
                    TransformerLayerConfig tcfg;
                    fill_tp_pmoe_attn_cfg(md, r, ffn_only, i, 1u, pl.neuron, dom_ropes, dom_bkts, no_causal, 1u,
                                          false, false, false, no_runs, dom_sub256,
                                          /*skip_start_barrier=*/(i > 0u || include_embd_norm),
                                          /*skip_post_attn_res_norm=*/true, tcfg);
                    emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                    if (!ffn_only) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                      kTagActNeuron, pl.neuron.proj_tmp, pl.neuron.proj_tmp,
                                                      ar_elems, msg, c2c_seq);
                        msg = 0x18;
                    }
                    uint64_t moe_in_off = 0, router_in_off = 0;
                    emit_tp_post_attn_and_norms(cmd, md, i, 1u, pl, /*need_router_norm=*/true, msg,
                                                moe_in_off, router_in_off);
                    if (!l.is_parallel_dense_moe && !l.is_moe) {
                        continue;
                    }
                    if (l.is_parallel_dense_moe) {
                        emit_tp_pmoe_dense_partial(cmd, md, i, 1u, pl, msg);
                    }

                    const auto& moe = tp_layer_moe_ref(l);
                    const auto& ao = md.pmoe_aux->layers[i];
                    const auto& mw = md.pmoe_w[i];

                    MoeRouterTopKConfig rtk;
                    rtk.M = 1u;
                    rtk.hidden_size = g.hidden_size;
                    rtk.n_experts = moe.n_experts;
                    rtk.top_k = moe.top_k;
                    rtk.gating_func = moe.gating_func;
                    rtk.normalize_weights = moe.normalize_weights;
                    rtk.norm_eps = moe.norm_eps;
                    rtk.clamp_min = moe.clamp_min;
                    rtk.weights_scale = moe.weights_scale;
                    rtk.has_exp_probs_bias = ao.has_exp_probs_b;
                    rtk.has_router_bias = ao.has_router_bias;
                    rtk.has_down_exps_scale = ao.has_down_exps_scale;
                    rtk.tag_input = kTagActNeuron;
                    rtk.offset_input = router_in_off;
                    if (ao.router_is_bf16) {
                        rtk.weight_is_quantized = false;
                        rtk.tag_weight = MultiDomainRequest::kTagPmoeAux;
                        rtk.offset_weight = ao.router_w_bf16_off;
                    } else {
                        BufferContext* tb = nullptr;
                        RepackedTensorInfo rm;
                        if (!resolve_weight_meta(moe.gate_inp_w, tb, rm)) {
                            throw std::runtime_error("cv84x6-tp-pmoe: missing router weight meta");
                        }
                        rtk.weight_is_quantized = true;
                        rtk.weight_bits = rm.weight_bits;
                        rtk.group_size = rm.group_size;
                        rtk.sym_zp_bf16 = rm.sym_zp_bf16;
                        rtk.tag_weight = kTagLayerWeights;
                        rtk.tag_scale_zp = kTagLayerWeights;
                        rtk.offset_weight = rm.w_offset;
                        rtk.offset_scale_zp = rm.q_offset;
                    }
                    rtk.tag_aux = MultiDomainRequest::kTagPmoeAux;
                    rtk.offset_iota_u32 = md.pmoe_aux->iota_u32_off;
                    rtk.offset_exp_probs_bias = ao.exp_probs_b_off;
                    rtk.offset_router_bias = ao.router_bias_off;
                    rtk.offset_down_exps_scale = ao.down_exps_scale_off;
                    rtk.tag_scratch = kTagActNeuron;
                    rtk.offset_router_scores = pl.total_act_bytes + i * guard_stride;
                    rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                    rtk.offset_top_w_eu = rtk.offset_router_scores + score_bytes;
                    rtk.emit_end_barrier = true;

                    MoeFfnOnChipDecodeConfig omc;
                    omc.hidden_size = g.hidden_size;
                    omc.ffn_exp_size = moe.ffn_exp_size;
                    omc.n_experts = moe.n_experts;
                    omc.top_k = moe.top_k;
                    omc.group_size = mw.group_size;
                    omc.gate_bits = mw.gate_bits;
                    omc.up_bits = mw.up_bits;
                    omc.down_bits = mw.down_bits;
                    omc.gate_sym_zp = mw.gate_sym_zp;
                    omc.up_sym_zp = mw.up_sym_zp;
                    omc.down_sym_zp = mw.down_sym_zp;
                    omc.tag_weights = kTagLayerWeights;
                    omc.gate_sliced = mw.gate_sliced;
                    omc.up_sliced = mw.up_sliced;
                    omc.down_sliced = mw.down_sliced;
                    omc.tag_routing = kTagActNeuron;
                    omc.offset_top_idx_eu = rtk.offset_top_idx_eu;
                    omc.offset_top_w_eu = rtk.offset_top_w_eu;
                    omc.has_shared_expert = false;
                    omc.tag_act = kTagActNeuron;
                    omc.offset_norm_x = moe_in_off;
                    omc.offset_hidden = pl.neuron.hidden;
                    omc.offset_out = pl.off_moe_out;
                    omc.offset_moe_swiglu = moe_base + pl.moe_scratch.packed_swiglu;
                    omc.fuse_residual_add = false;
                    omc.max_phase2_tn = p2_tn;
                    omc.emit_start_barrier = false;
                    omc.emit_end_barrier = true;
                    bind_tp_pmoe_exps_bias(md.wbuf0, moe, r, omc);

                    emit_moe_routed_rows(cmd, rtk, omc, msg);

                    emit_tp_pmoe_c2c_branch_ar(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                               l, pl, ar_elems, msg, c2c_seq, /*skip_start_barrier=*/false);
                    emit_tp_pmoe_post_ar_combine(cmd, md, i, 1u, pl, msg);
                }

                // Sharded LM head
                uint64_t hw_off = 0, hq_off = 0;
                uint32_t hbits = 4, hgs = 32;
                uint16_t hzp = 0;
                if (!rs[r]->resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) {
                    throw std::runtime_error("cv84x6-tp-pmoe: missing lm_head meta");
                }
                OutputHeadConfig hc;
                hc.M = 1u;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = md.g.vocab_size;
                hc.lm_head_bits = hbits;
                hc.group_size = hgs;
                hc.lm_head_sym_zp = hzp;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (md.g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = pl.neuron.hidden;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = pl.neuron.norm;
                hc.skip_start_barrier = true;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = md.wbuf0->offset_of(md.g.output_norm_w);
                hc.offset_lm_head_w = hw_off;
                hc.offset_lm_head_q = hq_off;
                if (md.g.lm_head_b) hc.offset_output_b = md.wbuf0->offset_of(md.g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_scale = g.logit_scale;
                hc.logit_softcap = g.logit_softcap;
                emit_output_head_4core(cmd, hc, msg);

                cmd.finalize();
                rp.c2c_fused_segs.push_back(detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion));
                built[r] = std::move(rp);
            });
        });

        const std::vector<uint32_t> no_r_shifts(md0.domains.size(), 0u);
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& rp = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, static_cast<size_t>(pl.total_act_bytes + guard_bytes),
                          BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, rp.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(rp.vocab_rank) * sizeof(uint16_t),
                          BackendContext::ScratchPolicy::AttentionOnly);
            write_tp_pmoe_hidden(g, md0, sc, sc.neuron_ion, pl.neuron.hidden, all_toks);
            fill_tp_pmoe_rope_mask(*rs[r], rp.domain_rope_layouts, rp.total_rope_bytes,
                                   sc.host_pos_buf.data(), all_toks, 1u, dom_bkts, no_r_shifts);
        });

        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                              : 0u;
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
                    const uint64_t wb = dom.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                        static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    req.inputs.push_back({wb & ~255ULL, make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                }
            }
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({md.pmoe_aux->aux_ion.device_addr(), make_tagged_addr(MultiDomainRequest::kTagPmoeAux, 0), 0});
            req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            req.sccl = group.sccl_info(r);
            (*plans)[r].c2c_fused_segs[0].fill_request(req);
            md.rt->launch_async(req);
            sc.stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();

        publish_tp_sharded_logits(ctx, group, g, 1u, (*plans)[0].vocab_rank, /*is_moe_head=*/false);
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // General Path 2: TP=2/4 Parallel-Dense-MoE (C2C=1 Fused Prefill/CB & C2C=0 Cached Fallback)
    // Shared rank-0 routing guarantees bit-identical expert assignment across all ranks!
    // ------------------------------------------------------------------------
    const bool unified = md0.all_unified_kv;
    bool prefill_use_stride_read = false;
    if (!unified) {
        if ((g.M % md0.graph_fa_streams) != 0u) return GGML_STATUS_FAILED;
        const uint32_t tps_chk = g.M / md0.graph_fa_streams;
        bool streams_id = (md0.graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
        if (streams_id) {
            for (const auto& dom : md0.domains) {
                if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                for (uint32_t s = 0; s < md0.graph_fa_streams; ++s) {
                    if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                        streams_id = false;
                        break;
                    }
                }
                if (!streams_id) break;
            }
        }
        prefill_use_stride_read = streams_id;
        if (!prefill_use_stride_read && md0.graph_fa_streams > 4u) return GGML_STATUS_FAILED;
    }

    const bool want_all = (g.inp_out_ids == nullptr);
    if ((g.has_output_norm || g.has_lm_head) && (g.n_outputs > 0 || want_all)) {
        const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    const bool use_c2c_prefill = use_c2c && !env_flag("CV84X6_NO_TP_C2C_PREFILL");
    const C2cTopologyKind c2c_topo = group.c2c_status().topology_kind;
    const uint32_t unified_cap = static_cast<uint32_t>(
        std::clamp(env_int("CV84X6_PMOE_PREFILL_CHUNK", 2048), 64, 2048));
    const uint32_t chunk_cap = unified ? unified_cap : std::max<uint32_t>(1u, 512u / md0.graph_fa_streams);
    const uint32_t total_steps = unified ? g.M : (g.M / md0.graph_fa_streams);
    const uint32_t streams = unified ? 1u : md0.graph_fa_streams;
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));

    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;

    std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
    rank_moe_cmds.reserve(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r]->rt->topology());
    std::vector<float> host_router_scores;
    auto& cache = ensure_tp_cache(ctx);

    auto find_min_active_col = [](const KvDomain& dom, const std::vector<uint32_t>& tok_list) -> uint32_t {
        if (!dom.has_full_mask || dom.full_mask_f16.empty() || dom.full_mask_cols == 0u) return 0u;
        uint32_t min_c = dom.full_mask_cols;
        const uint32_t cols = dom.full_mask_cols;
        const uint16_t* mf = dom.full_mask_f16.data();
        for (uint32_t tok : tok_list) {
            const uint16_t* row = mf + static_cast<size_t>(tok) * cols;
            const uint32_t limit = std::min(min_c, cols);
            for (uint32_t c = 0; c < limit; ++c) {
                if (f16_to_f32(row[c]) > -1e4f) {
                    min_c = c;
                    break;
                }
            }
            if (min_c == 0u) return 0u;
        }
        return (min_c < cols) ? min_c : 0u;
    };

    for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
        const uint32_t cur_tps = std::min(chunk_cap, total_steps - c0);
        const uint32_t cur_M = unified ? cur_tps : (streams * cur_tps);
        std::vector<uint32_t> tok_list;
        tok_list.reserve(cur_M);
        if (unified) {
            for (uint32_t i = 0; i < cur_M; ++i) tok_list.push_back(c0 + i);
        } else {
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) tok_list.push_back(s * total_steps + c0 + i);
            }
        }

        std::vector<std::vector<KvWriteRun>> dom_runs(md0.domains.size());
        TpDomSub256Vec dom_sub256(md0.domains.size());
        bool all_single_contig = unified;
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            if (!md0.domains[d].has_owner) continue;
            if (unified) {
                auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
                const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * md0.domains[d].head_dim * 2ULL);
                if (runs.size() == 1u) {
                    dom_sub256[d][0] = static_cast<uint16_t>((md0.domains[d].kv_buf->base_addr + ws0) & 255ULL);
                } else {
                    all_single_contig = false;
                    dom_runs[d] = std::move(runs);
                }
            } else {
                for (uint32_t s = 0; s < streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    const uint32_t t0 = s * total_steps + c0;
                    const uint32_t strm = (md0.domains[d].n_kv_streams > 1u)
                                              ? static_cast<uint32_t>(md0.domains[d].k_idxs[t0] / md0.domains[d].max_seq)
                                              : 0u;
                    const uint32_t loc = static_cast<uint32_t>(md0.domains[d].k_idxs[t0] % md0.domains[d].max_seq);
                    const uint64_t wb = md0.domains[d].kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * md0.domains[d].kv_stream_bytes +
                                        static_cast<uint64_t>(loc) * md0.domains[d].head_dim * 2ULL;
                    dom_sub256[d][s] = static_cast<uint16_t>(wb & 255ULL);
                }
            }
        }
        if (unified && !all_single_contig) {
            for (size_t d = 0; d < md0.domains.size(); ++d) {
                dom_sub256[d].fill(0u);
                if (!md0.domains[d].has_owner || !dom_runs[d].empty()) continue;
                dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
            }
        }

        // Compute per-domain KV read shift (for sliding-window active span), bucket, and causal suffix
        std::vector<uint32_t> dom_bkts(md0.domains.size(), 64u);
        std::vector<uint32_t> dom_r_shifts(md0.domains.size(), 0u);
        std::vector<bool> dom_causal(md0.domains.size(), false);
        const bool allow_dom_opt = !env_flag("CV84X6_NO_MD_CAUSAL_MASK");
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            const auto& dom = md0.domains[d];
            const detail::AttentionMask mv(
                dom.k_idxs.empty() ? nullptr : dom.k_idxs.data(),
                dom.has_full_mask ? dom.full_mask_f16.data() : nullptr,
                dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr,
                dom.max_seq, dom.full_mask_cols, g.M, dom.full_kv_rows_slices);
            const uint32_t max_col = mv.last(tok_list.size(), [&](size_t ii) { return tok_list[ii]; });
            uint32_t r_shift = 0u;
            if (allow_dom_opt && unified && !dom.has_full_kv_rows && dom.has_full_mask) {
                const uint32_t min_col = find_min_active_col(dom, tok_list);
                if (min_col >= 64u && min_col <= max_col) {
                    uint32_t col_align = 64u;
                    while (((static_cast<uint64_t>(col_align) * dom.head_dim * 2ULL) & 255ULL) != 0ULL) {
                        col_align *= 2u;
                    }
                    r_shift = (min_col / col_align) * col_align;
                    if (r_shift + 64u > dom.max_seq) r_shift = 0u;
                }
            }
            uint32_t bkt = choose_kv_bucket(max_col - r_shift + 1u, dom.max_seq - r_shift,
                                            /*use_256_align=*/unified);
            if (r_shift > 0u && r_shift + bkt > dom.max_seq) {
                r_shift = 0u;
                bkt = choose_kv_bucket(max_col + 1u, dom.max_seq, /*use_256_align=*/unified);
            }
            dom_r_shifts[d] = r_shift;
            dom_bkts[d] = bkt;
            if (allow_dom_opt && unified && all_single_contig && !dom.has_full_kv_rows &&
                dom.has_owner && cur_M > 1u) {
                const uint64_t k0 = static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq);
                if (k0 >= r_shift && (!dom.has_full_mask || r_shift + bkt <= dom.full_mask_cols)) {
                    const uint16_t* mptr = dom.has_full_mask
                                               ? (dom.full_mask_f16.data() +
                                                  static_cast<size_t>(tok_list[0]) * dom.full_mask_cols + r_shift)
                                               : nullptr;
                    dom_causal[d] = detail::causal_suffix(cur_M, k0 - r_shift, bkt, mptr, dom.full_mask_cols);
                }
            }
        }

        const uint32_t fa_streams = unified ? 1u : streams;
        const bool per_token_write = (!unified && streams > 1u);
        const bool per_stream_read = (!unified && !prefill_use_stride_read);
        const bool use_stride_read = (!unified && prefill_use_stride_read);
        const bool want_select_rows = (cur_M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS"));
        const bool overlap_dense_c2c =
            use_c2c_prefill && (n_ranks == 2u) &&
            md0.g.has_parallel_dense_moe && !env_flag("CV84X6_NO_TP_OVERLAP_C2C");

        // Sub-chunk non-causal unified sliding-window domains (e.g. SWA window=1024 at cur_M=2048)
        // into 512-token Attention sub-chunks inside attn_cmds[i] so SWA uses causal diagonal masks
        // + active-window KV shifts while Dense+MoE still execute once on full cur_M!
        int swa_sub_domain = -1;
        uint32_t swa_sub_M = 0u;
        uint64_t swa_k0 = 0ULL;
        std::vector<uint32_t> swa_sub_r_shifts;
        std::vector<uint32_t> swa_sub_bkts;
        std::vector<bool> swa_sub_causal;
        if (allow_dom_opt && unified && all_single_contig && !md0.mrope_used &&
            cur_M >= 1024u && (cur_M % 512u) == 0u && !env_flag("CV84X6_NO_SWA_SUBCHUNK")) {
            for (size_t d = 0; d < md0.domains.size(); ++d) {
                const auto& dom = md0.domains[d];
                if (dom_causal[d] || dom.has_full_kv_rows || !dom.has_owner || !dom.has_full_mask) continue;
                const uint64_t k0 = static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq);
                if (k0 + cur_M > dom.max_seq) continue;
                const uint32_t sub_m = 512u;
                const uint32_t n_sub = cur_M / sub_m;
                std::vector<uint32_t> rsh(n_sub, 0u), bks(n_sub, 64u);
                std::vector<bool> csl(n_sub, false);
                uint64_t sub_pairs = 0ULL;
                const detail::AttentionMask mv(
                    dom.k_idxs.empty() ? nullptr : dom.k_idxs.data(),
                    dom.full_mask_f16.data(), nullptr,
                    dom.max_seq, dom.full_mask_cols, g.M, 1u);
                uint32_t col_align = 64u;
                while (((static_cast<uint64_t>(col_align) * dom.head_dim * 2ULL) & 255ULL) != 0ULL) {
                    col_align *= 2u;
                }
                bool ok_sub = true;
                for (uint32_t s = 0; s < n_sub; ++s) {
                    std::vector<uint32_t> sub_toks(tok_list.begin() + static_cast<ptrdiff_t>(s * sub_m),
                                                   tok_list.begin() + static_cast<ptrdiff_t>((s + 1u) * sub_m));
                    const uint32_t max_c = mv.last(sub_toks.size(), [&](size_t ii) { return sub_toks[ii]; });
                    const uint32_t min_c = find_min_active_col(dom, sub_toks);
                    uint32_t rs_s = 0u;
                    if (min_c >= col_align && min_c <= max_c) {
                        rs_s = (min_c / col_align) * col_align;
                        if (rs_s > k0 + s * sub_m || rs_s + 64u > dom.max_seq) rs_s = 0u;
                    }
                    uint32_t bk_s = choose_kv_bucket(max_c - rs_s + 1u, dom.max_seq - rs_s, /*use_256_align=*/true);
                    if (rs_s > 0u && rs_s + bk_s > dom.max_seq) {
                        rs_s = 0u;
                        bk_s = choose_kv_bucket(max_c + 1u, dom.max_seq, /*use_256_align=*/true);
                    }
                    if (k0 + s * sub_m < rs_s) {
                        ok_sub = false;
                        break;
                    }
                    rsh[s] = rs_s;
                    bks[s] = bk_s;
                    if (rs_s + bk_s <= dom.full_mask_cols) {
                        const uint16_t* mptr = dom.full_mask_f16.data() +
                                               static_cast<size_t>(sub_toks[0]) * dom.full_mask_cols + rs_s;
                        csl[s] = detail::causal_suffix(sub_m, (k0 + s * sub_m) - rs_s, bk_s, mptr, dom.full_mask_cols);
                    }
                    sub_pairs += static_cast<uint64_t>(sub_m) * (csl[s] ? (bk_s / 2u) : bk_s);
                }
                const uint64_t full_pairs = static_cast<uint64_t>(cur_M) * dom_bkts[d];
                if (ok_sub && sub_pairs * 4ULL <= full_pairs * 3ULL) {
                    swa_sub_domain = static_cast<int>(d);
                    swa_sub_M = sub_m;
                    swa_k0 = k0;
                    swa_sub_r_shifts = std::move(rsh);
                    swa_sub_bkts = std::move(bks);
                    swa_sub_causal = std::move(csl);
                    break;
                }
            }
        }

        uint64_t plan_key = g.structural_hash ^ 0x54505046ULL; // "TPPF"
        plan_key ^= (static_cast<uint64_t>(cur_M) << 32);
        plan_key ^= (static_cast<uint64_t>(unified ? 0u : streams) << 44);
        plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 51);
        plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 52);
        plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 53);
        plan_key ^= (static_cast<uint64_t>(use_c2c_prefill ? 1u : 0u) << 54);
        plan_key ^= (static_cast<uint64_t>(want_select_rows ? 1u : 0u) << 55);
        plan_key ^= (static_cast<uint64_t>(overlap_dense_c2c ? 1u : 0u) << 56);
        plan_key ^= (static_cast<uint64_t>(swa_sub_domain >= 0 ? 1u : 0u) << 57);
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            plan_key = (plan_key ^ (dom_causal[d] ? 1ULL : 0ULL)) * 0xbf58476d1ce4e5b9ULL;
            for (uint32_t s = 0; s < fa_streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                if (dom_sub256[d][s] != 0u) {
                    plan_key = (plan_key ^ (static_cast<uint64_t>(dom_sub256[d][s]) +
                                            (static_cast<uint64_t>(s) << 8))) * 0x94d049bb133111ebULL;
                }
            }
            for (const auto& r : dom_runs[d]) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }
        if (swa_sub_domain >= 0) {
            plan_key = (plan_key ^ static_cast<uint64_t>(swa_sub_domain) ^ (swa_k0 << 8)) * 0x9e3779b97f4a7c15ULL;
            for (size_t s = 0; s < swa_sub_bkts.size(); ++s) {
                plan_key = (plan_key ^ swa_sub_bkts[s] ^ (static_cast<uint64_t>(swa_sub_r_shifts[s]) << 20) ^
                            (swa_sub_causal[s] ? (1ULL << 40) : 0ULL)) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        const TpPmoeLayout pl = plan_tp_pmoe_layout(md0, cur_M, /*is_prefill=*/(cur_M > 8u));
        const uint32_t ar_elems_u32 = cur_M * g.hidden_size;

        auto* plans = cache.pmoe_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
            std::vector<RopeMaskLayout> dom_ropes(md0.domains.size());
            std::vector<RopeMaskLayout> sub_ropes;
            uint64_t rope_cursor = 0;
            for (size_t d = 0; d < md0.domains.size(); ++d) {
                if (static_cast<int>(d) == swa_sub_domain && !swa_sub_bkts.empty()) {
                    sub_ropes.resize(swa_sub_bkts.size());
                    for (size_t s = 0; s < swa_sub_bkts.size(); ++s) {
                        RopeMaskLayout rl = plan_rope_mask_layout(swa_sub_M, md0.domains[d].rotary_dim,
                                                                  swa_sub_bkts[s], swa_sub_causal[s], 0);
                        rl.cos_off += rope_cursor;
                        rl.sin_off += rope_cursor;
                        rl.mask_off += rope_cursor;
                        if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
                        sub_ropes[s] = rl;
                        rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
                    }
                    dom_ropes[d] = sub_ropes[0];
                } else {
                    RopeMaskLayout rl = plan_rope_mask_layout(cur_M, md0.domains[d].rotary_dim,
                                                              dom_bkts[d], dom_causal[d], 0);
                    rl.cos_off += rope_cursor;
                    rl.sin_off += rope_cursor;
                    rl.mask_off += rope_cursor;
                    if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
                    dom_ropes[d] = rl;
                    rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
                }
            }

            std::vector<uint32_t> sel_vec(n_layers, 0u);
            size_t iota_off = 0;
            if (want_select_rows) {
                for (size_t i = 0; i < n_layers; ++i) {
                    if (!g.layers[i].is_parallel_dense_moe && !g.layers[i].is_moe) continue;
                    const auto& moe = tp_layer_moe_ref(g.layers[i]);
                    if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                        md0.pmoe_aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                        moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                        sel_vec[i] = moe.top_k;
                        iota_off = align_up_sz(static_cast<size_t>(cur_M) * md0.max_experts * 4u, 64u);
                    }
                }
            }

            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& md = *rs[r];
                TpPmoeRankPlan rp;
                rp.neuron_layout = pl.neuron;
                rp.moe_scratch = pl.moe_scratch;
                rp.domain_rope_layouts = dom_ropes;
                rp.total_rope_bytes = rope_cursor;
                rp.off_dense_act = pl.off_dense_act;
                rp.off_dense_out = pl.off_dense_out;
                rp.off_moe_out = pl.off_moe_out;
                rp.off_moe_norm = pl.off_moe_norm;
                rp.off_router_in = pl.off_router_in;
                rp.total_act_bytes = pl.total_act_bytes;
                rp.dense_fused_glu = pl.dense_fused_glu;
                rp.contiguous_ar_pair = pl.contiguous_ar_pair;
                rp.M = cur_M;
                rp.max_experts = md0.max_experts;
                rp.ffn_only = ffn_only;
                rp.c2c_prefill = use_c2c_prefill;
                rp.overlap_dense_c2c = overlap_dense_c2c;
                rp.swa_sub_domain = swa_sub_domain;
                rp.swa_sub_M = swa_sub_M;
                rp.swa_sub_r_shifts = swa_sub_r_shifts;
                rp.swa_sub_bkts = swa_sub_bkts;
                rp.swa_sub_causal = swa_sub_causal;
                rp.swa_sub_ropes = sub_ropes;
                rp.prefill_selection = sel_vec;
                rp.prefill_iota_offset = iota_off;
                rp.attn_cmds.resize(n_layers);
                if (!use_c2c_prefill) {
                    rp.post_attn_router_cmds.resize(n_layers);
                    rp.combine_cmds.resize(n_layers);
                }
                rp.dense_cmds.resize(n_layers);

                auto emit_layer_attn = [&](MultiCoreCmdBuffer& cmd, size_t li, uint16_t& msg, bool skip_start0) {
                    const uint32_t d = md.layer_domain[li];
                    if (static_cast<int>(d) == swa_sub_domain && !sub_ropes.empty()) {
                        const auto& dom = md.domains[d];
                        const uint64_t hd_b = static_cast<uint64_t>(dom.head_dim) * 2ULL;
                        const uint64_t h_sub_b = static_cast<uint64_t>(swa_sub_M) * g.hidden_size * 2ULL;
                        for (size_t s = 0; s < sub_ropes.size(); ++s) {
                            NeuronLayout snl = pl.neuron;
                            snl.hidden = pl.neuron.hidden + s * h_sub_b;
                            snl.proj_tmp = pl.neuron.proj_tmp + s * h_sub_b;
                            TransformerLayerConfig tcfg;
                            fill_tp_pmoe_attn_cfg(md, r, ffn_only, li, swa_sub_M, snl, dom_ropes, dom_bkts, dom_causal,
                                                  1u, false, false, false, dom_runs, dom_sub256,
                                                  /*skip_start_barrier=*/(s > 0u || skip_start0),
                                                  /*skip_post_attn_res_norm=*/true, tcfg);
                            tcfg.kv_bucket = swa_sub_bkts[s];
                            tcfg.fa_causal_suffix = swa_sub_causal[s];
                            tcfg.rope_mask = sub_ropes[s];
                            const uint64_t rsh_b = static_cast<uint64_t>(swa_sub_r_shifts[s]) * hd_b;
                            tcfg.kv_k_layer_offset += rsh_b;
                            tcfg.kv_v_layer_offset += rsh_b;
                            tcfg.fa_kv_write_sub256_offs[0] = 0u;
                            if (!md.g.layers[li].kv_shared) {
                                tcfg.fa_kv_write_runs = {KvWriteRun{
                                    0u, swa_sub_M,
                                    static_cast<uint32_t>(swa_k0 + s * swa_sub_M - swa_sub_r_shifts[s])}};
                            }
                            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                        }
                    } else {
                        TransformerLayerConfig tcfg;
                        fill_tp_pmoe_attn_cfg(md, r, ffn_only, li, cur_M, pl.neuron, dom_ropes, dom_bkts, dom_causal,
                                              fa_streams, per_token_write, per_stream_read, use_stride_read,
                                              dom_runs, dom_sub256,
                                              /*skip_start_barrier=*/skip_start0,
                                              /*skip_post_attn_res_norm=*/true, tcfg);
                        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                    }
                };

                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& l = md.g.layers[i];
                    const bool prev_any_moe =
                        (i > 0u) && (md.g.layers[i - 1u].is_parallel_dense_moe || md.g.layers[i - 1u].is_moe);
                    if (use_c2c_prefill) {
                        // Fused C2C Prefill/CB stage:
                        //   [C2C_AR_ffn_{i-1} + PostArCombine_{i-1}] -> Attn_i -> [C2C_AR_attn_i]
                        //   -> PostAttnNorms_i -> Router_i (Rank 0)
                        MultiCoreCmdBuffer cmd(md.rt->topology());
                        uint16_t msg = 0x18;
                        uint32_t c2c_seq = 0;
                        if (prev_any_moe) {
                            emit_tp_pmoe_c2c_branch_ar(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                       md.g.layers[i - 1u], pl, ar_elems_u32, msg, c2c_seq,
                                                       /*skip_start_barrier=*/true,
                                                       /*dense_already_reduced=*/overlap_dense_c2c);
                            emit_tp_pmoe_post_ar_combine(cmd, md, i - 1u, cur_M, pl, msg);
                        }
                        if (i == 0u && include_embd_norm) {
                            RmsNormConfig en;
                            en.M = cur_M; en.hidden = g.hidden_size; en.eps = g.embd_norm_eps; en.has_weight = false;
                            en.tag_input = kTagActNeuron; en.tag_output = kTagActNeuron;
                            en.offset_input = pl.neuron.hidden; en.offset_output = pl.neuron.hidden;
                            en.emit_end_barrier = true; en.barrier_msg_id = adv_tp_pmoe_msg(msg);
                            emit_rmsnorm_4core(cmd, en);
                        }
                        emit_layer_attn(cmd, i, msg, /*skip_start0=*/(prev_any_moe || (i == 0u && include_embd_norm)));
                        if (!ffn_only) {
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                          kTagActNeuron, pl.neuron.proj_tmp, pl.neuron.proj_tmp,
                                                          ar_elems_u32, msg, c2c_seq, /*skip_start_barrier=*/true);
                            msg = 0x18;
                        }
                        uint64_t moe_in_off = 0, router_in_off = 0;
                        emit_tp_post_attn_and_norms(cmd, md, i, cur_M, pl, /*need_router_norm=*/(r == 0u), msg,
                                                    moe_in_off, router_in_off);
                        if ((l.is_parallel_dense_moe || l.is_moe) && r == 0u) {
                            emit_tp_pmoe_router(cmd, md, i, cur_M, router_in_off,
                                                rp.prefill_selection[i], rp.prefill_iota_offset, msg);
                        }
                        cmd.finalize();
                        rp.attn_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);

                        // All ranks launch DenseBranch_i async in parallel right after Router_i completes
                        // (overlaps Host routing & Wave-0 JIT with zero cross-rank skew in attn_cmds[i]!).
                        if (l.is_parallel_dense_moe) {
                            MultiCoreCmdBuffer dcmd(md.rt->topology());
                            uint16_t dmsg = 0x18;
                            emit_tp_pmoe_dense_partial(dcmd, md, i, cur_M, pl, dmsg);
                            dcmd.finalize();
                            rp.dense_cmds[i] = detail::StaticProgram::upload(*md.rt, dcmd, sc.opt_mmap_ion);
                        }
                    } else {
                        // C2C=0 Cached Path
                        {
                            MultiCoreCmdBuffer cmd(md.rt->topology());
                            uint16_t msg = 0x18;
                            if (i == 0u && include_embd_norm) {
                                RmsNormConfig en;
                                en.M = cur_M; en.hidden = g.hidden_size; en.eps = g.embd_norm_eps; en.has_weight = false;
                                en.tag_input = kTagActNeuron; en.tag_output = kTagActNeuron;
                                en.offset_input = pl.neuron.hidden; en.offset_output = pl.neuron.hidden;
                                en.emit_end_barrier = true; en.barrier_msg_id = adv_tp_pmoe_msg(msg);
                                emit_rmsnorm_4core(cmd, en);
                            }
                            emit_layer_attn(cmd, i, msg, /*skip_start0=*/(i == 0u && include_embd_norm));
                            cmd.finalize();
                            rp.attn_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                        }
                        {
                            MultiCoreCmdBuffer cmd(md.rt->topology());
                            uint16_t msg = 0x18;
                            uint64_t moe_in_off = 0, router_in_off = 0;
                            emit_tp_post_attn_and_norms(cmd, md, i, cur_M, pl, /*need_router_norm=*/(r == 0u), msg,
                                                        moe_in_off, router_in_off);
                            if ((l.is_parallel_dense_moe || l.is_moe) && r == 0u) {
                                emit_tp_pmoe_router(cmd, md, i, cur_M, router_in_off,
                                                    rp.prefill_selection[i], rp.prefill_iota_offset, msg);
                            }
                            cmd.finalize();
                            rp.post_attn_router_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                        }
                        if (l.is_parallel_dense_moe) {
                            MultiCoreCmdBuffer cmd(md.rt->topology());
                            uint16_t msg = 0x18;
                            emit_tp_pmoe_dense_partial(cmd, md, i, cur_M, pl, msg);
                            cmd.finalize();
                            rp.dense_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                        }
                        if (l.is_parallel_dense_moe || l.is_moe) {
                            MultiCoreCmdBuffer cmd(md.rt->topology());
                            uint16_t msg = 0x18;
                            emit_tp_pmoe_post_ar_combine(cmd, md, i, cur_M, pl, msg);
                            cmd.finalize();
                            rp.combine_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                        }
                    }
                }

                if (use_c2c_prefill && n_layers > 0u &&
                    (md.g.layers[n_layers - 1u].is_parallel_dense_moe || md.g.layers[n_layers - 1u].is_moe)) {
                    MultiCoreCmdBuffer fcmd(md.rt->topology());
                    uint16_t fmsg = 0x18;
                    uint32_t fseq = 0;
                    emit_tp_pmoe_c2c_branch_ar(fcmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                               md.g.layers[n_layers - 1u], pl, ar_elems_u32, fmsg, fseq,
                                               /*skip_start_barrier=*/true,
                                               /*dense_already_reduced=*/overlap_dense_c2c);
                    emit_tp_pmoe_post_ar_combine(fcmd, md, n_layers - 1u, cur_M, pl, fmsg);
                    fcmd.finalize();
                    rp.ffn_ar_combine_cmd = detail::StaticProgram::upload(*md.rt, fcmd, sc.opt_mmap_ion);
                }
                built[r] = std::move(rp);
            });
        });

        std::vector<int32_t> chunk_pos(md0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = tok_list[idx];
            if (!md0.mrope_used) chunk_pos[idx] = md0.ctx.host_pos_buf[m];
            else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = md0.ctx.host_pos_buf[ax * g.M + m];
            }
        }

        // Dequantize embeddings ONCE on Rank 0 when mmap ION is active, then copy to Ranks 1..N-1.
        const bool reuse_r0_embd = (n_ranks >= 2u) && md0.ctx.opt_mmap_ion;
        if (reuse_r0_embd) {
            auto& sc0 = *ctx.multi_sub_ctxs[0];
            const auto& rp0 = (*plans)[0];
            sc0.ensure_ion(sc0.neuron_ion, static_cast<size_t>(rp0.total_act_bytes),
                           BackendContext::ScratchPolicy::AttentionOnly);
            write_tp_pmoe_hidden(g, md0, sc0, sc0.neuron_ion, rp0.neuron_layout.hidden, tok_list);
        }
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& rp = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, static_cast<size_t>(rp.total_act_bytes),
                          BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, rp.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            if (r == 0u) {
                if (rp.prefill_iota_offset > 0u) {
                    std::vector<uint32_t> iota(rp.max_experts);
                    for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
                    sc.ensure_ion(sc.router_ion, rp.prefill_iota_offset + iota.size() * sizeof(uint32_t));
                    sc.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), rp.prefill_iota_offset);
                } else {
                    sc.ensure_ion(sc.router_ion, static_cast<size_t>(cur_M) * rp.max_experts * sizeof(float));
                }
            }
            if (reuse_r0_embd) {
                if (r > 0u) {
                    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
                    const uint8_t* src0 = static_cast<const uint8_t*>(md0.ctx.neuron_ion.map()) +
                                          (*plans)[0].neuron_layout.hidden;
                    sc.neuron_ion.upload(src0, bytes, rp.neuron_layout.hidden);
                }
            } else {
                write_tp_pmoe_hidden(g, md0, sc, sc.neuron_ion, rp.neuron_layout.hidden, tok_list);
            }
            fill_tp_pmoe_rope_mask(*rs[r], rp.domain_rope_layouts, rp.total_rope_bytes,
                                   chunk_pos.data(), tok_list, cur_M, dom_bkts, dom_r_shifts,
                                   rp.swa_sub_domain, rp.swa_sub_M,
                                   rp.swa_sub_domain >= 0 ? &rp.swa_sub_ropes : nullptr,
                                   rp.swa_sub_domain >= 0 ? &rp.swa_sub_bkts : nullptr,
                                   rp.swa_sub_domain >= 0 ? &rp.swa_sub_r_shifts : nullptr);
        });

        auto make_attn_req = [&](size_t r, size_t li) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            const auto& rp = (*plans)[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                if (!unified && prefill_use_stride_read) {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        for (uint32_t s = 0; s < streams; ++s) {
                            const uint32_t t0 = s * total_steps + c0;
                            const uint32_t strm = (dom.n_kv_streams > 1u)
                                                      ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                                      : 0u;
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = dom.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomUnifiedWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else if (!unified) {
                    for (uint32_t s = 0; s < streams; ++s) {
                        const uint32_t t0 = s * total_steps + c0;
                        const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s;
                        const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                        req.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                        if (dom.has_owner) {
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else if (static_cast<int>(d) == rp.swa_sub_domain) {
                    req.inputs.push_back({dom.kv_buf->base_addr,
                                          make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        req.inputs.push_back({dom.kv_buf->base_addr,
                                              make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                    }
                } else {
                    const uint64_t r_shift_b = static_cast<uint64_t>(dom_r_shifts[d]) * dom.head_dim * 2ULL;
                    req.inputs.push_back({dom.kv_buf->base_addr + r_shift_b,
                                          make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        const uint64_t w_shift = all_single_contig
                                                     ? (static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq) *
                                                        dom.head_dim * 2ULL)
                                                     : 0ULL;
                        req.inputs.push_back({(dom.kv_buf->base_addr + w_shift) & ~255ULL,
                                              make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                    }
                }
            }
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (use_c2c_prefill && r == 0u) {
                req.inputs.push_back({md.pmoe_aux->aux_ion.device_addr(),
                                      make_tagged_addr(MultiDomainRequest::kTagPmoeAux, 0), 0});
                req.outputs.push_back({sc.router_ion.device_addr(),
                                       make_tagged_addr(MultiDomainRequest::kTagPmoeRouter, 0), 0});
            }
            rp.attn_cmds[li].fill_request(req);
            if (req.cdma_cmd_nums[0] > 0u) req.sccl = group.sccl_info(r);
            return req;
        };

        auto make_final_ar_req = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            const auto& rp = (*plans)[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            rp.ffn_ar_combine_cmd.fill_request(req);
            if (req.cdma_cmd_nums[0] > 0u) req.sccl = group.sccl_info(r);
            return req;
        };

        const uint64_t moe_base = (*plans)[0].neuron_layout.total_bytes;
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;
        const float* mapped_router0 =
            md0.ctx.opt_mmap_ion ? static_cast<const float*>(md0.ctx.router_ion.map()) : nullptr;

        if (use_c2c_prefill && n_layers > 0u) {
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req0 = make_attn_req(r, 0u);
                rs[r]->rt->launch_async(req0);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
        }

        for (size_t i = 0; i < n_layers; ++i) {
            if (!use_c2c_prefill) {
                // C2C=0 fallback: Attn -> Host AllReduce -> PostAttnNorms+Router
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = make_attn_req(r, i);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                if (!ffn_only) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, static_cast<size_t>(pl.neuron.proj_tmp), ar_elems);
                }
                for (size_t r = 0; r < n_ranks; ++r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    MultiFullnetRequest req;
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    if (r == 0u) {
                        req.inputs.push_back({md0.pmoe_aux->aux_ion.device_addr(),
                                              make_tagged_addr(MultiDomainRequest::kTagPmoeAux, 0), 0});
                        req.outputs.push_back({sc.router_ion.device_addr(),
                                               make_tagged_addr(MultiDomainRequest::kTagPmoeRouter, 0), 0});
                    }
                    (*plans)[r].post_attn_router_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    sc.stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            }

            if (!g.layers[i].is_parallel_dense_moe && !g.layers[i].is_moe) {
                if (use_c2c_prefill && i + 1u < n_layers) {
                    for (size_t r = 0; r < n_ranks; ++r) {
                        MultiFullnetRequest nreq = make_attn_req(r, i + 1u);
                        rs[r]->rt->launch_async(nreq);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                    for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                }
                continue;
            }

            // Launch DenseBranch_i ASYNC on all ranks immediately while CPU computes shared routing & Wave-0 JIT!
            if (g.layers[i].is_parallel_dense_moe) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    MultiFullnetRequest req;
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    (*plans)[r].dense_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    sc.stats.multi_fullnet_launches++;
                }
            }

            // Host routes ONCE from Rank 0's router output (guaranteed identical across all ranks)
            const auto& moe0 = tp_layer_moe_ref(md0.g.layers[i]);
            const auto& ao0 = md0.pmoe_aux->layers[i];
            const uint32_t select_k = (*plans)[0].prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? (2u * select_k + 1u) : moe0.n_experts);
            const float* scores_ptr = nullptr;
            if (mapped_router0) {
                md0.ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router0;
            } else {
                host_router_scores.resize(sc_cnt);
                md0.ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }
            MoeRoutingParams rp_cfg;
            rp_cfg.n_experts = moe0.n_experts;
            rp_cfg.top_k = moe0.top_k;
            rp_cfg.gating_func = moe0.gating_func;
            rp_cfg.normalize_weights = moe0.normalize_weights;
            rp_cfg.norm_eps = moe0.norm_eps;
            rp_cfg.clamp_min = moe0.clamp_min;
            rp_cfg.weights_scale = moe0.weights_scale;
            const bool npu_gated = (rp_cfg.gating_func == MoeGatingFunc::Softmax ||
                                    rp_cfg.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = ao0.exp_probs_b_host.empty() ? nullptr : ao0.exp_probs_b_host.data();
            const float* dscale_ptr = ao0.down_exps_scale_host.empty() ? nullptr : ao0.down_exps_scale_host.data();
            MoeRouteResult route = select_k
                                       ? moe_route_selected(scores_ptr, cur_M, rp_cfg, 2048u, dscale_ptr)
                                       : moe_route_tokens(scores_ptr, cur_M, rp_cfg, npu_gated, bias_ptr, 2048u, dscale_ptr);

            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            const bool use_split_pool = (n_ranks >= 2u) && !env_flag("CV84X6_NO_TP_SPLIT_POOL");
            group.parallel_run([&](size_t r) {
                MoeWorkerPoolSlotGuard pool_guard(static_cast<uint32_t>(r & 1u), use_split_pool);
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& md = *rs[r];
                auto& rp = (*plans)[r];
                const auto& l = md.g.layers[i];
                const auto& moe = tp_layer_moe_ref(l);
                const auto& mw = md.pmoe_w[i];

                uint64_t moe_in_off = pl.neuron.norm;
                if (l.is_parallel_dense_moe) {
                    const auto& pm = l.parallel_moe;
                    moe_in_off = pl.neuron.hidden;
                    if (pm.moe_pre_norm_w != nullptr) {
                        moe_in_off = (pm.moe_pre_norm_w == pm.dense_pre_norm_w &&
                                      pm.moe_pre_norm_eps == pm.dense_pre_norm_eps)
                                         ? pl.neuron.norm
                                         : pl.off_moe_norm;
                    }
                }
                MoeFfnPrefillConfig pc;
                pc.M = cur_M;
                pc.hidden_size = g.hidden_size;
                pc.ffn_exp_size = moe.ffn_exp_size;
                pc.group_size = mw.group_size;
                pc.gate_bits = mw.gate_bits;
                pc.up_bits = mw.up_bits;
                pc.down_bits = mw.down_bits;
                pc.gate_sym_zp = mw.gate_sym_zp;
                pc.up_sym_zp = mw.up_sym_zp;
                pc.down_sym_zp = mw.down_sym_zp;
                pc.tag_weights = kTagLayerWeights;
                pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
                pc.base_up_w = mw.up_w; pc.base_up_q = mw.up_q; pc.stride_up = mw.stride_up;
                pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
                pc.gate_sliced = mw.gate_sliced;
                pc.up_sliced = mw.up_sliced;
                pc.down_sliced = mw.down_sliced;
                pc.has_shared_expert = false;
                pc.emit_shared_expert = false;
                pc.tag_act = kTagActNeuron;
                pc.offset_norm_x = moe_in_off;
                pc.offset_hidden = pl.off_moe_out;
                pc.offset_packed_in = moe_base + pl.moe_scratch.packed_in;
                pc.offset_packed_swiglu = moe_base + pl.moe_scratch.packed_swiglu;
                pc.offset_packed_out = moe_base + pl.moe_scratch.packed_out;
                if (vec_s4 && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                    upload_moe_routes(sc, route, moe_base, pl.moe_scratch, pc);
                }
                pc.vectorize_scatter_64lane = vec_s4;
                pc.cross_bucket_zero_bubble = cb_zb;
                pc.fuse_residual_add = false;
                pc.emit_start_barrier = false;
                pc.emit_end_barrier = true;
                pc.base_msg_id = 0x18;
                bind_tp_pmoe_exps_bias(md.wbuf0, moe, r, pc);

                if (do_wave_split) {
                    const uint32_t split_idx = static_cast<uint32_t>(
                        std::max<size_t>(2u, route.buckets.size() / wave_div));
                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u;
                    w0.bucket_end = split_idx;
                    w0.emit_stage1_gather = true;
                    w0.emit_stage4_scatter = false;

                    MultiFullnetRequest req0;
                    assemble_tp_pmoe_wave(sc, md.rt, md.wbuf0, group, r, 0, rp.moe_cdma_ion[0],
                                          w0, route, rank_moe_cmds[r], req0);
                    md.rt->launch_async(req0);
                    sc.stats.multi_fullnet_launches++;

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = split_idx;
                    w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                    w1.emit_stage1_gather = false;
                    w1.emit_stage4_scatter = true;
                    if (rp.overlap_dense_c2c && l.is_parallel_dense_moe) {
                        w1.overlap_c2c_ar_elems = ar_elems_u32;
                        w1.overlap_c2c_ar_tag = kTagActNeuron;
                        w1.overlap_c2c_ar_offset = pl.off_dense_out;
                        w1.overlap_c2c_ar_seq_base = 0u;
                    }

                    MultiFullnetRequest req1;
                    assemble_tp_pmoe_wave(sc, md.rt, md.wbuf0, group, r, 1, rp.moe_cdma_ion[1],
                                          w1, route, rank_moe_cmds[r], req1);
                    md.rt->launch_async(req1);
                    sc.stats.multi_fullnet_launches++;
                } else {
                    if (rp.overlap_dense_c2c && l.is_parallel_dense_moe) {
                        pc.overlap_c2c_ar_elems = ar_elems_u32;
                        pc.overlap_c2c_ar_tag = kTagActNeuron;
                        pc.overlap_c2c_ar_offset = pl.off_dense_out;
                        pc.overlap_c2c_ar_seq_base = 0u;
                    }
                    const int slot = static_cast<int>(i & 1u);
                    MultiFullnetRequest mreq;
                    assemble_tp_pmoe_wave(sc, md.rt, md.wbuf0, group, r, slot, rp.moe_cdma_ion[slot],
                                          pc, route, rank_moe_cmds[r], mreq);
                    md.rt->launch_async(mreq);
                    sc.stats.multi_fullnet_launches++;
                }

                if (use_c2c_prefill) {
                    if (i + 1u < n_layers) {
                        MultiFullnetRequest nreq = make_attn_req(r, i + 1u);
                        md.rt->launch_async(nreq);
                        sc.stats.multi_fullnet_launches++;
                    } else {
                        MultiFullnetRequest freq = make_final_ar_req(r);
                        md.rt->launch_async(freq);
                        sc.stats.multi_fullnet_launches++;
                    }
                }
            });

            if (use_c2c_prefill) {
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            } else {
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                // C2C=0 fallback: Host AllReduce branch output(s) + post-AR combine across all ranks
                if (g.layers[i].is_parallel_dense_moe) {
                    do_tp_pmoe_branch_allreduce(ctx.multi_link, ar_bufs, pl, cur_M, g.hidden_size);
                } else {
                    allreduce_same_off(ctx.multi_link, ar_bufs, static_cast<size_t>(pl.off_moe_out), ar_elems);
                }
                for (size_t r = 0; r < n_ranks; ++r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    MultiFullnetRequest req;
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    (*plans)[r].combine_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    sc.stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            }
        }

        // Collect output hidden states from rank 0
        if ((g.has_output_norm || g.has_lm_head) && !ctx.pending_hidden_bf16.empty()) {
            const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
            const uint8_t* m0 = md0.ctx.opt_mmap_ion ? static_cast<const uint8_t*>(md0.ctx.neuron_ion.map()) : nullptr;
            auto dl = [&](uint32_t local_idx, void* dst) {
                const uint64_t off = pl.neuron.hidden + static_cast<uint64_t>(local_idx) * row_bytes;
                if (m0) {
                    md0.ctx.neuron_ion.invalidate(off, row_bytes);
                    std::memcpy(dst, m0 + off, row_bytes);
                } else {
                    md0.ctx.neuron_ion.download(dst, row_bytes, off);
                }
            };
            if (want_all) {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    dl(i, ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size);
                }
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs && oi < md0.ctx.host_outids_buf.size(); ++oi) {
                    const int32_t tgt = md0.ctx.host_outids_buf[oi];
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        if (static_cast<int32_t>(tok_list[i]) == tgt) {
                            dl(i, ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size);
                            break;
                        }
                    }
                }
            }
        }
    }

    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r]->wbuf0;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
            gathered.resize(static_cast<size_t>(head_rows) * g.hidden_size);
            for (uint32_t oi = 0; oi < head_rows; ++oi) {
                const uint32_t tok = static_cast<uint32_t>(md0.ctx.host_outids_buf[oi]);
                std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
            head_in = gathered.data();
        }
        run_tp_sharded_prefill_head(ctx, group, g, rank_g, rwbufs, head_in, head_rows, /*is_moe_head=*/false);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif

} // namespace cv84x6::backend
