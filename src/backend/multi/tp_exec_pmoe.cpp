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
    uint16_t m = msg;
    msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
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
                           const std::vector<uint32_t>& dom_bkts, uint32_t fa_n_streams,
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
                                 const TpPmoeLayout& pl, uint16_t& msg,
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
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }

    if (pm.moe.has_router_pre_norm) {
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
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = adv_tp_pmoe_msg(msg);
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
                            uint32_t cur_M, const std::vector<uint32_t>& dom_bkts) {
    auto& sc = md.ctx;
    auto fill_into = [&](uint8_t* base) {
        for (size_t d = 0; d < md.domains.size(); ++d) {
            const auto& dom = md.domains[d];
            const auto& rl = dom_ropes[d];
            auto* cos_p = reinterpret_cast<float*>(base + rl.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base + rl.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base + rl.mask_off);
            if (dom.has_rope) {
                if (sc.opt_incr_rope && !md.mrope_used) {
                    compute_ggml_rope_cos_sin_fast(dom.rope_table, pos_ptr, cur_M, cos_p, sin_p);
                } else {
                    const float* ff = dom.freq_factors.empty() ? nullptr : dom.freq_factors.data();
                    compute_ggml_rope_cos_sin(dom.rope, pos_ptr, ff, cur_M, dom.head_dim, cos_p, sin_p);
                }
            }
            const uint32_t bkt = dom_bkts[d];
            const uint32_t src_cols = dom.full_mask_cols;
            const auto& m_f16 = dom.full_mask_f16;
            const bool has_kvr = dom.has_full_kv_rows;
            const auto& kvr = dom.full_kv_rows;
            const uint32_t kvr_slices = dom.full_kv_rows_slices;
            if (!m_f16.empty() && src_cols > 0) {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    const uint32_t src_row = tok_list[idx];
                    float* dst = mask_p + static_cast<size_t>(idx) * bkt;
                    const uint16_t* src = m_f16.data() + static_cast<size_t>(src_row) * src_cols;
                    const uint32_t copy_n = std::min(bkt, src_cols);
                    for (uint32_t c = 0; c < copy_n; ++c) dst[c] = f16_to_f32(src[c]);
                    for (uint32_t c = copy_n; c < bkt; ++c) dst[c] = -1e9f;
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
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    const int32_t kp = dom.has_owner
                                           ? static_cast<int32_t>(dom.k_idxs[tok_list[idx]] % dom.max_seq)
                                           : pos_ptr[idx];
                    float* dst = mask_p + static_cast<size_t>(idx) * bkt;
                    for (uint32_t c = 0; c < bkt; ++c) {
                        dst[c] = (static_cast<int32_t>(c) <= kp) ? 0.0f : -1e9f;
                    }
                }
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

void assemble_tp_pmoe_wave(BackendContext& sc, BareRuntime* rt, BufferContext* wbuf, int buf_slot,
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

                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& l = md.g.layers[i];
                    TransformerLayerConfig tcfg;
                    fill_tp_pmoe_attn_cfg(md, r, ffn_only, i, 1u, pl.neuron, dom_ropes, dom_bkts, 1u,
                                          false, false, false, no_runs, dom_sub256,
                                          /*skip_start_barrier=*/(i > 0u || include_embd_norm),
                                          /*skip_post_attn_res_norm=*/true, tcfg);
                    emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                    if (!ffn_only) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                      kTagActNeuron, pl.neuron.proj_tmp, pl.neuron.proj_tmp,
                                                      ar_elems, msg, c2c_seq);
                    }
                    uint64_t moe_in_off = 0, router_in_off = 0;
                    emit_tp_post_attn_and_norms(cmd, md, i, 1u, pl, msg, moe_in_off, router_in_off);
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

                    if (l.is_parallel_dense_moe) {
                        if (pl.contiguous_ar_pair) {
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                          kTagActNeuron, pl.off_dense_out, pl.off_dense_out,
                                                          2u * ar_elems, msg, c2c_seq);
                        } else {
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                          kTagActNeuron, pl.off_dense_out, pl.off_dense_out,
                                                          ar_elems, msg, c2c_seq);
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                          kTagActNeuron, pl.off_moe_out, pl.off_moe_out,
                                                          ar_elems, msg, c2c_seq);
                        }
                    } else {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r), c2c_topo,
                                                      kTagActNeuron, pl.off_moe_out, pl.off_moe_out,
                                                      ar_elems, msg, c2c_seq);
                    }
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
                                   sc.host_pos_buf.data(), all_toks, 1u, dom_bkts);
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
    // General Path 2: TP=2/4 Parallel-Dense-MoE (C2C=0 Decode M>=1, CB B=2..8, & Prefill M>8)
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

    const uint32_t unified_cap = static_cast<uint32_t>(
        std::clamp(env_int("CV84X6_PMOE_PREFILL_CHUNK", 1024), 64, 2048));
    const uint32_t chunk_cap = unified ? unified_cap : std::max<uint32_t>(1u, 512u / md0.graph_fa_streams);
    const uint32_t total_steps = unified ? g.M : (g.M / md0.graph_fa_streams);
    const uint32_t streams = unified ? 1u : md0.graph_fa_streams;
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");

    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;

    std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
    rank_moe_cmds.reserve(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r]->rt->topology());
    std::vector<float> host_router_scores;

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

        const auto dom_bkts = md0.compute_dom_buckets(tok_list, false, /*use_256_align=*/unified);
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

        const TpPmoeLayout pl = plan_tp_pmoe_layout(md0, cur_M, /*is_prefill=*/(cur_M > 8u));
        std::vector<RopeMaskLayout> dom_ropes(md0.domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(cur_M, md0.domains[d].rotary_dim, dom_bkts[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            dom_ropes[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }

        const uint32_t fa_streams = unified ? 1u : streams;
        const bool per_token_write = (!unified && streams > 1u);
        const bool per_stream_read = (!unified && !prefill_use_stride_read);
        const bool use_stride_read = (!unified && prefill_use_stride_read);

        struct RankChunkProgs {
            std::vector<detail::StaticProgram> attn_cmds;
            std::vector<detail::StaticProgram> post_attn_router_cmds;
            std::vector<detail::StaticProgram> dense_cmds;
            std::vector<detail::StaticProgram> combine_cmds;
        };
        std::vector<RankChunkProgs> rprogs(n_ranks);

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            auto& rp = rprogs[r];
            rp.attn_cmds.resize(n_layers);
            rp.post_attn_router_cmds.resize(n_layers);
            rp.dense_cmds.resize(n_layers);
            rp.combine_cmds.resize(n_layers);

            for (size_t i = 0; i < n_layers; ++i) {
                const auto& l = md.g.layers[i];
                // 1. Attn command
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
                    TransformerLayerConfig tcfg;
                    fill_tp_pmoe_attn_cfg(md, r, ffn_only, i, cur_M, pl.neuron, dom_ropes, dom_bkts, fa_streams,
                                          per_token_write, per_stream_read, use_stride_read, dom_runs, dom_sub256,
                                          /*skip_start_barrier=*/(i == 0u && include_embd_norm),
                                          /*skip_post_attn_res_norm=*/true, tcfg);
                    emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                    cmd.finalize();
                    rp.attn_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                }
                // 2. Post-Attn residual + norms (+ Router on Rank 0)
                {
                    MultiCoreCmdBuffer cmd(md.rt->topology());
                    uint16_t msg = 0x18;
                    uint64_t moe_in_off = 0, router_in_off = 0;
                    emit_tp_post_attn_and_norms(cmd, md, i, cur_M, pl, msg, moe_in_off, router_in_off);
                    if ((l.is_parallel_dense_moe || l.is_moe) && r == 0u) {
                        const auto& moe = tp_layer_moe_ref(l);
                        const auto& ao = md.pmoe_aux->layers[i];
                        MoeRouterConfig rc;
                        rc.M = cur_M;
                        rc.hidden_size = g.hidden_size;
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
                        rc.emit_end_barrier = true;
                        rc.barrier_msg_id = adv_tp_pmoe_msg(msg);
                        emit_moe_router_4core(cmd, rc);
                    }
                    cmd.finalize();
                    rp.post_attn_router_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                }
                if (l.is_parallel_dense_moe) {
                    // 3. Partial DenseBranch (no dense_post_norm)
                    {
                        MultiCoreCmdBuffer cmd(md.rt->topology());
                        uint16_t msg = 0x18;
                        emit_tp_pmoe_dense_partial(cmd, md, i, cur_M, pl, msg);
                        cmd.finalize();
                        rp.dense_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                    }
                }
                if (l.is_parallel_dense_moe || l.is_moe) {
                    // 4. Post-AR Combine (or simple residual add for pure sparse MoE)
                    {
                        MultiCoreCmdBuffer cmd(md.rt->topology());
                        uint16_t msg = 0x18;
                        emit_tp_pmoe_post_ar_combine(cmd, md, i, cur_M, pl, msg);
                        cmd.finalize();
                        rp.combine_cmds[i] = detail::StaticProgram::upload(*md.rt, cmd, sc.opt_mmap_ion);
                    }
                }
            }
        });

        std::vector<int32_t> chunk_pos(md0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = tok_list[idx];
            if (!md0.mrope_used) chunk_pos[idx] = md0.ctx.host_pos_buf[m];
            else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = md0.ctx.host_pos_buf[ax * g.M + m];
            }
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            sc.ensure_ion(sc.neuron_ion, static_cast<size_t>(pl.total_act_bytes),
                          BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, rope_cursor, BackendContext::ScratchPolicy::AttentionOnly);
            if (r == 0u) {
                sc.ensure_ion(sc.router_ion, static_cast<size_t>(cur_M) * md0.max_experts * sizeof(float));
            }
            write_tp_pmoe_hidden(g, md0, sc, sc.neuron_ion, pl.neuron.hidden, tok_list);
            fill_tp_pmoe_rope_mask(*rs[r], dom_ropes, rope_cursor, chunk_pos.data(), tok_list, cur_M, dom_bkts);
        });

        auto make_attn_req = [&](size_t r, size_t li) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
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
                } else {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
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
            rprogs[r].attn_cmds[li].fill_request(req);
            return req;
        };

        const uint64_t moe_base = pl.neuron.total_bytes;
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;
        const float* mapped_router0 =
            md0.ctx.opt_mmap_ion ? static_cast<const float*>(md0.ctx.router_ion.map()) : nullptr;

        for (size_t i = 0; i < n_layers; ++i) {
            // 1. Attention across all ranks
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req = make_attn_req(r, i);
                rs[r]->rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            if (!ffn_only) {
                allreduce_same_off(ctx.multi_link, ar_bufs, static_cast<size_t>(pl.neuron.proj_tmp), ar_elems);
            }

            // 2. Post-attn residual + norms + Router (on Rank 0)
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
                rprogs[r].post_attn_router_cmds[i].fill_request(req);
                rs[r]->rt->launch_async(req);
                sc.stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();

            if (!g.layers[i].is_parallel_dense_moe && !g.layers[i].is_moe) continue;

            // 3. Launch DenseBranch_i ASYNC on all ranks while CPU computes shared routing!
            if (g.layers[i].is_parallel_dense_moe) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    MultiFullnetRequest req;
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    rprogs[r].dense_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    sc.stats.multi_fullnet_launches++;
                }
            }

            const auto& moe0 = tp_layer_moe_ref(md0.g.layers[i]);
            const auto& ao0 = md0.pmoe_aux->layers[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * moe0.n_experts;
            const float* scores_ptr = nullptr;
            if (mapped_router0) {
                md0.ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router0;
            } else {
                host_router_scores.resize(sc_cnt);
                md0.ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }
            MoeRoutingParams rp;
            rp.n_experts = moe0.n_experts;
            rp.top_k = moe0.top_k;
            rp.gating_func = moe0.gating_func;
            rp.normalize_weights = moe0.normalize_weights;
            rp.norm_eps = moe0.norm_eps;
            rp.clamp_min = moe0.clamp_min;
            rp.weights_scale = moe0.weights_scale;
            const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                    rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = ao0.exp_probs_b_host.empty() ? nullptr : ao0.exp_probs_b_host.data();
            const float* dscale_ptr = ao0.down_exps_scale_host.empty() ? nullptr : ao0.down_exps_scale_host.data();
            MoeRouteResult route = moe_route_tokens(scores_ptr, cur_M, rp, npu_gated, bias_ptr, 2048u, dscale_ptr);

            // 4. Sharded MoE FFN across all ranks (queued behind async dense_cmds[i]!)
            std::vector<MultiFullnetRequest> moe_reqs(n_ranks);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& md = *rs[r];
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

                assemble_tp_pmoe_wave(sc, md.rt, md.wbuf0, static_cast<int>(i & 1u),
                                      pc, route, rank_moe_cmds[r], moe_reqs[r]);
            });
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r]->rt->launch_async(moe_reqs[r]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();

            // 5. AllReduce branch output(s) + post-AR combine across all ranks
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
                rprogs[r].combine_cmds[i].fill_request(req);
                rs[r]->rt->launch_async(req);
                sc.stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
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
