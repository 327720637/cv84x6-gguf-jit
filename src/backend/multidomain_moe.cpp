#include "multidomain_request.hpp"
#include "moe/ops.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

namespace {

inline uint16_t advance_pmoe_msg(uint16_t& msg) {
    uint16_t m = msg;
    msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
    return m;
}

void bind_pmoe_linear_w(BufferContext* wbuf0, const ggml_tensor* t,
                        uint64_t& ow, uint64_t& oq, uint32_t& bits, uint32_t& gs, uint16_t& sym_zp) {
    if (!t) throw std::runtime_error("cv84x6-ggml-pmoe: null linear weight");
    if (t->type == GGML_TYPE_BF16) {
        ow = wbuf0->offset_of(t);
        oq = 0;
        bits = 16u;
        gs = 32u;
        sym_zp = 0;
        return;
    }
    BufferContext* tb = nullptr;
    RepackedTensorInfo mi;
    if (!resolve_weight_meta(t, tb, mi)) {
        throw std::runtime_error("cv84x6-ggml-pmoe: missing repacked weight meta");
    }
    ow = mi.w_offset;
    oq = mi.q_offset;
    bits = mi.weight_bits;
    gs = mi.group_size;
    sym_zp = mi.sym_zp_bf16;
}

bool check_pmoe_layers_valid(const MatchedLlmGraph& g) {
    if ((g.hidden_size % 64u) != 0u) return false;
    for (const auto& l : g.layers) {
        if (l.is_parallel_dense_moe) {
            const auto& pm = l.parallel_moe;
            if (!pm.dense_gate_w || !pm.dense_up_w || !pm.dense_down_w) return false;
            if (pm.dense_ffn_size == 0u || (pm.dense_ffn_size % 64u) != 0u) return false;
            if (pm.moe.ffn_exp_size == 0u || (pm.moe.ffn_exp_size % 64u) != 0u) return false;
            if (pm.moe.n_experts < 4u || pm.moe.top_k == 0u || pm.moe.top_k > pm.moe.n_experts) return false;
            if (pm.moe.has_shared_expert || pm.moe.is_non_gated_relu_sqr) return false;
        } else if (l.is_moe) {
            if (l.moe.ffn_exp_size == 0u || (l.moe.ffn_exp_size % 64u) != 0u) return false;
            if (l.moe.n_experts < 4u || l.moe.top_k == 0u || l.moe.top_k > l.moe.n_experts) return false;
            if (l.moe.has_shared_expert || l.moe.is_non_gated_relu_sqr) return false;
        }
    }
    return true;
}

inline const MatchedMoeFfn& layer_moe_ref(const MatchedLlmLayer& l) {
    return l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
}

template <typename MoeCfg>
void bind_pmoe_exps_bias(BufferContext* wbuf0, const MatchedMoeFfn& moe, MoeCfg& cfg) {
    cfg.glu_act = moe.glu_act;
    cfg.glu_alpha = moe.glu_alpha;
    cfg.glu_limit = moe.glu_limit;
    if (moe.gate_up_exps_b) {
        cfg.has_gate_exps_bias = true;
        cfg.has_up_exps_bias = true;
        cfg.tag_exps_bias = kTagLayerWeights;
        cfg.offset_gate_exps_bias = wbuf0->offset_of(moe.gate_up_exps_b);
        cfg.offset_up_exps_bias = cfg.offset_gate_exps_bias + static_cast<uint64_t>(moe.ffn_exp_size) * 4ULL;
        cfg.gate_exps_bias_stride = static_cast<uint64_t>(moe.ffn_exp_size) * 8ULL;
        cfg.up_exps_bias_stride = static_cast<uint64_t>(moe.ffn_exp_size) * 8ULL;
    } else {
        if (moe.gate_exps_b) {
            cfg.has_gate_exps_bias = true;
            cfg.tag_exps_bias = kTagLayerWeights;
            cfg.offset_gate_exps_bias = wbuf0->offset_of(moe.gate_exps_b);
        }
        if (moe.up_exps_b) {
            cfg.has_up_exps_bias = true;
            cfg.tag_exps_bias = kTagLayerWeights;
            cfg.offset_up_exps_bias = wbuf0->offset_of(moe.up_exps_b);
        }
    }
    if (moe.down_exps_b) {
        cfg.has_down_exps_bias = true;
        cfg.tag_exps_bias = kTagLayerWeights;
        cfg.offset_down_exps_bias = wbuf0->offset_of(moe.down_exps_b);
    }
}

using DomSub256Vec = std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>>;

struct PmoeLayout {
    NeuronLayout neuron;
    MoeScratchLayout moe_scratch;
    uint64_t off_dense_act = 0;
    uint64_t off_dense_out = 0;
    uint64_t off_moe_norm = 0;
    uint64_t off_router_in = 0;
    uint64_t off_moe_out = 0;
    uint64_t total_act_bytes = 0;
    bool dense_fused_glu = false;
};

PmoeLayout plan_pmoe_layout(const MultiDomainRequest& req, uint32_t M, bool is_prefill) {
    PmoeLayout out;
    out.dense_fused_glu = req.ctx.opt_fused_swiglu &&
        std::all_of(req.g.layers.begin(), req.g.layers.end(), [](const auto& l) {
            if (l.is_parallel_dense_moe) {
                return l.parallel_moe.dense_gate_w && l.parallel_moe.dense_up_w &&
                       ggml_is_quantized(l.parallel_moe.dense_gate_w->type) &&
                       ggml_is_quantized(l.parallel_moe.dense_up_w->type);
            }
            if (l.is_moe) return true;
            return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) && ggml_is_quantized(l.w_up->type);
        });
    const uint32_t eff_max_ffn = std::max<uint32_t>(req.max_ffn, 64u);
    out.neuron = plan_neuron_layout(
        M, req.g.hidden_size, eff_max_ffn,
        req.max_n_heads ? req.max_n_heads : 8u,
        req.max_n_kv_heads ? req.max_n_kv_heads : 1u,
        req.max_head_dim ? req.max_head_dim : 256u,
        req.any_attn_gate,
        /*gdn=*/0u, 0u, 0u,
        /*allocate_gate_up=*/!out.dense_fused_glu,
        req.any_sep_attn_gate,
        0u, 0u, false, req.any_fused_qkv);
    out.moe_scratch = plan_moe_scratch_layout(
        M, req.g.hidden_size, req.max_ffn_exp, req.max_top_k, 0u,
        /*reuse_input_rows=*/is_prefill);

    uint64_t cur = align_up_sz(static_cast<size_t>(out.neuron.total_bytes + out.moe_scratch.total_bytes), 4096u);
    if (req.g.has_parallel_dense_moe) {
        const size_t h_bytes = align_up_sz(static_cast<size_t>(M) * req.g.hidden_size * sizeof(uint16_t), 256u);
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
    }
    out.total_act_bytes = align_up_sz(static_cast<size_t>(cur), 4096u);
    return out;
}

void fill_pmoe_attn_tcfg(const MultiDomainRequest& req, size_t i, uint32_t M,
                         const NeuronLayout& nlayout, const std::vector<RopeMaskLayout>& dom_ropes,
                         const std::vector<uint32_t>& dom_bkts, uint32_t fa_n_streams,
                         bool per_token_write, bool per_stream_read, bool use_stride_read,
                         const std::vector<std::vector<KvWriteRun>>& dom_write_runs,
                         const DomSub256Vec& dom_sub256,
                         bool skip_start_barrier, bool& out_manual_res_norm,
                         TransformerLayerConfig& tcfg) {
    const auto& l = req.g.layers[i];
    const uint32_t d = req.layer_domain[i];
    const auto& dom = req.domains[d];
    const bool is_any_moe = l.is_parallel_dense_moe || l.is_moe;

    LayerQuantSpec qs;
    LayerWeightOffsets woff;
    woff.attn_norm_w = req.wbuf0->offset_of(l.attn_norm_w);
    if (l.attn_post_norm_w) woff.attn_post_norm_w = req.wbuf0->offset_of(l.attn_post_norm_w);

    const ggml_tensor* ffn_pre_w = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_w : l.ffn_norm_w;
    const float ffn_pre_eps = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_eps : l.ffn_norm_eps;
    out_manual_res_norm = (l.is_parallel_dense_moe &&
                           (ffn_pre_w == nullptr || ffn_pre_eps != l.attn_norm_eps)) ||
                          (l.is_moe && (ffn_pre_w == nullptr || ffn_pre_eps != l.attn_norm_eps));
    if (ffn_pre_w) woff.ffn_norm_w = req.wbuf0->offset_of(ffn_pre_w);
    if (!is_any_moe) {
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = req.wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = req.wbuf0->offset_of(l.out_scale);
    }

    if (l.wqkv != nullptr) {
        bind_pmoe_linear_w(req.wbuf0, l.wqkv, woff.q_w, woff.q_q, qs.q_bits, qs.group_size, qs.q_sym_zp);
        if (l.wqkv_b) woff.q_b = req.wbuf0->offset_of(l.wqkv_b);
    } else {
        bind_pmoe_linear_w(req.wbuf0, l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.group_size, qs.q_sym_zp);
        if (!l.kv_shared) {
            bind_pmoe_linear_w(req.wbuf0, l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.group_size, qs.k_sym_zp);
            if (!l.k_eq_v) {
                bind_pmoe_linear_w(req.wbuf0, l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.group_size, qs.v_sym_zp);
            }
        }
    }
    if (l.attn_output_gate && l.attn_gate_w != nullptr) {
        bind_pmoe_linear_w(req.wbuf0, l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                           qs.attn_gate_bits, qs.group_size, qs.attn_gate_sym_zp);
        if (l.attn_gate_b) woff.attn_gate_b = req.wbuf0->offset_of(l.attn_gate_b);
    }
    bind_pmoe_linear_w(req.wbuf0, l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.group_size, qs.o_sym_zp);
    if (!is_any_moe) {
        bind_pmoe_linear_w(req.wbuf0, l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.group_size, qs.gate_sym_zp);
        bind_pmoe_linear_w(req.wbuf0, l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.group_size, qs.up_sym_zp);
        bind_pmoe_linear_w(req.wbuf0, l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.group_size, qs.down_sym_zp);
    }
    if (l.q_norm_w) woff.q_norm_w = req.wbuf0->offset_of(l.q_norm_w);
    if (l.k_norm_w) woff.k_norm_w = req.wbuf0->offset_of(l.k_norm_w);
    if (l.wqkv == nullptr) {
        if (l.wq_b) woff.q_b = req.wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = req.wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = req.wbuf0->offset_of(l.wv_b);
    }
    if (l.wo_b) woff.o_b = req.wbuf0->offset_of(l.wo_b);
    if (l.attn_sinks) woff.attn_sinks = req.wbuf0->offset_of(l.attn_sinks);

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = dom_bkts[d];
    tcfg.max_seq = dom.max_seq;
    tcfg.hidden_size = req.g.hidden_size;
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
    tcfg.has_o_bias = (l.wo_b != nullptr);
    tcfg.has_attn_sinks = (l.attn_sinks != nullptr);
    tcfg.attn_output_gate = l.attn_output_gate;
    tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
    tcfg.attn_output_gate_per_head = (l.attn_output_gate && l.attn_output_gate_per_head);
    tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
    tcfg.skip_start_barrier = skip_start_barrier;
    tcfg.skip_post_attn_res_norm = out_manual_res_norm;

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

    tcfg.use_multi_proj = req.ctx.opt_multi_proj;
    tcfg.use_fused_swiglu = req.ctx.opt_fused_swiglu;
    tcfg.use_fused_res_norm = req.ctx.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = req.ctx.opt_k_outer;
    tcfg.quant = qs;
    tcfg.neuron = nlayout;
    tcfg.rope_mask = dom_ropes[d];
    tcfg.weights = woff;
    tcfg.kv_k_layer_offset = dom.kv_buf->offset_of(l.k_cache);
    tcfg.kv_v_layer_offset = dom.kv_buf->offset_of(l.v_cache);
}

void emit_pmoe_attn_stage(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& req, size_t i, uint32_t M,
                          const PmoeLayout& pl, const TransformerLayerConfig& tcfg, bool manual_res_norm,
                          uint16_t& msg) {
    emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
    if (!manual_res_norm) return;

    const auto& l = req.g.layers[i];
    const ggml_tensor* ffn_pre_w = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_w : l.ffn_norm_w;
    const float ffn_pre_eps = l.is_parallel_dense_moe ? l.parallel_moe.dense_pre_norm_eps : l.ffn_norm_eps;
    if (l.attn_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = req.g.hidden_size;
        rn.eps = (l.attn_post_norm_eps > 0.0f) ? l.attn_post_norm_eps : l.attn_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.proj_tmp;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = req.wbuf0->offset_of(l.attn_post_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = pl.neuron.proj_tmp;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }
    if (ffn_pre_w) {
        ResidualRmsNormConfig rrn;
        rrn.M = M;
        rrn.hidden = req.g.hidden_size;
        rrn.eps = ffn_pre_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = pl.neuron.hidden;
        rrn.offset_b = pl.neuron.proj_tmp;
        rrn.offset_weight = req.wbuf0->offset_of(ffn_pre_w);
        rrn.offset_hidden_out = pl.neuron.hidden;
        rrn.offset_norm_out = pl.neuron.norm;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        ResidualAddConfig add;
        add.M = M;
        add.hidden = req.g.hidden_size;
        add.tag_a = kTagActNeuron;
        add.tag_b = kTagActNeuron;
        add.tag_output = kTagActNeuron;
        add.offset_a = pl.neuron.hidden;
        add.offset_b = pl.neuron.proj_tmp;
        add.offset_output = pl.neuron.hidden;
        add.emit_end_barrier = true;
        add.barrier_msg_id = advance_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }
}

void emit_pmoe_dense_branch(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& req, size_t i, uint32_t M,
                            const PmoeLayout& pl, uint16_t& msg) {
    const auto& pm = req.g.layers[i].parallel_moe;
    const uint64_t dense_in = pm.dense_pre_norm_w ? pl.neuron.norm : pl.neuron.hidden;

    uint64_t gw = 0, gq = 0, uw = 0, uq = 0, dw = 0, dq = 0;
    uint32_t gbits = 4, ubits = 4, dbits = 4, ggs = 32, ugs = 32, dgs = 32;
    uint16_t gzp = 0, uzp = 0, dzp = 0;
    bind_pmoe_linear_w(req.wbuf0, pm.dense_gate_w, gw, gq, gbits, ggs, gzp);
    bind_pmoe_linear_w(req.wbuf0, pm.dense_up_w, uw, uq, ubits, ugs, uzp);
    bind_pmoe_linear_w(req.wbuf0, pm.dense_down_w, dw, dq, dbits, dgs, dzp);

    if (pl.dense_fused_glu && gbits < 16u && ubits < 16u && ggs == ugs) {
        Dq2FusedSwiGluConfig fsg;
        fsg.M = M;
        fsg.K = req.g.hidden_size;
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
        cmd.emit_all_cores_barrier(advance_pmoe_msg(msg));
    } else {
        auto emit_proj = [&](uint64_t ow, uint64_t oq, uint32_t bits, uint32_t gs, uint16_t zp, uint64_t out_off) {
            if (bits == 16u) {
                Bf16MatMulConfig mm;
                mm.M = M;
                mm.K = req.g.hidden_size;
                mm.N = pm.dense_ffn_size;
                mm.tag_input = kTagActNeuron;
                mm.tag_output = kTagActNeuron;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_input = dense_in;
                mm.offset_output = out_off;
                mm.offset_weight = ow;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
            } else {
                Dq2MatMulConfig mm;
                mm.M = M;
                mm.K = req.g.hidden_size;
                mm.N = pm.dense_ffn_size;
                mm.group_size = gs;
                mm.weight_bits = bits;
                mm.sym_zp_bf16 = zp;
                mm.tag_input = kTagActNeuron;
                mm.tag_output = kTagActNeuron;
                mm.tag_scale_zp = kTagLayerWeights;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_input = dense_in;
                mm.offset_output = out_off;
                mm.offset_scale_zp = oq;
                mm.offset_weight = ow;
                mm.allow_k_outer_resident_y = req.ctx.opt_k_outer;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
            }
        };
        emit_proj(gw, gq, gbits, ggs, gzp, pl.neuron.gate);
        emit_proj(uw, uq, ubits, ugs, uzp, pl.neuron.up);
        cmd.emit_all_cores_barrier(advance_pmoe_msg(msg));

        SwiGluConfig sg;
        sg.M = M;
        sg.ffn_size = pm.dense_ffn_size;
        sg.act = pm.dense_glu_act;
        sg.tag_gate = kTagActNeuron;
        sg.tag_up = kTagActNeuron;
        sg.tag_output = kTagActNeuron;
        sg.offset_gate = pl.neuron.gate;
        sg.offset_up = pl.neuron.up;
        sg.offset_output = pl.off_dense_act;
        sg.emit_end_barrier = true;
        sg.barrier_msg_id = advance_pmoe_msg(msg);
        emit_swiglu_4core(cmd, sg);
    }

    if (dbits == 16u) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = pm.dense_ffn_size;
        mm.N = req.g.hidden_size;
        mm.tag_input = kTagActNeuron;
        mm.tag_output = kTagActNeuron;
        mm.tag_weight = kTagLayerWeights;
        mm.offset_input = pl.off_dense_act;
        mm.offset_output = pl.off_dense_out;
        mm.offset_weight = dw;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = pm.dense_ffn_size;
        mm.N = req.g.hidden_size;
        mm.group_size = dgs;
        mm.weight_bits = dbits;
        mm.sym_zp_bf16 = dzp;
        mm.tag_input = kTagActNeuron;
        mm.tag_output = kTagActNeuron;
        mm.tag_scale_zp = kTagLayerWeights;
        mm.tag_weight = kTagLayerWeights;
        mm.offset_input = pl.off_dense_act;
        mm.offset_output = pl.off_dense_out;
        mm.offset_scale_zp = dq;
        mm.offset_weight = dw;
        mm.allow_k_outer_resident_y = req.ctx.opt_k_outer;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    cmd.emit_all_cores_barrier(advance_pmoe_msg(msg));

    if (pm.dense_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = req.g.hidden_size;
        rn.eps = pm.dense_post_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.off_dense_out;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = req.wbuf0->offset_of(pm.dense_post_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = pl.off_dense_out;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }
}

void emit_pmoe_input_norms(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& req, size_t i, uint32_t M,
                           const PmoeLayout& pl, uint16_t& msg,
                           uint64_t& out_moe_in_off, uint64_t& out_router_in_off) {
    const auto& pm = req.g.layers[i].parallel_moe;
    if (pm.moe_pre_norm_w == nullptr) {
        out_moe_in_off = pl.neuron.hidden;
    } else if (pm.moe_pre_norm_w == pm.dense_pre_norm_w && pm.moe_pre_norm_eps == pm.dense_pre_norm_eps) {
        out_moe_in_off = pl.neuron.norm;
    } else {
        out_moe_in_off = pl.off_moe_norm;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = req.g.hidden_size;
        rn.eps = pm.moe_pre_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = req.wbuf0->offset_of(pm.moe_pre_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = out_moe_in_off;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }

    if (pm.moe.has_router_pre_norm) {
        out_router_in_off = pl.off_router_in;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = req.g.hidden_size;
        rn.eps = pm.moe.router_pre_norm_eps;
        rn.has_weight = (pm.moe.router_pre_norm_w != nullptr);
        rn.weight_scale = pm.moe.router_in_scale;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.neuron.hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = pm.moe.router_pre_norm_w ? req.wbuf0->offset_of(pm.moe.router_pre_norm_w) : 0ULL;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = out_router_in_off;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    } else {
        out_router_in_off = out_moe_in_off;
    }
}

void emit_pmoe_combine(MultiCoreCmdBuffer& cmd, const MultiDomainRequest& req, size_t i, uint32_t M,
                       const PmoeLayout& pl, uint16_t& msg) {
    const auto& l = req.g.layers[i];
    const auto& pm = l.parallel_moe;

    if (pm.moe_post_norm_w) {
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = req.g.hidden_size;
        rn.eps = pm.moe_post_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = pl.off_moe_out;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = req.wbuf0->offset_of(pm.moe_post_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = pl.off_moe_out;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    }

    if (pm.combined_post_norm_w) {
        // Fused add(dense_out, moe_out) + combined_post_norm: eliminates 1 DDR pass + 1 barrier/layer!
        ResidualRmsNormConfig rrn;
        rrn.M = M;
        rrn.hidden = req.g.hidden_size;
        rrn.eps = pm.combined_post_norm_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = pl.off_dense_out;
        rrn.offset_b = pl.off_moe_out;
        rrn.offset_weight = req.wbuf0->offset_of(pm.combined_post_norm_w);
        rrn.offset_hidden_out = pl.off_moe_out; // scratch (dead after combine)
        rrn.offset_norm_out = pl.off_dense_out;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = advance_pmoe_msg(msg);
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        ResidualAddConfig add;
        add.M = M;
        add.hidden = req.g.hidden_size;
        add.tag_a = kTagActNeuron;
        add.tag_b = kTagActNeuron;
        add.tag_output = kTagActNeuron;
        add.offset_a = pl.off_dense_out;
        add.offset_b = pl.off_moe_out;
        add.offset_output = pl.off_dense_out;
        add.emit_end_barrier = true;
        add.barrier_msg_id = advance_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }

    {
        ResidualAddConfig add;
        add.M = M;
        add.hidden = req.g.hidden_size;
        add.tag_a = kTagActNeuron;
        add.tag_b = kTagActNeuron;
        add.tag_output = kTagActNeuron;
        add.offset_a = pl.neuron.hidden;
        add.offset_b = pl.off_dense_out;
        add.offset_output = pl.neuron.hidden;
        add.has_out_scale = (l.out_scale != nullptr);
        if (l.out_scale) {
            add.tag_out_scale = kTagLayerWeights;
            add.offset_out_scale = req.wbuf0->offset_of(l.out_scale);
        }
        add.emit_end_barrier = true;
        add.barrier_msg_id = advance_pmoe_msg(msg);
        emit_residual_add_4core(cmd, add);
    }
}

MoeRouterConfig make_pmoe_router_cfg(const MultiDomainRequest& req, size_t i, uint32_t M,
                                     uint64_t router_in_off, uint32_t select_k, uint64_t iota_off) {
    const auto& moe = layer_moe_ref(req.g.layers[i]);
    const auto& ao = req.pmoe_aux->layers[i];
    MoeRouterConfig rc;
    rc.M = M;
    rc.hidden_size = req.g.hidden_size;
    rc.n_experts = moe.n_experts;
    rc.gating_func = moe.gating_func;
    rc.apply_gating_on_npu = (moe.gating_func == MoeGatingFunc::Softmax ||
                              moe.gating_func == MoeGatingFunc::Sigmoid);
    rc.tag_input = kTagActNeuron;
    rc.offset_input = router_in_off;
    rc.tag_output = MultiDomainRequest::kTagPmoeRouter;
    rc.offset_output = 0;
    rc.select_k = select_k;
    rc.offset_iota_u32 = iota_off;
    if (ao.router_is_bf16) {
        rc.weight_is_quantized = false;
        rc.tag_weight = MultiDomainRequest::kTagPmoeAux;
        rc.offset_weight = ao.router_w_bf16_off;
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo rm;
        if (!resolve_weight_meta(moe.gate_inp_w, tb, rm)) {
            throw std::runtime_error("cv84x6-ggml-pmoe: missing router weight meta");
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
    return rc;
}

void check_pmoe_route_guard(const MatchedLlmGraph& g, const float* guard, size_t score_bytes, size_t guard_stride) {
    const auto finite = [](float v) { return std::isfinite(v); };
    for (const auto& layer : g.layers) {
        if (layer.is_parallel_dense_moe || layer.is_moe) {
            const auto& moe = layer_moe_ref(layer);
            const float* weights = guard + score_bytes / sizeof(float);
            if (!std::all_of(guard, guard + g.M * moe.n_experts, finite) ||
                !std::all_of(weights, weights + g.M * moe.top_k * (kEuBytes / sizeof(float)), finite)) {
                throw std::domain_error("non-finite on-chip parallel MoE route");
            }
        }
        guard += guard_stride / sizeof(float);
    }
}

void assemble_pmoe_wave(BackendContext& ctx, BareRuntime* rt, BufferContext* wbuf0, int buf_slot,
                        const MoeFfnPrefillConfig& pc, const MoeRouteResult& route,
                        MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req,
                        const MultiCoreCmdBuffer* tail) {
    const bool use_direct_mmap = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
    const uint32_t nc = rt->num_cores();
    auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
    auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];

    out_req = MultiFullnetRequest{};
    out_req.num_cores = nc;
    out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

    if (use_direct_mmap) {
        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t tb_sz = tail ? tail->core(c).bdc_size() : 0u;
            const size_t tg_sz = tail ? tail->core(c).gdma_size() : 0u;
            ctx.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u) + tb_sz);
            ctx.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u) + tg_sz);
            uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
            uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
            cmd_tmp.core(c).bind_external_buffers(bp, bdc_pool[c].size() - tb_sz, gp, gdma_pool[c].size() - tg_sz);
        }
        emit_moe_ffn_prefill_4core(
            cmd_tmp, pc, route, /*finalize_in_workers=*/true,
            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                if (tail) {
                    const auto& next = tail->core(c);
                    std::memcpy(static_cast<uint8_t*>(bdc_pool[c].map()) + b_sz, next.bdc_data(), next.bdc_size());
                    std::memcpy(static_cast<uint8_t*>(gdma_pool[c].map()) + g_sz, next.gdma_data(), next.gdma_size());
                    b_sz += next.bdc_size();
                    g_sz += next.gdma_size();
                }
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            });
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
            if (tail) {
                const auto& next = tail->core(c);
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(next.bdc_cmd_count()),
                    static_cast<int32_t>(next.gdma_cmd_count()),
                    static_cast<uint32_t>(next.bdc_size()),
                    static_cast<uint32_t>(next.gdma_size()),
                });
            }
            cmd_tmp.core(c).unbind_external_buffers();
        }
    } else {
        for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
        cmd_tmp.reset();
        emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);

        std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
        size_t total_pack = 0;
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            const size_t tb_sz = tail ? tail->core(c).bdc_size() : 0u;
            const size_t tg_sz = tail ? tail->core(c).gdma_size() : 0u;
            total_pack = align_up_sz(total_pack, 256u);
            bdc_off[c] = total_pack;
            total_pack += b_sz + tb_sz;
            total_pack = align_up_sz(total_pack, 256u);
            gdma_off[c] = total_pack;
            total_pack += g_sz + tg_sz;
        }
        total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
        if (ctx.host_cmd_pack_buf.size() < total_pack) ctx.host_cmd_pack_buf.resize(total_pack);
        uint8_t* pack_dst = ctx.host_cmd_pack_buf.data();
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            std::memcpy(pack_dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), b_sz);
            std::memcpy(pack_dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), g_sz);
            if (tail) {
                const auto& next = tail->core(c);
                std::memcpy(pack_dst + bdc_off[c] + b_sz, next.bdc_data(), next.bdc_size());
                std::memcpy(pack_dst + gdma_off[c] + g_sz, next.gdma_data(), next.gdma_size());
            }
        }

        auto& packed_ion = ctx.moe_prefill_cmd_packed[buf_slot];
        ctx.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
        packed_ion.upload(pack_dst, total_pack, 0);
        const uint64_t base_addr = packed_ion.device_addr();
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_req.bdc_cmd_addrs[c] = base_addr + bdc_off[c];
            out_req.gdma_cmd_addrs[c] = base_addr + gdma_off[c];
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
            if (tail) {
                const auto& next = tail->core(c);
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(next.bdc_cmd_count()),
                    static_cast<int32_t>(next.gdma_cmd_count()),
                    static_cast<uint32_t>(next.bdc_size()),
                    static_cast<uint32_t>(next.gdma_size()),
                });
            }
        }
    }
}

} // namespace

ggml_status MultiDomainRequest::run_parallel_moe() {
    if (g.has_gated_ple || !pmoe_aux || !prune_is_identity || !check_pmoe_layers_valid(g)) {
        return GGML_STATUS_FAILED;
    }

    bool decode_streams_identity = !all_unified_kv && (graph_fa_streams == g.M) &&
                                   (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams);
    if (decode_streams_identity) {
        for (const auto& dom : domains) {
            if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
            for (uint32_t s = 0; s < g.M; ++s) {
                if (static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) != s) {
                    decode_streams_identity = false;
                    break;
                }
            }
            if (!decode_streams_identity) break;
        }
    }

    const uint32_t max_decode_m = static_cast<uint32_t>(
        std::clamp(env_int("CV84X6_PMOE_DECODE_MAX_M", 8), 1, static_cast<int>(GqaAttentionConfig::kMaxTagStreams)));
    const bool has_head = g.has_output_norm && g.has_lm_head;
    const bool eligible_pmoe_decode =
        all_pmoe_sliced &&
        (g.M >= 1u && g.M <= max_decode_m) &&
        (all_unified_kv || (graph_fa_streams == g.M && (decode_streams_identity || g.M <= 4u))) &&
        (has_head || ctx.stage_output_keep_in_ion) &&
        (!has_head || g.n_outputs == g.M) &&
        outids_identity && keep_is_identity;
    if (!eligible_pmoe_decode) {
        return pmoe_prefill();
    }
    if (g.M >= 2u && !env_flag("CV84X6_PMOE_NO_UNION_DECODE")) {
        return pmoe_union_decode(decode_streams_identity);
    }
    return pmoe_decode(decode_streams_identity);
}

ggml_status MultiDomainRequest::pmoe_decode(bool decode_streams_identity) {
    const size_t n_layers = g.layers.size();
    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    const auto dom_bkts = compute_dom_buckets(all_toks, /*use_pruned_masks=*/false, /*use_256_align=*/false);
    const bool use_stride_read = !all_unified_kv && decode_streams_identity;
    const bool per_stream_read = !all_unified_kv && !use_stride_read;
    const bool per_token_write = (g.M > 1u);
    const bool include_embd_norm = !ctx.use_stage_in_ion && g.has_embd_norm && input.use_fused_get_rows;
    const bool include_head = !ctx.stage_output_keep_in_ion && g.has_output_norm && g.has_lm_head;
    const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));

    const size_t score_bytes = align_up_sz(static_cast<size_t>(g.M) * max_experts * sizeof(float), 64u);
    const size_t guard_stride = score_bytes + align_up_sz(static_cast<size_t>(g.M) * max_top_k * kEuBytes, 64u);
    const size_t guard_bytes = n_layers * guard_stride;

    DomSub256Vec dom_sub256(domains.size());
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dom = domains[d];
        if (!dom.has_owner) continue;
        for (uint32_t s = 0; s < g.M && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            const uint32_t strm = (dom.n_kv_streams > 1u)
                                      ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                      : 0u;
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
            const uint64_t wb = dom.kv_buf->base_addr +
                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            dom_sub256[d][s] = static_cast<uint16_t>(wb & 255ULL);
        }
    }

    uint64_t plan_key = g.structural_hash ^ 0x504D4445ULL; // "PMDE"
    plan_key ^= (static_cast<uint64_t>(g.M) << 32);
    plan_key ^= (static_cast<uint64_t>(p2_tn) << 40);
    plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
    plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
    plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
    plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 51);
    plan_key ^= (static_cast<uint64_t>(include_head ? 1u : 0u) << 52);
    for (size_t d = 0; d < domains.size(); ++d) {
        plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        for (uint32_t s = 0; s < g.M && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            if (dom_sub256[d][s] != 0u) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(dom_sub256[d][s]) + (static_cast<uint64_t>(s) << 8))) *
                           0xbf58476d1ce4e5b9ULL;
            }
        }
    }

    CachedParallelMoeDecodePlan* plan = nullptr;
    auto it = ctx.pmoe_decode_plans.find(plan_key);
    if (it != ctx.pmoe_decode_plans.end()) {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        const PmoeLayout pl = plan_pmoe_layout(*this, g.M, /*is_prefill=*/false);
        std::vector<RopeMaskLayout> dom_ropes(domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(g.M, domains[d].rotary_dim, dom_bkts[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            dom_ropes[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }

        const uint64_t moe_base = pl.neuron.total_bytes;
        const std::vector<std::vector<KvWriteRun>> no_runs;
        const size_t parts = std::min<size_t>(4u, n_layers);
        std::vector<MultiCoreCmdBuffer> fragments;
        fragments.reserve(parts);
        for (size_t p = 0; p < parts; ++p) fragments.emplace_back(rt->topology());

        auto emit_layer = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg, size_t i) {
            const auto& l = g.layers[i];
            bool manual_res_norm = false;
            TransformerLayerConfig tcfg;
            fill_pmoe_attn_tcfg(*this, i, g.M, pl.neuron, dom_ropes, dom_bkts, g.M,
                                per_token_write, per_stream_read, use_stride_read, no_runs, dom_sub256,
                                /*skip_start_barrier=*/(i > 0u || include_embd_norm),
                                manual_res_norm, tcfg);
            emit_pmoe_attn_stage(cmd, *this, i, g.M, pl, tcfg, manual_res_norm, msg);

            if (!l.is_parallel_dense_moe && !l.is_moe) {
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                return;
            }

            uint64_t moe_in_off = pl.neuron.norm, router_in_off = pl.neuron.norm;
            if (l.is_parallel_dense_moe) {
                emit_pmoe_dense_branch(cmd, *this, i, g.M, pl, msg);
                emit_pmoe_input_norms(cmd, *this, i, g.M, pl, msg, moe_in_off, router_in_off);
            }

            const auto& moe = layer_moe_ref(l);
            const auto& ao = pmoe_aux->layers[i];
            const auto& mw = pmoe_w[i];

            MoeRouterTopKConfig rtk;
            rtk.M = g.M;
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
                rtk.tag_weight = kTagPmoeAux;
                rtk.offset_weight = ao.router_w_bf16_off;
            } else {
                BufferContext* tb = nullptr;
                RepackedTensorInfo rm;
                if (!resolve_weight_meta(moe.gate_inp_w, tb, rm)) {
                    throw std::runtime_error("cv84x6-ggml-pmoe: missing router weight meta");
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
            rtk.tag_aux = kTagPmoeAux;
            rtk.offset_iota_u32 = pmoe_aux->iota_u32_off;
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
            omc.offset_out = l.is_parallel_dense_moe ? pl.off_moe_out : pl.neuron.hidden;
            omc.offset_moe_swiglu = moe_base + pl.moe_scratch.packed_swiglu;
            omc.fuse_residual_add = !l.is_parallel_dense_moe;
            omc.max_phase2_tn = p2_tn;
            omc.emit_start_barrier = false;
            omc.emit_end_barrier = true;
            bind_pmoe_exps_bias(wbuf0, moe, omc);

            emit_moe_routed_rows(cmd, rtk, omc, msg);
            if (l.is_parallel_dense_moe) {
                emit_pmoe_combine(cmd, *this, i, g.M, pl, msg);
            }
        };

        auto emit_head = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            if (!include_head) return;
            uint64_t hw_off = 0, hq_off = 0;
            uint32_t hbits = 4, hgs = 32;
            uint16_t hzp = 0;
            if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) {
                throw std::runtime_error("cv84x6-ggml-pmoe: missing lm_head meta");
            }
            OutputHeadConfig hc;
            hc.M = g.M;
            hc.hidden_size = g.hidden_size;
            hc.vocab_size = g.vocab_size;
            hc.lm_head_bits = hbits;
            hc.group_size = hgs;
            hc.lm_head_sym_zp = hzp;
            hc.rms_eps = g.output_norm_eps;
            hc.has_output_bias = (g.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = pl.neuron.hidden;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = pl.neuron.norm;
            hc.skip_start_barrier = true;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
            hc.offset_lm_head_w = hw_off;
            hc.offset_lm_head_q = hq_off;
            if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_scale = g.logit_scale;
            hc.logit_softcap = g.logit_softcap;
            emit_output_head_4core(cmd, hc, msg);
        };

        g_thread_pool().parallel_for(parts, 1, [&](size_t begin, size_t end) {
            for (size_t part = begin; part < end; ++part) {
                auto& cmd = fragments[part];
                uint16_t msg = 0x18;
                if (part == 0u && include_embd_norm) {
                    RmsNormConfig en;
                    en.M = g.M;
                    en.hidden = g.hidden_size;
                    en.eps = g.embd_norm_eps;
                    en.has_weight = false;
                    en.tag_input = kTagActNeuron;
                    en.tag_output = kTagActNeuron;
                    en.offset_input = pl.neuron.hidden;
                    en.offset_output = pl.neuron.hidden;
                    en.emit_end_barrier = true;
                    en.barrier_msg_id = advance_pmoe_msg(msg);
                    emit_rmsnorm_4core(cmd, en);
                }
                for (size_t i = n_layers * part / parts; i < n_layers * (part + 1u) / parts; ++i) {
                    emit_layer(cmd, msg, i);
                }
                if (part + 1u == parts) emit_head(cmd, msg);
                cmd.finalize();
            }
        });

        std::vector<const MultiCoreCmdBuffer*> groups;
        for (const auto& cmd : fragments) groups.push_back(&cmd);

        constexpr size_t kBudget = 512u * 1024u * 1024u;
        size_t total = detail::StaticProgramLayout(groups).bytes;
        for (const auto& entry : ctx.pmoe_decode_plans) total += entry.second.cmd.storage.size();
        while ((total > kBudget || ctx.pmoe_decode_plans.size() >= BackendContext::kMaxDecodePlans) &&
               !ctx.pmoe_decode_lru.empty()) {
            auto evict = ctx.pmoe_decode_plans.find(ctx.pmoe_decode_lru.front());
            ctx.pmoe_decode_lru.pop_front();
            if (evict != ctx.pmoe_decode_plans.end()) {
                total -= evict->second.cmd.storage.size();
                ctx.pmoe_decode_plans.erase(evict);
            }
        }

        CachedParallelMoeDecodePlan built;
        built.neuron_layout = pl.neuron;
        built.moe_scratch = pl.moe_scratch;
        built.domain_rope_layouts = std::move(dom_ropes);
        built.total_rope_bytes = rope_cursor;
        built.off_dense_act = pl.off_dense_act;
        built.off_dense_out = pl.off_dense_out;
        built.off_moe_norm = pl.off_moe_norm;
        built.off_router_in = pl.off_router_in;
        built.off_moe_out = pl.off_moe_out;
        built.total_act_bytes = pl.total_act_bytes;
        built.max_experts = max_experts;
        built.includes_head = include_head;
        built.cmd = detail::StaticProgram::upload_groups(
            *rt, groups, ctx.opt_mmap_ion, g_thread_pool(),
            [](size_t, const CoreCmdStream&, uint8_t*) {});

        auto ins = ctx.pmoe_decode_plans.emplace(plan_key, std::move(built));
        ctx.pmoe_decode_lru.push_back(plan_key);
        plan = &ins.first->second;
    }

    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan->total_act_bytes + guard_bytes),
                   BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    if (include_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t),
                       BackendContext::ScratchPolicy::AttentionOnly);
    }

    upload_hidden_rows(plan->neuron_layout, all_toks);
    fill_domains_rope_mask(plan->domain_rope_layouts, plan->total_rope_bytes,
                           ctx.host_pos_buf.data(), all_toks, g.M, dom_bkts, false);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dom = domains[d];
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = (dom.n_kv_streams > 1u)
                                          ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s)
                                          : 0u;
                const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
                if (dom.has_owner) {
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                    const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    const uint8_t wtag = per_token_write ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d];
                    req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                }
            }
        } else {
            req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
            if (dom.has_owner) {
                if (per_token_write) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        req.inputs.push_back({wb & ~255ULL, make_tagged_addr(kDomUnifiedWriteTags[d][s], 0), 0});
                    }
                } else {
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                              : 0u;
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
                    const uint64_t wb = dom.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                        static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    req.inputs.push_back({wb & ~255ULL, make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                }
            }
        }
    }
    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    req.inputs.push_back({pmoe_aux->aux_ion.device_addr(), make_tagged_addr(kTagPmoeAux, 0), 0});
    if (include_head) {
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    plan->cmd.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (mapped_neuron) {
        ctx.neuron_ion.invalidate(plan->total_act_bytes, guard_bytes);
        check_pmoe_route_guard(g, reinterpret_cast<const float*>(mapped_neuron + plan->total_act_bytes),
                               score_bytes, guard_stride);
    } else {
        std::vector<float> guard(guard_bytes / sizeof(float));
        ctx.neuron_ion.download(guard.data(), guard_bytes, plan->total_act_bytes);
        check_pmoe_route_guard(g, guard.data(), score_bytes, guard_stride);
    }

    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    nextn.publish(plan->neuron_layout);

    PendingLogitsEntry pe;
    pe.kind = PendingLogitsKind::ReadyIon;
    pe.n_outputs = g.M;
    pe.hidden_size = g.hidden_size;
    pe.vocab_size = g.vocab_size;
    pe.structural_hash = g.structural_hash;
    pe.logit_scale = g.logit_scale;
    pe.logit_softcap = g.logit_softcap;
    nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

    if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), g.M - 1u);
        const size_t row_off = static_cast<size_t>(r) * g.vocab_size;
        const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                            ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                            : nullptr;
        if (mapped_logits) {
            ctx.logits_ion.invalidate(row_off * sizeof(uint16_t), row_bytes);
            run_sampling_if_needed(mapped_logits + row_off);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off * sizeof(uint16_t));
            run_sampling_if_needed(ctx.host_bf16_out.data());
        }
    } else if (!g.sampled_rows.empty()) {
        finish_greedy_rows(g.M, g.vocab_size);
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status MultiDomainRequest::pmoe_union_decode(bool decode_streams_identity) {
    const size_t n_layers = g.layers.size();
    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    const auto dom_bkts = compute_dom_buckets(all_toks, /*use_pruned_masks=*/false, /*use_256_align=*/false);
    const bool use_stride_read = !all_unified_kv && decode_streams_identity;
    const bool per_stream_read = !all_unified_kv && !use_stride_read;
    const bool per_token_write = (g.M > 1u);
    const bool include_embd_norm = !ctx.use_stage_in_ion && g.has_embd_norm && input.use_fused_get_rows;
    const bool include_head = !ctx.stage_output_keep_in_ion && g.has_output_norm && g.has_lm_head;
    const bool pair_cb = !env_flag("CV84X6_PMOE_NO_CB_PAIR");

    const size_t id_base = align_up_sz(static_cast<size_t>(g.M) * max_experts * sizeof(float), 64u);
    const size_t topk_eu_bytes = align_up_sz(static_cast<size_t>(g.M) * max_top_k * kEuBytes, 64u);
    const size_t weight_base = id_base + topk_eu_bytes;
    const size_t route_bytes = weight_base + topk_eu_bytes;

    DomSub256Vec dom_sub256(domains.size());
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dom = domains[d];
        if (!dom.has_owner) continue;
        for (uint32_t s = 0; s < g.M && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            const uint32_t strm = (dom.n_kv_streams > 1u)
                                      ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                      : 0u;
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
            const uint64_t wb = dom.kv_buf->base_addr +
                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            dom_sub256[d][s] = static_cast<uint16_t>(wb & 255ULL);
        }
    }

    uint64_t plan_key = g.structural_hash ^ 0x504D5544ULL; // "PMUD"
    plan_key ^= (static_cast<uint64_t>(g.M) << 32);
    plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
    plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
    plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
    plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 51);
    plan_key ^= (static_cast<uint64_t>(include_head ? 1u : 0u) << 52);
    plan_key ^= (static_cast<uint64_t>(pair_cb ? 1u : 0u) << 53);
    for (size_t d = 0; d < domains.size(); ++d) {
        plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        for (uint32_t s = 0; s < g.M && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            if (dom_sub256[d][s] != 0u) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(dom_sub256[d][s]) + (static_cast<uint64_t>(s) << 8))) *
                           0xbf58476d1ce4e5b9ULL;
            }
        }
    }

    CachedParallelMoePrefillPlan* plan = nullptr;
    auto it = ctx.pmoe_prefill_plans.find(plan_key);
    if (it != ctx.pmoe_prefill_plans.end()) {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (ctx.pmoe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
            !ctx.pmoe_prefill_lru.empty()) {
            uint64_t ev = ctx.pmoe_prefill_lru.front();
            ctx.pmoe_prefill_lru.pop_front();
            ctx.pmoe_prefill_plans.erase(ev);
        }

        CachedParallelMoePrefillPlan built;
        const PmoeLayout pl = plan_pmoe_layout(*this, g.M, /*is_prefill=*/false);
        built.neuron_layout = pl.neuron;
        built.moe_scratch = pl.moe_scratch;
        built.off_dense_act = pl.off_dense_act;
        built.off_dense_out = pl.off_dense_out;
        built.off_moe_norm = pl.off_moe_norm;
        built.off_router_in = pl.off_router_in;
        built.off_moe_out = pl.off_moe_out;
        built.total_act_bytes = pl.total_act_bytes;
        built.chunk_M = g.M;
        built.max_experts = max_experts;
        built.includes_head = include_head;
        built.route_id_base = id_base;
        built.route_weight_base = weight_base;
        built.route_bytes = route_bytes;

        built.domain_rope_layouts.resize(domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(g.M, domains[d].rotary_dim, dom_bkts[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            built.domain_rope_layouts[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }
        built.total_rope_bytes = rope_cursor;

        const std::vector<std::vector<KvWriteRun>> no_runs;
        auto emit_pre_stage = [&](MultiCoreCmdBuffer& cmd, size_t li, uint16_t& msg, bool skip_start) {
            const auto& l = g.layers[li];
            if (li == 0u && include_embd_norm) {
                RmsNormConfig en;
                en.M = g.M;
                en.hidden = g.hidden_size;
                en.eps = g.embd_norm_eps;
                en.has_weight = false;
                en.tag_input = kTagActNeuron;
                en.tag_output = kTagActNeuron;
                en.offset_input = pl.neuron.hidden;
                en.offset_output = pl.neuron.hidden;
                en.emit_end_barrier = true;
                en.barrier_msg_id = advance_pmoe_msg(msg);
                emit_rmsnorm_4core(cmd, en);
                skip_start = true;
            }
            bool manual_res_norm = false;
            TransformerLayerConfig tcfg;
            fill_pmoe_attn_tcfg(*this, li, g.M, pl.neuron, built.domain_rope_layouts, dom_bkts, g.M,
                                per_token_write, per_stream_read, use_stride_read, no_runs, dom_sub256,
                                skip_start, manual_res_norm, tcfg);
            emit_pmoe_attn_stage(cmd, *this, li, g.M, pl, tcfg, manual_res_norm, msg);
            if (!l.is_parallel_dense_moe && !l.is_moe) {
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                return;
            }
            uint64_t moe_in_off = pl.neuron.norm, router_in_off = pl.neuron.norm;
            if (l.is_parallel_dense_moe) {
                emit_pmoe_input_norms(cmd, *this, li, g.M, pl, msg, moe_in_off, router_in_off);
            }
            const auto& moe = layer_moe_ref(l);
            const auto& ao = pmoe_aux->layers[li];
            MoeRouterTopKConfig rtk;
            rtk.M = g.M;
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
                rtk.tag_weight = kTagPmoeAux;
                rtk.offset_weight = ao.router_w_bf16_off;
            } else {
                BufferContext* tb = nullptr;
                RepackedTensorInfo rm;
                if (!resolve_weight_meta(moe.gate_inp_w, tb, rm)) {
                    throw std::runtime_error("cv84x6-ggml-pmoe: missing router weight meta");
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
            rtk.tag_aux = kTagPmoeAux;
            rtk.offset_iota_u32 = pmoe_aux->iota_u32_off;
            rtk.offset_exp_probs_bias = ao.exp_probs_b_off;
            rtk.offset_router_bias = ao.router_bias_off;
            rtk.offset_down_exps_scale = ao.down_exps_scale_off;
            rtk.tag_scratch = kTagPmoeRouter;
            rtk.offset_router_scores = 0;
            rtk.offset_top_idx_eu = id_base;
            rtk.offset_top_w_eu = weight_base;
            rtk.emit_end_barrier = true;
            emit_moe_router_topk_4core(cmd, rtk, msg);
        };

        built.pre_cmds.resize(n_layers);
        built.dense_cmds.resize(n_layers);
        built.post_cmds.reserve(n_layers);
        built.pair_tails.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            built.post_cmds.emplace_back(rt->topology());
            built.pair_tails.emplace_back(rt->topology());
        }

        for (size_t base = 0; base < n_layers; base += kCoreNum) {
            const size_t count = std::min<size_t>(kCoreNum, n_layers - base);
            std::array<MultiCoreCmdBuffer, kCoreNum> pre_bufs;
            std::array<MultiCoreCmdBuffer, kCoreNum> dense_bufs;
            g_thread_pool().parallel_for(count, 1, [&](size_t begin, size_t end) {
                for (size_t j = begin; j < end; ++j) {
                    const size_t li = base + j;
                    const bool prev_is_moe = (li > 0u) &&
                                             (g.layers[li - 1u].is_parallel_dense_moe || g.layers[li - 1u].is_moe);
                    const bool need_pre = (li == 0u) || !pair_cb || !prev_is_moe;
                    if (need_pre) {
                        pre_bufs[j] = MultiCoreCmdBuffer(rt->topology());
                        uint16_t msg = 0x18;
                        emit_pre_stage(pre_bufs[j], li, msg, /*skip_start=*/false);
                        pre_bufs[j].finalize();
                    }
                    const bool li_is_moe = g.layers[li].is_parallel_dense_moe || g.layers[li].is_moe;
                    if (li_is_moe) {
                        if (g.layers[li].is_parallel_dense_moe) {
                            dense_bufs[j] = MultiCoreCmdBuffer(rt->topology());
                            uint16_t dmsg = 0x18;
                            emit_pmoe_dense_branch(dense_bufs[j], *this, li, g.M, pl, dmsg);
                            dense_bufs[j].finalize();
                        }

                        if (pair_cb && li + 1u < n_layers) {
                            uint16_t pmsg = 0x18;
                            if (g.layers[li].is_parallel_dense_moe) {
                                emit_pmoe_combine(built.pair_tails[li], *this, li, g.M, pl, pmsg);
                            }
                            emit_pre_stage(built.pair_tails[li], li + 1u, pmsg, /*skip_start=*/true);
                            built.pair_tails[li].finalize();
                        } else if (g.layers[li].is_parallel_dense_moe) {
                            uint16_t pmsg = 0x18;
                            emit_pmoe_combine(built.post_cmds[li], *this, li, g.M, pl, pmsg);
                            built.post_cmds[li].finalize();
                        }
                    }
                }
            });
            for (size_t j = 0; j < count; ++j) {
                const size_t li = base + j;
                const bool prev_is_moe = (li > 0u) &&
                                         (g.layers[li - 1u].is_parallel_dense_moe || g.layers[li - 1u].is_moe);
                const bool need_pre = (li == 0u) || !pair_cb || !prev_is_moe;
                if (need_pre) {
                    built.pre_cmds[li] = detail::StaticProgram::upload(*rt, pre_bufs[j], ctx.opt_mmap_ion);
                }
                if (g.layers[li].is_parallel_dense_moe) {
                    built.dense_cmds[li] = detail::StaticProgram::upload(*rt, dense_bufs[j], ctx.opt_mmap_ion);
                }
            }
        }

        if (include_head) {
            uint64_t hw_off = 0, hq_off = 0;
            uint32_t hbits = 4, hgs = 32;
            uint16_t hzp = 0;
            if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) {
                throw std::runtime_error("cv84x6-ggml-pmoe: missing lm_head meta");
            }
            OutputHeadConfig hc;
            hc.M = g.M;
            hc.hidden_size = g.hidden_size;
            hc.vocab_size = g.vocab_size;
            hc.lm_head_bits = hbits;
            hc.group_size = hgs;
            hc.lm_head_sym_zp = hzp;
            hc.rms_eps = g.output_norm_eps;
            hc.has_output_bias = (g.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = pl.neuron.hidden;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = pl.neuron.norm;
            hc.skip_start_barrier = true;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
            hc.offset_lm_head_w = hw_off;
            hc.offset_lm_head_q = hq_off;
            if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_scale = g.logit_scale;
            hc.logit_softcap = g.logit_softcap;
            MultiCoreCmdBuffer hcmd(rt->topology());
            uint16_t hmsg = 0x18;
            emit_output_head_4core(hcmd, hc, hmsg);
            hcmd.finalize();
            built.head_cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
        }

        auto ins = ctx.pmoe_prefill_plans.emplace(plan_key, std::move(built));
        ctx.pmoe_prefill_lru.push_back(plan_key);
        plan = &ins.first->second;
    }

    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan->total_act_bytes),
                   BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.router_ion, plan->route_bytes);
    if (include_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t),
                       BackendContext::ScratchPolicy::AttentionOnly);
    }

    upload_hidden_rows(plan->neuron_layout, all_toks);
    fill_domains_rope_mask(plan->domain_rope_layouts, plan->total_rope_bytes,
                           ctx.host_pos_buf.data(), all_toks, g.M, dom_bkts, false);

    auto make_pre_bindings = [&](MultiFullnetRequest& req) {
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (per_stream_read) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s)
                                              : 0u;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = per_token_write ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        req.inputs.push_back({wb & ~255ULL, make_tagged_addr(kDomUnifiedWriteTags[d][s], 0), 0});
                    }
                }
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({pmoe_aux->aux_ion.device_addr(), make_tagged_addr(kTagPmoeAux, 0), 0});
        req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(kTagPmoeRouter, 0), 0});
    };

    auto make_pre_req = [&](size_t li) {
        MultiFullnetRequest req;
        make_pre_bindings(req);
        plan->pre_cmds[li].fill_request(req);
        return req;
    };

    auto make_dense_req = [&](size_t li) {
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        plan->dense_cmds[li].fill_request(req);
        return req;
    };

    // Launch Layer 0 pre-stage (Attn + InputNorms + RouterTopK)
    rt->launch_sync(make_pre_req(0));
    ctx.stats.multi_fullnet_launches++;

    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
    const float* mapped_router = ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
    std::vector<float> host_route_buf;
    MultiCoreCmdBuffer moe_cmd(rt->topology());
    const uint64_t moe_base = plan->neuron_layout.total_bytes;

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        if (!l.is_parallel_dense_moe && !l.is_moe) {
            if (i + 1u < n_layers) {
                rt->launch_sync(make_pre_req(i + 1u));
                ctx.stats.multi_fullnet_launches++;
            }
            continue;
        }

        // Overlap: launch static DenseBranch_i ASYNC immediately while CPU buckets top-k & JITs MoE wave!
        if (l.is_parallel_dense_moe) {
            rt->launch_async(make_dense_req(i));
            ctx.stats.multi_fullnet_launches++;
        }

        const auto& moe = layer_moe_ref(l);
        const auto& mw = pmoe_w[i];
        const uint32_t E = moe.n_experts;

        const float* scores_ptr = nullptr;
        if (mapped_router) {
            ctx.router_ion.invalidate(0, plan->route_bytes);
            scores_ptr = mapped_router;
        } else {
            host_route_buf.resize(plan->route_bytes / sizeof(float));
            ctx.router_ion.download(host_route_buf.data(), plan->route_bytes, 0);
            scores_ptr = host_route_buf.data();
        }
        if (!std::all_of(scores_ptr, scores_ptr + static_cast<size_t>(g.M) * E,
                         [](float v) { return std::isfinite(v); })) {
            throw std::domain_error("non-finite parallel MoE union route");
        }
        const auto* rbytes = reinterpret_cast<const uint8_t*>(scores_ptr);
        MoeRouteResult route = moe_bucket_topk(rbytes + plan->route_id_base,
                                               rbytes + plan->route_weight_base,
                                               g.M, E, moe.top_k, 16u);

        uint64_t moe_in_off = plan->neuron_layout.norm;
        if (l.is_parallel_dense_moe) {
            const auto& pm = l.parallel_moe;
            moe_in_off = plan->neuron_layout.hidden;
            if (pm.moe_pre_norm_w != nullptr) {
                moe_in_off = (pm.moe_pre_norm_w == pm.dense_pre_norm_w &&
                              pm.moe_pre_norm_eps == pm.dense_pre_norm_eps)
                                 ? plan->neuron_layout.norm
                                 : plan->off_moe_norm;
            }
        }

        MoeFfnPrefillConfig pc;
        pc.M = g.M;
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
        pc.base_gate_w = mw.gate_w;
        pc.base_gate_q = mw.gate_q;
        pc.stride_gate = mw.stride_gate;
        pc.base_up_w = mw.up_w;
        pc.base_up_q = mw.up_q;
        pc.stride_up = mw.stride_up;
        pc.base_down_w = mw.down_w;
        pc.base_down_q = mw.down_q;
        pc.stride_down = mw.stride_down;
        pc.gate_sliced = mw.gate_sliced;
        pc.up_sliced = mw.up_sliced;
        pc.down_sliced = mw.down_sliced;
        pc.has_shared_expert = false;
        pc.emit_shared_expert = false;
        pc.tag_act = kTagActNeuron;
        pc.offset_norm_x = moe_in_off;
        pc.offset_hidden = l.is_parallel_dense_moe ? plan->off_moe_out : plan->neuron_layout.hidden;
        pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
        pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
        pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
        pc.emit_stage1_gather = true;
        pc.emit_stage4_scatter = true;
        pc.vectorize_scatter_64lane = vec_s4;
        pc.cross_bucket_zero_bubble = cb_zb;
        pc.fuse_residual_add = !l.is_parallel_dense_moe;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;
        bind_pmoe_exps_bias(wbuf0, moe, pc);

        const bool use_pair_tail = pair_cb && (i + 1u < n_layers);
        const MultiCoreCmdBuffer* tail =
            use_pair_tail ? &plan->pair_tails[i]
                          : (l.is_parallel_dense_moe ? &plan->post_cmds[i] : nullptr);

        MultiFullnetRequest mreq;
        assemble_pmoe_wave(ctx, rt, wbuf0, static_cast<int>(i & 1u), pc, route, moe_cmd, mreq, tail);
        if (use_pair_tail) {
            mreq.inputs.clear();
            mreq.outputs.clear();
            make_pre_bindings(mreq);
            rt->launch_sync(mreq);
            ctx.stats.multi_fullnet_launches++;
        } else if (i + 1u < n_layers) {
            rt->launch_async(mreq);
            ctx.stats.multi_fullnet_launches++;
            rt->launch_sync(make_pre_req(i + 1u));
            ctx.stats.multi_fullnet_launches++;
        } else if (include_head) {
            rt->launch_async(mreq);
            ctx.stats.multi_fullnet_launches++;
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            plan->head_cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
        } else {
            rt->launch_sync(mreq);
            ctx.stats.multi_fullnet_launches++;
        }
    }

    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    nextn.publish(plan->neuron_layout);

    PendingLogitsEntry pe;
    pe.kind = PendingLogitsKind::ReadyIon;
    pe.n_outputs = g.M;
    pe.hidden_size = g.hidden_size;
    pe.vocab_size = g.vocab_size;
    pe.structural_hash = g.structural_hash;
    pe.logit_scale = g.logit_scale;
    pe.logit_softcap = g.logit_softcap;
    nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

    if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), g.M - 1u);
        const size_t row_off = static_cast<size_t>(r) * g.vocab_size;
        const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                            ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                            : nullptr;
        if (mapped_logits) {
            ctx.logits_ion.invalidate(row_off * sizeof(uint16_t), row_bytes);
            run_sampling_if_needed(mapped_logits + row_off);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off * sizeof(uint16_t));
            run_sampling_if_needed(ctx.host_bf16_out.data());
        }
    } else if (!g.sampled_rows.empty()) {
        finish_greedy_rows(g.M, g.vocab_size);
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

void MultiDomainRequest::run_pmoe_prefill_chunk(const std::vector<uint32_t>& tok_list, uint32_t c0,
                                                uint32_t cur_tps, uint32_t chunk_cap, bool allow_lru,
                                                std::vector<float>& host_router_scores,
                                                MultiCoreCmdBuffer& moe_cmd,
                                                uint32_t stream_begin, uint32_t chunk_streams) {
    const size_t n_layers = g.layers.size();
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const uint32_t eff_streams = (chunk_streams > 0u) ? chunk_streams : graph_fa_streams;
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");

    const auto dom_bkts = compute_dom_buckets(tok_list, /*use_pruned_masks=*/false, /*use_256_align=*/all_unified_kv);
    std::vector<std::vector<KvWriteRun>> dom_runs(domains.size());
    DomSub256Vec dom_sub256(domains.size());
    bool all_single_contig = all_unified_kv;
    for (size_t d = 0; d < domains.size(); ++d) {
        if (!domains[d].has_owner) continue;
        if (all_unified_kv) {
            auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return domains[d].k_idxs[tok_list[i]];
            });
            const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * domains[d].head_dim * 2ULL);
            if (runs.size() == 1u) {
                dom_sub256[d][0] = static_cast<uint16_t>((domains[d].kv_buf->base_addr + ws0) & 255ULL);
            } else {
                all_single_contig = false;
                dom_runs[d] = std::move(runs);
            }
        } else {
            const uint32_t tps_total = g.M / graph_fa_streams;
            for (uint32_t ls = 0; ls < eff_streams && ls < GqaAttentionConfig::kMaxTagStreams; ++ls) {
                const uint32_t s = stream_begin + ls;
                const uint32_t t0 = s * tps_total + c0;
                const uint32_t strm = (domains[d].n_kv_streams > 1u)
                                          ? static_cast<uint32_t>(domains[d].k_idxs[t0] / domains[d].max_seq)
                                          : 0u;
                const uint32_t loc = static_cast<uint32_t>(domains[d].k_idxs[t0] % domains[d].max_seq);
                const uint64_t wb = domains[d].kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * domains[d].kv_stream_bytes +
                                    static_cast<uint64_t>(loc) * domains[d].head_dim * 2ULL;
                dom_sub256[d][ls] = static_cast<uint16_t>(wb & 255ULL);
            }
        }
    }
    if (all_unified_kv && !all_single_contig) {
        for (size_t d = 0; d < domains.size(); ++d) {
            dom_sub256[d].fill(0u);
            if (!domains[d].has_owner || !dom_runs[d].empty()) continue;
            dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return domains[d].k_idxs[tok_list[i]];
            });
        }
    }

    const bool include_embd_norm = !ctx.use_stage_in_ion && g.has_embd_norm && input.use_fused_get_rows;
    const uint32_t fa_streams = all_unified_kv ? 1u : eff_streams;
    const bool per_token_write = (!all_unified_kv && eff_streams > 1u);
    const bool per_stream_read = (!all_unified_kv && !prefill_use_stride_read);
    const bool use_stride_read = (!all_unified_kv && prefill_use_stride_read);

    uint64_t plan_key = g.structural_hash ^ 0x504D5053ULL; // "PMPS" (split async dense_cmds)
    plan_key ^= (static_cast<uint64_t>(cur_M) << 32);
    plan_key ^= (static_cast<uint64_t>(all_unified_kv ? 0u : eff_streams) << 44);
    plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 52);
    plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 53);
    for (size_t d = 0; d < domains.size(); ++d) {
        plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        for (uint32_t s = 0; s < fa_streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            if (dom_sub256[d][s] != 0u) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(dom_sub256[d][s]) + (static_cast<uint64_t>(s) << 8))) *
                           0xbf58476d1ce4e5b9ULL;
            }
        }
        for (const auto& r : dom_runs[d]) {
            plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
            plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
        }
    }

    auto build_plan = [&]() -> CachedParallelMoePrefillPlan {
        CachedParallelMoePrefillPlan built;
        const PmoeLayout pl = plan_pmoe_layout(*this, cur_M, /*is_prefill=*/true);
        built.neuron_layout = pl.neuron;
        built.moe_scratch = pl.moe_scratch;
        built.off_dense_act = pl.off_dense_act;
        built.off_dense_out = pl.off_dense_out;
        built.off_moe_norm = pl.off_moe_norm;
        built.off_router_in = pl.off_router_in;
        built.off_moe_out = pl.off_moe_out;
        built.total_act_bytes = pl.total_act_bytes;
        built.chunk_M = cur_M;
        built.max_experts = max_experts;

        built.domain_rope_layouts.resize(domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(cur_M, domains[d].rotary_dim, dom_bkts[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            built.domain_rope_layouts[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }
        built.total_rope_bytes = rope_cursor;

        built.prefill_selection.assign(n_layers, 0u);
        if (cur_M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS")) {
            for (size_t i = 0; i < n_layers; ++i) {
                if (!g.layers[i].is_parallel_dense_moe && !g.layers[i].is_moe) continue;
                const auto& moe = layer_moe_ref(g.layers[i]);
                if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                    pmoe_aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                    moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                    built.prefill_selection[i] = moe.top_k;
                    built.prefill_iota_offset = align_up_sz(static_cast<size_t>(cur_M) * max_experts * 4u, 64u);
                }
            }
        }

        built.pre_cmds.resize(n_layers);
        built.dense_cmds.resize(n_layers);
        built.post_cmds.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) built.post_cmds.emplace_back(rt->topology());

        for (size_t base = 0; base < n_layers; base += kCoreNum) {
            const size_t count = std::min<size_t>(kCoreNum, n_layers - base);
            std::array<MultiCoreCmdBuffer, kCoreNum> pre_bufs;
            std::array<MultiCoreCmdBuffer, kCoreNum> dense_bufs;
            g_thread_pool().parallel_for(count, 1, [&](size_t begin, size_t end) {
                for (size_t j = begin; j < end; ++j) {
                    const size_t li = base + j;
                    const auto& l = g.layers[li];
                    pre_bufs[j] = MultiCoreCmdBuffer(rt->topology());
                    auto& pre = pre_bufs[j];
                    uint16_t msg = 0x18;
                    if (li == 0u && include_embd_norm) {
                        RmsNormConfig en;
                        en.M = cur_M;
                        en.hidden = g.hidden_size;
                        en.eps = g.embd_norm_eps;
                        en.has_weight = false;
                        en.tag_input = kTagActNeuron;
                        en.tag_output = kTagActNeuron;
                        en.offset_input = pl.neuron.hidden;
                        en.offset_output = pl.neuron.hidden;
                        en.emit_end_barrier = true;
                        en.barrier_msg_id = advance_pmoe_msg(msg);
                        emit_rmsnorm_4core(pre, en);
                    }
                    bool manual_res_norm = false;
                    TransformerLayerConfig tcfg;
                    fill_pmoe_attn_tcfg(*this, li, cur_M, pl.neuron, built.domain_rope_layouts, dom_bkts,
                                        fa_streams, per_token_write, per_stream_read, use_stride_read,
                                        dom_runs, dom_sub256, /*skip_start_barrier=*/(li == 0u && include_embd_norm),
                                        manual_res_norm, tcfg);
                    emit_pmoe_attn_stage(pre, *this, li, cur_M, pl, tcfg, manual_res_norm, msg);
                    if (!l.is_parallel_dense_moe && !l.is_moe) {
                        emit_transformer_ffn_4core(pre, tcfg, msg);
                    } else {
                        uint64_t moe_in_off = pl.neuron.norm, router_in_off = pl.neuron.norm;
                        if (l.is_parallel_dense_moe) {
                            emit_pmoe_input_norms(pre, *this, li, cur_M, pl, msg, moe_in_off, router_in_off);
                        }
                        auto rc = make_pmoe_router_cfg(*this, li, cur_M, router_in_off,
                                                       built.prefill_selection[li], built.prefill_iota_offset);
                        rc.barrier_msg_id = advance_pmoe_msg(msg);
                        emit_moe_router_4core(pre, rc);

                        if (l.is_parallel_dense_moe) {
                            dense_bufs[j] = MultiCoreCmdBuffer(rt->topology());
                            uint16_t dmsg = 0x18;
                            emit_pmoe_dense_branch(dense_bufs[j], *this, li, cur_M, pl, dmsg);
                            dense_bufs[j].finalize();

                            uint16_t pmsg = 0x18;
                            emit_pmoe_combine(built.post_cmds[li], *this, li, cur_M, pl, pmsg);
                            built.post_cmds[li].finalize();
                        }
                    }
                    pre.finalize();
                }
            });
            for (size_t j = 0; j < count; ++j) {
                built.pre_cmds[base + j] = detail::StaticProgram::upload(*rt, pre_bufs[j], ctx.opt_mmap_ion);
                if (g.layers[base + j].is_parallel_dense_moe) {
                    built.dense_cmds[base + j] = detail::StaticProgram::upload(*rt, dense_bufs[j], ctx.opt_mmap_ion);
                }
            }
        }
        return built;
    };

    const bool use_lru = allow_lru &&
                         ((all_single_contig && cur_tps == chunk_cap) ||
                          (!all_unified_kv && cur_tps == 1u && eff_streams <= 4u));
    CachedParallelMoePrefillPlan* plan = nullptr;
    if (use_lru) {
        auto it = ctx.pmoe_prefill_plans.find(plan_key);
        if (it != ctx.pmoe_prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.pmoe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                !ctx.pmoe_prefill_lru.empty()) {
                uint64_t ev = ctx.pmoe_prefill_lru.front();
                ctx.pmoe_prefill_lru.pop_front();
                ctx.pmoe_prefill_plans.erase(ev);
            }
            auto ins = ctx.pmoe_prefill_plans.emplace(plan_key, build_plan());
            ctx.pmoe_prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
    } else {
        if (ctx.tail_pmoe_prefill_key == plan_key && !ctx.tail_pmoe_prefill_plan.pre_cmds.empty()) {
            plan = &ctx.tail_pmoe_prefill_plan;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            ctx.tail_pmoe_prefill_plan = build_plan();
            ctx.tail_pmoe_prefill_key = plan_key;
            plan = &ctx.tail_pmoe_prefill_plan;
        }
    }

    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan->total_act_bytes),
                   BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    if (plan->prefill_iota_offset) {
        std::vector<uint32_t> iota(plan->max_experts);
        for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
        ctx.ensure_ion(ctx.router_ion, plan->prefill_iota_offset + iota.size() * sizeof(uint32_t));
        ctx.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), plan->prefill_iota_offset);
    } else {
        ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(cur_M) * plan->max_experts * sizeof(float));
    }

    upload_hidden_rows(plan->neuron_layout, tok_list);
    std::vector<int32_t> chunk_pos(mrope_used ? (4u * cur_M) : cur_M);
    for (uint32_t idx = 0; idx < cur_M; ++idx) {
        const uint32_t m = tok_list[idx];
        if (!mrope_used) {
            chunk_pos[idx] = ctx.host_pos_buf[m];
        } else {
            for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
        }
    }
    fill_domains_rope_mask(plan->domain_rope_layouts, plan->total_rope_bytes,
                           chunk_pos.data(), tok_list, cur_M, dom_bkts, false);

    auto make_pre_req = [&](size_t li) {
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (!all_unified_kv && prefill_use_stride_read) {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint32_t tps_total = g.M / graph_fa_streams;
                    for (uint32_t ls = 0; ls < eff_streams; ++ls) {
                        const uint32_t s = stream_begin + ls;
                        const uint32_t t0 = s * tps_total + c0;
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = (eff_streams > 1u) ? kDomUnifiedWriteTags[d][ls]
                                                                : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else if (!all_unified_kv) {
                const uint32_t tps_total = g.M / graph_fa_streams;
                for (uint32_t ls = 0; ls < eff_streams; ++ls) {
                    const uint32_t s = stream_begin + ls;
                    const uint32_t t0 = s * tps_total + c0;
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s)
                                              : 0u;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][ls], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = (eff_streams > 1u) ? kDomMsWriteTags[d][ls]
                                                                : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb & ~255ULL, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint64_t w_shift = all_single_contig
                                                 ? (static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq) *
                                                    dom.head_dim * 2ULL)
                                                 : 0ULL;
                    req.inputs.push_back({(dom.kv_buf->base_addr + w_shift) & ~255ULL,
                                          make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                }
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({pmoe_aux->aux_ion.device_addr(), make_tagged_addr(kTagPmoeAux, 0), 0});
        req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(kTagPmoeRouter, 0), 0});
        plan->pre_cmds[li].fill_request(req);
        return req;
    };

    auto make_dense_req = [&](size_t li) {
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        plan->dense_cmds[li].fill_request(req);
        return req;
    };

    // Launch Layer 0 pre-stage (Attn + InputNorms + Router)
    rt->launch_sync(make_pre_req(0));
    ctx.stats.multi_fullnet_launches++;

    const float* mapped_router = ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
    const uint64_t moe_base = plan->neuron_layout.total_bytes;

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        if (!l.is_parallel_dense_moe && !l.is_moe) {
            if (i + 1u < n_layers) {
                rt->launch_sync(make_pre_req(i + 1u));
                ctx.stats.multi_fullnet_launches++;
            }
            continue;
        }

        // Overlap: launch DenseBranch_i ASYNC on NPU immediately while CPU routes & JITs Wave-0!
        if (l.is_parallel_dense_moe) {
            rt->launch_async(make_dense_req(i));
            ctx.stats.multi_fullnet_launches++;
        }

        const auto& moe = layer_moe_ref(l);
        const auto& mw = pmoe_w[i];
        const auto& ao = pmoe_aux->layers[i];
        const uint32_t E = moe.n_experts;
        const uint32_t select_k = plan->prefill_selection[i];
        const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? (2u * select_k + 1u) : E);

        const float* scores_ptr = nullptr;
        if (mapped_router) {
            ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
            scores_ptr = mapped_router;
        } else {
            host_router_scores.resize(sc_cnt);
            ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
            scores_ptr = host_router_scores.data();
        }

        MoeRoutingParams rp;
        rp.n_experts = E;
        rp.top_k = moe.top_k;
        rp.gating_func = moe.gating_func;
        rp.normalize_weights = moe.normalize_weights;
        rp.norm_eps = moe.norm_eps;
        rp.clamp_min = moe.clamp_min;
        rp.weights_scale = moe.weights_scale;
        const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_ptr = ao.exp_probs_b_host.empty() ? nullptr : ao.exp_probs_b_host.data();
        const float* dscale_ptr = ao.down_exps_scale_host.empty() ? nullptr : ao.down_exps_scale_host.data();

        MoeRouteResult route = select_k
            ? moe_route_selected(scores_ptr, cur_M, rp, 2048u, dscale_ptr)
            : moe_route_tokens(scores_ptr, cur_M, rp, npu_gated, bias_ptr, 2048u, dscale_ptr);

        uint64_t moe_in_off = plan->neuron_layout.norm;
        if (l.is_parallel_dense_moe) {
            const auto& pm = l.parallel_moe;
            moe_in_off = plan->neuron_layout.hidden;
            if (pm.moe_pre_norm_w != nullptr) {
                moe_in_off = (pm.moe_pre_norm_w == pm.dense_pre_norm_w &&
                              pm.moe_pre_norm_eps == pm.dense_pre_norm_eps)
                                 ? plan->neuron_layout.norm
                                 : plan->off_moe_norm;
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
        pc.base_gate_w = mw.gate_w;
        pc.base_gate_q = mw.gate_q;
        pc.stride_gate = mw.stride_gate;
        pc.base_up_w = mw.up_w;
        pc.base_up_q = mw.up_q;
        pc.stride_up = mw.stride_up;
        pc.base_down_w = mw.down_w;
        pc.base_down_q = mw.down_q;
        pc.stride_down = mw.stride_down;
        pc.gate_sliced = mw.gate_sliced;
        pc.up_sliced = mw.up_sliced;
        pc.down_sliced = mw.down_sliced;
        pc.has_shared_expert = false;
        pc.emit_shared_expert = false;
        pc.tag_act = kTagActNeuron;
        pc.offset_norm_x = moe_in_off;
        pc.offset_hidden = l.is_parallel_dense_moe ? plan->off_moe_out : plan->neuron_layout.hidden;
        pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
        pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
        pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
        if (vec_s4 && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
            upload_moe_routes(ctx, route, moe_base, plan->moe_scratch, pc);
        }
        pc.vectorize_scatter_64lane = vec_s4;
        pc.cross_bucket_zero_bubble = cb_zb;
        pc.fuse_residual_add = !l.is_parallel_dense_moe;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;
        bind_pmoe_exps_bias(wbuf0, moe, pc);

        const MultiCoreCmdBuffer* post_tail = l.is_parallel_dense_moe ? &plan->post_cmds[i] : nullptr;
        const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
        if (do_wave_split) {
            const uint32_t split_idx = static_cast<uint32_t>(
                std::max<size_t>(2u, route.buckets.size() / wave_div));
            MoeFfnPrefillConfig w0 = pc;
            w0.bucket_begin = 0u;
            w0.bucket_end = split_idx;
            w0.emit_stage1_gather = true;
            w0.emit_stage4_scatter = false;

            MultiFullnetRequest req0;
            assemble_pmoe_wave(ctx, rt, wbuf0, 0, w0, route, moe_cmd, req0, nullptr);
            rt->launch_async(req0);
            ctx.stats.multi_fullnet_launches++;

            MoeFfnPrefillConfig w1 = pc;
            w1.bucket_begin = split_idx;
            w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
            w1.emit_stage1_gather = false;
            w1.emit_stage4_scatter = true;

            MultiFullnetRequest req1;
            assemble_pmoe_wave(ctx, rt, wbuf0, 1, w1, route, moe_cmd, req1, post_tail);
            if (i + 1u < n_layers) {
                rt->launch_async(req1);
                ctx.stats.multi_fullnet_launches++;
                rt->launch_sync(make_pre_req(i + 1u));
                ctx.stats.multi_fullnet_launches++;
            } else {
                rt->launch_sync(req1);
                ctx.stats.multi_fullnet_launches++;
            }
        } else {
            MultiFullnetRequest mreq;
            assemble_pmoe_wave(ctx, rt, wbuf0, static_cast<int>(i & 1u), pc, route, moe_cmd, mreq, post_tail);
            if (i + 1u < n_layers) {
                rt->launch_async(mreq);
                ctx.stats.multi_fullnet_launches++;
                rt->launch_sync(make_pre_req(i + 1u));
                ctx.stats.multi_fullnet_launches++;
            } else {
                rt->launch_sync(mreq);
                ctx.stats.multi_fullnet_launches++;
            }
        }
    }

    // Collect output hidden states for this chunk
    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
    } else if ((g.has_output_norm || g.has_lm_head) && !ctx.pending_hidden_bf16.empty()) {
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        auto download_row = [&](uint32_t local_idx, void* dst) {
            const uint64_t off = plan->neuron_layout.hidden + static_cast<uint64_t>(local_idx) * h_row_bytes;
            if (m_neu) {
                ctx.neuron_ion.invalidate(off, h_row_bytes);
                std::memcpy(dst, m_neu + off, h_row_bytes);
            } else {
                ctx.neuron_ion.download(dst, h_row_bytes, off);
            }
        };
        if (want_all_outputs) {
            for (uint32_t local = 0; local < cur_M; ++local) {
                download_row(local, ctx.pending_hidden_bf16.data() +
                                        static_cast<size_t>(tok_list[local]) * g.hidden_size);
            }
        } else {
            const auto& sel_ids = !prune_keep_host.empty() ? prune_keep_host : ctx.host_outids_buf;
            for (uint32_t oi = 0; oi < g.n_outputs && oi < sel_ids.size(); ++oi) {
                const int32_t tgt = sel_ids[oi];
                for (uint32_t local = 0; local < cur_M; ++local) {
                    if (static_cast<int32_t>(tok_list[local]) == tgt) {
                        download_row(local, ctx.pending_hidden_bf16.data() +
                                                static_cast<size_t>(oi) * g.hidden_size);
                        break;
                    }
                }
            }
        }
    }
}

ggml_status MultiDomainRequest::pmoe_prefill() {
    if (!all_unified_kv) {
        if ((g.M % graph_fa_streams) != 0u) return GGML_STATUS_FAILED;
        const uint32_t tps_chk = g.M / graph_fa_streams;
        bool streams_id = (graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
        if (streams_id) {
            for (const auto& dom : domains) {
                if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                    if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                        streams_id = false;
                        break;
                    }
                }
                if (!streams_id) break;
            }
        }
        prefill_use_stride_read = streams_id;
    }

    want_all_outputs = (g.inp_out_ids == nullptr && g.inp_prune_keep == nullptr) || need_h_nextn_all;
    if ((g.has_output_norm || g.has_lm_head) && (g.n_outputs > 0 || want_all_outputs)) {
        const uint32_t collect_rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    // Unified contiguous prefill raises chunk_cap to 2048 so pp2048/pp4096 read all 128 experts ONCE
    // per 2048 tokens instead of 4x (512)! Configurable via CV84X6_PMOE_PREFILL_CHUNK.
    const uint32_t unified_cap = static_cast<uint32_t>(
        std::clamp(env_int("CV84X6_PMOE_PREFILL_CHUNK", 2048), 64, 2048));
    const uint32_t total_streams = all_unified_kv ? 1u : graph_fa_streams;
    const uint32_t stream_group_cap =
        (!all_unified_kv && !prefill_use_stride_read) ? 4u : total_streams;
    const uint32_t chunk_cap = all_unified_kv ? unified_cap : std::max<uint32_t>(1u, 512u / stream_group_cap);
    const uint32_t total_steps = all_unified_kv ? g.M : (g.M / graph_fa_streams);
    std::vector<float> host_router_scores;
    MultiCoreCmdBuffer moe_cmd(rt->topology());

    for (uint32_t s0 = 0; s0 < total_streams; s0 += stream_group_cap) {
        const uint32_t cur_streams = std::min(stream_group_cap, total_streams - s0);
        for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
            const uint32_t cur_tps = std::min(chunk_cap, total_steps - c0);
            const uint32_t cur_M = all_unified_kv ? cur_tps : (cur_streams * cur_tps);
            std::vector<uint32_t> tok_list;
            tok_list.reserve(cur_M);
            if (all_unified_kv) {
                for (uint32_t i = 0; i < cur_M; ++i) tok_list.push_back(c0 + i);
            } else {
                const uint32_t tps_total = g.M / graph_fa_streams;
                for (uint32_t ls = 0; ls < cur_streams; ++ls) {
                    const uint32_t s = s0 + ls;
                    for (uint32_t i = 0; i < cur_tps; ++i) tok_list.push_back(s * tps_total + c0 + i);
                }
            }
            run_pmoe_prefill_chunk(tok_list, c0, cur_tps, chunk_cap, /*allow_lru=*/true,
                                   host_router_scores, moe_cmd, s0, cur_streams);
        }
    }

    return output();
}

} // namespace cv84x6::backend
