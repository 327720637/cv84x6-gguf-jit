#include "ops.hpp"
#include "backend/sequence.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <stdexcept>

namespace cv84x6::backend {

MoeDecodeMode parse_moe_decode_mode() {
    const char* v = std::getenv("CV84X6_MOE_DECODE_MODE");
    if (!v || v[0] == '\0') return MoeDecodeMode::ZeroBubble;
    if (std::strcmp(v, "ep") == 0 || std::strcmp(v, "expert_parallel") == 0) {
        return MoeDecodeMode::ExpertParallel;
    }
    if (std::strcmp(v, "legacy") == 0) {
        return MoeDecodeMode::Legacy;
    }
    return MoeDecodeMode::ZeroBubble;
}

// One permutation describes the gather into expert-major order, the
// inverse permutation and the FP32 weights are token-major per output term.
void upload_moe_routes(BackendContext& ctx, const MoeRouteResult& route, uint64_t base,
                       const MoeScratchLayout& layout, MoeFfnPrefillConfig& pc) {
    const uint32_t M = route.M, K = route.top_k;
    const size_t bytes = static_cast<size_t>(M) * K * sizeof(float);
    const bool mapped = ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped();
    const bool gather = M >= 8u && !env_flag("CV84X6_MOE_NO_INDEX_GATHER");
    const bool scatter = M >= 8u && !env_flag("CV84X6_MOE_NO_INDEX_SCATTER");
    const size_t last = scatter ? layout.scatter_t : (gather ? layout.gather_tok : layout.routing_w_t);
    const size_t span_bytes = last - layout.routing_w_t + bytes;
    uint8_t* mem_base = nullptr;
    std::vector<uint8_t> host;
    if (mapped) {
        mem_base = static_cast<uint8_t*>(ctx.neuron_ion.map()) + base + layout.routing_w_t;
    } else {
        host.resize(span_bytes);
        mem_base = host.data();
    }
    auto* weights = reinterpret_cast<float*>(mem_base);
    auto* rows = scatter ? reinterpret_cast<uint32_t*>(mem_base + (layout.scatter_t - layout.routing_w_t)) : nullptr;
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t m = 0; m < M; ++m) {
            const size_t out = static_cast<size_t>(k) * M + m;
            const size_t in = static_cast<size_t>(m) * K + k;
            weights[out] = route.expert_weights[in];
            if (rows) rows[out] = route.scatter_pos[in];
        }
    }
    pc.offset_routing_w_t = base + layout.routing_w_t;
    if (gather) {
        std::memcpy(mem_base + (layout.gather_tok - layout.routing_w_t), route.gather_tok.data(), bytes);
        pc.offset_gather_tok = base + layout.gather_tok;
        pc.direct_gather = M >= 64 && pc.hidden_size <= UINT16_MAX && pc.hidden_size % (kEuBytes / 2) == 0 &&
                           !env_flag("CV84X6_MOE_NO_DIRECT_INPUT");
    }
    if (scatter) pc.offset_scatter_t = base + layout.scatter_t;
    if (mapped) {
        ctx.neuron_ion.flush(pc.offset_routing_w_t, span_bytes);
    } else {
        ctx.neuron_ion.upload(host.data(), span_bytes, pc.offset_routing_w_t);
    }
}

// Shared experts use the same weight planes and scratch addresses for
// batched decode, ordinary prefill and HC/QSA graphs.
MoeFfnPrefillConfig shared_expert_config(const MatchedLlmGraph& g, size_t i, const ResolvedMoeWeights& mw,
                                         uint32_t rows, const NeuronLayout& nlayout,
                                         const MoeScratchLayout& mscratch) {
    const uint64_t moe_base = nlayout.total_bytes;
    const auto& l = g.layers[i];
    MoeFfnPrefillConfig sc;
    sc.M = rows;
    sc.hidden_size = g.hidden_size;
    sc.ffn_exp_size = l.moe.ffn_exp_size;
    sc.group_size = mw.group_size;
    sc.tag_weights = kTagLayerWeights;
    sc.has_shared_expert = true;
    sc.has_shared_gate = mw.has_shared_gate;
    sc.ffn_shexp_size = l.moe.ffn_shexp_size;
    sc.shexp_gate_bits = mw.sh_gate_bits;
    sc.shexp_up_bits = mw.sh_up_bits;
    sc.shexp_down_bits = mw.sh_down_bits;
    sc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
    sc.shexp_up_sym_zp = mw.sh_up_sym_zp;
    sc.shexp_down_sym_zp = mw.sh_down_sym_zp;
    sc.offset_shexp_gate_w = mw.sh_gate_w;
    sc.offset_shexp_gate_q = mw.sh_gate_q;
    sc.offset_shexp_up_w = mw.sh_up_w;
    sc.offset_shexp_up_q = mw.sh_up_q;
    sc.offset_shexp_down_w = mw.sh_down_w;
    sc.offset_shexp_down_q = mw.sh_down_q;
    sc.offset_shexp_gate_inp = mw.sh_gate_inp;
    sc.shared_gate_bf16 = mw.sh_gate_bf16;
    sc.tag_act = kTagActNeuron;
    sc.offset_norm_x = nlayout.norm;
    sc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
    sc.offset_shexp_out = moe_base + mscratch.shexp_out;
    sc.offset_shexp_gate_f = moe_base + mscratch.shexp_gate_f;
    sc.emit_start_barrier = false;
    sc.emit_end_barrier = true;
    return sc;
}

// Helper: populate TransformerLayerConfig for a MoE layer's Attention + ResNorm stage
void fill_moe_attn_layer_cfg(const BackendContext& ctx, const MatchedLlmGraph& g, size_t i, uint32_t M,
                             uint32_t kv_bucket, uint32_t max_seq, uint32_t n_heads, uint32_t n_kv_heads,
                             uint32_t head_dim, uint32_t rotary_dim, const NeuronLayout& nlayout,
                             const RopeMaskLayout& rlayout, BufferContext* wbuf0, BufferContext* kv_buf,
                             BufferContext* rec_buf, const MoeAuxPack& aux, uint64_t gdn_conv4_layer_off,
                             const MoeAttnCbParams& cb, TransformerLayerConfig& tcfg) {
    const auto& l = g.layers[i];
    const auto& ao = aux.layers[i];
    LayerQuantSpec qs;
    qs.is_gdn = l.is_gdn;
    qs.is_shortconv = l.is_shortconv;
    LayerWeightOffsets woff;
    woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
    woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);

    BufferContext* tmp_b = nullptr;
    RepackedTensorInfo mi;
    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
        if (t && t->type == GGML_TYPE_BF16) {
            ow = wbuf0->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        if (!resolve_weight_meta(t, tmp_b, mi)) {
            throw std::runtime_error("cv84x6-ggml-moe: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        qs.group_size = mi.group_size;
    };

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = kv_bucket;
    tcfg.max_seq = max_seq;
    tcfg.hidden_size = g.hidden_size;
    tcfg.ffn_size = l.ffn_size;
    tcfg.n_heads = n_heads ? n_heads : 16u;
    tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
    tcfg.head_dim = head_dim ? head_dim : 128u;
    tcfg.rotary_dim = rotary_dim;
    tcfg.rms_eps = l.attn_norm_eps;
    tcfg.is_gdn = l.is_gdn;
    tcfg.is_shortconv = l.is_shortconv;
    tcfg.shortconv_has_state = (l.shortconv_states_all != nullptr);
    tcfg.shortconv_kernel = l.shortconv_kernel;
    tcfg.shortconv_n_seqs = cb.shortconv_n_seqs;
    tcfg.shortconv_conv_w_tag = 13u;
    tcfg.shortconv_state_slot_stride = cb.shortconv_slot_stride;
    tcfg.gdn_chunkwise_wy = true;
    tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(g);
    tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
    tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
    tcfg.gdn_head_dim = l.gdn_head_dim;
    tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
    tcfg.gdn_alpha_is_bf16 = ao.gdn_alpha_is_bf16;
    tcfg.gdn_beta_is_bf16 = ao.gdn_beta_is_bf16;
    tcfg.gdn_aux_bf16_tag = 13u;
    tcfg.gdn_n_seqs = cb.gdn_n_seqs;
    tcfg.gdn_conv_slot_stride = cb.gdn_conv_slot_stride;
    tcfg.gdn_rec_slot_stride = cb.gdn_rec_slot_stride;
    tcfg.gdn_rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
    tcfg.fa_n_streams = cb.fa_n_streams;
    tcfg.fa_per_stream_kv_read = cb.fa_per_stream_kv_read;
    tcfg.fa_per_token_kv_write = cb.fa_per_token_kv_write;
    tcfg.fa_kv_write_runs = cb.fa_kv_write_runs;
    tcfg.fa_causal_suffix = cb.fa_causal_suffix;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.fa_kv_read_tags[s] = cb.fa_per_stream_kv_read ? kMoeMultiKvReadTags[s] : kTagKvKRead;
        tcfg.fa_kv_write_tags[s] = cb.fa_per_token_kv_write ? kMoeMultiKvWriteTags[s] : kTagKvKWrite;
        tcfg.fa_kv_write_sub256_offs[s] = cb.fa_kv_write_sub256_offs[s];
    }
    tcfg.skip_start_barrier = cb.skip_start_barrier;
    tcfg.use_multi_proj = ctx.opt_multi_proj;
    tcfg.use_fused_swiglu = ctx.opt_fused_swiglu;
    tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
    tcfg.neuron = nlayout;
    tcfg.rope_mask = rlayout;

    if (l.is_gdn) {
        bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp);
        bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp);
        if (ao.gdn_alpha_is_bf16) {
            woff.alpha_w = ao.gdn_alpha_bf16_off;
        } else {
            bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp);
        }
        if (ao.gdn_beta_is_bf16) {
            woff.beta_w = ao.gdn_beta_bf16_off;
        } else {
            bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp);
        }
        bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp);
        woff.conv_w = 0; // Patched to Tag 13 + ao.gdn_conv_w_off after finalize (or direct when gdn_conv_w_tag=13)!
        woff.neg_a = wbuf0->offset_of(l.gdn_ssm_a);
        woff.dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
        woff.ssm_norm_w = wbuf0->offset_of(l.gdn_ssm_norm);
        tcfg.gdn_conv_layer_offset = gdn_conv4_layer_off;
        tcfg.gdn_rec_layer_offset = rec_buf->offset_of(l.gdn_ssm_states_all);
        if (l.gdn_is_replay) {
            tcfg.gdn_is_replay = true;
            tcfg.gdn_replay_keep = cb.keep;
            tcfg.gdn_replay_n_pend = l.gdn_replay_n_pend;
            std::copy(cb.accepted.begin(), cb.accepted.end(), tcfg.gdn_replay_n_rep);
            tcfg.gdn_spk_slot_stride = l.gdn_spk->nb[1];
            tcfg.gdn_spv_slot_stride = l.gdn_spv->nb[1];
            tcfg.gdn_spgb_slot_stride = l.gdn_spgb->nb[1];
            tcfg.gdn_spk_layer_offset = rec_buf->offset_of(l.gdn_spk);
            tcfg.gdn_spv_layer_offset = rec_buf->offset_of(l.gdn_spv);
            tcfg.gdn_spgb_layer_offset = rec_buf->offset_of(l.gdn_spgb);
        }
    } else if (l.is_shortconv) {
        bind_q(l.shortconv_in_proj, woff.sc_in_w, woff.sc_in_q, qs.sc_in_bits, qs.sc_in_sym_zp);
        bind_q(l.shortconv_out_proj, woff.sc_out_w, woff.sc_out_q, qs.sc_out_bits, qs.sc_out_sym_zp);
        woff.sc_conv_w = ao.sc_conv_w_off;
        if (l.shortconv_states_all && rec_buf) {
            tcfg.shortconv_state_layer_offset = rec_buf->offset_of(l.shortconv_states_all);
        }
    } else {
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
        }
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);
        if (l.attn_sinks) woff.attn_sinks = wbuf0->offset_of(l.attn_sinks);
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_attn_sinks = (l.attn_sinks != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.qk_norm_post_rope = l.qk_norm_post_rope;
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);
    }
    if (!l.is_moe) {
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
    }
    tcfg.quant = qs;
    tcfg.weights = woff;
}

MoeRouterConfig moe_router_config(const MatchedLlmGraph& g, size_t i, uint32_t M, const NeuronLayout& nlayout,
                                  const MoeAuxPack& aux) {
    const auto& l = g.layers[i];
    const auto& ao = aux.layers[i];
    MoeRouterConfig rc;
    rc.M = M;
    rc.hidden_size = g.hidden_size;
    rc.n_experts = l.moe.n_experts;
    rc.gating_func = l.moe.gating_func;
    rc.apply_gating_on_npu = (l.moe.gating_func == MoeGatingFunc::Softmax ||
                              l.moe.gating_func == MoeGatingFunc::Sigmoid);
    rc.tag_input = kTagActNeuron;
    rc.offset_input = nlayout.norm;
    rc.tag_output = 11u; // kTagRouterOut
    rc.offset_output = 0;
    if (ao.router_is_bf16) {
        rc.weight_is_quantized = false;
        rc.tag_weight = 13u;
        rc.offset_weight = ao.router_w_bf16_off;
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo rm;
        if (!resolve_weight_meta(l.moe.gate_inp_w, tb, rm)) {
            throw std::runtime_error("cv84x6-ggml-moe: missing router weight meta");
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
    rc.tag_bias = 13u;
    rc.offset_router_bias = ao.router_bias_off;
    rc.emit_end_barrier = true;
    return rc;
}

MoeRouterTopKConfig make_router_topk(const MatchedLlmGraph& g, const MoeAuxPack& aux, size_t i,
                                     const NeuronLayout& nlayout) {
    const auto& moe = g.layers[i].moe;
    const auto src = moe_router_config(g, i, 1, nlayout, aux);
    MoeRouterTopKConfig r;
    r.hidden_size = src.hidden_size;
    r.n_experts = src.n_experts;
    r.top_k = moe.top_k;
    r.gating_func = src.gating_func;
    r.normalize_weights = moe.normalize_weights;
    r.norm_eps = moe.norm_eps;
    r.clamp_min = moe.clamp_min;
    r.weights_scale = moe.weights_scale;
    r.has_exp_probs_bias = aux.layers[i].has_exp_probs_b;
    r.has_router_bias = aux.layers[i].has_router_bias;
    r.has_down_exps_scale = aux.layers[i].has_down_exps_scale;
    r.compensated_norm = r.normalize_weights && !r.has_exp_probs_bias &&
        r.gating_func == MoeGatingFunc::Softmax && r.norm_eps == 0.0f &&
        r.clamp_min * r.n_experts <= 0.5f && consistent_short_gdn(g);
    r.tag_input = src.tag_input;
    r.offset_input = src.offset_input;
    r.weight_is_quantized = src.weight_is_quantized;
    r.weight_bits = src.weight_bits;
    r.group_size = src.group_size;
    r.sym_zp_bf16 = src.sym_zp_bf16;
    r.tag_weight = src.tag_weight;
    r.tag_scale_zp = src.tag_scale_zp;
    r.offset_weight = src.offset_weight;
    r.offset_scale_zp = src.offset_scale_zp;
    r.tag_aux = 13u;
    r.offset_iota_u32 = aux.iota_u32_off;
    r.offset_exp_probs_bias = aux.layers[i].exp_probs_b_off;
    r.offset_router_bias = aux.layers[i].router_bias_off;
    r.offset_down_exps_scale = aux.layers[i].down_exps_scale_off;
    return r;
}

MoeFfnOnChipDecodeConfig make_gather_ffn(const MatchedLlmGraph& g, size_t i, const ResolvedMoeWeights& mw,
                                         const NeuronLayout& nlayout, const MoeScratchLayout& mscratch,
                                         const MoeRouterTopKConfig& rtk, uint32_t p2_tn, bool fuse_residual) {
    const auto& l = g.layers[i];
    const uint64_t moe_base = nlayout.total_bytes;
    MoeFfnOnChipDecodeConfig omc;
    omc.hidden_size = g.hidden_size;
    omc.ffn_exp_size = l.moe.ffn_exp_size;
    omc.n_experts = l.moe.n_experts;
    omc.top_k = l.moe.top_k;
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
    omc.has_shared_expert = mw.has_shared;
    omc.has_shared_gate = mw.has_shared_gate;
    omc.ffn_shexp_size = l.moe.ffn_shexp_size;
    omc.shexp_gate_bits = mw.sh_gate_bits;
    omc.shexp_up_bits = mw.sh_up_bits;
    omc.shexp_down_bits = mw.sh_down_bits;
    omc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
    omc.shexp_up_sym_zp = mw.sh_up_sym_zp;
    omc.shexp_down_sym_zp = mw.sh_down_sym_zp;
    omc.tag_shexp_weights = kTagLayerWeights;
    omc.offset_shexp_gate_w = mw.sh_gate_w;
    omc.offset_shexp_gate_q = mw.sh_gate_q;
    omc.offset_shexp_up_w = mw.sh_up_w;
    omc.offset_shexp_up_q = mw.sh_up_q;
    omc.offset_shexp_down_w = mw.sh_down_w;
    omc.offset_shexp_down_q = mw.sh_down_q;
    omc.offset_shexp_gate_inp = mw.sh_gate_inp;
    omc.shared_gate_bf16 = mw.sh_gate_bf16;
    omc.tag_act = kTagActNeuron;
    omc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
    omc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
    omc.fuse_residual_add = fuse_residual;
    omc.max_phase2_tn = p2_tn;
    omc.emit_start_barrier = false;
    omc.emit_end_barrier = true;
    omc.offset_top_idx_eu = rtk.offset_top_idx_eu;
    omc.offset_top_w_eu = rtk.offset_top_w_eu;
    omc.offset_norm_x = nlayout.norm;
    omc.offset_hidden = nlayout.hidden;
    omc.glu_act = l.moe.glu_act;
    omc.glu_alpha = l.moe.glu_alpha;
    omc.glu_limit = l.moe.glu_limit;
    if (l.moe.gate_up_exps_b || l.moe.gate_exps_b || l.moe.up_exps_b || l.moe.down_exps_b) {
        BufferContext* wb = find_buffer(l.attn_norm_w->buffer);
        if (wb) {
            omc.tag_exps_bias = kTagLayerWeights;
            if (l.moe.gate_up_exps_b) {
                omc.has_gate_exps_bias = true;
                omc.has_up_exps_bias = true;
                omc.offset_gate_exps_bias = wb->offset_of(l.moe.gate_up_exps_b);
                omc.offset_up_exps_bias = omc.offset_gate_exps_bias + static_cast<uint64_t>(l.moe.ffn_exp_size) * 4ULL;
                omc.gate_exps_bias_stride = static_cast<uint64_t>(l.moe.ffn_exp_size) * 8ULL;
                omc.up_exps_bias_stride = static_cast<uint64_t>(l.moe.ffn_exp_size) * 8ULL;
            } else {
                if (l.moe.gate_exps_b) {
                    omc.has_gate_exps_bias = true;
                    omc.offset_gate_exps_bias = wb->offset_of(l.moe.gate_exps_b);
                }
                if (l.moe.up_exps_b) {
                    omc.has_up_exps_bias = true;
                    omc.offset_up_exps_bias = wb->offset_of(l.moe.up_exps_b);
                }
            }
            if (l.moe.down_exps_b) {
                omc.has_down_exps_bias = true;
                omc.offset_down_exps_bias = wb->offset_of(l.moe.down_exps_b);
            }
        }
    }
    return omc;
}

void check_route_guard(const MatchedLlmGraph& g, const float* guard, size_t score_bytes, size_t guard_stride) {
    const auto finite = [](float v) { return std::isfinite(v); };
    for (const auto& layer : g.layers) {
        if (layer.is_moe) {
            const float* weights = guard + score_bytes / sizeof(float);
            if (!std::all_of(guard, guard + g.M * layer.moe.n_experts, finite) ||
                !std::all_of(weights, weights + g.M * layer.moe.top_k * (kEuBytes / sizeof(float)), finite)) {
                throw std::domain_error("non-finite on-chip MoE route");
            }
        }
        guard += guard_stride / sizeof(float);
    }
}

void emit_moe_layer_router_step(MultiCoreCmdBuffer& cmd, const MatchedLlmGraph& g, size_t i, uint32_t M,
                                const NeuronLayout& nlayout, const MoeAuxPack& aux, uint16_t& msg) {
    MoeRouterConfig rc = moe_router_config(g, i, M, nlayout, aux);
    rc.barrier_msg_id = msg;
    msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
    emit_moe_router_4core(cmd, rc);
}

} // namespace cv84x6::backend
