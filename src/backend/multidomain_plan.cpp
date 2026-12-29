#include "multidomain_request.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

bool MultiDomainRequest::resolve_head_w(uint64_t& w_off, uint64_t& q_off, uint32_t& bits, uint32_t& gs,
                                        uint16_t& sym_zp) {
    if (g.lm_head_w->type == GGML_TYPE_BF16) {
        w_off = wbuf0->offset_of(g.lm_head_w);
        q_off = 0;
        bits = 16u;
        gs = 32u;
        sym_zp = 0;
        return true;
    }
    BufferContext* hb = nullptr;
    RepackedTensorInfo hmeta;
    if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return false;
    w_off = hmeta.w_offset;
    q_off = hmeta.q_offset;
    bits = hmeta.weight_bits;
    gs = hmeta.group_size;
    sym_zp = hmeta.sym_zp_bf16;
    return true;
}

CachedLlmPlan MultiDomainRequest::build_md_plan(const MultiDomainPlanReq& mreq) {
    CachedLlmPlan plan;
    const bool fused_glu = ctx.opt_fused_swiglu &&
        std::all_of(g.layers.begin() + static_cast<ptrdiff_t>(mreq.layer_begin),
                    g.layers.begin() + static_cast<ptrdiff_t>(mreq.layer_end),
                    [](const auto& l) {
                        return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                               ggml_is_quantized(l.w_up->type);
                    });
    const uint32_t eff_ple_layers = g.has_gated_ple
                                        ? ((mreq.ple_n_layers > 0u) ? mreq.ple_n_layers
                                                                    : static_cast<uint32_t>(g.layers.size()))
                                        : 0u;
    const uint32_t eff_ple_total_dim = eff_ple_layers * g.gated_ple_dim;
    NeuronLayout nlayout = plan_neuron_layout(
        mreq.cur_M, g.hidden_size, max_ffn,
        max_n_heads ? max_n_heads : 8u,
        max_n_kv_heads ? max_n_kv_heads : 1u,
        max_head_dim ? max_head_dim : 256u,
        any_attn_gate,
        /*gdn=*/0u, 0u, 0u,
        /*allocate_gate_up=*/!fused_glu,
        any_sep_attn_gate,
        g.has_gated_ple ? g.gated_ple_dim : 0u,
        eff_ple_layers,
        /*allocate_shortconv=*/false,
        any_fused_qkv);

    // Pack all domains' RopeMaskLayouts sequentially inside Tag 10.
    // If swa_sub_domain >= 0, append its n_sub sub-chunk layouts at [domains.size() .. domains.size()+n_sub).
    const bool has_swa_sub = (mreq.swa_sub_domain >= 0) && (mreq.swa_sub_M > 0u) && !mreq.swa_sub_bkts.empty();
    plan.domain_rope_layouts.resize(domains.size() + (has_swa_sub ? mreq.swa_sub_bkts.size() : 0u));
    uint64_t rope_cursor = 0;
    for (size_t d = 0; d < domains.size(); ++d) {
        if (has_swa_sub && static_cast<int>(d) == mreq.swa_sub_domain) {
            for (size_t s = 0; s < mreq.swa_sub_bkts.size(); ++s) {
                const bool causal_s = (s < mreq.swa_sub_causal.size()) ? mreq.swa_sub_causal[s] : false;
                RopeMaskLayout rl = plan_rope_mask_layout(mreq.swa_sub_M, domains[d].rotary_dim,
                                                          mreq.swa_sub_bkts[s], causal_s, 0);
                rl.cos_off += rope_cursor;
                rl.sin_off += rope_cursor;
                rl.mask_off += rope_cursor;
                if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
                plan.domain_rope_layouts[domains.size() + s] = rl;
                rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
            }
            plan.domain_rope_layouts[d] = plan.domain_rope_layouts[domains.size()];
        } else {
            const bool causal_d = (d < mreq.dom_causal.size()) ? mreq.dom_causal[d] : false;
            RopeMaskLayout rl = plan_rope_mask_layout(mreq.cur_M, domains[d].rotary_dim, mreq.dom_kv_buckets[d],
                                                      causal_d, 0);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            plan.domain_rope_layouts[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }
    }
    plan.total_rope_bytes = rope_cursor;
    plan.rope_layout = plan.domain_rope_layouts[0];

    std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
    MultiCoreCmdBuffer ple_cmd(rt->topology());
    MultiCoreCmdBuffer embd_norm_cmd(rt->topology());
    if ((mreq.layer_begin == 0 || mreq.ple_prologue_from_norm) && mreq.include_embd_norm && g.has_embd_norm) {
        RmsNormConfig en;
        en.M = mreq.cur_M;
        en.hidden = g.hidden_size;
        en.eps = g.embd_norm_eps;
        en.has_weight = false;
        en.tag_input = kTagActNeuron;
        en.tag_output = kTagActNeuron;
        en.offset_input = mreq.ple_prologue_from_norm ? nlayout.norm : nlayout.hidden;
        en.offset_output = mreq.ple_prologue_from_norm ? nlayout.norm : nlayout.hidden;
        en.emit_end_barrier = true;
        en.barrier_msg_id = 0x18;
        emit_rmsnorm_4core(embd_norm_cmd, en);
        embd_norm_cmd.finalize();
        cmd_ptrs.push_back(&embd_norm_cmd);
    }

    if (mreq.include_ple_prologue && g.has_gated_ple) {
        GatedPlePrologueConfig pcfg;
        pcfg.M = mreq.cur_M;
        pcfg.hidden_size = g.hidden_size;
        pcfg.ple_dim = g.gated_ple_dim;
        pcfg.n_layers = eff_ple_layers;
        pcfg.proj_eps = g.gated_ple_proj_norm_eps;
        pcfg.proj_norm_scale = g.gated_ple_proj_norm_scale;
        pcfg.tag_act = kTagActNeuron;
        pcfg.offset_hidden = mreq.ple_prologue_from_norm ? nlayout.norm : nlayout.hidden;
        pcfg.offset_ple_tok_embd = nlayout.ple_tok_embd;
        pcfg.offset_ple_inp = nlayout.ple_inp;
        pcfg.tag_norm_w = kTagLayerWeights;
        pcfg.offset_norm_w = wbuf0->offset_of(g.gated_ple_proj_norm_w);
        const ggml_tensor* mpw = g.gated_ple_model_proj_w;
        if (mpw->type == GGML_TYPE_BF16) {
            pcfg.proj_bits = 16u;
            pcfg.tag_proj_w = kTagLayerWeights;
            pcfg.offset_proj_w = wbuf0->offset_of(mpw);
        } else if (aux_bf16_offs.count(mpw)) {
            pcfg.proj_bits = 16u;
            pcfg.tag_proj_w = 16u;
            pcfg.offset_proj_w = aux_bf16_offs.at(mpw);
        } else {
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            if (!resolve_weight_meta(mpw, tb, mi)) {
                throw std::runtime_error("cv84x6-ggml: missing gated PLE model_proj meta");
            }
            pcfg.proj_bits = mi.weight_bits;
            pcfg.group_size = mi.group_size;
            pcfg.proj_sym_zp = mi.sym_zp_bf16;
            pcfg.tag_proj_w = kTagLayerWeights;
            pcfg.tag_proj_q = kTagLayerWeights;
            pcfg.offset_proj_w = mi.w_offset;
            pcfg.offset_proj_q = mi.q_offset;
        }
        uint16_t pmsg = 0x18;
        emit_gated_ple_prologue_4core(ple_cmd, pcfg, pmsg);
        ple_cmd.finalize();
        cmd_ptrs.push_back(&ple_cmd);
    }

    const size_t layer_cmd_base = cmd_ptrs.size();
    std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
    std::vector<detail::LayerBindings> bindings;
    bindings.reserve((mreq.layer_end - mreq.layer_begin) * 3u);

    // Guard against the 8192B MULTI_FULLNET coprocessor payload limit (~114 cmd_groups max).
    size_t swa_sub_layers_cnt = 0;
    if (has_swa_sub) {
        for (size_t i = mreq.layer_begin; i < mreq.layer_end; ++i) {
            if (static_cast<int>(layer_domain[i]) == mreq.swa_sub_domain) ++swa_sub_layers_cnt;
        }
    }
    const size_t projected_groups = cmd_ptrs.size() + (mreq.layer_end - mreq.layer_begin) +
                                    swa_sub_layers_cnt * 2u + (mreq.include_head ? 1u : 0u);
    const bool allow_swa_sub_groups = has_swa_sub && (projected_groups <= 108u);

    auto bind_any_w = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                          uint32_t& bits, uint16_t& sym_zp, uint32_t& gs, uint8_t& out_tag) {
        out_tag = kTagLayerWeights;
        if (t->type == GGML_TYPE_BF16) {
            ow = wbuf0->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        auto it_aux = aux_bf16_offs.find(t);
        if (it_aux != aux_bf16_offs.end()) {
            ow = it_aux->second;
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            out_tag = 16u;
            return;
        }
        BufferContext* tb = nullptr;
        RepackedTensorInfo mi;
        if (!resolve_weight_meta(t, tb, mi)) {
            throw std::runtime_error("cv84x6-ggml: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        gs = mi.group_size;
    };

    for (size_t i = mreq.layer_begin; i < mreq.layer_end; ++i) {
        const auto& l = g.layers[i];
        const uint32_t d = layer_domain[i];
        const auto& dom = domains[d];

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);

        uint8_t dummy_tag = kTagLayerWeights;
        if (l.wqkv != nullptr) {
            bind_any_w(l.wqkv, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, qs.group_size, dummy_tag);
            if (l.wqkv_b) woff.q_b = wbuf0->offset_of(l.wqkv_b);
        } else {
            bind_any_w(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, qs.group_size, dummy_tag);
            if (!l.kv_shared) {
                bind_any_w(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, qs.group_size, dummy_tag);
                if (!l.k_eq_v) {
                    bind_any_w(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, qs.group_size, dummy_tag);
                }
            }
        }
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_any_w(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                       qs.attn_gate_bits, qs.attn_gate_sym_zp, qs.group_size, dummy_tag);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
        }
        bind_any_w(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, qs.group_size, dummy_tag);
        bind_any_w(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, qs.group_size, dummy_tag);
        bind_any_w(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, qs.group_size, dummy_tag);
        bind_any_w(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, qs.group_size, dummy_tag);

        uint8_t ple_gate_tag = kTagLayerWeights;
        uint8_t ple_proj_tag = kTagLayerWeights;
        if (l.has_gated_ple) {
            bind_any_w(l.gated_ple_gate_w, woff.ple_gate_w, woff.ple_gate_q,
                       qs.ple_gate_bits, qs.ple_gate_sym_zp, qs.group_size, ple_gate_tag);
            bind_any_w(l.gated_ple_proj_w, woff.ple_proj_w, woff.ple_proj_q,
                       qs.ple_proj_bits, qs.ple_proj_sym_zp, qs.group_size, ple_proj_tag);
            woff.ple_post_norm_w = wbuf0->offset_of(l.gated_ple_post_norm_w);
            woff.ple_inp_off = static_cast<uint64_t>(l.gated_ple_slice_idx) * g.gated_ple_dim * 2ULL;
        }

        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);
        if (l.attn_sinks) woff.attn_sinks = wbuf0->offset_of(l.attn_sinks);

        TransformerLayerConfig tcfg;
        tcfg.has_attn_sinks = (l.attn_sinks != nullptr);
        tcfg.M = mreq.cur_M;
        tcfg.kv_bucket = mreq.dom_kv_buckets[d];
        tcfg.max_seq = dom.max_seq;
        tcfg.hidden_size = g.hidden_size;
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
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
        tcfg.has_out_scale = (l.out_scale != nullptr);
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_q_bias = (l.wqkv != nullptr) ? (l.wqkv_b != nullptr) : (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wqkv == nullptr) && (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wqkv == nullptr) && (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.attn_output_gate_per_head = (l.attn_output_gate && l.attn_output_gate_per_head);
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
        tcfg.has_gated_ple = l.has_gated_ple;
        tcfg.ple_dim = g.gated_ple_dim;
        tcfg.ple_total_dim = eff_ple_total_dim;
        tcfg.ple_glu_act = l.gated_ple_glu_act;
        tcfg.ple_gate_tag = ple_gate_tag;
        tcfg.ple_proj_tag = ple_proj_tag;

        tcfg.fa_n_streams = mreq.fa_n_streams;
        tcfg.fa_per_token_kv_write = mreq.per_token_write && !l.kv_shared;
        tcfg.fa_per_stream_kv_read = mreq.per_stream_read;
        tcfg.fa_causal_suffix = (d < mreq.dom_causal.size()) ? mreq.dom_causal[d] : false;
        tcfg.fa_kv_read_stream_stride = (mreq.use_stride_read && dom.n_kv_streams > 1u) ? dom.kv_stream_bytes : 0ULL;
        tcfg.fa_tag_kv_k_read = kDomReadTags[d];
        tcfg.fa_tag_kv_v_read = kDomReadTags[d];
        tcfg.fa_tag_kv_k_write = kDomSingleWriteTags[d];
        tcfg.fa_tag_kv_v_write = kDomSingleWriteTags[d];
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tcfg.fa_kv_read_tags[s] = (mreq.per_stream_read && s < 4u)
                                          ? kDomMsReadTags[d][s]
                                          : kDomReadTags[d];
            tcfg.fa_kv_write_tags[s] = mreq.per_stream_read
                                           ? ((s < 4u) ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d])
                                           : kDomUnifiedWriteTags[d][s];
        }
        if (!l.kv_shared && d < mreq.dom_write_runs.size()) {
            tcfg.fa_kv_write_runs = mreq.dom_write_runs[d];
        }

        tcfg.use_multi_proj = ctx.opt_multi_proj;
        tcfg.use_fused_swiglu = fused_glu;
        tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
        tcfg.quant = qs;
        tcfg.neuron = nlayout;
        tcfg.rope_mask = plan.domain_rope_layouts[d];

        uint64_t kv_k_off = dom.kv_buf->offset_of(l.k_cache);
        uint64_t kv_v_off = dom.kv_buf->offset_of(l.v_cache);

        auto add_part = [&](const TransformerLayerConfig& pcfg, LayerPart part, uint64_t kk_off, uint64_t kv_off) {
            const MultiCoreCmdBuffer* tmpl_ptr = nullptr;
            for (const auto& t : pending) {
                if (t->matches(pcfg, part) &&
                    t->cfg.M == pcfg.M &&
                    t->cfg.fa_causal_suffix == pcfg.fa_causal_suffix &&
                    t->cfg.neuron.q == pcfg.neuron.q &&
                    t->cfg.neuron.k == pcfg.neuron.k &&
                    t->cfg.neuron.v == pcfg.neuron.v &&
                    t->cfg.neuron.attn_out == pcfg.neuron.attn_out &&
                    t->cfg.fa_kv_write_runs.size() == pcfg.fa_kv_write_runs.size() &&
                    (pcfg.fa_kv_write_runs.empty() ||
                     (t->cfg.fa_kv_write_runs[0].tok_start == pcfg.fa_kv_write_runs[0].tok_start &&
                      t->cfg.fa_kv_write_runs[0].tok_len == pcfg.fa_kv_write_runs[0].tok_len &&
                      t->cfg.fa_kv_write_runs[0].cell_offset == pcfg.fa_kv_write_runs[0].cell_offset))) {
                    tmpl_ptr = &t->code;
                    break;
                }
            }
            if (!tmpl_ptr) {
                auto t = std::make_shared<DenseLayerTemplate>();
                t->cfg = pcfg;
                t->part = part;
                tmpl_ptr = &t->code;
                pending.push_back(std::move(t));
            }
            cmd_ptrs.push_back(tmpl_ptr);

            auto lb = detail::LayerBindings::attention(woff, kk_off, kv_off);
            if (l.has_gated_ple && ple_gate_tag != kTagLayerWeights) {
                lb.set(PatchRole::Weight, ple_gate_tag, woff.ple_gate_w, kSlotGatedPleGateProj);
            }
            if (l.has_gated_ple && ple_proj_tag != kTagLayerWeights) {
                lb.set(PatchRole::Weight, ple_proj_tag, woff.ple_proj_w, kSlotGatedPleProj);
            }
            bindings.push_back(std::move(lb));
        };

        const bool use_swa_sub_layer =
            allow_swa_sub_groups && static_cast<int>(d) == mreq.swa_sub_domain &&
            !tcfg.fused_qkv && !tcfg.attn_output_gate;
        if (use_swa_sub_layer) {
            // Read Q/K/V weights ONCE at full cur_M, run all sub_M FlashAttention sub-chunks
            // inside ONE combined cmd_group (only 3 groups/layer -> well under 8192B payload limit!),
            // then Output+FFN+PLE ONCE at full cur_M!
            add_part(tcfg, LayerPart::Qkv, kv_k_off, kv_v_off);

            // Deduplicate the combined sub-chunk Attention cmd buffer across identical SWA layers
            const MultiCoreCmdBuffer* combined_ptr = nullptr;
            for (const auto& t : pending) {
                if (t->part == LayerPart::Attention && t->matches(tcfg, LayerPart::Attention)) {
                    combined_ptr = &t->code;
                    break;
                }
            }
            if (!combined_ptr) {
                auto t = std::make_shared<DenseLayerTemplate>();
                t->cfg = tcfg;
                t->part = LayerPart::Attention;
                MultiCoreCmdBuffer acmd(rt->topology());
                uint16_t amsg = 0x18;
                auto next_amsg = [&]() -> uint16_t {
                    uint16_t m = amsg;
                    amsg = static_cast<uint16_t>(0x18 + ((amsg - 0x18 + 1) & 0x3F));
                    return m;
                };
                const uint64_t q_sub_b = static_cast<uint64_t>(mreq.swa_sub_M) * l.n_heads * l.head_dim * 2ULL;
                const uint64_t kv_sub_b = static_cast<uint64_t>(mreq.swa_sub_M) * l.n_kv_heads * l.head_dim * 2ULL;
                const uint64_t hd_b = static_cast<uint64_t>(dom.head_dim) * 2ULL;
                for (size_t s = 0; s < mreq.swa_sub_bkts.size(); ++s) {
                    const RopeMaskLayout& srl = plan.domain_rope_layouts[domains.size() + s];
                    const uint64_t rsh_b = static_cast<uint64_t>(mreq.swa_sub_r_shifts[s]) * hd_b;
                    GqaAttentionConfig attn;
                    attn.M = mreq.swa_sub_M;
                    attn.kv_bucket = mreq.swa_sub_bkts[s];
                    attn.max_seq = dom.max_seq;
                    attn.n_heads = l.n_heads;
                    attn.n_kv_heads = l.n_kv_heads;
                    attn.head_dim = l.head_dim;
                    attn.rotary_dim = dom.rotary_dim;
                    attn.has_rope = l.has_rope;
                    attn.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    attn.attn_scale = l.attn_scale;
                    attn.has_qk_norm = (l.q_norm_w != nullptr) && !l.has_full_qk_norm;
                    attn.has_v_norm = l.has_v_norm;
                    attn.v_norm_eps = l.v_norm_eps;
                    attn.skip_kv_write = l.kv_shared;
                    attn.rms_eps = l.attn_norm_eps;
                    attn.n_streams = 1u;
                    attn.per_token_kv_write = false;
                    attn.causal_suffix = (s < mreq.swa_sub_causal.size()) ? mreq.swa_sub_causal[s] : false;
                    attn.diagonal_mask = srl.diagonal_mask;
                    attn.per_stream_kv_read = false;
                    attn.kv_read_stream_stride = 0ULL;
                    for (uint32_t st = 0; st < GqaAttentionConfig::kMaxTagStreams; ++st) {
                        attn.kv_read_tags[st] = kDomReadTags[d];
                        attn.kv_write_tags[st] = kDomSingleWriteTags[d];
                    }
                    if (!l.kv_shared) {
                        attn.kv_write_runs = {KvWriteRun{
                            0u, mreq.swa_sub_M,
                            static_cast<uint32_t>(mreq.swa_k0 + s * mreq.swa_sub_M - mreq.swa_sub_r_shifts[s])}};
                    }
                    attn.tag_q = kTagActNeuron;
                    attn.tag_k = kTagActNeuron;
                    attn.tag_v = kTagActNeuron;
                    attn.tag_out = kTagActNeuron;
                    attn.offset_q = nlayout.q + s * q_sub_b;
                    attn.offset_k = nlayout.k + s * kv_sub_b;
                    attn.offset_v = l.k_eq_v ? (nlayout.k + s * kv_sub_b) : (nlayout.v + s * kv_sub_b);
                    attn.offset_out = nlayout.attn_out + s * q_sub_b;
                    attn.tag_qk_norm_w = kTagLayerWeights;
                    attn.offset_q_norm_w = 0ULL;
                    attn.offset_k_norm_w = 0ULL;
                    attn.slot_q_norm_w = kSlotQNormW;
                    attn.slot_k_norm_w = kSlotKNormW;
                    attn.has_attn_sinks = (l.attn_sinks != nullptr);
                    attn.tag_attn_sinks = kTagLayerWeights;
                    attn.offset_attn_sinks = 0ULL;
                    attn.slot_attn_sinks = kSlotAttnSinks;
                    attn.tag_kv_k_read = kDomReadTags[d];
                    attn.tag_kv_v_read = kDomReadTags[d];
                    attn.tag_kv_k_write = kDomSingleWriteTags[d];
                    attn.tag_kv_v_write = kDomSingleWriteTags[d];
                    // Bake rsh_b into the template; LayerBindings::apply adds kv_k_off / kv_v_off!
                    attn.offset_kv_k_read = rsh_b;
                    attn.offset_kv_v_read = rsh_b;
                    attn.offset_kv_k_write = rsh_b;
                    attn.offset_kv_v_write = rsh_b;
                    attn.slot_kv_k_read = kSlotKvKRead;
                    attn.slot_kv_v_read = kSlotKvVRead;
                    attn.slot_kv_k_write = kSlotKvKWrite;
                    attn.slot_kv_v_write = kSlotKvVWrite;
                    attn.tag_rope_mask = kTagRopeMask;
                    attn.offset_rope_cos = srl.cos_off;
                    attn.offset_rope_sin = srl.sin_off;
                    attn.offset_attn_mask = srl.mask_off;
                    attn.offset_kv_rows = srl.kv_rows_off;
                    attn.offset_splitk_scratch = nlayout.fa_splitk;
                    attn.emit_end_barrier = true;
                    const bool use_splitk = attn.can_shard_splitk(acmd.num_cores());
                    if (attn.can_shard_queries(acmd.num_cores()) || attn.can_shard_streams(acmd.num_cores()) || use_splitk) {
                        attn.kv_ready_msg_id = next_amsg();
                    }
                    if (use_splitk) {
                        attn.splitk_ready_msg_id = next_amsg();
                    }
                    attn.barrier_msg_id = next_amsg();
                    emit_gqa_attention_4core(acmd, attn);
                }
                acmd.finalize();
                t->code = std::move(acmd);
                combined_ptr = &t->code;
                pending.push_back(std::move(t));
            }
            cmd_ptrs.push_back(combined_ptr);
            auto lb_attn = detail::LayerBindings::attention(woff, kv_k_off, kv_v_off);
            bindings.push_back(std::move(lb_attn));

            add_part(tcfg, LayerPart::Output, kv_k_off, kv_v_off);
        } else {
            add_part(tcfg, LayerPart::Whole, kv_k_off, kv_v_off);
        }
    }

    g_thread_pool().parallel_for(pending.size(), 1, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            if (pending[i]->code.core(0).bdc_cmd_count() > 0u ||
                pending[i]->code.core(0).gdma_cmd_count() > 0u) {
                continue; // Already built (combined SWA sub-chunk Attention)
            }
            pending[i]->code = detail::jit_layer_part_4core(
                pending[i]->cfg, pending[i]->part, rt->num_cores(), rt->core_start());
        }
    });

    MultiCoreCmdBuffer head_cmd(rt->topology());
    if (mreq.include_head && g.has_output_norm && g.has_lm_head) {
        uint64_t hw_off = 0, hq_off = 0;
        uint32_t hbits = 4, hgs = 32;
        uint16_t hzp = 0;
        if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) {
            throw std::runtime_error("cv84x6-ggml: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = mreq.cur_M;
        hc.hidden_size = g.hidden_size;
        hc.vocab_size = g.vocab_size;
        hc.lm_head_bits = hbits;
        hc.group_size = hgs;
        hc.lm_head_sym_zp = hzp;
        hc.rms_eps = g.output_norm_eps;
        hc.has_output_bias = (g.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = nlayout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = nlayout.norm;
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
        hc.offset_lm_head_w = hw_off;
        hc.offset_lm_head_q = hq_off;
        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_scale = g.logit_scale;
        hc.logit_softcap = g.logit_softcap;
        head_cmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
        cmd_ptrs.push_back(&head_cmd);
    }

    plan.cmd = detail::StaticProgram::upload_groups(
        *rt, cmd_ptrs, ctx.opt_mmap_ion, g_thread_pool(),
        [&](size_t idx, const CoreCmdStream& core, uint8_t* gdma) {
            if (idx >= layer_cmd_base && (idx - layer_cmd_base) < bindings.size()) {
                bindings[idx - layer_cmd_base].apply(core, gdma);
            }
        });
    plan.neuron_layout = nlayout;
    plan.chunk_M = mreq.cur_M;
    plan.kv_bucket = mreq.dom_kv_buckets[0];
    plan.includes_head = mreq.include_head && g.has_output_norm && g.has_lm_head;
    plan.n_groups = static_cast<uint32_t>(cmd_ptrs.size());
    return plan;
}

CachedLlmPlan* MultiDomainRequest::lookup_or_build_md_prefill(uint64_t plan_key, const MultiDomainPlanReq& mreq,
                                                              bool use_lru) {
    if (use_lru) {
        auto it = ctx.prefill_plans.find(plan_key);
        if (it != ctx.prefill_plans.end()) {
            ctx.stats.plan_cache_hits++;
            return &it->second;
        }
        ctx.stats.plan_cache_misses++;
        if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
            uint64_t evict = ctx.prefill_lru.front();
            ctx.prefill_lru.pop_front();
            ctx.prefill_plans.erase(evict);
        }
        auto ins = ctx.prefill_plans.emplace(plan_key, build_md_plan(mreq));
        ctx.prefill_lru.push_back(plan_key);
        return &ins.first->second;
    }
    if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
        ctx.stats.plan_cache_hits++;
        return &ctx.tail_prefill_plan;
    }
    ctx.stats.plan_cache_misses++;
    ctx.tail_prefill_plan = build_md_plan(mreq);
    ctx.tail_prefill_key = plan_key;
    return &ctx.tail_prefill_plan;
}

} // namespace cv84x6::backend
