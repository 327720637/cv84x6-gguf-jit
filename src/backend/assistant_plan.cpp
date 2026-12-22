#include "assistant_request.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

CachedMtpPlan AssistantRequest::build_assist_plan(uint32_t cur_M, const std::vector<uint32_t>& dom_buckets,
                                                  bool fuse_post_proj, bool fuse_lm_head) {
    // Plan neuron layout covering max Q/attn/FFN across all heterogeneous draft layers
    const uint32_t eff_heads = std::max(max_n_heads, (max_q_dim + max_head_dim - 1u) / max_head_dim);
    MtpNeuronLayout mnl;
    mnl.layer_neuron = plan_neuron_layout(
        cur_M, H_draft, max_ffn, eff_heads, max_n_kv_heads, max_head_dim,
        /*attn_output_gate=*/false, 0, 0, 0, /*allocate_gate_up=*/false);
    uint64_t cur = mnl.layer_neuron.total_bytes;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    mnl.e_in = m.has_enorm_hnorm ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in) : 0ULL;
    mnl.h_in = m.has_enorm_hnorm ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in) : 0ULL;
    mnl.eh_concat = alloc_bf16(static_cast<uint64_t>(cur_M) * (2ULL * H_in));
    const uint64_t post_out_off =
        (fuse_post_proj && m.post_proj_w != nullptr)
            ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in)
            : 0ULL;
    mnl.total_bytes = cur;

    CachedMtpPlan plan;
    plan.domain_rope_layouts.resize(domains.size());
    uint64_t rope_off = 0;
    for (size_t d = 0; d < domains.size(); ++d) {
        RopeMaskLayout rl = plan_rope_mask_layout(cur_M, domains[d].rotary_dim, dom_buckets[d]);
        rl.cos_off += rope_off;
        rl.sin_off += rope_off;
        rl.mask_off += rope_off;
        rope_off += rl.total_bytes;
        plan.domain_rope_layouts[d] = rl;
    }
    plan.rope_total_bytes = rope_off;
    plan.rope_layout = plan.domain_rope_layouts[0];
    plan.post_proj_out_off = post_out_off;

    std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
    std::vector<detail::LayerBindings> bindings;

    // Group 0: MTP Prologue -> layer_neuron.hidden
    MultiCoreCmdBuffer pro_cmd(rt->topology());
    {
        uint16_t pmsg = 0x18;
        MtpPrologueConfig pro;
        pro.M = cur_M;
        pro.hidden_size = H_draft;
        pro.in_hidden_size = H_in;
        pro.has_enorm_hnorm = m.has_enorm_hnorm;
        pro.enorm_eps = m.enorm_eps;
        pro.hnorm_eps = m.hnorm_eps;
        pro.eh_is_bf16 = eh_is_bf16;
        pro.eh_bits = eh_meta.weight_bits;
        pro.eh_group_size = eh_meta.group_size;
        pro.eh_sym_zp = eh_meta.sym_zp_bf16;
        pro.has_eh_bias = (m.eh_proj_b != nullptr);
        pro.tag_act = kTagActNeuron;
        pro.offset_e_in = mnl.e_in;
        pro.offset_h_in = mnl.h_in;
        pro.offset_eh_concat = mnl.eh_concat;
        pro.offset_hidden_out = mnl.layer_neuron.hidden;
        pro.tag_weights = kTagLayerWeights;
        if (m.enorm_w) pro.offset_enorm_w = wbuf0->offset_of(m.enorm_w);
        if (m.hnorm_w) pro.offset_hnorm_w = wbuf0->offset_of(m.hnorm_w);
        pro.offset_eh_w = eh_w_off;
        pro.offset_eh_q = eh_q_off;
        if (m.eh_proj_b) pro.offset_eh_b = wbuf0->offset_of(m.eh_proj_b);
        pro.emit_start_barrier = true;
        pro.emit_end_barrier = true;
        emit_mtp_prologue_4core(pro_cmd, pro, pmsg);
        pro_cmd.finalize();
        cmd_ptrs.push_back(&pro_cmd);
    }

    // Groups 1..N: Heterogeneous KV-shared 4-norm GEGLU/SwiGLU layers
    const size_t layer_cmd_base = cmd_ptrs.size();
    std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& l = m.layers[i];
        const uint32_t d = layer_domain[i];
        const auto& dom = domains[d];

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                          uint32_t& bits, uint16_t& sym_zp) {
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            if (!resolve_weight_meta(t, tb, mi)) {
                throw std::runtime_error("cv84x6-ggml-mtp: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            qs.group_size = mi.group_size;
        };
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

        TransformerLayerConfig tcfg;
        tcfg.M = cur_M;
        tcfg.kv_bucket = dom_buckets[d];
        tcfg.max_seq = dom.max_seq;
        tcfg.hidden_size = H_draft;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = l.n_heads;
        tcfg.n_kv_heads = l.n_kv_heads;
        tcfg.head_dim = l.head_dim;
        tcfg.rotary_dim = dom.rotary_dim;
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.rms_eps = l.attn_norm_eps;
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.has_v_norm = false; // Read-only KV-shared layer: V is already normalized in target cache!
        tcfg.fa_skip_kv_write = true;
        tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.has_out_scale = (l.out_scale != nullptr);
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.fa_tag_kv_k_read = dom.tag_k_read;
        tcfg.fa_tag_kv_v_read = dom.tag_v_read;
        tcfg.fa_tag_kv_k_write = dom.tag_k_read;
        tcfg.fa_tag_kv_v_write = dom.tag_v_read;
        tcfg.skip_start_barrier = true;
        tcfg.use_multi_proj = false;
        tcfg.use_fused_swiglu = ctx.opt_fused_swiglu;
        tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
        tcfg.quant = qs;
        tcfg.neuron = mnl.layer_neuron;
        tcfg.rope_mask = plan.domain_rope_layouts[d];

        const MultiCoreCmdBuffer* tmpl_ptr = nullptr;
        for (const auto& t : pending) {
            if (t->matches(tcfg, LayerPart::Whole)) {
                tmpl_ptr = &t->code;
                break;
            }
        }
        if (!tmpl_ptr) {
            auto t = std::make_shared<DenseLayerTemplate>();
            t->cfg = tcfg;
            t->part = LayerPart::Whole;
            tmpl_ptr = &t->code;
            pending.push_back(std::move(t));
        }
        cmd_ptrs.push_back(tmpl_ptr);

        uint64_t kv_k_off = dom.kv_buf->offset_of(l.k_cache);
        uint64_t kv_v_off = dom.kv_buf->offset_of(l.v_cache);
        bindings.push_back(detail::LayerBindings::attention(woff, kv_k_off, kv_v_off));
    }

    g_thread_pool().parallel_for(pending.size(), 1, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            pending[i]->code = detail::jit_layer_part_4core(
                pending[i]->cfg, LayerPart::Whole, rt->num_cores(), rt->core_start());
        }
    });

    // Final Head Group: shared_head_norm -> optional post_proj (t_h_nextn) -> optional lm_head (t_logits)
    MultiCoreCmdBuffer head_cmd(rt->topology());
    {
        uint16_t hmsg = 0x18;
        auto next_hmsg = [&]() -> uint16_t {
            uint16_t r = hmsg;
            hmsg = static_cast<uint16_t>(0x18 + ((hmsg - 0x18 + 1) & 0x3F));
            return r;
        };
        RmsNormConfig rn;
        rn.M = cur_M;
        rn.hidden = H_draft;
        rn.eps = m.shared_head_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = mnl.layer_neuron.hidden;
        rn.tag_weight = kTagHeadWeights;
        rn.offset_weight = head_wbuf->offset_of(m.shared_head_norm_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = mnl.layer_neuron.norm;
        rn.weight_role = PatchRole::None;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_hmsg();
        emit_rmsnorm_4core(head_cmd, rn);

        if (fuse_post_proj && m.post_proj_w != nullptr) {
            if (post_is_bf16) {
                Bf16MatMulConfig pm;
                pm.M = cur_M;
                pm.K = H_draft;
                pm.N = H_in;
                pm.tag_input = kTagActNeuron;
                pm.offset_input = mnl.layer_neuron.norm;
                pm.tag_output = kTagActNeuron;
                pm.offset_output = post_out_off;
                pm.tag_weight = kTagHeadWeights;
                pm.offset_weight = post_w_off;
                pm.has_bias = (m.post_proj_b != nullptr);
                pm.tag_bias = kTagHeadWeights;
                if (m.post_proj_b) pm.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                pm.emit_barriers = false;
                emit_bf16_matmul_4core(head_cmd, pm);
            } else {
                Dq2MatMulConfig pm;
                pm.M = cur_M;
                pm.K = H_draft;
                pm.N = H_in;
                pm.group_size = post_meta.group_size;
                pm.weight_bits = post_meta.weight_bits;
                pm.sym_zp_bf16 = post_meta.sym_zp_bf16;
                pm.tag_input = kTagActNeuron;
                pm.offset_input = mnl.layer_neuron.norm;
                pm.tag_output = kTagActNeuron;
                pm.offset_output = post_out_off;
                pm.tag_weight = kTagHeadWeights;
                pm.offset_weight = post_w_off;
                pm.tag_scale_zp = kTagHeadWeights;
                pm.offset_scale_zp = post_q_off;
                pm.allow_k_outer_resident_y = true;
                pm.emit_barriers = false;
                emit_dq2_matmul_4core(head_cmd, pm);
                if (m.post_proj_b) {
                    head_cmd.emit_all_cores_barrier(next_hmsg());
                    BiasAddConfig ba;
                    ba.M = cur_M;
                    ba.N = H_in;
                    ba.tag_input = kTagActNeuron;
                    ba.offset_input = post_out_off;
                    ba.tag_bias = kTagHeadWeights;
                    ba.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                    ba.tag_output = kTagActNeuron;
                    ba.offset_output = post_out_off;
                    ba.bias_role = PatchRole::None;
                    ba.emit_end_barrier = false;
                    emit_bias_add_4core(head_cmd, ba);
                }
            }
            head_cmd.emit_all_cores_barrier(next_hmsg());
        }

        if (fuse_lm_head && m.has_lm_head) {
            if (lm_is_bf16) {
                Bf16MatMulConfig bm;
                bm.M = cur_M;
                bm.K = H_draft;
                bm.N = m.draft_vocab_size;
                bm.tag_input = kTagActNeuron;
                bm.offset_input = mnl.layer_neuron.norm;
                bm.tag_output = kTagLogitsOut;
                bm.offset_output = 0;
                bm.tag_weight = kTagHeadWeights;
                bm.offset_weight = lm_w_off;
                bm.has_bias = (m.lm_head_b != nullptr);
                bm.tag_bias = kTagHeadWeights;
                if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                bm.emit_barriers = false;
                emit_bf16_matmul_4core(head_cmd, bm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = cur_M;
                lm.K = H_draft;
                lm.N = m.draft_vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron;
                lm.offset_input = mnl.layer_neuron.norm;
                lm.tag_output = kTagLogitsOut;
                lm.offset_output = 0;
                lm.tag_weight = kTagHeadWeights;
                lm.offset_weight = lm_w_off;
                lm.tag_scale_zp = kTagHeadWeights;
                lm.offset_scale_zp = lm_q_off;
                lm.emit_barriers = false;
                emit_dq2_matmul_4core(head_cmd, lm);
                if (m.lm_head_b) {
                    head_cmd.emit_all_cores_barrier(next_hmsg());
                    BiasAddConfig ba;
                    ba.M = cur_M;
                    ba.N = m.draft_vocab_size;
                    ba.tag_input = kTagLogitsOut;
                    ba.offset_input = 0;
                    ba.tag_bias = kTagHeadWeights;
                    ba.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                    ba.tag_output = kTagLogitsOut;
                    ba.offset_output = 0;
                    ba.bias_role = PatchRole::None;
                    ba.emit_end_barrier = false;
                    emit_bias_add_4core(head_cmd, ba);
                }
            }
            head_cmd.emit_all_cores_barrier(next_hmsg());
        }
        head_cmd.finalize();
        cmd_ptrs.push_back(&head_cmd);
    }

    plan.cmd = detail::StaticProgram::upload_groups(
        *rt, cmd_ptrs, ctx.opt_mmap_ion, g_thread_pool(),
        [&](size_t idx, const CoreCmdStream& core, uint8_t* gdma) {
            if (idx >= layer_cmd_base && (idx - layer_cmd_base) < bindings.size()) {
                bindings[idx - layer_cmd_base].apply(core, gdma);
            }
        });
    plan.neuron_layout = mnl;
    plan.chunk_M = cur_M;
    plan.kv_bucket = dom_buckets[0];
    plan.includes_post_proj = fuse_post_proj && (m.post_proj_w != nullptr);
    plan.includes_lm_head = fuse_lm_head && m.has_lm_head;
    return plan;
}

} // namespace cv84x6::backend
