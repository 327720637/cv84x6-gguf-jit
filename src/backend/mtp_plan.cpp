#include "expert_gather.hpp"
#include "mtp_request.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

CachedMtpPlan MtpRequest::build_mtp_plan(uint32_t cur_M, uint32_t kv_bucket, bool fuse_lm_head,
                                         const std::vector<KvWriteRun>& runs,
                                         uint16_t kv_w_sub256,
                                         std::vector<detail::StaticProgram>* split) {
    MtpNeuronLayout mnl = plan_mtp_neuron_layout(
        cur_M, m.hidden_size, l.ffn_size, l.n_heads, l.n_kv_heads, l.head_dim, l.attn_output_gate);
    const uint32_t rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
    RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, rotary_dim, kv_bucket);

    MtpGraphConfig gcfg;
    gcfg.reduce_attention = reduce_attention;
    gcfg.reduce_ffn = reduce_ffn;
    const bool want_c2c_bcast = has_sccl && !split && !l.is_moe && cur_M <= 8u &&
                                !env_flag("CV84X6_NO_C2C_BCAST") &&
                                rlayout.total_bytes <= 512u * 1024u &&
                                (rlayout.total_bytes & 1u) == 0u;
    gcfg.c2c_bcast_inputs = want_c2c_bcast;
    gcfg.c2c_rank = has_sccl ? sccl_info.rank : 0u;
    gcfg.rope_mask_bytes = want_c2c_bcast ? static_cast<uint32_t>(rlayout.total_bytes) : 0u;
    gcfg.prologue.M = cur_M;
    gcfg.prologue.hidden_size = m.hidden_size;
    gcfg.prologue.enorm_eps = m.enorm_eps;
    gcfg.prologue.hnorm_eps = m.hnorm_eps;
    gcfg.prologue.eh_is_bf16 = eh_is_bf16;
    gcfg.prologue.eh_bits = eh_meta.weight_bits;
    gcfg.prologue.eh_group_size = eh_meta.group_size;
    gcfg.prologue.eh_sym_zp = eh_meta.sym_zp_bf16;
    gcfg.prologue.has_eh_bias = (m.eh_proj_b != nullptr);
    gcfg.prologue.tag_act = kTagActNeuron;
    gcfg.prologue.offset_e_in = mnl.e_in;
    gcfg.prologue.offset_h_in = mnl.h_in;
    gcfg.prologue.offset_eh_concat = mnl.eh_concat;
    gcfg.prologue.offset_hidden_out = mnl.layer_neuron.hidden;
    gcfg.prologue.tag_weights = kTagLayerWeights;
    gcfg.prologue.offset_enorm_w = wbuf0->offset_of(m.enorm_w);
    gcfg.prologue.offset_hnorm_w = wbuf0->offset_of(m.hnorm_w);
    gcfg.prologue.offset_eh_w = eh_w_off;
    gcfg.prologue.offset_eh_q = eh_q_off;
    if (m.eh_proj_b) gcfg.prologue.offset_eh_b = wbuf0->offset_of(m.eh_proj_b);

    LayerQuantSpec qs;
    LayerWeightOffsets woff;
    woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
    woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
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
    bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
    bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
    bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
    if (l.is_moe) {
        // The two embedding inputs and the concat workspace are dead
        // after the prologue barrier. Reuse these bytes for expert work.
        draft.M = cur_M;
        const auto& nl = mnl.layer_neuron;
        auto scratch = plan_moe_scratch_layout(cur_M, m.hidden_size, l.moe.ffn_exp_size,
                                               l.moe.top_k, l.moe.ffn_shexp_size);
        gcfg.is_moe = true;
        auto& router = gcfg.router;
        router = make_router_topk(draft, *aux, 0, nl);
        router.M = cur_M;
        router.tag_scratch = kTagActNeuron;
        router.offset_router_scores = nl.total_bytes + scratch.total_bytes;
        router.offset_top_idx_eu = nl.total_bytes + scratch.packed_in;
        router.offset_top_w_eu = router.offset_router_scores +
            align_up_sz(size_t(cur_M) * l.moe.n_experts * sizeof(float), 64);
        router.emit_end_barrier = true;
        mnl.total_bytes = std::max<uint64_t>(mnl.total_bytes,
            router.offset_top_w_eu + align_up_sz(size_t(cur_M) * l.moe.top_k * kEuBytes, 64));
        gcfg.experts = make_gather_ffn(draft, 0, experts, nl, scratch, router, 512, true);
    } else {
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
    }
    if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
    if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
    if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
    if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
    if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
    if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

    auto& lc = gcfg.layer;
    lc.M = cur_M;
    lc.kv_bucket = kv_bucket;
    lc.max_seq = max_seq;
    lc.hidden_size = m.hidden_size;
    lc.ffn_size = l.ffn_size;
    lc.n_heads = l.n_heads;
    lc.n_kv_heads = l.n_kv_heads;
    lc.head_dim = l.head_dim;
    lc.rotary_dim = rotary_dim;
    lc.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
    lc.attn_scale = l.attn_scale;
    lc.rms_eps = l.attn_norm_eps;
    lc.has_qk_norm = (l.q_norm_w != nullptr);
    lc.has_full_qk_norm = l.has_full_qk_norm;
    lc.has_q_bias = (l.wq_b != nullptr);
    lc.has_k_bias = (l.wk_b != nullptr);
    lc.has_v_bias = (l.wv_b != nullptr);
    lc.has_o_bias = (l.wo_b != nullptr);
    lc.attn_output_gate = l.attn_output_gate;
    lc.fa_kv_write_runs = runs;
    lc.fa_kv_write_sub256_offs[0] = kv_w_sub256;
    lc.use_multi_proj = ctx.opt_multi_proj;
    lc.use_fused_swiglu = ctx.opt_fused_swiglu;
    lc.use_fused_res_norm = ctx.opt_fused_res_norm;
    lc.use_k_outer_resident_y = ctx.opt_k_outer;
    lc.quant = qs;
    lc.neuron = mnl.layer_neuron;
    lc.rope_mask = rlayout;
    lc.weights = woff;
    lc.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
    lc.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);

    gcfg.shared_head_norm_eps = m.shared_head_norm_eps;
    gcfg.tag_head_weights = kTagHeadWeights;
    gcfg.offset_shared_head_norm_w = head_wbuf->offset_of(m.shared_head_norm_w);

    gcfg.fuse_lm_head = fuse_lm_head && m.has_lm_head;
    if (gcfg.fuse_lm_head) {
        gcfg.lm_head_vocab = m.draft_vocab_size;
        gcfg.lm_head_is_bf16 = lm_is_bf16;
        gcfg.lm_head_bits = lm_meta.weight_bits;
        gcfg.lm_head_group_size = lm_meta.group_size;
        gcfg.lm_head_sym_zp = lm_meta.sym_zp_bf16;
        gcfg.has_lm_head_bias = (m.lm_head_b != nullptr);
        gcfg.offset_lm_head_w = lm_w_off;
        gcfg.offset_lm_head_q = lm_q_off;
        if (m.lm_head_b) gcfg.offset_lm_head_b = head_wbuf->offset_of(m.lm_head_b);
        gcfg.tag_logits = kTagLogitsOut;
        gcfg.offset_logits = 0;
    }

    std::vector<MultiCoreCmdBuffer> parts;
    auto cmd = jit_mtp_graph_4core(gcfg, rt->num_cores(), rt->core_start(), split ? &parts : nullptr);
    for (const auto& part : parts) {
        split->push_back(detail::StaticProgram::upload(*rt, part, ctx.opt_mmap_ion));
    }
    CachedMtpPlan plan;
    plan.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
    plan.neuron_layout = mnl;
    plan.rope_layout = rlayout;
    plan.chunk_M = cur_M;
    plan.kv_bucket = kv_bucket;
    plan.includes_lm_head = gcfg.fuse_lm_head;
    plan.c2c_bcast_inputs = gcfg.c2c_bcast_inputs;
    if (l.is_moe) {
        plan.score_offset = gcfg.router.offset_router_scores;
        plan.score_bytes = gcfg.router.offset_top_w_eu - plan.score_offset;
        plan.guard_bytes = mnl.total_bytes - plan.score_offset;
    }
    return plan;
}

} // namespace cv84x6::backend
