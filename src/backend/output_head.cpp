#include "next_token.hpp"
#include "sampling.hpp"
#include "vision_request.hpp"

#include <algorithm>

namespace cv84x6::backend {

OutputHeadConfig NextTokenRows::head_config(const RepackedTensorInfo& meta, uint32_t rows, uint64_t hidden,
                                            uint64_t norm) const {
    OutputHeadConfig hc;
    hc.M = rows;
    hc.hidden_size = g.hidden_size;
    hc.vocab_size = g.vocab_size;
    hc.lm_head_bits = meta.weight_bits;
    hc.group_size = meta.group_size;
    hc.lm_head_sym_zp = meta.sym_zp_bf16;
    hc.rms_eps = g.output_norm_eps;
    hc.has_output_bias = (g.lm_head_b != nullptr);
    hc.tag_input = kTagActNeuron;
    hc.offset_input = hidden;
    hc.tag_norm_tmp = kTagActNeuron;
    hc.offset_norm_tmp = norm;
    hc.tag_head_weights = kTagLayerWeights;
    hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
    if (g.lm_head_w != nullptr && g.lm_head_w->type == GGML_TYPE_F16) {
        hc.tag_lm_head_w = 19u;
        hc.offset_lm_head_w = 0;
        hc.offset_lm_head_q = 0;
    } else {
        hc.offset_lm_head_w = meta.w_offset;
        hc.offset_lm_head_q = meta.q_offset;
    }
    if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
    hc.tag_logits = kTagLogitsOut;
    hc.offset_logits = 0;
    return hc;
}

MultiFullnetRequest NextTokenRows::head_request(const detail::StaticProgram& program) const {
    MultiFullnetRequest hreq;
    hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    program.fill_request(hreq);
    return hreq;
}

void NextTokenRows::sample(uint32_t n_rows_avail, HeadPolicy policy) {
    if (!g.sampling_tail.valid || g.sampling_tail.sampled_token == nullptr || n_rows_avail == 0) return;
    auto run = [&](const uint16_t* bf16_logits_ptr) {
        if (policy == HeadPolicy::Dense && !ctx.opt_stoch_sampling) {
            // Ablation mode: only handle legacy pure greedy
            const bool is_greedy =
                (g.sampling_tail.stages.size() == 1 &&
                 g.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                g.sampled_is_temp0_greedy;
            if (!is_greedy) return;
        }
        execute_bf16_sampling_chain(ctx, g, bf16_logits_ptr, g.vocab_size);
    };
    const uint32_t r = std::min<uint32_t>(
        static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_rows_avail - 1u);
    const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
    const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
    const uint16_t* mapped_logits =
        ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
    if (mapped_logits) {
        ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
        run(mapped_logits + row_off_elems);
    } else {
        ctx.host_bf16_out.resize(g.vocab_size);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
        run(ctx.host_bf16_out.data());
    }
}

void NextTokenRows::ready(HeadPolicy policy) {
    PendingLogitsEntry pe;
    pe.kind = PendingLogitsKind::ReadyIon;
    pe.n_outputs = g.M;
    pe.hidden_size = g.hidden_size;
    pe.vocab_size = g.vocab_size;
    pe.structural_hash = g.structural_hash;
    attach_pending_logits(g.logits_tensor, std::move(pe));
    if (g.sampling_tail.valid && g.sampling_tail.sampled_token) {
        sample(g.M, policy);
    } else if (!g.sampled_rows.empty()) {
        greedy(g.M, g.vocab_size);
    }
}

ggml_status NextTokenRows::finish_prefill(BareRuntime& rt, HeadPolicy policy) {
    if (!g.has_output_norm || !g.has_lm_head || !g.n_outputs) return GGML_STATUS_SUCCESS;
    BufferContext* hb = nullptr;
    RepackedTensorInfo hmeta;
    if (!resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

    PendingLogitsEntry pe;
    pe.kind = PendingLogitsKind::DeferredHead;
    pe.n_outputs = g.n_outputs;
    pe.hidden_size = g.hidden_size;
    pe.vocab_size = g.vocab_size;
    pe.structural_hash = g.structural_hash;
    pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
    pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
    pe.output_norm_eps = g.output_norm_eps;
    pe.lm_head_w_off = hmeta.w_offset;
    pe.lm_head_q_off = hmeta.q_offset;
    pe.lm_head_bits = hmeta.weight_bits;
    pe.lm_head_gs = hmeta.group_size;
    pe.lm_head_sym_zp = hmeta.sym_zp_bf16;
    pe.lm_head_is_f16 = (g.lm_head_w != nullptr && g.lm_head_w->type == GGML_TYPE_F16);
    pe.has_output_bias = (g.lm_head_b != nullptr);
    if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
    pe.logit_scale = g.logit_scale;
    pe.logit_softcap = g.logit_softcap;

    // The dense sampler caps immediate prefill at 256 rows. Routed heads
    // support larger batches and include their row count in the cache key.
    const bool single = g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr;
    const bool immediate = (policy == HeadPolicy::MoE || g.n_outputs <= 256u)
                           && (single || !g.sampled_rows.empty());
    if (immediate) {
        const uint32_t cur_o = g.n_outputs;
        const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
        ctx.ensure_ion(ctx.neuron_ion, in_bytes * 2u);
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t));
        uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;
        if (policy == HeadPolicy::MoE) h_hash ^= static_cast<uint64_t>(cur_o) << 32;
        if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
            auto hc = head_config(hmeta, cur_o, 0, in_bytes);
            hc.logit_scale = g.logit_scale;
            hc.logit_softcap = g.logit_softcap;
            auto hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
            ctx.head_plan.cmd = detail::StaticProgram::upload(rt, hcmd, ctx.opt_mmap_ion);
            ctx.head_plan.M = cur_o;
            ctx.head_plan.hidden_size = g.hidden_size;
            ctx.head_plan.vocab_size = g.vocab_size;
            ctx.head_plan.weight_hash = h_hash;
        }
        ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                              static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);
        MultiFullnetRequest hreq = head_request(ctx.head_plan.cmd);
        VisionHalfPackHandle head_half_pack;
        if (pe.lm_head_is_f16) {
            const std::vector<HalfProjection> head_part = {{
                wbuf0->offset_of(g.lm_head_w), 0ULL,
                static_cast<uint32_t>(g.lm_head_w->ne[1]),
                static_cast<uint32_t>(g.lm_head_w->ne[0]),
            }};
            head_half_pack = pack_vision_half_cached(*wbuf0, rt, head_part, ctx.opt_mmap_ion);
            if (!head_half_pack.dev_addr) return GGML_STATUS_FAILED;
            hreq.inputs.push_back({head_half_pack.dev_addr, make_tagged_addr(/*tag=*/19u, 0), 0});
        }
        rt.launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
        if (single) sample(cur_o, policy);
        else greedy(cur_o, g.vocab_size);
        pe.kind = PendingLogitsKind::ReadyIon;
    } else {
        ctx.pending_head_unconsumed = true;
    }
    attach_pending_logits(g.logits_tensor, std::move(pe));
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
