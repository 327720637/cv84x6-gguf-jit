#include "sampling.hpp"
#include "multidomain_request.hpp"
#include "sequence.hpp"

#include <algorithm>

namespace cv84x6::backend {

void MultiDomainRequest::run_sampling_if_needed(const uint16_t* bf16_logits_ptr) {
    if (!g.sampling_tail.valid || !g.sampling_tail.sampled_token) return;
    execute_bf16_sampling_chain(ctx, g, bf16_logits_ptr, g.vocab_size);
}

void MultiDomainRequest::finish_greedy_rows(uint32_t n_rows_avail, uint32_t vocab) {
    if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
    const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
    const uint16_t* logits_base = nullptr;
    const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
    if (mapped) {
        ctx.logits_ion.invalidate(0, total_bf16_bytes);
        logits_base = mapped;
    } else {
        ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
        logits_base = ctx.host_bf16_out.data();
    }
    for (const auto& sr : g.sampled_rows) {
        const uint32_t r = std::min(sr.row_idx, n_rows_avail - 1u);
        const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
        uint32_t best = argmax_bf16_neon(row_ptr, vocab);
        int32_t tok = static_cast<int32_t>(best);
        float max_logit = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
        if (sr.is_temp0_greedy) {
            if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
            if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), true);
        } else if (sr.candidates) {
            size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
            std::vector<int32_t> cands(nc, 0);
            if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) && best < nc) {
                tok = cands[best];
            }
        }
        if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
        ctx.stats.backend_argmax_hits++;
    }
}

ggml_status MultiDomainRequest::output() {
    nextn.prefill(need_h_nextn_all);
    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        uint64_t hw_off = 0, hq_off = 0;
        uint32_t hbits = 4, hgs = 32;
        uint16_t hzp = 0;
        if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hw_off;
        pe.lm_head_q_off = hq_off;
        pe.lm_head_bits = hbits;
        pe.lm_head_gs = hgs;
        pe.lm_head_sym_zp = hzp;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_scale = g.logit_scale;
        pe.logit_softcap = g.logit_softcap;

        const bool want_single_tail =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr && g.n_outputs >= 1u && g.n_outputs <= 256u);
        const bool want_multi_rows =
            (!want_single_tail && !g.sampled_rows.empty() && g.n_outputs >= 1u && g.n_outputs <= 256u);
        if (want_single_tail || want_multi_rows) {
            const uint32_t cur_o = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
            ctx.ensure_ion(ctx.neuron_ion, in_bytes * 2u, BackendContext::ScratchPolicy::AttentionOnly);
            ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t), BackendContext::ScratchPolicy::AttentionOnly);
            const uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;
            if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = cur_o;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hbits;
                hc.group_size = hgs;
                hc.lm_head_sym_zp = hzp;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hw_off;
                hc.offset_lm_head_q = hq_off;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_scale = g.logit_scale;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = cur_o;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (want_single_tail) {
                const uint32_t r = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), cur_o - 1u);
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
            } else {
                finish_greedy_rows(cur_o, g.vocab_size);
            }
            pe.kind = PendingLogitsKind::ReadyIon;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        } else {
            ctx.pending_head_unconsumed = true;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
