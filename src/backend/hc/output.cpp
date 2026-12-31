#include "request.hpp"
#include "backend/conversion.hpp"
#include "backend/sampling.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

ggml_status HcRequest::publish_decode(std::vector<float>& host_router_scores) {
    // Deliver logits / sampling tail

    if (scratch.gather) {
        if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
            ctx.neuron_ion.invalidate(scratch.guard_base, scratch.guard_bytes);
            const auto* ptr = static_cast<const uint8_t*>(ctx.neuron_ion.map()) + scratch.guard_base;
            check_route_guard(g, reinterpret_cast<const float*>(ptr), scratch.route_score_bytes, scratch.guard_stride);
        } else {
            host_router_scores.resize(scratch.guard_bytes / sizeof(float));
            ctx.neuron_ion.download(host_router_scores.data(), scratch.guard_bytes, scratch.guard_base);
            check_route_guard(g, host_router_scores.data(), scratch.route_score_bytes, scratch.guard_stride);
        }
    }
    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = scratch.q4_base + scratch.hc.hc_res;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    const size_t total_elems = static_cast<size_t>(M) * g.vocab_size;
    const size_t logits_bytes = total_elems * sizeof(uint16_t);
    if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), M - 1u);
        const size_t roff = static_cast<size_t>(r) * g.vocab_size;
        const size_t rbytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped) {
            ctx.logits_ion.invalidate(roff * sizeof(uint16_t), rbytes);
            execute_bf16_sampling_chain(ctx, g, mapped + roff, g.vocab_size);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), rbytes, roff * sizeof(uint16_t));
            execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
        }
    } else if (!g.sampled_rows.empty()) {
        const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        const uint16_t* base_p = mapped;
        if (mapped) {
            ctx.logits_ion.invalidate(0, logits_bytes);
        } else {
            ctx.host_bf16_out.resize(total_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), logits_bytes, 0);
            base_p = ctx.host_bf16_out.data();
        }
        for (const auto& sr : g.sampled_rows) {
            const uint32_t r = std::min(sr.row_idx, M - 1u);
            const uint16_t* row_p = base_p + static_cast<size_t>(r) * g.vocab_size;
            uint32_t best = argmax_bf16_neon(row_p, g.vocab_size);
            int32_t tok = static_cast<int32_t>(best);
            float max_l = bf16_to_f32(row_p[best]);
            if (sr.is_temp0_greedy) {
                if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
            }
            if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            ctx.stats.backend_argmax_hits++;
        }
    } else {
        ctx.host_f32_out.resize(total_elems);
        if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
            ctx.logits_ion.invalidate(0, logits_bytes);
            bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), ctx.host_f32_out.data(), total_elems);
        } else {
            ctx.host_bf16_out.resize(total_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), logits_bytes, 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
        }
        write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), true);
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status HcRequest::publish_prefill() {
    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = scratch.q4_base + scratch.hc.hc_res;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    // 3. Optional crop_after_nextn (inp_out_ids) on res_hc [M, hc * H] -> [n_outputs, hc * H]
    if (g.n_outputs == 0) {
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t n_out = g.n_outputs;
    if (g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
        bool identity = (n_out == M);
        if (identity) {
            for (uint32_t i = 0; i < n_out; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) { identity = false; break; }
            }
        }
        if (!identity) {
            const size_t row_bytes = static_cast<size_t>(g.hc_mult) * g.hidden_size * sizeof(uint16_t);
            std::vector<uint8_t> cropped_hc(static_cast<size_t>(n_out) * row_bytes);
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                auto* base_p = static_cast<uint8_t*>(ctx.neuron_ion.map()) + scratch.q4_base + scratch.hc.hc_res;
                for (uint32_t o = 0; o < n_out; ++o) {
                    const size_t src_r = static_cast<size_t>(
                        std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                    ctx.neuron_ion.invalidate(static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res) + src_r * row_bytes, row_bytes);
                    std::memcpy(cropped_hc.data() + static_cast<size_t>(o) * row_bytes,
                                base_p + src_r * row_bytes, row_bytes);
                }
                std::memcpy(base_p, cropped_hc.data(), cropped_hc.size());
                ctx.neuron_ion.flush(static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res), cropped_hc.size());
            } else {
                for (uint32_t o = 0; o < n_out; ++o) {
                    const size_t src_r = static_cast<size_t>(
                        std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                    ctx.neuron_ion.download(cropped_hc.data() + static_cast<size_t>(o) * row_bytes,
                                            row_bytes, static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res) + src_r * row_bytes);
                }
                ctx.neuron_ion.upload(cropped_hc.data(), cropped_hc.size(), static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res));
            }
        }
    }

    // 4. Final HC Head Mixer + LM Head on n_out rows (cached across chunks!)
    if (g.hc_head.active && g.has_lm_head) {
        const BackendContext::SparseKey head_key{
            g.structural_hash, 0x40000000ULL, n_out, scratch.q4_base + scratch.hc.hc_res,
            scratch.q4_base + scratch.hc.hc_xn, scratch.q4_base + scratch.hc.hc_lo, scratch.q4_base + scratch.hc.hc_gate, scratch.neuron.norm};
        run_sparse_plan(ctx.sparse_shexp_plans, head_key, make_base_inputs(false, false, false, false, true),
                        [&](MultiCoreCmdBuffer& cmd) {
                            HcMixConfig hmc;
                            hmc.M = n_out;
                            hmc.has_inject = false;
                            hmc.skip_grouped_rmsnorm = false;
                            hmc.tag_act = kTagActNeuron;
                            hmc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
                            hmc.offset_xn = scratch.q4_base + scratch.hc.hc_xn;
                            hmc.offset_lo = scratch.q4_base + scratch.hc.hc_lo;
                            hmc.offset_gate = scratch.q4_base + scratch.hc.hc_gate;
                            hmc.offset_mixed = scratch.neuron.norm;
                            hmc.emit_end_barrier = true;
                            hmc.base_msg_id = 0x18;
                            bind_hc_mix_weights(g.hc_head, wbuf0, hmc);
                            emit_hc_mix_4core(cmd, hmc);

                            BufferContext* hb = nullptr;
                            RepackedTensorInfo hmeta;
                            if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                                throw std::runtime_error("cv84x6-hc: missing lm_head meta");
                            }
                            Dq2MatMulConfig lm;
                            lm.M = n_out;
                            lm.K = g.hidden_size;
                            lm.N = g.vocab_size;
                            lm.group_size = hmeta.group_size;
                            lm.weight_bits = hmeta.weight_bits;
                            lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                            lm.tag_input = kTagActNeuron;
                            lm.offset_input = scratch.neuron.norm;
                            lm.tag_output = kTagLogitsOut;
                            lm.offset_output = 0;
                            lm.tag_weight = kTagLayerWeights;
                            lm.tag_scale_zp = kTagLayerWeights;
                            lm.offset_weight = hmeta.w_offset;
                            lm.offset_scale_zp = hmeta.q_offset;
                            lm.emit_barriers = true;
                            lm.start_msg_id = 0x22;
                            lm.end_msg_id = 0x23;
                            emit_dq2_matmul_4core(cmd, lm);
                        });

        const size_t total_elems = static_cast<size_t>(n_out) * g.vocab_size;
        const size_t total_bytes = total_elems * sizeof(uint16_t);
        if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_out - 1u);
            const size_t roff = static_cast<size_t>(r) * g.vocab_size;
            const size_t rbytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            if (mapped) {
                ctx.logits_ion.invalidate(roff * sizeof(uint16_t), rbytes);
                execute_bf16_sampling_chain(ctx, g, mapped + roff, g.vocab_size);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), rbytes, roff * sizeof(uint16_t));
                execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
            }
        } else if (!g.sampled_rows.empty()) {
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            const uint16_t* base_p = mapped;
            if (mapped) {
                ctx.logits_ion.invalidate(0, total_bytes);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
                base_p = ctx.host_bf16_out.data();
            }
            for (const auto& sr : g.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, n_out - 1u);
                const uint16_t* rp_l = base_p + static_cast<size_t>(r) * g.vocab_size;
                uint32_t best = argmax_bf16_neon(rp_l, g.vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                float max_l = bf16_to_f32(rp_l[best]);
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
        } else {
            ctx.host_f32_out.resize(total_elems);
            if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
                ctx.logits_ion.invalidate(0, total_bytes);
                bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), ctx.host_f32_out.data(), total_elems);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
            }
            write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), true);
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status HcRequest::publish_prefill_hc_rows(const uint16_t* hc_res_rows, uint32_t n_out) {
    if (n_out == 0u || !hc_res_rows) {
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    const size_t bytes = static_cast<size_t>(n_out) * g.hc_mult * g.hidden_size * sizeof(uint16_t);
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(scratch.q4_base + scratch.hc.total_bytes));
    if (g.has_lm_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(n_out) * g.vocab_size * sizeof(uint16_t));
    }
    if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
        std::memcpy(static_cast<uint8_t*>(ctx.neuron_ion.map()) + scratch.q4_base + scratch.hc.hc_res,
                    hc_res_rows, bytes);
        ctx.neuron_ion.flush(static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res), bytes);
    } else {
        ctx.neuron_ion.upload(hc_res_rows, bytes, static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res));
    }
    const bool saved_keep = ctx.stage_output_keep_in_ion;
    ctx.stage_output_keep_in_ion = false;
    auto saved_outids = std::move(ctx.host_outids_buf);
    ctx.host_outids_buf.clear(); // Rows are already cropped in exact output order [0..n_out)
    ggml_status st = publish_prefill();
    ctx.host_outids_buf = std::move(saved_outids);
    ctx.stage_output_keep_in_ion = saved_keep;
    return st;
}

bool HcRequest::publish_prefill_hc_rows_to_host(const uint16_t* hc_res_rows, uint32_t n_out,
                                                void* dst, size_t offset, size_t size) {
    if (n_out == 0u || !hc_res_rows || !g.hc_head.active || !g.has_lm_head) return false;
    const size_t total_elems = static_cast<size_t>(n_out) * g.vocab_size;
    const size_t total_f32_bytes = total_elems * sizeof(float);
    if (offset > total_f32_bytes || size > total_f32_bytes - offset) return false;
    if (size == 0u) return true;

    const size_t in_bytes = static_cast<size_t>(n_out) * g.hc_mult * g.hidden_size * sizeof(uint16_t);
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(scratch.q4_base + scratch.hc.total_bytes));
    ctx.ensure_ion(ctx.logits_ion, total_elems * sizeof(uint16_t));
    if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
        std::memcpy(static_cast<uint8_t*>(ctx.neuron_ion.map()) + scratch.q4_base + scratch.hc.hc_res,
                    hc_res_rows, in_bytes);
        ctx.neuron_ion.flush(static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res), in_bytes);
    } else {
        ctx.neuron_ion.upload(hc_res_rows, in_bytes, static_cast<size_t>(scratch.q4_base + scratch.hc.hc_res));
    }

    const BackendContext::SparseKey head_key{
        g.structural_hash, 0x40000000ULL, n_out, scratch.q4_base + scratch.hc.hc_res,
        scratch.q4_base + scratch.hc.hc_xn, scratch.q4_base + scratch.hc.hc_lo,
        scratch.q4_base + scratch.hc.hc_gate, scratch.neuron.norm};
    run_sparse_plan(ctx.sparse_shexp_plans, head_key, make_base_inputs(false, false, false, false, true),
                    [&](MultiCoreCmdBuffer& cmd) {
                        HcMixConfig hmc;
                        hmc.M = n_out;
                        hmc.has_inject = false;
                        hmc.skip_grouped_rmsnorm = false;
                        hmc.tag_act = kTagActNeuron;
                        hmc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
                        hmc.offset_xn = scratch.q4_base + scratch.hc.hc_xn;
                        hmc.offset_lo = scratch.q4_base + scratch.hc.hc_lo;
                        hmc.offset_gate = scratch.q4_base + scratch.hc.hc_gate;
                        hmc.offset_mixed = scratch.neuron.norm;
                        hmc.emit_end_barrier = true;
                        hmc.base_msg_id = 0x18;
                        bind_hc_mix_weights(g.hc_head, wbuf0, hmc);
                        emit_hc_mix_4core(cmd, hmc);

                        BufferContext* hb = nullptr;
                        RepackedTensorInfo hmeta;
                        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                            throw std::runtime_error("cv84x6-hc: missing lm_head meta");
                        }
                        Dq2MatMulConfig lm;
                        lm.M = n_out;
                        lm.K = g.hidden_size;
                        lm.N = g.vocab_size;
                        lm.group_size = hmeta.group_size;
                        lm.weight_bits = hmeta.weight_bits;
                        lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                        lm.tag_input = kTagActNeuron;
                        lm.offset_input = scratch.neuron.norm;
                        lm.tag_output = kTagLogitsOut;
                        lm.offset_output = 0;
                        lm.tag_weight = kTagLayerWeights;
                        lm.tag_scale_zp = kTagLayerWeights;
                        lm.offset_weight = hmeta.w_offset;
                        lm.offset_scale_zp = hmeta.q_offset;
                        lm.emit_barriers = true;
                        lm.start_msg_id = 0x22;
                        lm.end_msg_id = 0x23;
                        emit_dq2_matmul_4core(cmd, lm);
                    });

    const bool aligned = (offset % sizeof(float)) == 0 && (size % sizeof(float)) == 0 &&
                         (reinterpret_cast<uintptr_t>(dst) % alignof(float)) == 0;
    const bool full_direct = aligned && offset == 0 && size == total_f32_bytes;
    if (!full_direct) ctx.host_f32_out.resize(total_elems);
    float* out_f32 = full_direct ? static_cast<float*>(dst) : ctx.host_f32_out.data();

    const size_t total_bf16_bytes = total_elems * sizeof(uint16_t);
    if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
        ctx.logits_ion.invalidate(0, total_bf16_bytes);
        bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), out_f32, total_elems);
    } else {
        ctx.host_bf16_out.resize(total_elems);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), out_f32, total_elems);
    }
    if (!full_direct) {
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(ctx.host_f32_out.data()) + offset, size);
    }
    ctx.stats.llm_fused_calls++;
    return true;
}

} // namespace cv84x6::backend
