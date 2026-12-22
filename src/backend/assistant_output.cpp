#include "sampling.hpp"
#include "assistant_request.hpp"
#include "conversion.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void AssistantRequest::execute_head() {
    // If non-single-launch (e.g. M > 8 or non-identity inp_out_ids), gather selected norm rows
    // and run post_proj + lm_head on cur_o rows!
    std::vector<uint16_t> sel_norm_bf16;
    if (!single_launch && cur_o > 0 && ((m.post_proj_w && !fused_post_ran) || (m.has_lm_head && !fused_lm_ran))) {
        sel_norm_bf16.assign(static_cast<size_t>(cur_o) * H_draft, 0);
        for (uint32_t oi = 0; oi < cur_o; ++oi) {
            const int32_t tok = m.inp_out_ids ? ctx.host_outids_buf[oi] : static_cast<int32_t>(oi);
            if (tok >= 0 && static_cast<uint32_t>(tok) < m.M) {
                std::memcpy(sel_norm_bf16.data() + static_cast<size_t>(oi) * H_draft,
                            collected_norm_bf16.data() + static_cast<size_t>(tok) * H_draft,
                            H_draft * sizeof(uint16_t));
            }
        }
        const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * H_draft * sizeof(uint16_t), 4096u);
        const size_t post_bytes = m.post_proj_w
                                      ? align_up_sz(static_cast<size_t>(cur_o) * H_in * sizeof(uint16_t), 4096u)
                                      : 0u;
        ctx.ensure_ion(ctx.neuron_ion, in_bytes + post_bytes);
        if (m.has_lm_head) {
            ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * m.draft_vocab_size * sizeof(uint16_t));
        }
        ctx.neuron_ion.upload(sel_norm_bf16.data(), static_cast<size_t>(cur_o) * H_draft * sizeof(uint16_t), 0);

        MultiCoreCmdBuffer hcmd(rt->topology());
        uint16_t hmsg = 0x18;
        auto next_hmsg = [&]() -> uint16_t {
            uint16_t r = hmsg;
            hmsg = static_cast<uint16_t>(0x18 + ((hmsg - 0x18 + 1) & 0x3F));
            return r;
        };
        if (m.post_proj_w) {
            if (post_is_bf16) {
                Bf16MatMulConfig pm;
                pm.M = cur_o; pm.K = H_draft; pm.N = H_in;
                pm.tag_input = kTagActNeuron; pm.offset_input = 0;
                pm.tag_output = kTagActNeuron; pm.offset_output = in_bytes;
                pm.tag_weight = kTagHeadWeights; pm.offset_weight = post_w_off;
                pm.has_bias = (m.post_proj_b != nullptr);
                pm.tag_bias = kTagHeadWeights;
                if (m.post_proj_b) pm.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                pm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, pm);
            } else {
                Dq2MatMulConfig pm;
                pm.M = cur_o; pm.K = H_draft; pm.N = H_in;
                pm.group_size = post_meta.group_size;
                pm.weight_bits = post_meta.weight_bits;
                pm.sym_zp_bf16 = post_meta.sym_zp_bf16;
                pm.tag_input = kTagActNeuron; pm.offset_input = 0;
                pm.tag_output = kTagActNeuron; pm.offset_output = in_bytes;
                pm.tag_weight = kTagHeadWeights; pm.offset_weight = post_w_off;
                pm.tag_scale_zp = kTagHeadWeights; pm.offset_scale_zp = post_q_off;
                pm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, pm);
            }
            last_post_off = in_bytes;
            fused_post_ran = true;
        }
        if (m.has_lm_head) {
            if (lm_is_bf16) {
                Bf16MatMulConfig bm;
                bm.M = cur_o; bm.K = H_draft; bm.N = m.draft_vocab_size;
                bm.tag_input = kTagActNeuron; bm.offset_input = 0;
                bm.tag_output = kTagLogitsOut; bm.offset_output = 0;
                bm.tag_weight = kTagHeadWeights; bm.offset_weight = lm_w_off;
                bm.has_bias = (m.lm_head_b != nullptr);
                bm.tag_bias = kTagHeadWeights;
                if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                bm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, bm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = cur_o; lm.K = H_draft; lm.N = m.draft_vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron; lm.offset_input = 0;
                lm.tag_output = kTagLogitsOut; lm.offset_output = 0;
                lm.tag_weight = kTagHeadWeights; lm.offset_weight = lm_w_off;
                lm.tag_scale_zp = kTagHeadWeights; lm.offset_scale_zp = lm_q_off;
                lm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, lm);
            }
            hcmd.emit_all_cores_barrier(next_hmsg());
            fused_lm_ran = true;
        }
        hcmd.finalize();
        auto hprog = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
        MultiFullnetRequest hreq;
        hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (m.has_lm_head) {
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        hprog.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
    }
}

void AssistantRequest::publish_hidden() {
    // Materialize h_nextn_tensor and optional h_nextn_dev
    if ((m.h_nextn_tensor != nullptr || m.h_nextn_dev != nullptr) && cur_o > 0) {
        const uint32_t out_h = m.post_proj_w ? H_in : H_draft;
        const uint32_t out_rows = m.post_proj_w ? cur_o : m.M;
        const size_t n_elems = static_cast<size_t>(out_rows) * out_h;
        ctx.host_f32_hnextn.resize(n_elems);
        if (m.post_proj_w && fused_post_ran) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_post_off, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_post_off),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), last_post_off);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else if (single_launch) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_nl.layer_neuron.norm, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_nl.layer_neuron.norm),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), last_nl.layer_neuron.norm);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else {
            bf16_to_f32_vec(collected_norm_bf16.data(), ctx.host_f32_hnextn.data(), n_elems);
        }
        if (m.h_nextn_tensor != nullptr) {
            write_tensor_from_host(m.h_nextn_tensor, ctx.host_f32_hnextn.data(),
                                   n_elems * sizeof(float), /*cache_only=*/true);
        }
        if (m.h_nextn_dev != nullptr && m.h_nextn_dev_idxs != nullptr) {
            const uint32_t idxs_n = static_cast<uint32_t>(std::min<int64_t>(out_rows, ggml_nelements(m.h_nextn_dev_idxs)));
            ctx.host_h_idxs_buf.resize(idxs_n);
            if (read_tensor_to_host(m.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), idxs_n * sizeof(int64_t))) {
                auto* hbuf = m.h_nextn_dev->buffer ? find_buffer(m.h_nextn_dev->buffer) : nullptr;
                const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_dev->ne[1]);
                const uint64_t stride_b = static_cast<uint64_t>(m.h_nextn_dev->nb[1]);
                const size_t row_b = static_cast<size_t>(out_h) * sizeof(float);
                if (hbuf) {
                    const uint64_t boff = hbuf->offset_of(m.h_nextn_dev);
                    uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                    for (uint32_t r = 0; r < idxs_n; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = boff + static_cast<uint64_t>(dst_r) * stride_b;
                        if (hmap) {
                            std::memcpy(hmap + doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * out_h, row_b);
                            hbuf->ion.flush(doff, row_b);
                        } else {
                            hbuf->write_raw(doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * out_h, row_b);
                        }
                    }
                    std::lock_guard<std::mutex> lk(hbuf->mu);
                    hbuf->host_shadows.erase(boff);
                }
            }
        }
    }
}

void AssistantRequest::publish_logits() {
    // Materialize logits + TopK + Greedy backend sampling
    if (m.has_lm_head && fused_lm_ran && cur_o > 0) {
        const size_t draft_elems = static_cast<size_t>(cur_o) * m.draft_vocab_size;
        const uint16_t* logits_bf16 = nullptr;
        const uint16_t* mapped_l = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped_l) {
            ctx.logits_ion.invalidate(0, draft_elems * sizeof(uint16_t));
            logits_bf16 = mapped_l;
        } else {
            ctx.host_bf16_out.resize(draft_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), draft_elems * sizeof(uint16_t), 0);
            logits_bf16 = ctx.host_bf16_out.data();
        }
        if (m.logits_tensor != nullptr && m.logits_tensor->buffer != nullptr) {
            if (auto* lb = find_buffer(m.logits_tensor->buffer)) {
                PendingLogitsEntry pe;
                pe.kind = PendingLogitsKind::ReadyIon;
                pe.backend_ctx = &ctx;
                pe.gen = ctx.pending_logits_gen;
                pe.n_outputs = cur_o;
                pe.hidden_size = H_draft;
                pe.vocab_size = m.draft_vocab_size;
                pe.structural_hash = m.structural_hash;
                const uint64_t loff = lb->offset_of(m.logits_tensor);
                std::lock_guard<std::mutex> lk(lb->mu);
                lb->host_shadows.erase(loff);
                lb->pending_logits[loff] = std::move(pe);
            }
        }
        if (!m.topk_rows.empty()) {
            std::vector<SampleCand> cands;
            std::vector<int32_t> cand_ids;
            std::vector<float> cand_logits;
            for (const auto& tk : m.topk_rows) {
                const uint32_t r = std::min(tk.row_idx, cur_o - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                const size_t k = static_cast<size_t>(std::max<int32_t>(1, tk.k));
                bf16_topk_neon(row_p, m.draft_vocab_size, k, cands);
                cand_ids.resize(cands.size());
                cand_logits.resize(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    cand_ids[i] = cands[i].id;
                    cand_logits[i] = cands[i].logit;
                }
                write_tensor_from_host(tk.candidates_tensor, cand_ids.data(),
                                       cand_ids.size() * sizeof(int32_t), /*cache_only=*/true);
                write_tensor_from_host(tk.logits_tensor, cand_logits.data(),
                                       cand_logits.size() * sizeof(float), /*cache_only=*/true);
            }
        }
        if (!m.sampled_rows.empty()) {
            std::vector<SampleCand> top1;
            for (const auto& tgt : m.sampled_rows) {
                const uint32_t r = std::min(tgt.row_idx, cur_o - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                bf16_topk_neon(row_p, m.draft_vocab_size, 1u, top1);
                int32_t tok = top1.empty() ? 0 : top1[0].id;
                float val = top1.empty() ? 0.0f : top1[0].logit;
                if (tgt.is_temp0_greedy) {
                    if (tgt.candidates) {
                        write_tensor_from_host(tgt.candidates, &tok, sizeof(int32_t), /*cache_only=*/true);
                    }
                    if (tgt.logits_tensor) {
                        write_tensor_from_host(tgt.logits_tensor, &val, sizeof(float), /*cache_only=*/true);
                    }
                    write_tensor_from_host(tgt.token_tensor, &tok, sizeof(int32_t), /*cache_only=*/true);
                } else {
                    if (tgt.candidates && tgt.candidates->type == GGML_TYPE_I32) {
                        const size_t cn = static_cast<size_t>(ggml_nelements(tgt.candidates));
                        std::vector<int32_t> cbuf(cn);
                        if (static_cast<size_t>(tok) < cn &&
                            read_tensor_to_host(tgt.candidates, cbuf.data(), cn * sizeof(int32_t))) {
                            tok = cbuf[static_cast<size_t>(tok)];
                        }
                    }
                    write_tensor_from_host(tgt.token_tensor, &tok, sizeof(int32_t), /*cache_only=*/true);
                }
            }
        }
    }
}

} // namespace cv84x6::backend
