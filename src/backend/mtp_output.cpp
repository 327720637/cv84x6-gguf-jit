#include "sampling.hpp"
#include "mtp_request.hpp"
#include "multi/tp_exec_internal.hpp"
#include "conversion.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void MtpRequest::publish_hidden() {
    // Materialize h_nextn_tensor (and optional h_nextn_dev) for autoregressive multi-step MTP!
    if (m.h_nextn_tensor != nullptr || m.h_nextn_dev != nullptr) {
        const size_t n_elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_f32_hnextn.resize(n_elems);
        if (single_launch_draft) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_nl.layer_neuron.norm, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_nl.layer_neuron.norm),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t),
                                        last_nl.layer_neuron.norm);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else {
            bf16_to_f32_vec(collected_norm_bf16.data(), ctx.host_f32_hnextn.data(), n_elems);
        }
        if (m.h_nextn_tensor != nullptr) {
            write_tensor_from_host(m.h_nextn_tensor, ctx.host_f32_hnextn.data(),
                                   n_elems * sizeof(float), /*keep_shadow=*/true);
        }
        if (m.h_nextn_dev != nullptr && m.h_nextn_dev_idxs != nullptr) {
            ctx.host_h_idxs_buf.resize(m.M);
            if (read_tensor_to_host(m.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), m.M * sizeof(int64_t))) {
                auto* hbuf = m.h_nextn_dev->buffer ? find_buffer(m.h_nextn_dev->buffer) : nullptr;
                const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_dev->ne[1]);
                const uint64_t stride_b = static_cast<uint64_t>(m.h_nextn_dev->nb[1]);
                const size_t row_b = static_cast<size_t>(m.hidden_size) * sizeof(float);
                if (hbuf) {
                    const uint64_t boff = hbuf->offset_of(m.h_nextn_dev);
                    uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = boff + static_cast<uint64_t>(dst_r) * stride_b;
                        if (hmap) {
                            std::memcpy(hmap + doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * m.hidden_size, row_b);
                            hbuf->ion.flush(doff, row_b);
                        } else {
                            hbuf->write_raw(doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * m.hidden_size, row_b);
                        }
                    }
                    std::lock_guard<std::mutex> lk(hbuf->mu);
                    hbuf->host_shadows.erase(boff);
                }
            }
        }
    }
}

void MtpRequest::execute_head() {
    // If lm_head wasn't fused (e.g. catch-up prefill M > 8 with n_outputs == 1), run tiny lm_head on selected rows!
    if (m.has_lm_head && !fused_lm_ran && m.n_outputs > 0) {
        const uint32_t cur_o = m.n_outputs;
        const size_t in_bytes = static_cast<size_t>(cur_o) * m.hidden_size * sizeof(uint16_t);
        ctx.ensure_ion(ctx.neuron_ion, align_up_sz(in_bytes, 4096u));
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * m.draft_vocab_size * sizeof(uint16_t));

        std::vector<uint16_t> sel_norm(static_cast<size_t>(cur_o) * m.hidden_size, 0);
        for (uint32_t oi = 0; oi < cur_o; ++oi) {
            const int32_t tok = m.inp_out_ids ? ctx.host_outids_buf[oi] : static_cast<int32_t>(oi);
            if (tok >= 0 && static_cast<uint32_t>(tok) < m.M) {
                std::memcpy(sel_norm.data() + static_cast<size_t>(oi) * m.hidden_size,
                            collected_norm_bf16.data() + static_cast<size_t>(tok) * m.hidden_size,
                            m.hidden_size * sizeof(uint16_t));
            }
        }
        ctx.neuron_ion.upload(sel_norm.data(), in_bytes, 0);

        const uint64_t mh_hash = m.structural_hash ^ 0x4D545048ULL ^ (static_cast<uint64_t>(cur_o) << 32);
        if (ctx.mtp_head_plan.M != cur_o || ctx.mtp_head_plan.weight_hash != mh_hash) {
            MultiCoreCmdBuffer hcmd(rt->num_cores(), rt->core_start());
            if (lm_is_bf16) {
                Bf16MatMulConfig bm;
                bm.M = cur_o;
                bm.K = m.hidden_size;
                bm.N = m.draft_vocab_size;
                bm.tag_input = kTagActNeuron;
                bm.offset_input = 0;
                bm.tag_output = kTagLogitsOut;
                bm.offset_output = 0;
                bm.tag_weight = kTagHeadWeights;
                bm.offset_weight = lm_w_off;
                bm.has_bias = (m.lm_head_b != nullptr);
                bm.tag_bias = kTagHeadWeights;
                if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                bm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, bm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = cur_o;
                lm.K = m.hidden_size;
                lm.N = m.draft_vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron;
                lm.offset_input = 0;
                lm.tag_output = kTagLogitsOut;
                lm.offset_output = 0;
                lm.tag_weight = kTagHeadWeights;
                lm.offset_weight = lm_w_off;
                lm.tag_scale_zp = kTagHeadWeights;
                lm.offset_scale_zp = lm_q_off;
                lm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, lm);
                if (m.lm_head_b) {
                    BiasAddConfig ba;
                    ba.M = cur_o;
                    ba.N = m.draft_vocab_size;
                    ba.tag_input = kTagLogitsOut;
                    ba.offset_input = 0;
                    ba.tag_bias = kTagHeadWeights;
                    ba.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                    ba.tag_output = kTagLogitsOut;
                    ba.offset_output = 0;
                    ba.bias_role = PatchRole::None;
                    ba.emit_end_barrier = true;
                    emit_bias_add_4core(hcmd, ba);
                }
            }
            hcmd.finalize();
            ctx.mtp_head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
            ctx.mtp_head_plan.M = cur_o;
            ctx.mtp_head_plan.hidden_size = m.hidden_size;
            ctx.mtp_head_plan.vocab_size = m.draft_vocab_size;
            ctx.mtp_head_plan.weight_hash = mh_hash;
        }

        MultiFullnetRequest hreq;
        hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        ctx.mtp_head_plan.cmd.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
        fused_lm_ran = true;
    }
}

void MtpRequest::publish_logits(MultiDeviceGroup* group, uint32_t vocab_rank) {
    // Materialize logits / d2t / TopK backend sampling / Greedy backend sampling!
    if (m.has_lm_head && fused_lm_ran && m.n_outputs > 0) {
        const size_t draft_elems = static_cast<size_t>(m.n_outputs) * m.draft_vocab_size;
        const bool need_full_d2t = m.has_d2t && d2t_ptr != nullptr && m.logits_tensor != nullptr &&
                                   m.topk_rows.empty() && m.sampled_rows.empty();
        // Fast parallel per-rank local TopK / Greedy directly on each rank's logits_ion
        // (avoids full-vocab gather_tp_logits copy & single-threaded CPU scan on every draft step!)
        const bool parallel_sharded_sample =
            group && !need_full_d2t && (!m.topk_rows.empty() || !m.sampled_rows.empty()) &&
            vocab_rank > 0 && vocab_rank < m.draft_vocab_size;

        const uint16_t* logits_bf16 = nullptr;
        const bool need_values = need_full_d2t || !m.topk_rows.empty() || !m.sampled_rows.empty();
        if (need_values && !parallel_sharded_sample) {
            if (group) {
                logits_bf16 = gather_tp_logits(ctx, *group, m.n_outputs, m.draft_vocab_size, vocab_rank);
            } else {
                const uint16_t* mapped_l = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
                if (mapped_l) {
                    ctx.logits_ion.invalidate(0, draft_elems * sizeof(uint16_t));
                    logits_bf16 = mapped_l;
                } else {
                    ctx.host_bf16_out.resize(draft_elems);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), draft_elems * sizeof(uint16_t), 0);
                    logits_bf16 = ctx.host_bf16_out.data();
                }
            }
        }

        if (!m.has_d2t && m.logits_tensor != nullptr && m.logits_tensor->buffer != nullptr) {
            if (auto* lb = find_buffer(m.logits_tensor->buffer)) {
                PendingLogitsEntry pe;
                pe.kind = group ? PendingLogitsKind::ReadyMultiIon : PendingLogitsKind::ReadyIon;
                pe.multi_vocab_rank = vocab_rank;
                pe.backend_ctx = &ctx;
                pe.gen = ctx.pending_logits_gen;
                pe.n_outputs = m.n_outputs;
                pe.hidden_size = m.hidden_size;
                pe.vocab_size = m.draft_vocab_size;
                pe.structural_hash = m.structural_hash;
                const uint64_t loff = lb->offset_of(m.logits_tensor);
                std::lock_guard<std::mutex> lk(lb->mu);
                lb->host_shadows.erase(loff);
                lb->pending_logits[loff] = std::move(pe);
            }
        } else if (need_full_d2t) {
            const size_t full_elems = static_cast<size_t>(m.n_outputs) * m.full_vocab_size;
            ctx.host_f32_out.resize(full_elems);
            apply_d2t_scatter_bf16_to_f32(logits_bf16, d2t_ptr, m.n_outputs,
                                          m.draft_vocab_size, m.full_vocab_size,
                                          ctx.host_f32_out.data());
            write_tensor_from_host(m.logits_tensor, ctx.host_f32_out.data(),
                                   full_elems * sizeof(float), /*keep_shadow=*/true);
        }

        if (parallel_sharded_sample) {
            const size_t n_ranks = ctx.multi_sub_ctxs.size();
            std::vector<std::vector<std::vector<SampleCand>>> rank_topk(
                n_ranks, std::vector<std::vector<SampleCand>>(m.topk_rows.size()));
            std::vector<std::vector<uint32_t>> rank_arg_id(
                n_ranks, std::vector<uint32_t>(m.sampled_rows.size(), 0));
            std::vector<std::vector<float>> rank_arg_val(
                n_ranks, std::vector<float>(m.sampled_rows.size(), -1e30f));

            group->parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const uint32_t v_off = static_cast<uint32_t>(r) * vocab_rank;
                const uint32_t v_len = (v_off < m.draft_vocab_size)
                                           ? std::min<uint32_t>(vocab_rank, m.draft_vocab_size - v_off)
                                           : 0u;
                if (v_len == 0u) return;
                const size_t rank_elems = static_cast<size_t>(m.n_outputs) * v_len;
                const uint16_t* base = nullptr;
                const uint16_t* mapped = sc.opt_mmap_ion
                                             ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                             : nullptr;
                if (mapped) {
                    sc.logits_ion.invalidate(0, rank_elems * sizeof(uint16_t));
                    base = mapped;
                } else {
                    sc.host_bf16_out.resize(rank_elems);
                    sc.logits_ion.download(sc.host_bf16_out.data(), rank_elems * sizeof(uint16_t), 0);
                    base = sc.host_bf16_out.data();
                }
                for (size_t ti = 0; ti < m.topk_rows.size(); ++ti) {
                    const uint32_t row = std::min(m.topk_rows[ti].row_idx, m.n_outputs - 1u);
                    const uint16_t* rp = base + static_cast<size_t>(row) * v_len;
                    const size_t k = static_cast<size_t>(std::max<int32_t>(1, m.topk_rows[ti].k));
                    auto& out_c = rank_topk[r][ti];
                    bf16_topk_neon(rp, v_len, std::min<size_t>(k, v_len), out_c);
                    for (auto& c : out_c) c.id += static_cast<int32_t>(v_off);
                }
                for (size_t si = 0; si < m.sampled_rows.size(); ++si) {
                    const uint32_t row = std::min(m.sampled_rows[si].row_idx, m.n_outputs - 1u);
                    const uint16_t* rp = base + static_cast<size_t>(row) * v_len;
                    const uint32_t lb = argmax_bf16_neon(rp, v_len);
                    rank_arg_id[r][si] = v_off + lb;
                    rank_arg_val[r][si] = (lb < v_len) ? bf16_to_f32(rp[lb]) : -1e30f;
                }
            });

            std::vector<SampleCand> merged;
            std::vector<int32_t> cand_ids;
            std::vector<float> cand_logits;
            for (size_t ti = 0; ti < m.topk_rows.size(); ++ti) {
                const auto& tk = m.topk_rows[ti];
                const size_t k = static_cast<size_t>(std::max<int32_t>(1, tk.k));
                merged.clear();
                for (size_t r = 0; r < n_ranks; ++r) {
                    merged.insert(merged.end(), rank_topk[r][ti].begin(), rank_topk[r][ti].end());
                }
                std::sort(merged.begin(), merged.end(), [](const SampleCand& a, const SampleCand& b) {
                    return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
                });
                if (merged.size() > k) merged.resize(k);
                cand_ids.resize(merged.size());
                cand_logits.resize(merged.size());
                for (size_t i = 0; i < merged.size(); ++i) {
                    cand_ids[i] = merged[i].id;
                    cand_logits[i] = merged[i].logit;
                }
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(cand_ids.data(), cand_ids.size(), d2t_ptr, m.draft_vocab_size);
                }
                if (tk.candidates_tensor != nullptr) {
                    write_tensor_from_host(tk.candidates_tensor, cand_ids.data(),
                                           cand_ids.size() * sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (tk.logits_tensor != nullptr) {
                    write_tensor_from_host(tk.logits_tensor, cand_logits.data(),
                                           cand_logits.size() * sizeof(float), /*keep_shadow=*/true);
                }
                ctx.stats.backend_stoch_hits++;
            }

            for (size_t si = 0; si < m.sampled_rows.size(); ++si) {
                const auto& sr = m.sampled_rows[si];
                uint32_t best = rank_arg_id[0][si];
                float max_l = rank_arg_val[0][si];
                for (size_t r = 1; r < n_ranks; ++r) {
                    if (rank_arg_val[r][si] > max_l) {
                        max_l = rank_arg_val[r][si];
                        best = rank_arg_id[r][si];
                    }
                }
                int32_t tok = static_cast<int32_t>(best);
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(&tok, 1u, d2t_ptr, m.draft_vocab_size);
                }
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
            return;
        }

        // TopK-only backend sampling (used by llama.cpp common_speculative_impl_draft_mtp!)
        if (!m.topk_rows.empty()) {
            std::vector<SampleCand> cands;
            std::vector<int32_t> cand_ids;
            std::vector<float> cand_logits;
            for (const auto& tk : m.topk_rows) {
                const uint32_t r = std::min(tk.row_idx, m.n_outputs - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                const size_t k = static_cast<size_t>(std::max<int32_t>(1, tk.k));
                bf16_topk_neon(row_p, m.draft_vocab_size, k, cands);
                cand_ids.resize(cands.size());
                cand_logits.resize(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    cand_ids[i] = cands[i].id;
                    cand_logits[i] = cands[i].logit;
                }
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(cand_ids.data(), cand_ids.size(), d2t_ptr, m.draft_vocab_size);
                }
                if (tk.candidates_tensor != nullptr) {
                    write_tensor_from_host(tk.candidates_tensor, cand_ids.data(),
                                           cand_ids.size() * sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (tk.logits_tensor != nullptr) {
                    write_tensor_from_host(tk.logits_tensor, cand_logits.data(),
                                           cand_logits.size() * sizeof(float), /*keep_shadow=*/true);
                }
                ctx.stats.backend_stoch_hits++;
            }
        }

        // Standalone greedy ARGMAX backend sampling (if attached)
        if (!m.sampled_rows.empty()) {
            for (const auto& sr : m.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, m.n_outputs - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                uint32_t best = argmax_bf16_neon(row_p, m.draft_vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(&tok, 1u, d2t_ptr, m.draft_vocab_size);
                }
                float max_l = (best < m.draft_vocab_size) ? bf16_to_f32(row_p[best]) : 0.0f;
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
        }
    }
}

} // namespace cv84x6::backend
