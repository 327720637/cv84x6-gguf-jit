#include "multidomain_request.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <cstring>

namespace cv84x6::backend {

void MultiDomainRequest::upload_ple_tok_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list,
                                             uint32_t ple_layers, IonBuffer* neu_override) {
    if (!g.has_gated_ple || tok_list.empty()) return;
    IonBuffer& neu = neu_override ? *neu_override : ctx.neuron_ion;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const uint32_t eff_dim = (ple_layers > 0u) ? (ple_layers * g.gated_ple_dim) : ple_total_dim;
    const size_t row_bytes = static_cast<size_t>(eff_dim) * sizeof(uint16_t);
    const size_t total_bytes = static_cast<size_t>(cur_M) * row_bytes;
    std::vector<int32_t> ids;
    if (!ple_tok_broadcast_1) {
        ids.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) ids[i] = ple_tok_ids_host[tok_list[i]];
    }
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(neu.map()) : nullptr;
    if (m_neu) {
        auto* dst = reinterpret_cast<uint16_t*>(m_neu + nl.ple_tok_embd);
        if (ple_tok_broadcast_1) {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ple_tok_ids_host.data(), 1u,
                                      eff_dim, g.gated_ple_tok_embd_scale, dst);
            for (uint32_t i = 1; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * eff_dim, dst, row_bytes);
            }
        } else {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ids.data(), cur_M,
                                      eff_dim, g.gated_ple_tok_embd_scale, dst);
        }
        neu.flush(nl.ple_tok_embd, total_bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * eff_dim);
        if (ple_tok_broadcast_1) {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ple_tok_ids_host.data(), 1u,
                                      eff_dim, g.gated_ple_tok_embd_scale, tmp.data());
            for (uint32_t i = 1; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * eff_dim, tmp.data(), row_bytes);
            }
        } else {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ids.data(), cur_M,
                                      eff_dim, g.gated_ple_tok_embd_scale, tmp.data());
        }
        neu.upload(tmp.data(), total_bytes, nl.ple_tok_embd);
    }
}

void MultiDomainRequest::upload_hidden_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list,
                                            uint64_t dst_off_override, IonBuffer* neu_override) {
    IonBuffer& neu = neu_override ? *neu_override : ctx.neuron_ion;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const uint64_t dst_off = (dst_off_override != UINT64_MAX) ? dst_off_override : nl.hidden;
    const size_t total_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    if (ctx.use_stage_in_ion && dst_off_override == UINT64_MAX && !neu_override) {
        neu.copy_from(ctx.active_stage_in_buf(), dst_off, 0, total_bytes);
        rt->sync_all();
        if (ctx.on_stage_in_consumed) ctx.on_stage_in_consumed();
        return;
    }
    std::vector<int32_t> ids;
    if (input.use_fused_get_rows) {
        ids.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) ids[i] = input.tok_ids_ptr[tok_list[i]];
    }
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(neu.map()) : nullptr;
    if (m_neu) {
        auto* dst = reinterpret_cast<uint16_t*>(m_neu + dst_off);
        if (input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, input.embd_gt, ids.data(), cur_M,
                                      g.hidden_size, g.tok_embd_scale, dst);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                            ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t));
            }
        }
        neu.flush(dst_off, total_bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
        if (input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, input.embd_gt, ids.data(), cur_M,
                                      g.hidden_size, g.tok_embd_scale, tmp.data());
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * g.hidden_size,
                            ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t));
            }
        }
        neu.upload(tmp.data(), total_bytes, dst_off);
    }
}

void MultiDomainRequest::fill_domains_rope_mask(const std::vector<RopeMaskLayout>& dom_layouts,
                                                uint64_t total_rope_bytes, const int32_t* pos_ptr,
                                                const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                                const std::vector<uint32_t>& dom_buckets,
                                                bool use_pruned_masks,
                                                const std::vector<uint32_t>* dom_r_shifts,
                                                int swa_sub_domain, uint32_t swa_sub_M,
                                                const std::vector<uint32_t>* swa_sub_bkts,
                                                const std::vector<uint32_t>* swa_sub_r_shifts,
                                                IonBuffer* rope_override) {
    auto fill_one = [&](const KvDomain& dom, const RopeMaskLayout& rl, uint8_t* base_buf,
                        const int32_t* sub_pos, uint32_t sub_off, uint32_t sub_len,
                        uint32_t bkt, uint32_t r_shift) {
        auto* cos_p = reinterpret_cast<float*>(base_buf + rl.cos_off);
        auto* sin_p = reinterpret_cast<float*>(base_buf + rl.sin_off);
        auto* mask_p = reinterpret_cast<float*>(base_buf + rl.mask_off);
        if (dom.has_rope) {
            compute_ggml_rope_cos_sin_fast(dom.rope_table, sub_pos, sub_len, cos_p, sin_p);
        }
        if (rl.diagonal_mask) {
            detail::fill_diagonal_mask(mask_p);
            return;
        }

        const bool use_p = use_pruned_masks && dom.has_pruned_mask;
        const int64_t* ki_ptr = use_p ? (dom.pruned_k_idxs.empty() ? nullptr : dom.pruned_k_idxs.data())
                                      : (dom.k_idxs.empty() ? nullptr : dom.k_idxs.data());
        const uint16_t* mf16 = use_p ? dom.pruned_mask_f16.data()
                                     : (dom.has_full_mask ? dom.full_mask_f16.data() : nullptr);
        const int32_t* kvr = use_p ? (dom.has_pruned_kv_rows ? dom.pruned_kv_rows.data() : nullptr)
                                   : (dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr);
        const uint32_t mcols = use_p ? dom.pruned_mask_cols : dom.full_mask_cols;
        const uint32_t n_rows_total = use_p ? post_prune_M : g.M;
        const uint32_t kvr_slices = use_p ? dom.pruned_kv_rows_slices : dom.full_kv_rows_slices;
        if (r_shift > 0u && mf16 != nullptr && mcols > 0u && kvr == nullptr) {
            const uint32_t avail_cols = (r_shift < mcols) ? (mcols - r_shift) : 0u;
            const uint32_t copy_n = std::min(bkt, avail_cols);
            auto fill_rows = [&](size_t mb, size_t me) {
                for (size_t i = mb; i < me; ++i) {
                    const uint32_t src_row = tok_list[sub_off + i];
                    float* dst = mask_p + i * bkt;
                    const uint16_t* src = mf16 + static_cast<size_t>(src_row) * mcols + r_shift;
                    for (uint32_t c = 0; c < copy_n; ++c) dst[c] = f16_to_f32(src[c]);
                    for (uint32_t c = copy_n; c < bkt; ++c) dst[c] = -1e9f;
                }
            };
            if (sub_len >= 64u && bkt >= 256u) {
                g_thread_pool().parallel_for(sub_len, 32u, fill_rows);
            } else {
                fill_rows(0, sub_len);
            }
        } else {
            const detail::AttentionMask mv(ki_ptr, mf16, kvr, dom.max_seq, mcols, n_rows_total, kvr_slices);
            if (sub_len >= 64u && bkt >= 256u) {
                g_thread_pool().parallel_for(sub_len, 32u, [&](size_t mb, size_t me) {
                    for (size_t i = mb; i < me; ++i) {
                        mv.fill(tok_list[sub_off + i], bkt, mask_p + i * bkt);
                    }
                });
            } else {
                for (uint32_t i = 0; i < sub_len; ++i) {
                    mv.fill(tok_list[sub_off + i], bkt, mask_p + static_cast<size_t>(i) * bkt);
                }
            }
        }
    };
    auto fill_into = [&](uint8_t* base_buf) {
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (static_cast<int>(d) == swa_sub_domain && swa_sub_M > 0u &&
                swa_sub_bkts && swa_sub_r_shifts && !swa_sub_bkts->empty() &&
                dom_layouts.size() >= domains.size() + swa_sub_bkts->size()) {
                for (size_t s = 0; s < swa_sub_bkts->size(); ++s) {
                    const uint32_t sub_off = static_cast<uint32_t>(s) * swa_sub_M;
                    fill_one(dom, dom_layouts[domains.size() + s], base_buf,
                             pos_ptr + sub_off, sub_off, swa_sub_M,
                             (*swa_sub_bkts)[s], (*swa_sub_r_shifts)[s]);
                }
            } else {
                const uint32_t r_shift = (dom_r_shifts && d < dom_r_shifts->size()) ? (*dom_r_shifts)[d] : 0u;
                fill_one(dom, dom_layouts[d], base_buf, pos_ptr, 0u, cur_M, dom_buckets[d], r_shift);
            }
        }
    };
    IonBuffer& rope_ion = rope_override ? *rope_override : ctx.rope_mask_ion;
    uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(rope_ion.map()) : nullptr;
    if (m_rope) {
        fill_into(m_rope);
        rope_ion.flush(0, total_rope_bytes);
    } else {
        ctx.host_rope_buf.resize(total_rope_bytes);
        fill_into(ctx.host_rope_buf.data());
        rope_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
    ctx.last_mask_kv_bucket = 0;
}

void MultiDomainRequest::fill_all_domains_rope_mask(const CachedLlmPlan& plan, const int32_t* pos_ptr,
                                                    const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                                    const std::vector<uint32_t>& dom_buckets,
                                                    bool use_pruned_masks,
                                                    const std::vector<uint32_t>* dom_r_shifts,
                                                    int swa_sub_domain, uint32_t swa_sub_M,
                                                    const std::vector<uint32_t>* swa_sub_bkts,
                                                    const std::vector<uint32_t>* swa_sub_r_shifts,
                                                    IonBuffer* rope_override) {
    fill_domains_rope_mask(plan.domain_rope_layouts, plan.total_rope_bytes, pos_ptr, tok_list, cur_M,
                           dom_buckets, use_pruned_masks, dom_r_shifts,
                           swa_sub_domain, swa_sub_M, swa_sub_bkts, swa_sub_r_shifts, rope_override);
}

std::vector<uint32_t> MultiDomainRequest::compute_dom_buckets(const std::vector<uint32_t>& tok_list,
                                                              bool use_pruned_masks, bool use_256_align) {
    std::vector<uint32_t> bkts(domains.size(), 64u);
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dom = domains[d];
        const bool use_p = use_pruned_masks && dom.has_pruned_mask;
        const int64_t* ki_ptr = use_p ? (dom.pruned_k_idxs.empty() ? nullptr : dom.pruned_k_idxs.data())
                                      : (dom.k_idxs.empty() ? nullptr : dom.k_idxs.data());
        const uint16_t* mf16 = use_p ? dom.pruned_mask_f16.data()
                                     : (dom.has_full_mask ? dom.full_mask_f16.data() : nullptr);
        const int32_t* kvr = use_p ? (dom.has_pruned_kv_rows ? dom.pruned_kv_rows.data() : nullptr)
                                   : (dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr);
        const uint32_t mcols = use_p ? dom.pruned_mask_cols : dom.full_mask_cols;
        const uint32_t n_rows_total = use_p ? post_prune_M : g.M;
        const uint32_t kvr_slices = use_p ? dom.pruned_kv_rows_slices : dom.full_kv_rows_slices;
        const detail::AttentionMask mv(ki_ptr, mf16, kvr, dom.max_seq, mcols, n_rows_total, kvr_slices);
        const uint32_t max_col = mv.last(tok_list.size(), [&](size_t i) { return tok_list[i]; });
        bkts[d] = choose_kv_bucket(max_col + 1u, dom.max_seq, use_256_align);
    }
    return bkts;
}

} // namespace cv84x6::backend
