#include "multidomain_request.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <cstring>

namespace cv84x6::backend {

void MultiDomainRequest::upload_ple_tok_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list) {
    if (!g.has_gated_ple || tok_list.empty()) return;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t row_bytes = static_cast<size_t>(ple_total_dim) * sizeof(uint16_t);
    const size_t total_bytes = static_cast<size_t>(cur_M) * row_bytes;
    std::vector<int32_t> ids;
    if (!ple_tok_broadcast_1) {
        ids.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) ids[i] = ple_tok_ids_host[tok_list[i]];
    }
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        auto* dst = reinterpret_cast<uint16_t*>(m_neu + nl.ple_tok_embd);
        if (ple_tok_broadcast_1) {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ple_tok_ids_host.data(), 1u,
                                      ple_total_dim, g.gated_ple_tok_embd_scale, dst);
            for (uint32_t i = 1; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * ple_total_dim, dst, row_bytes);
            }
        } else {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ids.data(), cur_M,
                                      ple_total_dim, g.gated_ple_tok_embd_scale, dst);
        }
        ctx.neuron_ion.flush(nl.ple_tok_embd, total_bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * ple_total_dim);
        if (ple_tok_broadcast_1) {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ple_tok_ids_host.data(), 1u,
                                      ple_total_dim, g.gated_ple_tok_embd_scale, tmp.data());
            for (uint32_t i = 1; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * ple_total_dim, tmp.data(), row_bytes);
            }
        } else {
            dequant_embd_rows_to_bf16(g.gated_ple_tok_embd_w, ple_embd_gt, ids.data(), cur_M,
                                      ple_total_dim, g.gated_ple_tok_embd_scale, tmp.data());
        }
        ctx.neuron_ion.upload(tmp.data(), total_bytes, nl.ple_tok_embd);
    }
}

void MultiDomainRequest::upload_hidden_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list) {
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t total_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.stage_in_ion, nl.hidden, 0, total_bytes);
        return;
    }
    std::vector<int32_t> ids;
    if (input.use_fused_get_rows) {
        ids.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) ids[i] = input.tok_ids_ptr[tok_list[i]];
    }
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        auto* dst = reinterpret_cast<uint16_t*>(m_neu + nl.hidden);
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
        ctx.neuron_ion.flush(nl.hidden, total_bytes);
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
        ctx.neuron_ion.upload(tmp.data(), total_bytes, nl.hidden);
    }
}

void MultiDomainRequest::fill_all_domains_rope_mask(const CachedLlmPlan& plan, const int32_t* pos_ptr,
                                                    const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                                    const std::vector<uint32_t>& dom_buckets,
                                                    bool use_pruned_masks) {
    auto fill_into = [&](uint8_t* base_buf) {
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            const auto& rl = plan.domain_rope_layouts[d];
            auto* cos_p = reinterpret_cast<float*>(base_buf + rl.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + rl.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_buf + rl.mask_off);
            if (dom.has_rope) {
                compute_ggml_rope_cos_sin_fast(dom.rope_table, pos_ptr, cur_M, cos_p, sin_p);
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
            const detail::AttentionMask mv(ki_ptr, mf16, kvr, dom.max_seq, mcols, n_rows_total, kvr_slices);
            const uint32_t bkt = dom_buckets[d];
            if (cur_M >= 64u && bkt >= 256u) {
                g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                    for (size_t i = mb; i < me; ++i) {
                        mv.fill(tok_list[i], bkt, mask_p + i * bkt);
                    }
                });
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    mv.fill(tok_list[i], bkt, mask_p + static_cast<size_t>(i) * bkt);
                }
            }
        }
    };
    uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (m_rope) {
        fill_into(m_rope);
        ctx.rope_mask_ion.flush(0, plan.total_rope_bytes);
    } else {
        ctx.host_rope_buf.resize(plan.total_rope_bytes);
        fill_into(ctx.host_rope_buf.data());
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
    ctx.last_mask_kv_bucket = 0;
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
