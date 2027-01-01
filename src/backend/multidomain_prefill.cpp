#include "multidomain_request.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

ggml_status MultiDomainRequest::prefill() {
    if (!all_unified_kv) {
        if ((g.M % graph_fa_streams) != 0) return GGML_STATUS_FAILED;
        const uint32_t tps_chk = g.M / graph_fa_streams;
        bool streams_id = (graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
        if (streams_id) {
            for (const auto& dom : domains) {
                if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                    if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                        streams_id = false;
                        break;
                    }
                }
                if (!streams_id) break;
            }
        }
        prefill_use_stride_read = streams_id;
    }

    do_2seg_prune = (g.prune_before_layer > 0 &&
                                static_cast<size_t>(g.prune_before_layer) < g.layers.size() &&
                                !prune_is_identity);
    seg1_end = do_2seg_prune ? static_cast<size_t>(g.prune_before_layer) : g.layers.size();

    // Slice prefix PLE prologue & token-embedding dequant to [0 .. seg1_end) when pruned
    // (e.g. 24/42 layers = -42.9% Host PLE dequant, ION flush, ION scratch, and NPU prologue!),
    // recomputing full PLE prologue on-NPU in prefill_suffix for ONLY the post_prune_M token(s)!
    slice_prefix_ple = false;
    if (do_2seg_prune && g.has_gated_ple && !ctx.use_stage_in_ion &&
        seg1_end < g.layers.size() && !env_flag("CV84X6_NO_PLE_PREFIX_SLICE")) {
        bool slice_ok = true;
        for (size_t i = 0; i < seg1_end; ++i) {
            if (g.layers[i].has_gated_ple && g.layers[i].gated_ple_slice_idx >= seg1_end) {
                slice_ok = false;
                break;
            }
        }
        const ggml_tensor* mpw = g.gated_ple_model_proj_w;
        if (slice_ok && mpw && mpw->type != GGML_TYPE_BF16 && !aux_bf16_offs.count(mpw)) {
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            // Only single-plane DQ2 (4-bit or 8-bit) has contiguous N-prefix layout without plane1 shift.
            if (!resolve_weight_meta(mpw, tb, mi) || (mi.weight_bits != 4u && mi.weight_bits != 8u)) {
                slice_ok = false;
            }
        }
        // Prefix PLE dim must be aligned to embedding quant block size and 64 (4-core x 16 lanes).
        const uint32_t prefix_ple_dim = static_cast<uint32_t>(seg1_end) * g.gated_ple_dim;
        const uint32_t embd_blck = static_cast<uint32_t>(
            std::max<int64_t>(1, static_cast<int64_t>(ggml_blck_size(g.gated_ple_tok_embd_w->type))));
        if ((prefix_ple_dim % 64u) != 0u || (prefix_ple_dim % embd_blck) != 0u) {
            slice_ok = false;
        }
        slice_prefix_ple = slice_ok;
    }

    want_all_outputs = (!do_2seg_prune && g.inp_out_ids == nullptr && g.inp_prune_keep == nullptr) || need_h_nextn_all;

    if (do_2seg_prune && post_prune_M > 0) {
        pruned_hidden_bf16.assign(static_cast<size_t>(post_prune_M) * g.hidden_size, 0);
        if (g.has_gated_ple && !slice_prefix_ple) {
            pruned_ple_inp_bf16.assign(static_cast<size_t>(post_prune_M) * ple_total_dim, 0);
        }
    }
    if ((g.has_output_norm || g.has_lm_head) && (g.n_outputs > 0 || want_all_outputs)) {
        const uint32_t collect_rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    prefill_prefix();
    if (do_2seg_prune && post_prune_M > 0) prefill_suffix();
    return output();
}

void MultiDomainRequest::prefill_prefix() {
    // Segment 1: layers [0 .. seg1_end) on all g.M input tokens (chunked).
    // For gated-PLE models, keep default chunk cap at 512 with A/B double-buffered async
    // CPU-NPU overlap: DQ2 matmul tiles Tm <= 512 anyway, so 512 avoids 4x PLE/activation/mask
    // DDR bloat and SWA 3-group overhead while hiding chunk k+1 Host PLE dequant + RoPE/mask
    // completely inside chunk k NPU execution.
    const uint32_t env_cap = static_cast<uint32_t>(std::max(0, env_int("CV84X6_MD_PREFILL_CHUNK", 0)));
    const uint32_t default_unified_cap = g.has_gated_ple ? 512u : 2048u;
    const uint32_t base_cap = (env_cap > 0u) ? env_cap : (all_unified_kv ? default_unified_cap : 512u);
    const uint32_t chunk_cap = all_unified_kv ? base_cap : std::max<uint32_t>(1u, base_cap / graph_fa_streams);
    const uint32_t total_steps = all_unified_kv ? g.M : (g.M / graph_fa_streams);
    const bool allow_dom_opt = !env_flag("CV84X6_NO_MD_CAUSAL_MASK");

    auto find_min_active_col = [](const KvDomain& dom, const std::vector<uint32_t>& tok_list) -> uint32_t {
        if (!dom.has_full_mask || dom.full_mask_f16.empty() || dom.full_mask_cols == 0u || tok_list.empty()) return 0u;
        const uint32_t cols = dom.full_mask_cols;
        const uint16_t* mf = dom.full_mask_f16.data();
        // FP16 values <= -1e4f are negative with exponent/mantissa >= 0xF0E2 (-10000 in FP16 is 0xF0E2; -inf is 0xFC00).
        auto is_active_f16 = [](uint16_t h) noexcept -> bool {
            return (h & 0x8000u) == 0u || h < 0xF0E2u;
        };
        uint32_t min_c = cols;
        for (uint32_t tok : tok_list) {
            const uint16_t* row = mf + static_cast<size_t>(tok) * cols;
            const uint32_t limit = std::min(min_c, cols);
            for (uint32_t c = 0; c < limit; ++c) {
                if (is_active_f16(row[c])) {
                    min_c = c;
                    break;
                }
            }
            if (min_c == 0u) return 0u;
        }
        return (min_c < cols) ? min_c : 0u;
    };
    auto find_max_active_col_fast = [](const KvDomain& dom, const std::vector<uint32_t>& tok_list) -> uint32_t {
        const uint32_t cols = dom.full_mask_cols;
        const uint16_t* mf = dom.full_mask_f16.data();
        auto is_active_f16 = [](uint16_t h) noexcept -> bool {
            return (h & 0x8000u) == 0u || h < 0xF0E2u;
        };
        uint32_t max_c = 0u;
        // Scan in reverse token order so causal/SWA masks immediately raise max_c on the last token,
        // pruning the scan range of every preceding row down to O(1) elements.
        for (size_t ri = tok_list.size(); ri > 0u; --ri) {
            const uint16_t* row = mf + static_cast<size_t>(tok_list[ri - 1u]) * cols;
            for (uint32_t c = cols; c > max_c + 1u; --c) {
                if (is_active_f16(row[c - 1u])) {
                    max_c = c - 1u;
                    break;
                }
            }
            if (max_c + 1u >= cols) return cols - 1u;
        }
        return max_c;
    };

    struct ChunkDesc {
        uint32_t c0 = 0;
        uint32_t s0 = 0;
        uint32_t cur_streams = 1;
        uint32_t cur_tps = 0;
        uint32_t cur_M = 0;
        std::vector<uint32_t> tok_list;
        bool all_single_contig = false;
        std::vector<uint32_t> dom_bkts;
        std::vector<uint32_t> dom_r_shifts;
        int swa_sub_domain = -1;
        uint32_t swa_sub_M = 0;
        std::vector<uint32_t> swa_sub_r_shifts;
        std::vector<uint32_t> swa_sub_bkts;
        uint64_t plan_key = 0;
        MultiDomainPlanReq mreq;
        bool use_lru = false;
        CachedLlmPlan* plan = nullptr;
    };

    const uint32_t prefix_ple_layers = slice_prefix_ple ? static_cast<uint32_t>(seg1_end) : 0u;
    const bool include_embd_norm = g.has_embd_norm && input.use_fused_get_rows;
    const uint32_t total_streams = all_unified_kv ? 1u : graph_fa_streams;
    const uint32_t stream_group_cap =
        (!all_unified_kv && !prefill_use_stride_read) ? 4u : total_streams;

    std::vector<ChunkDesc> chunks;
    chunks.reserve(((total_steps + chunk_cap - 1u) / chunk_cap) *
                   ((total_streams + stream_group_cap - 1u) / stream_group_cap));
    size_t non_lru_chunks = 0u;

    for (uint32_t s0 = 0; s0 < total_streams; s0 += stream_group_cap) {
        const uint32_t cur_streams = std::min(stream_group_cap, total_streams - s0);
        for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
            ChunkDesc ck;
            ck.c0 = c0;
            ck.s0 = s0;
            ck.cur_streams = cur_streams;
            ck.cur_tps = std::min(chunk_cap, total_steps - c0);
            ck.cur_M = all_unified_kv ? ck.cur_tps : (cur_streams * ck.cur_tps);
            ck.tok_list.reserve(ck.cur_M);
            if (all_unified_kv) {
                for (uint32_t i = 0; i < ck.cur_M; ++i) ck.tok_list.push_back(c0 + i);
            } else {
                const uint32_t tps_total = g.M / graph_fa_streams;
                for (uint32_t ls = 0; ls < cur_streams; ++ls) {
                    const uint32_t s = s0 + ls;
                    for (uint32_t i = 0; i < ck.cur_tps; ++i) ck.tok_list.push_back(s * tps_total + c0 + i);
                }
            }

        std::vector<std::vector<KvWriteRun>> dom_runs(domains.size());
        ck.all_single_contig = all_unified_kv;
        for (size_t d = 0; d < domains.size(); ++d) {
            if (!domains[d].has_owner) continue;
            if (all_unified_kv) {
                auto runs = detail::kv_write_runs(ck.cur_M, [&](uint32_t i) {
                    return domains[d].k_idxs[ck.tok_list[i]];
                });
                const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * domains[d].head_dim * 2ULL);
                if (runs.size() == 1u && (ws0 & 255ULL) == 0ULL) {
                    // Single contiguous aligned write: use shifted write tag!
                } else {
                    ck.all_single_contig = false;
                    dom_runs[d] = std::move(runs);
                }
            }
        }
        if (all_unified_kv && !ck.all_single_contig) {
            for (size_t d = 0; d < domains.size(); ++d) {
                if (!domains[d].has_owner || !dom_runs[d].empty()) continue;
                dom_runs[d] = detail::kv_write_runs(ck.cur_M, [&](uint32_t i) {
                    return domains[d].k_idxs[ck.tok_list[i]];
                });
            }
        }

        ck.dom_bkts.assign(domains.size(), 64u);
        ck.dom_r_shifts.assign(domains.size(), 0u);
        std::vector<bool> dom_causal(domains.size(), false);
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            uint32_t max_col = 0u;
            if (!dom.has_full_kv_rows && dom.has_full_mask && !dom.full_mask_f16.empty() && dom.full_mask_cols > 0u) {
                max_col = find_max_active_col_fast(dom, ck.tok_list);
            } else {
                const detail::AttentionMask mv(
                    dom.k_idxs.empty() ? nullptr : dom.k_idxs.data(),
                    dom.has_full_mask ? dom.full_mask_f16.data() : nullptr,
                    dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr,
                    dom.max_seq, dom.full_mask_cols, g.M, dom.full_kv_rows_slices);
                max_col = mv.last(ck.tok_list.size(), [&](size_t ii) { return ck.tok_list[ii]; });
            }
            uint32_t r_shift = 0u;
            if (allow_dom_opt && all_unified_kv && !dom.has_full_kv_rows && dom.has_full_mask) {
                const uint32_t min_col = find_min_active_col(dom, ck.tok_list);
                if (min_col >= 64u && min_col <= max_col) {
                    uint32_t col_align = 64u;
                    while (((static_cast<uint64_t>(col_align) * dom.head_dim * 2ULL) & 255ULL) != 0ULL) {
                        col_align *= 2u;
                    }
                    r_shift = (min_col / col_align) * col_align;
                    if (r_shift + 64u > dom.max_seq) r_shift = 0u;
                }
            }
            uint32_t bkt = choose_kv_bucket(max_col - r_shift + 1u, dom.max_seq - r_shift,
                                            /*use_256_align=*/all_unified_kv);
            if (r_shift > 0u && r_shift + bkt > dom.max_seq) {
                r_shift = 0u;
                bkt = choose_kv_bucket(max_col + 1u, dom.max_seq, /*use_256_align=*/all_unified_kv);
            }
            ck.dom_r_shifts[d] = r_shift;
            ck.dom_bkts[d] = bkt;
            if (allow_dom_opt && all_unified_kv && ck.all_single_contig && !dom.has_full_kv_rows &&
                dom.has_owner && ck.cur_M > 1u) {
                const uint64_t k0 = static_cast<uint64_t>(dom.k_idxs[ck.tok_list[0]] % dom.max_seq);
                if (k0 >= r_shift && (!dom.has_full_mask || r_shift + bkt <= dom.full_mask_cols)) {
                    const uint16_t* mptr = dom.has_full_mask
                                               ? (dom.full_mask_f16.data() +
                                                  static_cast<size_t>(ck.tok_list[0]) * dom.full_mask_cols + r_shift)
                                               : nullptr;
                    dom_causal[d] = detail::causal_suffix(ck.cur_M, k0 - r_shift, bkt, mptr, dom.full_mask_cols);
                }
            }
        }

        uint64_t swa_k0 = 0ULL;
        std::vector<bool> swa_sub_causal;
        if (allow_dom_opt && all_unified_kv && ck.all_single_contig && !mrope_used &&
            !any_fused_qkv && !any_attn_gate && ck.cur_M >= 1024u && (ck.cur_M % 512u) == 0u &&
            !env_flag("CV84X6_NO_SWA_SUBCHUNK")) {
            for (size_t d = 0; d < domains.size(); ++d) {
                const auto& dom = domains[d];
                if (dom_causal[d] || dom.has_full_kv_rows || !dom.has_owner || !dom.has_full_mask) continue;
                size_t d_layers = 0;
                for (size_t li = 0; li < seg1_end; ++li) {
                    if (layer_domain[li] == d) ++d_layers;
                }
                if (seg1_end + d_layers * 2u + 3u > 108u) continue;
                const uint64_t k0 = static_cast<uint64_t>(dom.k_idxs[ck.tok_list[0]] % dom.max_seq);
                if (k0 + ck.cur_M > dom.max_seq) continue;
                const uint32_t sub_m = 512u;
                const uint32_t n_sub = ck.cur_M / sub_m;
                std::vector<uint32_t> rsh(n_sub, 0u), bks(n_sub, 64u);
                std::vector<bool> csl(n_sub, false);
                uint64_t sub_pairs = 0ULL;
                const detail::AttentionMask mv(
                    dom.k_idxs.empty() ? nullptr : dom.k_idxs.data(),
                    dom.full_mask_f16.data(), nullptr,
                    dom.max_seq, dom.full_mask_cols, g.M, 1u);
                uint32_t col_align = 64u;
                while (((static_cast<uint64_t>(col_align) * dom.head_dim * 2ULL) & 255ULL) != 0ULL) {
                    col_align *= 2u;
                }
                bool ok_sub = true;
                for (uint32_t s = 0; s < n_sub; ++s) {
                    std::vector<uint32_t> sub_toks(ck.tok_list.begin() + static_cast<ptrdiff_t>(s * sub_m),
                                                   ck.tok_list.begin() + static_cast<ptrdiff_t>((s + 1u) * sub_m));
                    const uint32_t max_c = mv.last(sub_toks.size(), [&](size_t ii) { return sub_toks[ii]; });
                    const uint32_t min_c = find_min_active_col(dom, sub_toks);
                    uint32_t rs_s = 0u;
                    if (min_c >= col_align && min_c <= max_c) {
                        rs_s = (min_c / col_align) * col_align;
                        if (rs_s > k0 + s * sub_m || rs_s + 64u > dom.max_seq) rs_s = 0u;
                    }
                    uint32_t bk_s = choose_kv_bucket(max_c - rs_s + 1u, dom.max_seq - rs_s, /*use_256_align=*/true);
                    if (rs_s > 0u && rs_s + bk_s > dom.max_seq) {
                        rs_s = 0u;
                        bk_s = choose_kv_bucket(max_c + 1u, dom.max_seq, /*use_256_align=*/true);
                    }
                    if (k0 + s * sub_m < rs_s) {
                        ok_sub = false;
                        break;
                    }
                    rsh[s] = rs_s;
                    bks[s] = bk_s;
                    if (rs_s + bk_s <= dom.full_mask_cols) {
                        const uint16_t* mptr = dom.full_mask_f16.data() +
                                               static_cast<size_t>(sub_toks[0]) * dom.full_mask_cols + rs_s;
                        csl[s] = detail::causal_suffix(sub_m, (k0 + s * sub_m) - rs_s, bk_s, mptr, dom.full_mask_cols);
                    }
                    sub_pairs += static_cast<uint64_t>(sub_m) * (csl[s] ? (bk_s / 2u) : bk_s);
                }
                const uint64_t full_pairs = static_cast<uint64_t>(ck.cur_M) * ck.dom_bkts[d];
                if (ok_sub && sub_pairs * 4ULL <= full_pairs * 3ULL) {
                    ck.swa_sub_domain = static_cast<int>(d);
                    ck.swa_sub_M = sub_m;
                    swa_k0 = k0;
                    ck.swa_sub_r_shifts = std::move(rsh);
                    ck.swa_sub_bkts = std::move(bks);
                    swa_sub_causal = std::move(csl);
                    break;
                }
            }
        }

        uint64_t plan_key = g.structural_hash ^ 0x4D505231ULL;
        plan_key ^= (static_cast<uint64_t>(ck.cur_M) << 32) ^ (static_cast<uint64_t>(seg1_end) << 44);
        plan_key ^= (static_cast<uint64_t>(all_unified_kv ? 0u : ck.cur_streams) << 52);
        plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 56);
        plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 57);
        plan_key ^= (static_cast<uint64_t>(slice_prefix_ple ? 1u : 0u) << 58);
        plan_key ^= (static_cast<uint64_t>(ck.swa_sub_domain >= 0 ? 1u : 0u) << 59);
        for (size_t d = 0; d < domains.size(); ++d) {
            plan_key = (plan_key ^ ck.dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            plan_key = (plan_key ^ (dom_causal[d] ? 1ULL : 0ULL)) * 0xbf58476d1ce4e5b9ULL;
            for (const auto& r : dom_runs[d]) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }
        if (ck.swa_sub_domain >= 0) {
            plan_key = (plan_key ^ static_cast<uint64_t>(ck.swa_sub_domain) ^ (swa_k0 << 8)) * 0x9e3779b97f4a7c15ULL;
            for (size_t s = 0; s < ck.swa_sub_bkts.size(); ++s) {
                plan_key = (plan_key ^ ck.swa_sub_bkts[s] ^ (static_cast<uint64_t>(ck.swa_sub_r_shifts[s]) << 20) ^
                            (swa_sub_causal[s] ? (1ULL << 40) : 0ULL)) * 0xbf58476d1ce4e5b9ULL;
            }
        }
        ck.plan_key = plan_key;

        ck.mreq.layer_begin = 0;
        ck.mreq.layer_end = seg1_end;
        ck.mreq.cur_M = ck.cur_M;
        ck.mreq.fa_n_streams = all_unified_kv ? 1u : ck.cur_streams;
        ck.mreq.per_token_write = (!all_unified_kv && ck.cur_streams > 1u);
        ck.mreq.per_stream_read = (!all_unified_kv && !prefill_use_stride_read);
        ck.mreq.use_stride_read = (!all_unified_kv && prefill_use_stride_read);
        ck.mreq.include_embd_norm = include_embd_norm;
        ck.mreq.include_ple_prologue = g.has_gated_ple;
        ck.mreq.ple_n_layers = prefix_ple_layers;
        ck.mreq.include_head = false;
        ck.mreq.dom_kv_buckets = ck.dom_bkts;
        ck.mreq.dom_causal = std::move(dom_causal);
        ck.mreq.dom_write_runs = std::move(dom_runs);
        ck.mreq.swa_sub_domain = ck.swa_sub_domain;
        ck.mreq.swa_sub_M = ck.swa_sub_M;
        ck.mreq.swa_k0 = swa_k0;
        ck.mreq.swa_sub_r_shifts = ck.swa_sub_r_shifts;
        ck.mreq.swa_sub_bkts = ck.swa_sub_bkts;
        ck.mreq.swa_sub_causal = std::move(swa_sub_causal);

        ck.use_lru = (ck.all_single_contig &&
                      (ck.cur_tps == chunk_cap || ck.cur_tps == total_steps ||
                       (ck.cur_tps >= 64u && (ck.cur_tps & 63u) == 0u))) ||
                     (!all_unified_kv && ck.cur_tps == 1u && ck.cur_streams <= 4u);
        if (!ck.use_lru) ++non_lru_chunks;
        chunks.push_back(std::move(ck));
        }
    }

    auto prepare_chunk_inputs = [&](const ChunkDesc& ck, IonBuffer& neu_ion, IonBuffer& rope_ion) {
        upload_hidden_rows(ck.plan->neuron_layout, ck.tok_list, UINT64_MAX, &neu_ion);
        upload_ple_tok_rows(ck.plan->neuron_layout, ck.tok_list, prefix_ple_layers, &neu_ion);

        std::vector<int32_t> chunk_pos(mrope_used ? (4u * ck.cur_M) : ck.cur_M);
        for (uint32_t idx = 0; idx < ck.cur_M; ++idx) {
            const uint32_t m = ck.tok_list[idx];
            if (!mrope_used) {
                chunk_pos[idx] = ctx.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * ck.cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
            }
        }
        fill_all_domains_rope_mask(*ck.plan, chunk_pos.data(), ck.tok_list, ck.cur_M, ck.dom_bkts, false,
                                   &ck.dom_r_shifts, ck.swa_sub_domain, ck.swa_sub_M,
                                   ck.swa_sub_domain >= 0 ? &ck.swa_sub_bkts : nullptr,
                                   ck.swa_sub_domain >= 0 ? &ck.swa_sub_r_shifts : nullptr,
                                   &rope_ion);
    };

    auto build_chunk_request = [&](const ChunkDesc& ck, const IonBuffer& neu_ion,
                                   const IonBuffer& rope_ion) -> MultiFullnetRequest {
        MultiFullnetRequest req;
        req.inputs.push_back({neu_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (!all_unified_kv && prefill_use_stride_read) {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint32_t tps_total = g.M / graph_fa_streams;
                    for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                        const uint32_t t0 = s * tps_total + ck.c0;
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = (graph_fa_streams > 1u) ? kDomUnifiedWriteTags[d][s] : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else if (!all_unified_kv) {
                const uint32_t tps_total = g.M / graph_fa_streams;
                for (uint32_t ls = 0; ls < ck.cur_streams; ++ls) {
                    const uint32_t s = ck.s0 + ls;
                    const uint32_t t0 = s * tps_total + ck.c0;
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s)
                                              : 0u;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][ls], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = (ck.cur_streams > 1u) ? kDomMsWriteTags[d][ls] : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else if (static_cast<int>(d) == ck.swa_sub_domain) {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                }
            } else {
                const uint64_t r_shift_b = static_cast<uint64_t>(ck.dom_r_shifts[d]) * dom.head_dim * 2ULL;
                req.inputs.push_back({dom.kv_buf->base_addr + r_shift_b, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint64_t w_shift = ck.all_single_contig
                                                 ? (static_cast<uint64_t>(dom.k_idxs[ck.tok_list[0]] % dom.max_seq) * dom.head_dim * 2ULL)
                                                 : 0ULL;
                    req.inputs.push_back({dom.kv_buf->base_addr + w_shift, make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                }
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({rope_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (aux_bf16_base != 0) {
            req.inputs.push_back({aux_bf16_base, make_tagged_addr(16u, 0), 0});
        }
        ck.plan->cmd.fill_request(req);
        return req;
    };

    auto collect_chunk_outputs = [&](const ChunkDesc& ck, IonBuffer& neu_ion) {
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(neu_ion.map()) : nullptr;
        auto download_row = [&](uint64_t base_off, uint32_t local_idx, size_t row_b, void* dst) {
            const uint64_t off = base_off + static_cast<uint64_t>(local_idx) * row_b;
            if (m_neu) {
                neu_ion.invalidate(off, row_b);
                std::memcpy(dst, m_neu + off, row_b);
            } else {
                neu_ion.download(dst, row_b, off);
            }
        };

        if (do_2seg_prune) {
            if (post_prune_M > 0) {
                const size_t ple_row_bytes = static_cast<size_t>(ple_total_dim) * sizeof(uint16_t);
                for (uint32_t p = 0; p < post_prune_M; ++p) {
                    const int32_t tgt = prune_ids_host[p];
                    for (uint32_t local = 0; local < ck.cur_M; ++local) {
                        if (static_cast<int32_t>(ck.tok_list[local]) == tgt) {
                            download_row(ck.plan->neuron_layout.hidden, local, h_row_bytes,
                                         pruned_hidden_bf16.data() + static_cast<size_t>(p) * g.hidden_size);
                            if (g.has_gated_ple && !slice_prefix_ple) {
                                download_row(ck.plan->neuron_layout.ple_inp, local, ple_row_bytes,
                                             pruned_ple_inp_bf16.data() + static_cast<size_t>(p) * ple_total_dim);
                            }
                            break;
                        }
                    }
                }
            }
        } else if ((g.has_output_norm || g.has_lm_head) && !ctx.pending_hidden_bf16.empty()) {
            if (want_all_outputs) {
                for (uint32_t local = 0; local < ck.cur_M; ++local) {
                    download_row(ck.plan->neuron_layout.hidden, local, h_row_bytes,
                                 ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.tok_list[local]) * g.hidden_size);
                }
            } else {
                const auto& sel_ids = !prune_keep_host.empty() ? prune_keep_host : ctx.host_outids_buf;
                for (uint32_t oi = 0; oi < g.n_outputs && oi < sel_ids.size(); ++oi) {
                    const int32_t tgt = sel_ids[oi];
                    for (uint32_t local = 0; local < ck.cur_M; ++local) {
                        if (static_cast<int32_t>(ck.tok_list[local]) == tgt) {
                            download_row(ck.plan->neuron_layout.hidden, local, h_row_bytes,
                                         ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size);
                            break;
                        }
                    }
                }
            }
        }
    };

    // Safe to pre-resolve all chunks into distinct plans whenever at most ONE chunk uses
    // the ephemeral (non-LRU) plan slot (e.g. a trailing partial chunk like 512+512+512+505).
    const bool use_ab_overlap =
        chunks.size() >= 2u && non_lru_chunks <= 1u && !ctx.use_stage_in_ion &&
        chunks.size() <= BackendContext::kMaxPrefillPlans &&
        !env_flag("CV84X6_NO_MD_AB_OVERLAP");

    if (use_ab_overlap) {
        size_t max_neu_bytes = 0;
        size_t max_rope_bytes = 0;
        for (auto& ck : chunks) {
            ck.plan = lookup_or_build_md_prefill(ck.plan_key, ck.mreq, ck.use_lru);
            max_neu_bytes = std::max(max_neu_bytes, static_cast<size_t>(ck.plan->neuron_layout.total_bytes));
            max_rope_bytes = std::max(max_rope_bytes, static_cast<size_t>(ck.plan->total_rope_bytes));
        }
        ctx.ensure_ion(ctx.neuron_ion, max_neu_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        ctx.ensure_ion(ctx.neuron_ion_b, max_neu_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        ctx.ensure_ion(ctx.rope_mask_ion, max_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        ctx.ensure_ion(ctx.rope_mask_ion_b, max_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);

        auto neu_slot = [&](size_t ci) -> IonBuffer& { return (ci & 1u) ? ctx.neuron_ion_b : ctx.neuron_ion; };
        auto rope_slot = [&](size_t ci) -> IonBuffer& { return (ci & 1u) ? ctx.rope_mask_ion_b : ctx.rope_mask_ion; };

        prepare_chunk_inputs(chunks[0], neu_slot(0), rope_slot(0));
        {
            MultiFullnetRequest req0 = build_chunk_request(chunks[0], neu_slot(0), rope_slot(0));
            rt->launch_async(req0);
            ctx.stats.multi_fullnet_launches++;
        }
        for (size_t ci = 1u; ci < chunks.size(); ++ci) {
            prepare_chunk_inputs(chunks[ci], neu_slot(ci), rope_slot(ci));
            rt->sync_all();
            collect_chunk_outputs(chunks[ci - 1u], neu_slot(ci - 1u));
            MultiFullnetRequest req_i = build_chunk_request(chunks[ci], neu_slot(ci), rope_slot(ci));
            rt->launch_async(req_i);
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_all();
        collect_chunk_outputs(chunks.back(), neu_slot(chunks.size() - 1u));
        return;
    }

    for (auto& ck : chunks) {
        ck.plan = lookup_or_build_md_prefill(ck.plan_key, ck.mreq, ck.use_lru);
        ctx.ensure_ion(ctx.neuron_ion, ck.plan->neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        ctx.ensure_ion(ctx.rope_mask_ion, ck.plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        prepare_chunk_inputs(ck, ctx.neuron_ion, ctx.rope_mask_ion);
        MultiFullnetRequest req = build_chunk_request(ck, ctx.neuron_ion, ctx.rope_mask_ion);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        collect_chunk_outputs(ck, ctx.neuron_ion);
    }
}

void MultiDomainRequest::prefill_suffix() {
    const uint32_t seg2_streams = all_unified_kv ? 1u : graph_fa_streams;
    const uint32_t seg2_stream_cap =
        (!all_unified_kv && !prefill_use_stride_read) ? 4u : seg2_streams;
    const uint32_t seg2_tps_total = post_prune_M / seg2_streams;
    const uint32_t env_cap = static_cast<uint32_t>(std::max(0, env_int("CV84X6_MD_PREFILL_CHUNK", 0)));
    const uint32_t base_cap = (env_cap > 0u) ? env_cap : 512u;
    const uint32_t seg2_cap = all_unified_kv ? base_cap : std::max<uint32_t>(1u, base_cap / seg2_streams);
    std::vector<uint16_t> seg2_out_bf16(static_cast<size_t>(post_prune_M) * g.hidden_size, 0);

    for (uint32_t s0 = 0; s0 < seg2_streams; s0 += seg2_stream_cap) {
        const uint32_t cur_streams = std::min(seg2_stream_cap, seg2_streams - s0);
        for (uint32_t p0 = 0; p0 < seg2_tps_total; p0 += seg2_cap) {
            const uint32_t cur_tps = std::min(seg2_cap, seg2_tps_total - p0);
            const uint32_t cur_M = cur_streams * cur_tps;
            std::vector<uint32_t> p_list;
            p_list.reserve(cur_M);
            for (uint32_t ls = 0; ls < cur_streams; ++ls) {
                const uint32_t s = s0 + ls;
                for (uint32_t i = 0; i < cur_tps; ++i) p_list.push_back(s * seg2_tps_total + p0 + i);
            }

            const auto dom_bkts = compute_dom_buckets(p_list, /*use_pruned_masks=*/true, /*use_256_align=*/false);

            const bool suffix_recompute_ple = g.has_gated_ple && slice_prefix_ple;
            const bool include_embd_norm = g.has_embd_norm && input.use_fused_get_rows;

            uint64_t plan_key = g.structural_hash ^ 0x4D505232ULL;
            plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(seg1_end) << 44);
            plan_key ^= (static_cast<uint64_t>(all_unified_kv ? 0u : cur_streams) << 52);
            plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 56);
            plan_key ^= (static_cast<uint64_t>(suffix_recompute_ple ? 1u : 0u) << 57);
            plan_key ^= (static_cast<uint64_t>((suffix_recompute_ple && include_embd_norm) ? 1u : 0u) << 58);
            for (size_t d = 0; d < domains.size(); ++d) {
                plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            }

            MultiDomainPlanReq mreq;
            mreq.layer_begin = seg1_end;
            mreq.layer_end = g.layers.size();
            mreq.cur_M = cur_M;
            mreq.fa_n_streams = cur_streams;
        mreq.per_token_write = false;
        mreq.per_stream_read = (!all_unified_kv && !prefill_use_stride_read);
        mreq.use_stride_read = (!all_unified_kv && prefill_use_stride_read);
        mreq.include_embd_norm = suffix_recompute_ple && include_embd_norm;
        mreq.include_ple_prologue = suffix_recompute_ple;
        mreq.ple_prologue_from_norm = suffix_recompute_ple;
        mreq.include_head = false;
        mreq.dom_kv_buckets = dom_bkts;

        CachedLlmPlan* plan = lookup_or_build_md_prefill(plan_key, mreq, /*use_lru=*/(cur_M <= 8u));
        ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);

        // Upload pruned hidden + either precomputed ple_inp or initial h_0 (into norm) + ple_tok_embd
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const size_t ple_row_bytes = static_cast<size_t>(ple_total_dim) * sizeof(uint16_t);
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                const uint32_t p = p_list[idx];
                std::memcpy(m_neu + plan->neuron_layout.hidden + static_cast<size_t>(idx) * h_row_bytes,
                            pruned_hidden_bf16.data() + static_cast<size_t>(p) * g.hidden_size, h_row_bytes);
                if (g.has_gated_ple && !suffix_recompute_ple) {
                    std::memcpy(m_neu + plan->neuron_layout.ple_inp + static_cast<size_t>(idx) * ple_row_bytes,
                                pruned_ple_inp_bf16.data() + static_cast<size_t>(p) * ple_total_dim, ple_row_bytes);
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, static_cast<size_t>(cur_M) * h_row_bytes);
            if (g.has_gated_ple && !suffix_recompute_ple) {
                ctx.neuron_ion.flush(plan->neuron_layout.ple_inp, static_cast<size_t>(cur_M) * ple_row_bytes);
            }
        } else {
            std::vector<uint16_t> h_tmp(static_cast<size_t>(cur_M) * g.hidden_size);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(h_tmp.data() + static_cast<size_t>(idx) * g.hidden_size,
                            pruned_hidden_bf16.data() + static_cast<size_t>(p_list[idx]) * g.hidden_size, h_row_bytes);
            }
            ctx.neuron_ion.upload(h_tmp.data(), h_tmp.size() * sizeof(uint16_t), plan->neuron_layout.hidden);
            if (g.has_gated_ple && !suffix_recompute_ple) {
                std::vector<uint16_t> p_tmp(static_cast<size_t>(cur_M) * ple_total_dim);
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(p_tmp.data() + static_cast<size_t>(idx) * ple_total_dim,
                                pruned_ple_inp_bf16.data() + static_cast<size_t>(p_list[idx]) * ple_total_dim, ple_row_bytes);
                }
                ctx.neuron_ion.upload(p_tmp.data(), p_tmp.size() * sizeof(uint16_t), plan->neuron_layout.ple_inp);
            }
        }
        if (suffix_recompute_ple) {
            std::vector<uint32_t> orig_tok_list(cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                orig_tok_list[idx] = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max<int32_t>(0, prune_ids_host[p_list[idx]])), g.M - 1u);
            }
            upload_hidden_rows(plan->neuron_layout, orig_tok_list, plan->neuron_layout.norm);
            upload_ple_tok_rows(plan->neuron_layout, orig_tok_list, /*ple_layers=*/0u);
        }

        // Build pruned RoPE positions from original host_pos_buf via prune_ids_host
        std::vector<int32_t> seg2_pos(mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t orig_m = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, prune_ids_host[p_list[idx]])), g.M - 1u);
            if (!mrope_used) {
                seg2_pos[idx] = ctx.host_pos_buf[orig_m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) seg2_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + orig_m];
            }
        }
        fill_all_domains_rope_mask(*plan, seg2_pos.data(), p_list, cur_M, dom_bkts, /*use_pruned_masks=*/true);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (!all_unified_kv && !prefill_use_stride_read) {
                for (uint32_t ls = 0; ls < cur_streams; ++ls) {
                    const uint32_t s = s0 + ls;
                    const uint32_t orig_m = std::min<uint32_t>(
                        static_cast<uint32_t>(std::max<int32_t>(0, prune_ids_host[s * seg2_tps_total + p0])), g.M - 1u);
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[orig_m] / dom.max_seq) : s)
                                              : 0u;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][ls], 0), 0});
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (aux_bf16_base != 0) {
            req.inputs.push_back({aux_bf16_base, make_tagged_addr(16u, 0), 0});
        }
        plan->cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        if (m_neu) {
            ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, static_cast<size_t>(cur_M) * h_row_bytes);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(seg2_out_bf16.data() + static_cast<size_t>(p_list[idx]) * g.hidden_size,
                            m_neu + plan->neuron_layout.hidden + static_cast<size_t>(idx) * h_row_bytes,
                            h_row_bytes);
            }
        } else {
            std::vector<uint16_t> h_out(static_cast<size_t>(cur_M) * g.hidden_size);
            ctx.neuron_ion.download(h_out.data(), h_out.size() * sizeof(uint16_t), plan->neuron_layout.hidden);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(seg2_out_bf16.data() + static_cast<size_t>(p_list[idx]) * g.hidden_size,
                            h_out.data() + static_cast<size_t>(idx) * g.hidden_size, h_row_bytes);
            }
        }
        }
    }

    // Gather inp_prune_keep rows into ctx.pending_hidden_bf16 [g.n_outputs, H]
    if ((g.has_output_norm || g.has_lm_head) && g.n_outputs > 0) {
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(g.n_outputs) * g.hidden_size, 0);
        for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
            const uint32_t src_p = !prune_keep_host.empty()
                                       ? std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(0, prune_keep_host[oi])), post_prune_M - 1u)
                                       : std::min<uint32_t>(oi, post_prune_M - 1u);
            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                        seg2_out_bf16.data() + static_cast<size_t>(src_p) * g.hidden_size, h_row_bytes);
        }
    }
}

} // namespace cv84x6::backend
