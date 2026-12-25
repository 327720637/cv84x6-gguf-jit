#include "request.hpp"
#include "backend/tensor.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"
#include "qsa_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

// Helper: update host QSA idx_cache mirror for a QSA layer from k_raw [M, idx_dim] BF16
void update_qsa_idx_cache_layer(BackendContext& ctx, const MatchedLlmLayer& l, uint32_t M, uint32_t max_seq,
                                uint32_t n_kv_streams, const uint16_t* k_raw_bf16, const int64_t* idx_k_idxs,
                                const int32_t* new_pool_idxs, const int64_t* new_pool_rep,
                                const int32_t* new_pool_pos, uint32_t n_new, const RopeFreqTable& rope_table) {
    const uint32_t D = l.qsa.idx_head_dim;
    const uint32_t kpool = l.qsa.kpool;
    const size_t total_cells = static_cast<size_t>(max_seq) * n_kv_streams;
    auto& st = ctx.qsa_idx_mirrors[l.qsa.idx_cache];
    if (st.raw_k_bf16.size() != total_cells * D) {
        st.raw_k_bf16.assign(total_cells * D, 0);
        st.pooled_k_bf16.assign(total_cells * D, 0);
        st.last_pool_cells.clear();
        st.k_norm_f32 = fetch_tensor_as_f32_flat(l.qsa.index_k_norm);
    }

    // 1. Write new raw keys
    for (uint32_t m = 0; m < M; ++m) {
        int64_t cell = idx_k_idxs[m];
        if (cell >= 0 && static_cast<size_t>(cell) < total_cells) {
            std::memcpy(st.raw_k_bf16.data() + static_cast<size_t>(cell) * D,
                        k_raw_bf16 + static_cast<size_t>(m) * D,
                        static_cast<size_t>(D) * sizeof(uint16_t));
        }
    }

    // 2. Pool newly completed/regrouped blocks: mean -> RMSNorm -> IMRoPE -> store in pooled_k_bf16[rep]
    if (n_new > 0 && new_pool_idxs && new_pool_rep && new_pool_pos) {
        const uint32_t half_R = rope_table.out_pairs;
        const uint32_t R = half_R * 2u;
        const bool interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
        std::vector<float> pcos(static_cast<size_t>(n_new) * half_R);
        std::vector<float> psin(static_cast<size_t>(n_new) * half_R);
        compute_ggml_rope_cos_sin_fast(rope_table, new_pool_pos, n_new, pcos.data(), psin.data());

        const float inv_kp = 1.0f / static_cast<float>(kpool);
        auto pool_range = [&](size_t pb, size_t pe) {
            std::vector<float> buf(D, 0.0f);
            std::vector<float> rot(D, 0.0f);
            for (size_t p = pb; p < pe; ++p) {
                int64_t rep = new_pool_rep[p];
                if (rep < 0 || static_cast<size_t>(rep) >= total_cells) continue;
                std::fill(buf.begin(), buf.end(), 0.0f);
                for (uint32_t k = 0; k < kpool; ++k) {
                    int32_t c = new_pool_idxs[p * kpool + k];
                    if (c < 0 || static_cast<size_t>(c) >= total_cells) continue;
                    const uint16_t* row = st.raw_k_bf16.data() + static_cast<size_t>(c) * D;
                    for (uint32_t d = 0; d < D; ++d) buf[d] += bf16_to_f32(row[d]);
                }
                double ss = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    buf[d] *= inv_kp;
                    ss += static_cast<double>(buf[d]) * buf[d];
                }
                float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / D) + l.qsa.qk_norm_eps);
                for (uint32_t d = 0; d < D; ++d) {
                    buf[d] = buf[d] * inv_rms * st.k_norm_f32[d];
                }
                rot = buf;
                const float* cs = pcos.data() + p * half_R;
                const float* sn = psin.data() + p * half_R;
                if (interleaved) {
                    for (uint32_t j = 0; j < half_R; ++j) {
                        float x0 = buf[2 * j], x1 = buf[2 * j + 1];
                        rot[2 * j]     = x0 * cs[j] - x1 * sn[j];
                        rot[2 * j + 1] = x0 * sn[j] + x1 * cs[j];
                    }
                } else {
                    for (uint32_t j = 0; j < half_R; ++j) {
                        float x0 = buf[j], x1 = buf[j + half_R];
                        rot[j]          = x0 * cs[j] - x1 * sn[j];
                        rot[j + half_R] = x1 * cs[j] + x0 * sn[j];
                    }
                }
                (void)R;
                uint16_t* dst = st.pooled_k_bf16.data() + static_cast<size_t>(rep) * D;
                for (uint32_t d = 0; d < D; ++d) dst[d] = f32_to_bf16(rot[d]);
            }
        };
        if (n_new < 16u) {
            pool_range(0u, n_new);
        } else {
            g_thread_pool().parallel_for(n_new, 16u, pool_range, detail::WorkerPool::host_workers());
        }
    }
}

void HcRequest::prepare_scores() {
    // The pool mask is identical for every layer in an ubatch. Bind it separately
    // from the per-layer attention mask, which is rewritten after each selection.
    // The dummy pool address changes on nearly every token. Refresh its
    // mapping before launch if none of the addressed keys is being rewritten.
    // A new completed pool must wait for the projection of this token.
    join_scores = scratch.gather && use_qsa_sparse && !env_flag("CV84X6_NO_QSA_JOIN");
    settled = join_scores && detail::qsa_pool_settled(graph.host_pool_cells, graph.host_new_pool_rep);
    // Coarse buckets avoid rebuilding the full decode program every 64 pools.
    // Only one row is scored on this path. Invisible padding is initialized
    // to zero and has its own negative mask.
    score_width = join_scores ? align_up(scratch.n_pool_aligned, 2048u) :
                                 scratch.fast_decode ? scratch.n_pool_aligned : graph.n_pool;
    const size_t score_bytes = static_cast<size_t>(M) * score_width * sizeof(float);
    if (use_qsa_sparse) {
        std::vector<float> mask(static_cast<size_t>(M) * score_width, -1e9f);
        for (size_t j = 0; j < graph.host_pool_mask_f16.size(); ++j) {
            float v = f16_to_f32(graph.host_pool_mask_f16[j]);
            if (std::isfinite(v)) mask[j] = std::max(v, -1e9f);
        }
        ctx.ensure_ion(ctx.qsa_scores_ion, score_bytes);
        ctx.ensure_ion(ctx.qsa_mask_ion, score_bytes);
        if (ctx.opt_mmap_ion && ctx.qsa_mask_ion.is_mapped()) {
            std::memcpy(ctx.qsa_mask_ion.map(), mask.data(), score_bytes);
            ctx.qsa_mask_ion.flush(0, score_bytes);
        } else {
            ctx.qsa_mask_ion.upload(mask.data(), score_bytes, 0);
        }
    }
    direct_archive = !env_flag("CV84X6_NO_QSA_DIRECT");
}

void HcRequest::emit_score(MultiCoreCmdBuffer& cmd) {
    QsaIndexerScoreConfig sc;
    sc.M = M;
    sc.n_pool = score_width;
    sc.group_heads = !env_flag("CV84X6_NO_IDX_GROUP");
    sc.idx_n_heads = graph.idx_n_heads;
    sc.idx_head_dim = graph.idx_head_dim;
    sc.tag_q_idx = kTagActNeuron;
    sc.offset_q_idx = scratch.q4_base + scratch.hc.qsa_qidx;
    sc.tag_k_pool = pool_tag;
    sc.offset_k_pool = 0;
    sc.tag_mask = pool_mask_tag;
    sc.offset_pool_mask = 0;
    sc.tag_scores = scores_tag;
    sc.offset_scores = 0;
    sc.emit_end_barrier = true;
    sc.barrier_msg_id = 0x18;
    emit_qsa_indexer_score_4core(cmd, sc);
}

void HcRequest::bind_score(std::vector<TensorBinding>& in, const IonBuffer& keys) {
    in.push_back({keys.device_addr(), make_tagged_addr(pool_tag, 0), 0});
    in.push_back({ctx.qsa_mask_ion.device_addr(), make_tagged_addr(pool_mask_tag, 0), 0});
    in.push_back({ctx.qsa_scores_ion.device_addr(), make_tagged_addr(scores_tag, 0), 0});
}

const float* HcRequest::score_pool(const IonBuffer& keys, bool joined) {
    if (!joined) {
        const BackendContext::ScoreKey key{
            M, score_width, graph.idx_n_heads, graph.idx_head_dim, scratch.q4_base + scratch.hc.qsa_qidx};
        std::vector<TensorBinding> in = {
            {ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
        bind_score(in, keys);
        run_sparse_plan(ctx.qsa_score_cmd_cache, key, in, [&](MultiCoreCmdBuffer& cmd) { emit_score(cmd); });
    }
    // Scores are consumed before the next submission touches this buffer.
    const size_t count = static_cast<size_t>(M) * graph.n_pool;
    const size_t bytes = count * sizeof(float);
    if (ctx.opt_mmap_ion && ctx.qsa_scores_ion.is_mapped()) {
        ctx.qsa_scores_ion.invalidate(0, bytes);
        return static_cast<const float*>(ctx.qsa_scores_ion.map());
    }
    score_copy.resize(count);
    ctx.qsa_scores_ion.download(score_copy.data(), bytes, 0);
    return score_copy.data();
}

void HcRequest::upload_indices(size_t offset) {
    auto& buf = ctx.qsa_sparse_kv_ion;
    const size_t bytes = indices.size() * sizeof(uint32_t);
    ctx.ensure_ion(buf, offset + bytes);
    if (ctx.opt_mmap_ion && buf.is_mapped()) {
        std::memcpy(static_cast<uint8_t*>(buf.map()) + offset, indices.data(), bytes);
        buf.flush(offset, bytes);
    } else {
        buf.upload(indices.data(), bytes, offset);
    }
}

void HcRequest::stage_indices(const QsaGroupSelection& gs, uint32_t rows, size_t offset) {
    if (gs.cells.size() > rows) throw std::logic_error("QSA selection exceeds gather capacity");
    indices.resize(rows);
    if (direct_archive) {
        // Selection is bounded by max_seq, so the cells are already
        // relative to this stream. Pad with the hardware fill sentinel.
        offset = 0;
        detail::stripe_kv_rows(gs.cells.data(), uint32_t(gs.cells.size()), rows, graph.max_seq, indices.data());
    } else {
        std::fill(indices.begin(), indices.end(), graph.max_seq);
        std::copy(gs.cells.begin(), gs.cells.end(), indices.begin());
    }
    upload_indices(offset);
}

bool is_qsa_dense_causal_suffix(const HcInputs& graph, const int64_t* kidxs,
                                uint32_t qsa_n_kv, uint32_t M, uint32_t kv_b,
                                uint32_t cell0) {
    if (env_flag("CV84X6_NO_HC_CAUSAL_MASK")) return false;
    if (M < 16u || kv_b < M || cell0 + M != kv_b || qsa_n_kv < kv_b) return false;
    if (!GqaAttentionConfig::can_tile_mask(M, kv_b)) return false;
    if (graph.n_qsa_layers == 0u) {
        for (uint32_t m = 0; m < M; ++m) {
            if (static_cast<uint32_t>(kidxs[m] % graph.max_seq) != cell0 + m) return false;
        }
        return true;
    }
    const uint32_t kpool = graph.qsa_kpool;
    const uint32_t max_vis_p = (kpool > 0u) ? (kv_b / kpool) : 0u;
    if (kpool == 0u || kpool > 32u || max_vis_p > graph.n_pool) {
        return false;
    }
    for (uint32_t p = 0; p < max_vis_p; ++p) {
        const int32_t* prow = graph.host_pool_idxs.data() + static_cast<size_t>(p) * kpool;
        const int32_t base = static_cast<int32_t>(p * kpool);
        for (uint32_t j = 0; j < kpool; ++j) {
            if (prow[j] != base + static_cast<int32_t>(j)) return false;
        }
    }
    auto f16_visible = [](uint16_t h) noexcept -> bool {
        if (h == 0x0000u) return true;
        if (h == 0xFC00u) return false;
        return f16_to_f32(h) > -1e4f;
    };
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t end_c = cell0 + m + 1u;
        const uint32_t full_p = end_c / kpool;
        const uint32_t rem = end_c % kpool;
        if (full_p > graph.n_pool) return false;
        const uint16_t* pmrow =
            graph.host_pool_mask_f16.data() + static_cast<size_t>(m) * graph.n_pool;
        for (uint32_t p = 0; p < full_p; ++p) {
            if (!f16_visible(pmrow[p])) return false;
        }
        for (uint32_t p = full_p; p < graph.n_pool; ++p) {
            if (f16_visible(pmrow[p])) return false;
        }
        const uint32_t base_c = full_p * kpool;
        uint32_t seen_mask = 0u;
        const int32_t* trow =
            graph.host_tail_idxs.data() + static_cast<size_t>(m) * (kpool - 1u);
        for (uint32_t j = 0; j < kpool - 1u; ++j) {
            const int32_t c = trow[j];
            if (c < 0 || static_cast<uint32_t>(c) >= kv_b) continue;
            const uint32_t uc = static_cast<uint32_t>(c);
            if (uc >= end_c) return false;
            if (uc >= base_c) seen_mask |= (1u << (uc - base_c));
        }
        const uint32_t expected_mask = (rem == 0u) ? 0u : ((1u << rem) - 1u);
        if (seen_mask != expected_mask) return false;
    }
    return true;
}

} // namespace cv84x6::backend
