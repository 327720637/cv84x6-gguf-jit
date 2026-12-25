#include "request.hpp"
#include "qsa_pool.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

void HcRequest::sparse_attention(const HcPrefill& opts, size_t i) {
    const auto& l = g.layers[i];
    const auto& st = ctx.qsa_idx_mirrors[l.qsa.idx_cache];
    // Pack k_pool [n_pool, idx_head_dim] BF16 directly into mapped qsa_kpool_ion in parallel
    const size_t kp_bytes = static_cast<size_t>(graph.n_pool) * graph.idx_head_dim * sizeof(uint16_t);
    ctx.ensure_ion(ctx.qsa_kpool_ion, kp_bytes);
    {
        const size_t total_cells = static_cast<size_t>(graph.max_seq) * graph.n_kv_streams;
        const size_t row_bytes = static_cast<size_t>(graph.idx_head_dim) * sizeof(uint16_t);
        const bool mapped_kp = ctx.opt_mmap_ion && ctx.qsa_kpool_ion.is_mapped();
        std::vector<uint16_t> kp_h(mapped_kp ? 0u : static_cast<size_t>(graph.n_pool) * graph.idx_head_dim, 0);
        uint16_t* dst_kp = mapped_kp ? static_cast<uint16_t*>(ctx.qsa_kpool_ion.map()) : kp_h.data();
        auto copy_kp = [&](size_t pb, size_t pe) {
            for (size_t p = pb; p < pe; ++p) {
                const int32_t c = graph.host_pool_cells[p];
                uint16_t* out = dst_kp + p * graph.idx_head_dim;
                if (c >= 0 && static_cast<size_t>(c) < total_cells) {
                    std::memcpy(out, st.pooled_k_bf16.data() + static_cast<size_t>(c) * graph.idx_head_dim, row_bytes);
                } else {
                    std::memset(out, 0, row_bytes);
                }
            }
        };
        if (graph.n_pool < 128u) copy_kp(0u, graph.n_pool);
        else g_thread_pool().parallel_for(graph.n_pool, 64u, copy_kp, detail::WorkerPool::host_workers());
        if (mapped_kp) ctx.qsa_kpool_ion.flush(0, kp_bytes);
        else ctx.qsa_kpool_ion.upload(kp_h.data(), kp_bytes, 0);
    }
    auto scores_h = score_pool(ctx.qsa_kpool_ion);
    const uint32_t n_group = (M <= 8u) ? 1u : 8u;
    // A single dense FA pass tiles M in 64-row Q blocks (M/64 KV passes, 1 launch)
    // whereas grouped sparse gather splits M into M/n_group (64 at M=512) separate
    // groups that each re-read >= qsa_top_k KV rows and launch separately.
    // Prefer dense single-launch FA whenever its total KV traffic and launch count
    // beat grouped gather (up to 16K KV for M>=64 prefill, 4K for small batches).
    const bool dense = opts.dense_qsa_prefill;
    std::vector<QsaGroupSelection> groups;
    if (!dense) {
        groups = detail::select_qsa_groups(g_thread_pool(),
            scores_h, graph.host_pool_idxs.data(), graph.host_tail_idxs.data(),
            M, graph.n_pool, graph.qsa_kpool, graph.qsa_top_k, qsa_n_kv, n_group);
    }
    // Execute FlashAttention over the exact top-K selected cells.
    const bool any_do_gather = !dense && kv_bucket_full > 4096u &&
        std::any_of(groups.begin(), groups.end(), [&](const auto& gs) {
            return gs.n_sel_aligned < (kv_bucket_full * 3u) / 4u;
        });
    if (!any_do_gather) {
        const size_t count = static_cast<size_t>(M) * kv_bucket_full;
        const size_t bytes = count * sizeof(float);
        auto& buf = ctx.rope_mask_ion;
        if (scratch.rope.mask_off + bytes > scratch.routing_w_off) throw std::logic_error("QSA dense mask overflow");
        const bool mapped = ctx.opt_mmap_ion && buf.is_mapped();
        std::vector<float> copy(mapped ? 0u : count);
        auto* dst = mapped ? reinterpret_cast<float*>(
            static_cast<uint8_t*>(buf.map()) + scratch.rope.mask_off) : copy.data();
        if (dense) {
            detail::qsa_dense_mask(g_thread_pool(), scores_h, graph.host_pool_idxs.data(),
                graph.host_tail_idxs.data(), M, graph.n_pool, graph.qsa_kpool, graph.qsa_top_k, qsa_n_kv, kv_bucket_full, dst);
        } else {
            g_thread_pool().parallel_for(groups.size(), 4u, [&](size_t begin, size_t end) {
                for (size_t j = begin; j < end; ++j)
                    detail::expand_qsa_mask(groups[j], kv_bucket_full,
                        dst + size_t(groups[j].tok_begin) * kv_bucket_full);
            }, detail::WorkerPool::host_workers());
        }
        if (mapped) buf.flush(scratch.rope.mask_off, bytes);
        else buf.upload(dst, bytes, scratch.rope.mask_off);

        const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
        run_sparse_plan(ctx.sparse_stage_plans, make_stage_key(i, SparseStage::Attention, kv_bucket_full, sk),
                        make_base_inputs(true, false, false, true, false), [&](MultiCoreCmdBuffer& cmd) {
            uint16_t smsg = 0x18;
            GqaAttentionConfig ac;
            ac.M = M;
            ac.kv_bucket = kv_bucket_full;
            ac.max_seq = graph.max_seq;
            ac.n_heads = l.n_heads;
            ac.n_kv_heads = l.n_kv_heads;
            ac.head_dim = l.head_dim;
            ac.rotary_dim = graph.rotary_dim;
            ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            ac.attn_scale = l.attn_scale;
            ac.has_qk_norm = (l.q_norm_w != nullptr);
            ac.attn_output_gate = l.attn_output_gate;
            ac.rms_eps = l.qk_norm_eps;
            ac.skip_kv_write = true;
            ac.tag_q = kTagActNeuron; ac.offset_q = scratch.neuron.q;
            ac.tag_k = kTagActNeuron; ac.offset_k = scratch.neuron.k;
            ac.tag_v = kTagActNeuron; ac.offset_v = scratch.neuron.v;
            ac.tag_out = kTagActNeuron; ac.offset_out = scratch.neuron.attn_out;
            ac.tag_qk_norm_w = kTagLayerWeights;
            if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
            ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = graph.kv_buf->offset_of(l.k_cache);
            ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = graph.kv_buf->offset_of(l.v_cache);
            ac.tag_rope_mask = kTagRopeMask;
            ac.offset_rope_cos = scratch.rope.cos_off;
            ac.offset_rope_sin = scratch.rope.sin_off;
            ac.offset_attn_mask = scratch.rope.mask_off;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = smsg++;
            emit_gqa_attention_4core(cmd, ac);
            emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                 wbuf0, aux, /*emit_wo=*/true, smsg, nullptr, false,
                                                 sk, opts.prefill_iota_off);
        });
    } else {
        const uint32_t q_proj_dim = l.n_heads * l.head_dim * (l.attn_output_gate ? 2u : 1u);
        const uint32_t q_out_dim = l.n_heads * l.head_dim;
        // Each batch consumes identical widths without changing a
        // single reduction or adding padding. Tag-shift Q, O and
        // positions independently. Masks and row IDs stream once.
        const bool combine = direct_archive && !env_flag("CV84X6_NO_QSA_BATCH");
        const auto batches = detail::batch_qsa_groups(groups, kv_bucket_full, combine);
        auto q_tag = [](uint32_t j) { return uint8_t(14u + j); };
        auto out_tag = [](uint32_t j) { return uint8_t(18u + j); };
        auto rope_tag = [](uint32_t j) { return uint8_t(22u + j); };
        // After KV writeback, groups are read-only on K/V and
        // write disjoint attention rows. Keep mask and ID slices
        // live until the last reader has finished, even on LRU
        // eviction. Legacy staging uses one shared gather buffer.
        const bool queue = combine && batches.size() > 1 && !env_flag("CV84X6_NO_QSA_QUEUE");
        const bool mapped = ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped();
        Pending pending;
        size_t mask_pos = 0, id_pos = 0, mask_count = 0, id_count = 0;
        if (queue) {
            for (const auto& b : batches) {
                const size_t rows = size_t(b.count) * b.width;
                mask_count += rows * groups[b.first].tok_count;
                if (b.indexed) id_count += rows;
            }
            if (scratch.rope.mask_off + mask_count * sizeof(float) > scratch.routing_w_off)
                throw std::logic_error("QSA queued masks exceed scratch");
            if (id_count) ctx.ensure_ion(ctx.qsa_sparse_kv_ion, id_count * sizeof(uint32_t));
            indices.resize(id_count);
            pending.reserve(batches.size());
        }
        std::vector<float> masks;
        if (queue && !mapped) masks.resize(mask_count);
        for (const auto& batch : batches) {
            const auto& gs = groups[batch.first];
            const bool do_gather = batch.indexed;
            const uint32_t eff_kv_b = batch.width;
            const size_t stride = size_t(gs.tok_count) * eff_kv_b;
            const size_t gmask_bytes = stride * sizeof(float);
            const size_t total = gmask_bytes * batch.count;
            if (scratch.rope.mask_off + total > scratch.routing_w_off) throw std::logic_error("QSA mask exceeds scratch");
            const uint64_t kv = graph.kv_buf->base_addr + kv_stream_off0;
            const uint64_t q = ctx.neuron_ion.device_addr() + scratch.neuron.q;
            const uint64_t out = ctx.neuron_ion.device_addr() + scratch.neuron.attn_out;
            const uint64_t rope = ctx.rope_mask_ion.device_addr();
            std::vector<TensorBinding> in = {
                {rope + scratch.rope.mask_off + mask_pos * sizeof(float), make_tagged_addr(kTagRopeMask, 0), 0},
                {kv + graph.kv_buf->offset_of(l.k_cache), make_tagged_addr(kTagKvKRead, 0), 0},
                {kv + graph.kv_buf->offset_of(l.v_cache), make_tagged_addr(kTagKvVRead, 0), 0},
            };
            uint32_t q_norm_sub = 0;
            if (l.q_norm_w) {
                const uint64_t qn_off = wbuf0->offset_of(l.q_norm_w);
                q_norm_sub = static_cast<uint32_t>(qn_off & 255ULL);
                in.push_back({wbuf0->base_addr + (qn_off & ~255ULL),
                              make_tagged_addr(kTagLayerWeights, 0), 0});
            }
            if (!mapped && !queue) masks.resize(stride * batch.count);
            auto* dst = mapped ? reinterpret_cast<float*>(
                static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + scratch.rope.mask_off) : masks.data();
            dst += mask_pos;
            if (!queue && do_gather && direct_archive) indices.resize(size_t(eff_kv_b) * batch.count);
            uint32_t rope_sub[4] = {0, 0, 0, 0};
            uint64_t rope_sub_bits = 0;
            for (uint32_t j = 0; j < batch.count; ++j) {
                const auto& part = groups[batch.first + j];
                const uint64_t pos = part.tok_begin;
                // TPU coprocessor sg_api_multi_fullnet tag bases require 256-byte alignment;
                // fold any sub-256B remainder (e.g. rotary_dim=64, odd pos -> +128B) into cos/sin offsets.
                const uint64_t rope_byte_off = pos * scratch.half_R * sizeof(float);
                rope_sub[j] = static_cast<uint32_t>(rope_byte_off & 255ULL);
                rope_sub_bits |= (static_cast<uint64_t>(rope_sub[j]) << (8u * j));
                in.push_back({q + pos * q_proj_dim * 2u, make_tagged_addr(q_tag(j), 0), 0});
                in.push_back({out + pos * q_out_dim * 2u, make_tagged_addr(out_tag(j), 0), 0});
                in.push_back({rope + (rope_byte_off & ~255ULL), make_tagged_addr(rope_tag(j), 0), 0});
                auto* mask = dst + j * stride;
                if (do_gather) {
                    std::memcpy(mask, part.local_mask.data(), gmask_bytes);
                    if (direct_archive) {
                        detail::stripe_kv_rows(part.cells.data(), uint32_t(part.cells.size()),
                                               eff_kv_b, graph.max_seq, indices.data() + id_pos + j * eff_kv_b);
                    }
                } else {
                    detail::expand_qsa_mask(part, eff_kv_b, mask);
                }
            }
            if (queue) mask_pos += stride * batch.count;
            else if (mapped) ctx.rope_mask_ion.flush(scratch.rope.mask_off, total);
            else ctx.rope_mask_ion.upload(masks.data(), total, scratch.rope.mask_off);
            const size_t sp_one = do_gather ? align_up_sz(
                static_cast<size_t>(l.n_kv_heads) * eff_kv_b * l.head_dim * 2u, 4096u) : 0u;
            if (do_gather) {
                if (!direct_archive) stage_indices(gs, eff_kv_b, 2u * sp_one);
                else if (!queue) upload_indices(0);
                in.push_back({ctx.qsa_sparse_kv_ion.device_addr() + id_pos * sizeof(uint32_t),
                              make_tagged_addr(12u, 0), 0});
                if (queue) id_pos += size_t(eff_kv_b) * batch.count;
            }
            // K has already been normalized and stored. The group reads only Q norm.
            uint32_t scale_bits, eps_bits;
            std::memcpy(&scale_bits, &l.attn_scale, sizeof(scale_bits));
            std::memcpy(&eps_bits, &l.qk_norm_eps, sizeof(eps_bits));
            const BackendContext::SparseKey key{
                M, gs.tok_count, eff_kv_b, graph.max_seq, do_gather, l.n_heads, l.n_kv_heads,
                l.head_dim, graph.rotary_dim, uint64_t(l.rope.mode),
                (uint64_t(scale_bits) << 32) | eps_bits,
                uint64_t((l.q_norm_w ? 1u : 0u) | (l.attn_output_gate ? 2u : 0u) |
                         (direct_archive && do_gather ? 4u : 0u) | (batch.count << 3)) |
                (uint64_t(q_norm_sub) << 8) | (rope_sub_bits << 16)};
            run_sparse_plan(ctx.sparse_fa_plans, key, in, [&](MultiCoreCmdBuffer& cmd) {
                const bool staged = do_gather && !direct_archive;
                if (staged) {
                    QsaSparseGatherKvConfig gc;
                    gc.n_kv_heads = l.n_kv_heads;
                    gc.head_dim = l.head_dim;
                    gc.src_max_seq = graph.max_seq;
                    gc.dst_max_seq = gs.n_sel_aligned;
                    gc.tag_src_k = kTagKvKRead; gc.offset_src_k = 0;
                    gc.tag_src_v = kTagKvVRead; gc.offset_src_v = 0;
                    gc.tag_dst_k = 12u; gc.offset_dst_k = 0;
                    gc.tag_dst_v = 12u; gc.offset_dst_v = sp_one;
                    gc.emit_end_barrier = true;
                    gc.barrier_msg_id = 0x18;
                    emit_qsa_indexed_gather_kv(cmd, gc, 12u, 2u * sp_one);
                }

                for (uint32_t j = 0; j < batch.count; ++j) {
                    GqaAttentionConfig ac;
                    ac.M = gs.tok_count;
                    ac.kv_bucket = eff_kv_b;
                    ac.max_seq = staged ? gs.n_sel_aligned : graph.max_seq;
                    ac.n_heads = l.n_heads;
                    ac.n_kv_heads = l.n_kv_heads;
                    ac.head_dim = l.head_dim;
                    ac.rotary_dim = graph.rotary_dim;
                    ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = l.attn_scale;
                    ac.has_qk_norm = (l.q_norm_w != nullptr);
                    ac.attn_output_gate = l.attn_output_gate;
                    ac.rms_eps = l.qk_norm_eps;
                    ac.skip_kv_write = true;
                    ac.tag_q = q_tag(j);
                    ac.tag_out = out_tag(j);
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    ac.offset_q_norm_w = q_norm_sub;
                    ac.offset_k_norm_w = q_norm_sub;
                    ac.tag_kv_k_read = staged ? 12u : kTagKvKRead;
                    ac.tag_kv_v_read = staged ? 12u : kTagKvVRead;
                    ac.offset_kv_k_read = 0;
                    ac.offset_kv_v_read = staged ? sp_one : 0;
                    ac.tag_kv_rows = do_gather && direct_archive ? 12u : 0;
                    ac.tag_rope_mask = rope_tag(j);
                    ac.tag_attn_mask = kTagRopeMask;
                    if (ac.tag_kv_rows) ac.offset_kv_rows = size_t(j) * eff_kv_b * sizeof(uint32_t);
                    ac.offset_rope_cos = scratch.rope.cos_off + rope_sub[j];
                    ac.offset_rope_sin = scratch.rope.sin_off + rope_sub[j];
                    ac.offset_attn_mask = j * gmask_bytes;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = 0x19 + j;
                    emit_gqa_attention_4core(cmd, ac);
                }
            }, queue ? &pending : nullptr);
        }
        if (queue) {
            if (mapped) ctx.rope_mask_ion.flush(scratch.rope.mask_off, mask_count * sizeof(float));
            else ctx.rope_mask_ion.upload(masks.data(), mask_count * sizeof(float), scratch.rope.mask_off);
            if (id_count) upload_indices(0);
            size_t issued = 0;
            try {
                for (const auto& item : pending) {
                    rt->launch_async(item.second);
                    ctx.stats.multi_fullnet_launches++;
                    if (++issued == 8) {
                        issued = 0;
                        rt->sync();
                    }
                }
            } catch (...) {
                if (issued) rt->sync();
                throw;
            }
            if (issued) rt->sync();
        }

        // Finish FA layer: wo + HcCombine_attn + HcMix_ffn + Router
        const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
        run_sparse_plan(ctx.sparse_stage_plans, make_stage_key(i, SparseStage::Output, 0, sk),
                        make_base_inputs(false, false, false, true, false), [&](MultiCoreCmdBuffer& cmd) {
            uint16_t msg = 0x18;
            emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                 wbuf0, aux, /*emit_wo=*/true, msg, nullptr, false,
                                                 sk, opts.prefill_iota_off);
        });
    } // end else (any_do_gather)
}

} // namespace cv84x6::backend
