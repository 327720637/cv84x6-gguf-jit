#include "dense_request.hpp"
#include "workers.hpp"
#include "recurrent_move.hpp"

#include <cstring>

namespace cv84x6::backend {

void DenseRequest::write_chunk_hidden_contiguous(const CachedLlmPlan* plan, uint32_t c0, uint32_t cur_M) {
    const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.stage_in_ion, plan->neuron_layout.hidden, 0, chunk_bytes);
        rt->sync_all();
        return;
    }
    uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (mapped_neuron) {
        auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
        if (batch.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr + c0, cur_M,
                                      g.hidden_size, g.tok_embd_scale, dst_bf16);
        } else {
            std::memcpy(dst_bf16, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                        chunk_bytes);
        }
        ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
    } else {
        if (batch.input.use_fused_get_rows) {
            ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * g.hidden_size);
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr + c0, cur_M,
                                      g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        } else {
            ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                                  chunk_bytes, plan->neuron_layout.hidden);
        }
    }
}

void DenseRequest::write_chunk_hidden_gathered(const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list) {
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.stage_in_ion, plan->neuron_layout.hidden, 0, chunk_bytes);
        rt->sync_all();
        return;
    }
    std::vector<int32_t> gathered_ids;
    if (batch.input.use_fused_get_rows) {
        gathered_ids.resize(cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) gathered_ids[idx] = batch.input.tok_ids_ptr[tok_list[idx]];
    }
    uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (mapped_neuron) {
        auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
        if (batch.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, gathered_ids.data(), cur_M,
                                      g.hidden_size, g.tok_embd_scale, dst_bf16);
        } else {
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(dst_bf16 + static_cast<size_t>(idx) * g.hidden_size,
                            ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t));
            }
        }
        ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
    } else {
        std::vector<uint16_t> chunk_bf16_in(static_cast<size_t>(cur_M) * g.hidden_size);
        if (batch.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, gathered_ids.data(), cur_M,
                                      g.hidden_size, g.tok_embd_scale, chunk_bf16_in.data());
        } else {
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(chunk_bf16_in.data() + static_cast<size_t>(idx) * g.hidden_size,
                            ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t));
            }
        }
        ctx.neuron_ion.upload(chunk_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
    }
}

void DenseRequest::write_chunk_rope_and_mask(const CachedLlmPlan* plan, const int32_t* chunk_pos_ptr,
                                             const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                             uint32_t kv_bucket, const detail::PrefillRows* packed) {
    auto fill_into = [&](uint8_t* base_buf) {
        auto* cos_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            if (cur_M >= 64u) {
                const uint32_t out_pairs = ctx.llm_rope_table.out_pairs;
                g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                    const uint32_t sub_M = static_cast<uint32_t>(me - mb);
                    if (!batch.mrope_used) {
                        compute_ggml_rope_cos_sin_fast(
                            ctx.llm_rope_table, chunk_pos_ptr + mb, sub_M,
                            cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                    } else {
                        std::vector<int32_t> sub_pos(4u * sub_M);
                        for (uint32_t ax = 0; ax < 4u; ++ax) {
                            std::memcpy(sub_pos.data() + ax * sub_M,
                                        chunk_pos_ptr + ax * cur_M + mb,
                                        sub_M * sizeof(int32_t));
                        }
                        compute_ggml_rope_cos_sin_fast(
                            ctx.llm_rope_table, sub_pos.data(), sub_M,
                            cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                    }
                });
            } else {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            }
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, chunk_pos_ptr, batch.freq_factors_ptr,
                                      cur_M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (packed && packed->view.rows) {
            packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                         reinterpret_cast<uint32_t*>(base_buf + plan->rope_layout.kv_rows_off));
        } else if (plan->rope_layout.diagonal_mask) {
            detail::fill_diagonal_mask(mask_p);
        } else if (cur_M >= 64u && kv_bucket >= 256u) {
            g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                for (size_t i = mb; i < me; ++i)
                    batch.mask().fill(tok_list[i], kv_bucket, mask_p + i * kv_bucket);
            });
        } else {
            batch.fill_mask(tok_list, kv_bucket, mask_p);
        }
    };

    uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (mapped_rope) {
        fill_into(mapped_rope);
        ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
    } else {
        ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
        fill_into(ctx.host_rope_buf.data());
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
}

void DenseRequest::collect_chunk_hidden(const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list,
                                        bool contiguous, uint32_t c0, uint32_t cur_M) {
    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
        return;
    }
    if (!(g.has_output_norm || g.has_lm_head || g.final_hidden_tensor != nullptr)) return;
    const bool collect_all = want_all_outputs || g.final_hidden_tensor != nullptr;
    const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
    const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (contiguous && collect_all) {
        const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
        if (m_neu) {
            ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                        m_neu + plan->neuron_layout.hidden, nbytes);
        } else {
            ctx.neuron_ion.download(
                ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                nbytes, plan->neuron_layout.hidden);
        }
    } else if (contiguous) {
        for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
            int32_t tok = ctx.host_outids_buf[oi];
            if (tok >= static_cast<int32_t>(c0) && tok < static_cast<int32_t>(c0 + cur_M)) {
                uint32_t local_idx = static_cast<uint32_t>(tok) - c0;
                const size_t src_off = plan->neuron_layout.hidden + static_cast<size_t>(local_idx) * row_bytes;
                if (m_neu) {
                    ctx.neuron_ion.invalidate(src_off, row_bytes);
                    std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                m_neu + src_off, row_bytes);
                } else {
                    ctx.neuron_ion.download(
                        ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                        row_bytes, src_off);
                }
            }
        }
    } else {
        const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
        std::vector<uint16_t> chunk_bf16_out;
        const uint16_t* src_rows = nullptr;
        if (m_neu) {
            ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
            src_rows = reinterpret_cast<const uint16_t*>(m_neu + plan->neuron_layout.hidden);
        } else {
            chunk_bf16_out.resize(static_cast<size_t>(cur_M) * g.hidden_size);
            ctx.neuron_ion.download(chunk_bf16_out.data(), nbytes, plan->neuron_layout.hidden);
            src_rows = chunk_bf16_out.data();
        }
        if (collect_all) {
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                            src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
            }
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                int32_t target_tok = ctx.host_outids_buf[oi];
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    if (static_cast<int32_t>(tok_list[idx]) == target_tok) {
                        std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                    src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace cv84x6::backend
