#include "next_token.hpp"
#include "conversion.hpp"
#include "workers.hpp"
#include "sampling.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

void NextTokenRows::greedy(uint32_t n_rows_avail, uint32_t vocab) {
    if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
    const size_t n_targets = g.sampled_rows.size();
    const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
    const uint16_t* logits_base = nullptr;
    const uint16_t* mapped = ctx.opt_mmap_ion
                                 ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                 : nullptr;
    if (mapped != nullptr) {
        ctx.logits_ion.invalidate(0, total_bf16_bytes);
        logits_base = mapped;
    } else {
        ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
        logits_base = ctx.host_bf16_out.data();
    }

    std::vector<uint32_t> best_idx(n_targets, 0);
    std::vector<float> best_logit(n_targets, 0.0f);
    auto run_range = [&](size_t t_begin, size_t t_end) {
        for (size_t t = t_begin; t < t_end; ++t) {
            const uint32_t r = std::min(g.sampled_rows[t].row_idx, n_rows_avail - 1u);
            const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
            uint32_t best = argmax_bf16_neon(row_ptr, vocab);
            best_idx[t] = best;
            best_logit[t] = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
        }
    };
    if (n_targets >= 2u) {
        g_thread_pool().parallel_for(n_targets, 1u, run_range);
    } else {
        run_range(0u, n_targets);
    }

    for (size_t t = 0; t < n_targets; ++t) {
        const auto& sr = g.sampled_rows[t];
        uint32_t best = best_idx[t];
        int32_t tok = static_cast<int32_t>(best);
        float max_logit = best_logit[t];
        if (sr.is_temp0_greedy) {
            if (sr.candidates != nullptr) {
                write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), /*keep_shadow=*/true);
            }
            if (sr.logits_tensor != nullptr) {
                write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), /*keep_shadow=*/true);
            }
        } else if (sr.candidates != nullptr) {
            size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
            std::vector<int32_t> cands(nc, 0);
            if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) &&
                best < nc) {
                tok = cands[best];
            }
        }
        if (sr.token_tensor != nullptr) {
            write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), /*keep_shadow=*/true);
        }
        ctx.stats.backend_argmax_hits++;
    }
}

void NextTokenRows::attach_pending_logits(const ggml_tensor* lt, PendingLogitsEntry&& e) {
    if (!lt || !lt->buffer) return;
    auto* lb = find_buffer(lt->buffer);
    if (!lb) return;
    const uint64_t loff = lb->offset_of(lt);
    e.backend_ctx = &ctx;
    e.gen = ctx.pending_logits_gen;
    std::lock_guard<std::mutex> lk(lb->mu);
    lb->host_shadows.erase(loff);
    lb->pending_logits[loff] = std::move(e);
}

void NextTokenRows::scatter_h_nextn_f32(const float* norm_f32, uint32_t n_rows) {
    if (n_rows == 0) return;
    const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(float);
    if (g.h_nextn_dev != nullptr && g.h_nextn_dev_idxs != nullptr) {
        ctx.host_h_idxs_buf.resize(n_rows);
        if (ggml_nelements(g.h_nextn_dev_idxs) != n_rows ||
            !read_tensor_to_host(g.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), n_rows * sizeof(int64_t))) {
            throw std::runtime_error("invalid target hidden row indices");
        }
        {
            auto* hbuf = g.h_nextn_dev->buffer ? find_buffer(g.h_nextn_dev->buffer) : nullptr;
            const uint64_t max_rows = static_cast<uint64_t>(g.h_nextn_dev->ne[1]);
            if (hbuf) {
                const uint64_t base_off = hbuf->offset_of(g.h_nextn_dev);
                const uint64_t stride_b = static_cast<uint64_t>(g.h_nextn_dev->nb[1]);
                uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                if (hmap) {
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = base_off + static_cast<uint64_t>(dst_r) * stride_b;
                        std::memcpy(hmap + doff, norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                        hbuf->ion.flush(doff, row_bytes);
                    }
                } else {
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = base_off + static_cast<uint64_t>(dst_r) * stride_b;
                        hbuf->write_raw(doff, norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                    }
                }
                std::lock_guard<std::mutex> lk(hbuf->mu);
                hbuf->host_shadows.erase(base_off);
            } else if (g.h_nextn_dev->data != nullptr) {
                auto* dst_base = static_cast<uint8_t*>(g.h_nextn_dev->data);
                const uint64_t stride_b = static_cast<uint64_t>(g.h_nextn_dev->nb[1]);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    const int64_t dst_r = ctx.host_h_idxs_buf[r];
                    if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                    std::memcpy(dst_base + static_cast<uint64_t>(dst_r) * stride_b,
                                norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                }
            } else {
                throw std::runtime_error("missing target hidden row destination");
            }
        }
    }
    if (g.h_nextn_tensor != nullptr && g.h_nextn_dev == nullptr &&
        static_cast<uint32_t>(g.h_nextn_tensor->ne[1]) == n_rows) {
        write_tensor_from_host(g.h_nextn_tensor, norm_f32, n_rows * row_bytes, /*keep_shadow=*/true);
    }
}

void NextTokenRows::materialize_h_nextn_from_ion_norm(const NeuronLayout& nl, uint32_t n_rows) {
    if (g.h_nextn_dev == nullptr && g.h_nextn_tensor == nullptr) return;
    const size_t n_elems = static_cast<size_t>(n_rows) * g.hidden_size;
    ctx.host_f32_hnextn.resize(n_elems);
    const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        ctx.neuron_ion.invalidate(nl.norm, n_elems * sizeof(uint16_t));
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + nl.norm),
                        ctx.host_f32_hnextn.data(), n_elems);
    } else {
        ctx.host_bf16_out.resize(n_elems);
        ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), nl.norm);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
    }
    scatter_h_nextn_f32(ctx.host_f32_hnextn.data(), n_rows);
}

void NextTokenRows::materialize_h_nextn_from_hidden_bf16(const uint16_t* hidden_bf16, uint32_t n_rows) {
    if (g.h_nextn_dev == nullptr && g.h_nextn_tensor == nullptr) return;
    if (!g.has_output_norm || !g.output_norm_w) return;
    const uint32_t H = g.hidden_size;
    std::vector<float> gamma(H);
    wbuf0->read_raw(wbuf0->offset_of(g.output_norm_w), gamma.data(), H * sizeof(float));
    ctx.host_f32_hnextn.resize(static_cast<size_t>(n_rows) * H);
    auto run_rows = [&](size_t rb, size_t re) {
        for (size_t r = rb; r < re; ++r) {
            const uint16_t* src_r = hidden_bf16 + r * H;
            float* dst_r = ctx.host_f32_hnextn.data() + r * H;
            bf16_to_f32_range(src_r, dst_r, H);
            double sum2 = 0.0;
            for (uint32_t k = 0; k < H; ++k) {
                const double v = static_cast<double>(dst_r[k]);
                sum2 += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sum2 / H) + g.output_norm_eps);
            for (uint32_t k = 0; k < H; ++k) {
                dst_r[k] = bf16_to_f32(f32_to_bf16(dst_r[k] * inv * gamma[k]));
            }
        }
    };
    if (n_rows >= 8u) {
        g_thread_pool().parallel_for(n_rows, 4u, run_rows);
    } else {
        run_rows(0u, n_rows);
    }
    scatter_h_nextn_f32(ctx.host_f32_hnextn.data(), n_rows);
}

void NextTokenRows::publish(const NeuronLayout& layout) {
    // Materialize h_nextn_dev eagerly ONLY when MTP dev buffer is active; otherwise attach zero-cost lazy hook!
    if (g.h_nextn_dev != nullptr) {
        materialize_h_nextn_from_ion_norm(layout, g.M);
    } else if (g.h_nextn_tensor != nullptr && g.h_nextn_tensor->buffer != nullptr) {
        PendingLogitsEntry hpe;
        hpe.kind = PendingLogitsKind::ReadyNormIon;
        hpe.n_outputs = g.M;
        hpe.hidden_size = g.hidden_size;
        hpe.vocab_size = g.hidden_size;
        hpe.norm_ion_off = layout.norm;
        hpe.structural_hash = g.structural_hash;
        attach_pending_logits(g.h_nextn_tensor, std::move(hpe));
    }
}

void NextTokenRows::prefill(bool need_h_nextn_all) {
    if (need_h_nextn_all) {
        materialize_h_nextn_from_hidden_bf16(ctx.pending_hidden_bf16.data(), g.M);
        if (g.inp_out_ids != nullptr && (g.has_output_norm || g.has_lm_head)) {
            std::vector<uint16_t> gathered(static_cast<size_t>(g.n_outputs) * g.hidden_size, 0);
            const size_t row_b = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t tok = ctx.host_outids_buf[oi];
                if (tok >= 0 && static_cast<uint32_t>(tok) < g.M) {
                    std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                                ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                                row_b);
                }
            }
            ctx.pending_hidden_bf16 = std::move(gathered);
        }
    }
    const bool norm_is_output =
        g.h_nextn_tensor != nullptr && (g.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    if (g.has_output_norm && (!g.has_lm_head || norm_is_output) && !need_h_nextn_all && g.n_outputs) {
        materialize_h_nextn_from_hidden_bf16(ctx.pending_hidden_bf16.data(), g.n_outputs);
    }
    if (!g.has_output_norm && !g.has_lm_head && g.final_hidden_tensor != nullptr) {
        write_stage_hidden_from_bf16(ctx.pending_hidden_bf16.data(), g.M);
    }
}

void NextTokenRows::write_stage_hidden_from_bf16(const uint16_t* hidden_bf16, uint32_t n_rows) {
    if (!g.final_hidden_tensor || !hidden_bf16 || n_rows == 0) return;
    const size_t n_elems = static_cast<size_t>(n_rows) * g.hidden_size;
    auto* fbuf = (g.final_hidden_tensor->buffer && !ggml_backend_buffer_is_host(g.final_hidden_tensor->buffer))
                     ? find_buffer(g.final_hidden_tensor->buffer)
                     : nullptr;
    if (fbuf) {
        const uint64_t off = fbuf->offset_of(g.final_hidden_tensor);
        uint8_t* fmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(fbuf->ion.map()) : nullptr;
        if (fmap) {
            bf16_to_f32_vec(hidden_bf16, reinterpret_cast<float*>(fmap + off), n_elems);
            fbuf->ion.flush(off, n_elems * sizeof(float));
            std::lock_guard<std::mutex> lk(fbuf->mu);
            fbuf->invalidate_writes(off, n_elems * sizeof(float));
            return;
        }
    }
    ctx.host_f32_out.resize(n_elems);
    bf16_to_f32_vec(hidden_bf16, ctx.host_f32_out.data(), n_elems);
    write_tensor_from_host(g.final_hidden_tensor, ctx.host_f32_out.data(),
                           n_elems * sizeof(float), /*keep_shadow=*/false);
}

void NextTokenRows::write_stage_hidden_from_ion(const NeuronLayout& nl, uint32_t n_rows) {
    if (!g.final_hidden_tensor || n_rows == 0) return;
    const size_t n_elems = static_cast<size_t>(n_rows) * g.hidden_size;
    const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        ctx.neuron_ion.invalidate(nl.hidden, n_elems * sizeof(uint16_t));
        write_stage_hidden_from_bf16(reinterpret_cast<const uint16_t*>(m_neu + nl.hidden), n_rows);
    } else {
        ctx.host_bf16_out.resize(n_elems);
        ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), nl.hidden);
        write_stage_hidden_from_bf16(ctx.host_bf16_out.data(), n_rows);
    }
}

} // namespace cv84x6::backend
