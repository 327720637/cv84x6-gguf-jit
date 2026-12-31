#include "mtp_inputs.hpp"
#include "conversion.hpp"
#include "multi/sharding.hpp"

#include <cstring>

namespace cv84x6::backend {

namespace {

bool decode_repacked_embd_row_to_bf16(BufferContext* eb,
                                      const RepackedTensorInfo& rmeta,
                                      uint32_t row,
                                      uint32_t width,
                                      float scale,
                                      uint16_t* dst_bf16) {
    if (!eb || rmeta.moe_sliced.enabled() || rmeta.E != 1u ||
        rmeta.K != width || rmeta.group_size == 0u || (width % rmeta.group_size) != 0u) {
        return false;
    }
    if (row >= rmeta.N) {
        std::memset(dst_bf16, 0, static_cast<size_t>(width) * sizeof(uint16_t));
        return true;
    }
    const uint32_t row_p0 = (rmeta.weight_bits == 8u) ? width : (width / 2u);
    const uint32_t row_p1 = (rmeta.weight_bits == 5u)
                                ? (width / 8u)
                                : ((rmeta.weight_bits == 6u) ? (width / 4u) : 0u);
    const uint64_t p1_base = rmeta.w_offset + static_cast<uint64_t>(rmeta.N) * row_p0;
    const uint32_t q_cnt = width / rmeta.group_size;

    Dq2PackedWeight row_hp;
    row_hp.N = 1u;
    row_hp.K = width;
    row_hp.group_size = rmeta.group_size;
    row_hp.weight_bits = rmeta.weight_bits;
    row_hp.weight_signed = false;
    row_hp.sym_zp_bf16 = rmeta.sym_zp_bf16;
    row_hp.weights.resize(static_cast<size_t>(row_p0) + row_p1);
    const bool sym_2b = row_hp.has_sym_scale_2b();
    if (sym_2b) row_hp.scale_bf16.resize(q_cnt);
    else row_hp.scale_zp.resize(q_cnt);
    const uint64_t q_row_bytes =
        static_cast<uint64_t>(q_cnt) * (sym_2b ? sizeof(uint16_t) : sizeof(uint32_t));

    eb->read_raw(rmeta.w_offset + static_cast<uint64_t>(row) * row_p0, row_hp.weights.data(), row_p0);
    if (row_p1 > 0u) {
        eb->read_raw(p1_base + static_cast<uint64_t>(row) * row_p1,
                     row_hp.weights.data() + row_p0, row_p1);
    }
    if (sym_2b) {
        eb->read_raw(rmeta.q_offset + static_cast<uint64_t>(row) * q_row_bytes,
                     row_hp.scale_bf16.data(), static_cast<size_t>(q_row_bytes));
    } else {
        eb->read_raw(rmeta.q_offset + static_cast<uint64_t>(row) * q_row_bytes,
                     row_hp.scale_zp.data(), static_cast<size_t>(q_row_bytes));
    }

    auto dq = simulate_dq2_to_f32(row_hp);
    if (dq.size() < width) return false;
    if (scale != 1.0f) {
        for (uint32_t h = 0; h < width; ++h) dq[h] *= scale;
    }
    f32_to_bf16_vec(dq.data(), dst_bf16, width);
    return true;
}

bool decode_device_embd_row_to_bf16(BufferContext* eb,
                                    const ggml_tensor* emb_t,
                                    GgmlType embd_gt,
                                    uint32_t row,
                                    uint32_t width,
                                    float scale,
                                    uint16_t* dst_bf16,
                                    std::vector<uint8_t>& row_raw) {
    if (!eb || !emb_t) return false;
    const uint64_t e_boff = eb->offset_of(emb_t);
    RepackedTensorInfo rmeta{};
    bool has_repacked = false;
    {
        std::lock_guard<std::mutex> lk(eb->mu);
        auto rit = eb->repacked_map.find(e_boff);
        if (rit != eb->repacked_map.end()) {
            rmeta = rit->second;
            has_repacked = true;
        }
    }
    if (has_repacked) {
        return decode_repacked_embd_row_to_bf16(eb, rmeta, row, width, scale, dst_bf16);
    }
    const size_t row_nb = static_cast<size_t>(emb_t->nb[1]);
    row_raw.resize(row_nb);
    eb->read_raw(e_boff + static_cast<uint64_t>(row) * row_nb, row_raw.data(), row_nb);
    dequantize_raw_to_bf16(row_raw.data(), width, embd_gt, dst_bf16, scale);
    return true;
}

} // namespace

bool MtpInputs::prepare_output_ids(BackendContext& ctx, const MatchedMtpGraph& m) {
    ctx.host_outids_buf.clear();
    outids_identity = (m.n_outputs == m.M);
    if (m.inp_out_ids != nullptr && m.n_outputs != 0) {
        ctx.host_outids_buf.resize(m.n_outputs);
        if (!read_tensor_to_host(m.inp_out_ids, ctx.host_outids_buf.data(), m.n_outputs * sizeof(int32_t))) {
            return false;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < m.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }
    return true;
}

bool MtpInputs::prepare_rows(BackendContext& ctx, const MatchedMtpGraph& m, uint32_t width) {
    use_fused_e_get_rows =
        ctx.opt_fused_get_rows && m.has_fused_e_get_rows &&
        m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr &&
        (m.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_weight->buffer)) &&
        m.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(m.tok_embd_weight) &&
        map_ggml_embd_type(m.tok_embd_weight->type, embd_gt);
    if (use_fused_e_get_rows) {
        if ((m.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_ids->buffer)) &&
            m.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(m.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return false;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t elems = static_cast<size_t>(m.M) * width;
        ctx.host_bf16_in.resize(elems);
        if (m.has_fused_e_get_rows && m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr) {
            // Device-side tok_embd lookup: handle both raw and DQ2-repacked device weights,
            // including ColSplit-sharded tied token_embd.weight across multi-chip TP ranks.
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return false;
            }
            auto* eb = find_buffer(m.tok_embd_weight->buffer);
            if (!eb || !map_ggml_embd_type(m.tok_embd_weight->type, embd_gt)) return false;
            std::vector<uint8_t> row_raw;
            if (eb->multi) {
                eb->multi->finalize_layout();
                const auto* pl = eb->multi->find_placement(eb->offset_of(m.tok_embd_weight));
                if (!pl) return false;
                const size_t n_ranks = eb->multi->rank_bufs.size();
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t tid = ctx.host_tok_ids_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_in.data() + static_cast<size_t>(r) * width;
                    if (tid < 0 || static_cast<int64_t>(tid) >= m.tok_embd_weight->ne[1]) {
                        std::memset(dst_r, 0, width * sizeof(uint16_t));
                        continue;
                    }
                    const uint32_t utid = static_cast<uint32_t>(tid);
                    size_t owner_r = 0u;
                    uint32_t local_row = utid;
                    if (pl->kind == TensorShardKind::StageOwned) {
                        owner_r = pl->owner_rank;
                    } else if (pl->kind == TensorShardKind::ColSplit) {
                        const uint32_t full_n = static_cast<uint32_t>(pl->rec.ne[1]);
                        const uint32_t n_slices = static_cast<uint32_t>(n_ranks / std::max<uint32_t>(1u, pl->kv_group_rep));
                        bool found_rank = false;
                        for (uint32_t s = 0; s < n_slices; ++s) {
                            const uint32_t off = aligned_shard_offset(full_n, n_slices, s, pl->split_align);
                            const uint32_t len = aligned_shard_len(full_n, n_slices, s, pl->split_align);
                            if (utid >= off && utid < off + len) {
                                owner_r = static_cast<size_t>(s) * std::max<uint32_t>(1u, pl->kv_group_rep);
                                local_row = utid - off;
                                found_rank = true;
                                break;
                            }
                        }
                        if (!found_rank) return false;
                    } else if (pl->kind != TensorShardKind::Replicated) {
                        return false;
                    }
                    auto* rbuf = eb->multi->rank_buffer(owner_r);
                    if (!rbuf || owner_r >= pl->rank_views.size()) return false;
                    if (!decode_device_embd_row_to_bf16(rbuf, &pl->rank_views[owner_r], embd_gt,
                                                        local_row, width, m.tok_embd_scale,
                                                        dst_r, row_raw)) {
                        return false;
                    }
                }
            } else {
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t tid = ctx.host_tok_ids_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_in.data() + static_cast<size_t>(r) * width;
                    if (tid < 0 || static_cast<int64_t>(tid) >= m.tok_embd_weight->ne[1]) {
                        std::memset(dst_r, 0, width * sizeof(uint16_t));
                        continue;
                    }
                    if (!decode_device_embd_row_to_bf16(eb, m.tok_embd_weight, embd_gt,
                                                        static_cast<uint32_t>(tid), width,
                                                        m.tok_embd_scale, dst_r, row_raw)) {
                        return false;
                    }
                }
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.e_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return false;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
        }
    }

    // Prepare h_in [M, H] BF16 (device-resident h_nextn_src gather OR Host mtp_h_input!)
    {
        const size_t elems = static_cast<size_t>(m.M) * width;
        ctx.host_bf16_h_in.resize(elems);
        if (m.has_dev_h_get_rows && m.h_nextn_src != nullptr && m.h_rows_ids != nullptr) {
            ctx.host_h_rows_buf.resize(m.M);
            if (!read_tensor_to_host(m.h_rows_ids, ctx.host_h_rows_buf.data(), m.M * sizeof(int32_t))) {
                return false;
            }
            const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_src->ne[1]);
            const uint64_t row_stride_b = static_cast<uint64_t>(m.h_nextn_src->nb[1]);
            const size_t row_f32_bytes = static_cast<size_t>(width) * sizeof(float);
            auto* hbuf = (m.h_nextn_src->buffer && !ggml_backend_buffer_is_host(m.h_nextn_src->buffer))
                             ? find_buffer(m.h_nextn_src->buffer)
                             : nullptr;
            if (hbuf) {
                const uint64_t base_off = hbuf->offset_of(m.h_nextn_src);
                const uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(hbuf->ion.map()) : nullptr;
                if (hmap) {
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * width;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, width * sizeof(uint16_t));
                            continue;
                        }
                        const uint64_t soff = base_off + static_cast<uint64_t>(sr) * row_stride_b;
                        hbuf->ion.invalidate(soff, row_f32_bytes);
                        f32_to_bf16_range(reinterpret_cast<const float*>(hmap + soff), dst_r, width);
                    }
                } else {
                    ctx.host_f32_in.resize(width);
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * width;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, width * sizeof(uint16_t));
                            continue;
                        }
                        hbuf->read_raw(base_off + static_cast<uint64_t>(sr) * row_stride_b,
                                       ctx.host_f32_in.data(), row_f32_bytes);
                        f32_to_bf16_range(ctx.host_f32_in.data(), dst_r, width);
                    }
                }
            } else if (m.h_nextn_src->data != nullptr) {
                const auto* base_p = static_cast<const uint8_t*>(m.h_nextn_src->data);
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t sr = ctx.host_h_rows_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * width;
                    if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                        std::memset(dst_r, 0, width * sizeof(uint16_t));
                        continue;
                    }
                    f32_to_bf16_range(reinterpret_cast<const float*>(base_p + static_cast<uint64_t>(sr) * row_stride_b),
                                      dst_r, width);
                }
            } else {
                return false;
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.h_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return false;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_h_in.data(), elems);
        }
    }
    return true;
}

} // namespace cv84x6::backend
