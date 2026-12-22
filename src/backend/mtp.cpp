#include "mtp.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "moe/ops.hpp"
#include "sampling.hpp"
#include "sequence.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

// ============================================================================
// 4-Core NPU Single-Launch MTP Executor (LLM_GRAPH_TYPE_DECODER_MTP)
// ============================================================================

ggml_status execute_matched_mtp_graph(BackendContext& ctx,
                                           const MatchedMtpGraph& m) {
    if (m.layers.empty()) return GGML_STATUS_FAILED;
    if (!m.has_enorm_hnorm || m.post_proj_w != nullptr || m.layers.size() > 1u || m.layers[0].kv_shared) {
        return execute_matched_assistant_mtp_graph(ctx, m);
    }
    if (m.layers.size() != 1u || m.layers[0].is_gdn) {
        return GGML_STATUS_FAILED;
    }
    const bool prof = ctx.profile;
    auto tp_tot0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const auto& l = m.layers[0];
    BufferContext* wbuf0 = find_buffer(m.enorm_w->buffer);
    BufferContext* kv_buf = find_buffer(l.k_cache->buffer);
    if (!wbuf0 || !kv_buf) return GGML_STATUS_FAILED;

    if (m.hnorm_w->buffer != m.enorm_w->buffer ||
        m.eh_proj_w->buffer != m.enorm_w->buffer ||
        l.attn_norm_w->buffer != m.enorm_w->buffer ||
        (l.is_moe ? l.moe.down_exps_w : l.w_down)->buffer != m.enorm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    BufferContext* head_wbuf = find_buffer(m.shared_head_norm_w->buffer);
    if (!head_wbuf) return GGML_STATUS_FAILED;
    if (m.has_lm_head && m.lm_head_w->buffer != m.shared_head_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // Treat the speculative head as a separate one-layer graph. Its
    // weights, including the router, may reside outside the target buffer.
    MatchedLlmGraph draft;
    ResolvedMoeWeights experts;
    const MoeAuxPack* aux = nullptr;
    if (l.is_moe) {
        if (!resolve_moe_layer_weights(l, wbuf0, experts) || !experts.gate_sliced.enabled() ||
            !experts.up_sliced.enabled() || !experts.down_sliced.enabled()) return GGML_STATUS_FAILED;
        draft.layers = m.layers;
        draft.hidden_size = m.hidden_size;
        draft.has_moe = true;
        draft.structural_hash = m.structural_hash;
        aux = &ensure_moe_aux_pack(wbuf0, *rt, draft);
    }

    // Resolve eh_proj weight format (quantized dq2 OR dense BF16)
    bool eh_is_bf16 = false;
    RepackedTensorInfo eh_meta;
    uint64_t eh_w_off = 0, eh_q_off = 0;
    if (m.eh_proj_w->type == GGML_TYPE_BF16) {
        eh_is_bf16 = true;
        eh_w_off = wbuf0->offset_of(m.eh_proj_w);
    } else {
        BufferContext* tmp_b = nullptr;
        if (!resolve_weight_meta(m.eh_proj_w, tmp_b, eh_meta)) return GGML_STATUS_FAILED;
        eh_w_off = eh_meta.w_offset;
        eh_q_off = eh_meta.q_offset;
    }

    // Resolve optional lm_head weight format (quantized dq2 OR dense BF16)
    bool lm_is_bf16 = false;
    RepackedTensorInfo lm_meta;
    uint64_t lm_w_off = 0, lm_q_off = 0;
    if (m.has_lm_head) {
        if (m.lm_head_w->type == GGML_TYPE_BF16) {
            lm_is_bf16 = true;
            lm_w_off = head_wbuf->offset_of(m.lm_head_w);
        } else {
            BufferContext* tmp_b = nullptr;
            if (!resolve_weight_meta(m.lm_head_w, tmp_b, lm_meta)) return GGML_STATUS_FAILED;
            lm_w_off = lm_meta.w_offset;
            lm_q_off = lm_meta.q_offset;
        }
    }

    const uint32_t max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(l.n_kv_heads) * max_seq * l.head_dim * 2ULL;
    if (n_kv_streams != 1u) {
        return GGML_STATUS_FAILED;
    }

    // Register head-major KV cache layout for MTP KV save/restore transparency
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                if (!kt) continue;
                const uint64_t boff = kv_buf->offset_of(kt);
                KvTensorLayout kvl;
                kvl.base_off = boff;
                kvl.end_off = boff + total_kv_bytes;
                kvl.n_kv_heads = l.n_kv_heads;
                kvl.max_seq = max_seq;
                kvl.head_dim = l.head_dim;
                kvl.n_streams = n_kv_streams;
                kv_buf->kv_layouts[boff] = kvl;
            }
        }
    }

    // Read k_idxs [M] I64
    ctx.host_kidxs_buf.resize(m.M);
    if (!read_tensor_to_host(l.k_idxs, ctx.host_kidxs_buf.data(), m.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    for (uint32_t i = 0; i < m.M; ++i) {
        if (ctx.host_kidxs_buf[i] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[i]) >= static_cast<uint64_t>(max_seq)) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read RoPE positions + optional freq_factors
    const bool mrope_used = (l.rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * m.M) : m.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(l.rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    const float* freq_factors_ptr = nullptr;
    if (l.rope.freq_factors != nullptr) {
        const size_t ff_n = static_cast<size_t>(ggml_nelements(l.rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(l.rope.freq_factors, ctx.host_freq_factors.data(), ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }
    if (ctx.opt_incr_rope) {
        if (!ctx.mtp_rope_table.matches(l.rope, l.head_dim, freq_factors_ptr)) {
            build_rope_freq_table(l.rope, freq_factors_ptr, l.head_dim, ctx.mtp_rope_table);
        }
    }

    // Read kq_mask + optional kv_rows
    const bool has_kq_mask = (l.kq_mask != nullptr);
    const bool has_kv_rows = (l.kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(l.kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * m.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(l.kq_mask, ctx.host_mask_f16.data(), mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, l.kv_rows->ne[1]));
        if (!has_kq_mask || l.kv_rows->ne[0] != mask_cols || m.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(l.kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(l.kv_rows, ctx.host_kv_rows_buf.data(), r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read optional inp_out_ids
    ctx.host_outids_buf.clear();
    bool outids_identity = (m.n_outputs == m.M);
    if (m.inp_out_ids != nullptr && m.n_outputs != 0) {
        ctx.host_outids_buf.resize(m.n_outputs);
        if (!read_tensor_to_host(m.inp_out_ids, ctx.host_outids_buf.data(), m.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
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

    // Read optional d2t vocab mapping (cached once per tensor)
    const int32_t* d2t_ptr = nullptr;
    if (m.has_d2t && m.d2t_tensor != nullptr) {
        const size_t dv = m.draft_vocab_size;
        if (m.d2t_tensor->buffer == nullptr || ggml_backend_buffer_is_host(m.d2t_tensor->buffer)) {
            if (m.d2t_tensor->type == GGML_TYPE_I32) {
                d2t_ptr = static_cast<const int32_t*>(m.d2t_tensor->data);
            } else {
                std::vector<int64_t> tmp(dv);
                std::memcpy(tmp.data(), m.d2t_tensor->data, dv * sizeof(int64_t));
                ctx.host_h_rows_buf.resize(dv);
                for (size_t i = 0; i < dv; ++i) ctx.host_h_rows_buf[i] = static_cast<int32_t>(tmp[i]);
                d2t_ptr = ctx.host_h_rows_buf.data();
            }
        } else {
            auto* dbuf = find_buffer(m.d2t_tensor->buffer);
            if (!dbuf) return GGML_STATUS_FAILED;
            const uint64_t doff = dbuf->offset_of(m.d2t_tensor);
            std::lock_guard<std::mutex> lk(dbuf->mu);
            auto it = dbuf->d2t_host_cache.find(doff);
            if (it == dbuf->d2t_host_cache.end()) {
                std::vector<int32_t> vec(dv, 0);
                if (m.d2t_tensor->type == GGML_TYPE_I32) {
                    dbuf->read_raw(doff, vec.data(), dv * sizeof(int32_t));
                } else {
                    std::vector<int64_t> tmp(dv, 0);
                    dbuf->read_raw(doff, tmp.data(), dv * sizeof(int64_t));
                    for (size_t i = 0; i < dv; ++i) vec[i] = static_cast<int32_t>(tmp[i]);
                }
                it = dbuf->d2t_host_cache.emplace(doff, std::move(vec)).first;
            }
            d2t_ptr = it->second.data();
        }
    }

    // Prepare e_in [M, H] (direct-to-BF16 fused GET_ROWS when host tok_embd, else F32->BF16)
    GgmlType embd_gt{};
    const bool use_fused_e_get_rows =
        ctx.opt_fused_get_rows && m.has_fused_e_get_rows &&
        m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr &&
        (m.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_weight->buffer)) &&
        m.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(m.tok_embd_weight) &&
        map_ggml_embd_type(m.tok_embd_weight->type, embd_gt);
    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_e_get_rows) {
        if ((m.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_ids->buffer)) &&
            m.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(m.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_bf16_in.resize(elems);
        if (m.has_fused_e_get_rows && m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr) {
            // Device-side tok_embd fallback: fetch ids & rows via host F32
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            auto* eb = find_buffer(m.tok_embd_weight->buffer);
            if (!eb || !map_ggml_embd_type(m.tok_embd_weight->type, embd_gt)) return GGML_STATUS_FAILED;
            const size_t row_nb = static_cast<size_t>(m.tok_embd_weight->nb[1]);
            const uint64_t e_boff = eb->offset_of(m.tok_embd_weight);
            std::vector<uint8_t> row_raw(row_nb);
            for (uint32_t r = 0; r < m.M; ++r) {
                int32_t tid = ctx.host_tok_ids_buf[r];
                uint16_t* dst_r = ctx.host_bf16_in.data() + static_cast<size_t>(r) * m.hidden_size;
                if (tid < 0 || static_cast<int64_t>(tid) >= m.tok_embd_weight->ne[1]) {
                    std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                    continue;
                }
                eb->read_raw(e_boff + static_cast<uint64_t>(tid) * row_nb, row_raw.data(), row_nb);
                dequantize_raw_to_bf16(row_raw.data(), m.hidden_size, embd_gt, dst_r, m.tok_embd_scale);
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.e_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
        }
    }

    // Prepare h_in [M, H] BF16 (device-resident h_nextn_src gather OR Host mtp_h_input!)
    {
        const size_t elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_bf16_h_in.resize(elems);
        if (m.has_dev_h_get_rows && m.h_nextn_src != nullptr && m.h_rows_ids != nullptr) {
            ctx.host_h_rows_buf.resize(m.M);
            if (!read_tensor_to_host(m.h_rows_ids, ctx.host_h_rows_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_src->ne[1]);
            const uint64_t row_stride_b = static_cast<uint64_t>(m.h_nextn_src->nb[1]);
            const size_t row_f32_bytes = static_cast<size_t>(m.hidden_size) * sizeof(float);
            auto* hbuf = (m.h_nextn_src->buffer && !ggml_backend_buffer_is_host(m.h_nextn_src->buffer))
                             ? find_buffer(m.h_nextn_src->buffer)
                             : nullptr;
            if (hbuf) {
                const uint64_t base_off = hbuf->offset_of(m.h_nextn_src);
                const uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(hbuf->ion.map()) : nullptr;
                if (hmap) {
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                            continue;
                        }
                        const uint64_t soff = base_off + static_cast<uint64_t>(sr) * row_stride_b;
                        hbuf->ion.invalidate(soff, row_f32_bytes);
                        f32_to_bf16_range(reinterpret_cast<const float*>(hmap + soff), dst_r, m.hidden_size);
                    }
                } else {
                    ctx.host_f32_in.resize(m.hidden_size);
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                            continue;
                        }
                        hbuf->read_raw(base_off + static_cast<uint64_t>(sr) * row_stride_b,
                                       ctx.host_f32_in.data(), row_f32_bytes);
                        f32_to_bf16_range(ctx.host_f32_in.data(), dst_r, m.hidden_size);
                    }
                }
            } else if (m.h_nextn_src->data != nullptr) {
                const auto* base_p = static_cast<const uint8_t*>(m.h_nextn_src->data);
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t sr = ctx.host_h_rows_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                    if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                        std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                        continue;
                    }
                    f32_to_bf16_range(reinterpret_cast<const float*>(base_p + static_cast<uint64_t>(sr) * row_stride_b),
                                      dst_r, m.hidden_size);
                }
            } else {
                return GGML_STATUS_FAILED;
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.h_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_h_in.data(), elems);
        }
    }

    // Ensure scratch ION buffers
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) ctx.gdn_wy_ion_addr = 0;
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, m.M, kv_rows_slices);
    auto compute_max_active_kv = [&](uint32_t start, uint32_t count) {
        return mask_view.last(count, [&](uint32_t i) { return start + i; });
    };
    auto fill_mask_rows = [&](uint32_t start, uint32_t count, uint32_t bucket, float* out) {
        for (uint32_t i = 0; i < count; ++i) mask_view.fill(start + i, bucket, out + size_t(i) * bucket);
    };

    // Build helper for a single-launch MTP plan
    auto build_mtp_plan = [&](uint32_t cur_M, uint32_t kv_bucket, bool fuse_lm_head,
                              const std::vector<KvWriteRun>& runs) -> CachedMtpPlan {
        MtpNeuronLayout mnl = plan_mtp_neuron_layout(
            cur_M, m.hidden_size, l.ffn_size, l.n_heads, l.n_kv_heads, l.head_dim, l.attn_output_gate);
        const uint32_t rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
        RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, rotary_dim, kv_bucket);

        MtpGraphConfig gcfg;
        gcfg.prologue.M = cur_M;
        gcfg.prologue.hidden_size = m.hidden_size;
        gcfg.prologue.enorm_eps = m.enorm_eps;
        gcfg.prologue.hnorm_eps = m.hnorm_eps;
        gcfg.prologue.eh_is_bf16 = eh_is_bf16;
        gcfg.prologue.eh_bits = eh_meta.weight_bits;
        gcfg.prologue.eh_group_size = eh_meta.group_size;
        gcfg.prologue.eh_sym_zp = eh_meta.sym_zp_bf16;
        gcfg.prologue.has_eh_bias = (m.eh_proj_b != nullptr);
        gcfg.prologue.tag_act = kTagActNeuron;
        gcfg.prologue.offset_e_in = mnl.e_in;
        gcfg.prologue.offset_h_in = mnl.h_in;
        gcfg.prologue.offset_eh_concat = mnl.eh_concat;
        gcfg.prologue.offset_hidden_out = mnl.layer_neuron.hidden;
        gcfg.prologue.tag_weights = kTagLayerWeights;
        gcfg.prologue.offset_enorm_w = wbuf0->offset_of(m.enorm_w);
        gcfg.prologue.offset_hnorm_w = wbuf0->offset_of(m.hnorm_w);
        gcfg.prologue.offset_eh_w = eh_w_off;
        gcfg.prologue.offset_eh_q = eh_q_off;
        if (m.eh_proj_b) gcfg.prologue.offset_eh_b = wbuf0->offset_of(m.eh_proj_b);

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            if (!resolve_weight_meta(t, tb, mi)) {
                throw std::runtime_error("cv84x6-ggml-mtp: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            qs.group_size = mi.group_size;
        };
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.is_moe) {
            // The two embedding inputs and the concat workspace are dead
            // after the prologue barrier. Reuse these bytes for expert work.
            draft.M = cur_M;
            const auto& nl = mnl.layer_neuron;
            auto scratch = plan_moe_scratch_layout(cur_M, m.hidden_size, l.moe.ffn_exp_size,
                                                   l.moe.top_k, l.moe.ffn_shexp_size);
            gcfg.is_moe = true;
            auto& router = gcfg.router;
            router = make_router_topk(draft, *aux, 0, nl);
            router.M = cur_M;
            router.tag_scratch = kTagActNeuron;
            router.offset_router_scores = nl.total_bytes + scratch.total_bytes;
            router.offset_top_idx_eu = nl.total_bytes + scratch.packed_in;
            router.offset_top_w_eu = router.offset_router_scores +
                align_up_sz(size_t(cur_M) * l.moe.n_experts * sizeof(float), 64);
            router.emit_end_barrier = true;
            mnl.total_bytes = std::max<uint64_t>(mnl.total_bytes,
                router.offset_top_w_eu + align_up_sz(size_t(cur_M) * l.moe.top_k * kEuBytes, 64));
            gcfg.experts = make_gather_ffn(draft, 0, experts, nl, scratch, router, 512, true);
        } else {
            bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
            bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
            bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
        }
        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

        auto& lc = gcfg.layer;
        lc.M = cur_M;
        lc.kv_bucket = kv_bucket;
        lc.max_seq = max_seq;
        lc.hidden_size = m.hidden_size;
        lc.ffn_size = l.ffn_size;
        lc.n_heads = l.n_heads;
        lc.n_kv_heads = l.n_kv_heads;
        lc.head_dim = l.head_dim;
        lc.rotary_dim = rotary_dim;
        lc.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        lc.attn_scale = l.attn_scale;
        lc.rms_eps = l.attn_norm_eps;
        lc.has_qk_norm = (l.q_norm_w != nullptr);
        lc.has_full_qk_norm = l.has_full_qk_norm;
        lc.has_q_bias = (l.wq_b != nullptr);
        lc.has_k_bias = (l.wk_b != nullptr);
        lc.has_v_bias = (l.wv_b != nullptr);
        lc.has_o_bias = (l.wo_b != nullptr);
        lc.attn_output_gate = l.attn_output_gate;
        lc.fa_kv_write_runs = runs;
        lc.use_multi_proj = ctx.opt_multi_proj;
        lc.use_fused_swiglu = ctx.opt_fused_swiglu;
        lc.use_fused_res_norm = ctx.opt_fused_res_norm;
        lc.use_k_outer_resident_y = ctx.opt_k_outer;
        lc.quant = qs;
        lc.neuron = mnl.layer_neuron;
        lc.rope_mask = rlayout;
        lc.weights = woff;
        lc.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        lc.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);

        gcfg.shared_head_norm_eps = m.shared_head_norm_eps;
        gcfg.tag_head_weights = kTagHeadWeights;
        gcfg.offset_shared_head_norm_w = head_wbuf->offset_of(m.shared_head_norm_w);

        gcfg.fuse_lm_head = fuse_lm_head && m.has_lm_head;
        if (gcfg.fuse_lm_head) {
            gcfg.lm_head_vocab = m.draft_vocab_size;
            gcfg.lm_head_is_bf16 = lm_is_bf16;
            gcfg.lm_head_bits = lm_meta.weight_bits;
            gcfg.lm_head_group_size = lm_meta.group_size;
            gcfg.lm_head_sym_zp = lm_meta.sym_zp_bf16;
            gcfg.has_lm_head_bias = (m.lm_head_b != nullptr);
            gcfg.offset_lm_head_w = lm_w_off;
            gcfg.offset_lm_head_q = lm_q_off;
            if (m.lm_head_b) gcfg.offset_lm_head_b = head_wbuf->offset_of(m.lm_head_b);
            gcfg.tag_logits = kTagLogitsOut;
            gcfg.offset_logits = 0;
        }

        MultiCoreCmdBuffer cmd = jit_mtp_graph_4core(gcfg, rt->num_cores(), rt->core_start());
        CachedMtpPlan plan;
        plan.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        plan.neuron_layout = mnl;
        plan.rope_layout = rlayout;
        plan.chunk_M = cur_M;
        plan.kv_bucket = kv_bucket;
        plan.includes_lm_head = gcfg.fuse_lm_head;
        if (l.is_moe) {
            plan.score_offset = gcfg.router.offset_router_scores;
            plan.score_bytes = gcfg.router.offset_top_w_eu - plan.score_offset;
            plan.guard_bytes = mnl.total_bytes - plan.score_offset;
        }
        return plan;
    };

    // Invalidate prior pending logits
    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;
    ctx.last_mask_kv_bucket = 0;

    // Collect full-sequence h_nextn BF16 rows across chunks (for M=1, directly from neuron_ion!)
    // Limit the unrolled expert command size while amortizing large input projections.
    const uint32_t routed_rows = env_flag("CV84X6_MTP_SMALL_CHUNK") ? 8u : 32u;
    const uint32_t chunk_cap = std::min(m.M, l.is_moe ? routed_rows : 256u);
    const bool single_launch_draft = (m.M <= 8u && m.has_lm_head && outids_identity);
    std::vector<uint16_t> collected_norm_bf16;
    if (!single_launch_draft) {
        collected_norm_bf16.assign(static_cast<size_t>(m.M) * m.hidden_size, 0);
    }

    bool fused_lm_ran = false;
    double mtp_npu_us_acc = 0.0;
    MtpNeuronLayout last_nl{};

    for (uint32_t c0 = 0; c0 < m.M; c0 += chunk_cap) {
        const uint32_t cur_M = std::min(chunk_cap, m.M - c0);
        const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return ctx.host_kidxs_buf[c0 + i];
        });
        const bool single_contiguous = (runs.size() == 1u);
        const uint32_t max_active_col = compute_max_active_kv(c0, cur_M);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq, cur_M > 16u && !l.is_moe);
        const bool fuse_lm_here = (c0 == 0u && cur_M == m.M && single_launch_draft);

        uint64_t plan_key = m.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(fuse_lm_here ? 1u : 0u) << 48);
        if (!single_contiguous) {
            plan_key ^= 0x52554E53ULL;
            for (const auto& r : runs) {
                // Run order matters when a slot is reclaimed or the
                // circular cache wraps during a mixed chunk.
                plan_key = (plan_key ^ (uint64_t(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        CachedMtpPlan* plan = nullptr;
        if (single_contiguous && (cur_M == 1u || cur_M == chunk_cap)) {
            auto it = ctx.mtp_plans.find(plan_key);
            if (it != ctx.mtp_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.mtp_plans.size() >= BackendContext::kMaxMtpPlans && !ctx.mtp_lru.empty()) {
                    uint64_t ev = ctx.mtp_lru.front();
                    ctx.mtp_lru.pop_front();
                    ctx.mtp_plans.erase(ev);
                }
                std::vector<KvWriteRun> empty_runs;
                auto ins = ctx.mtp_plans.emplace(
                    plan_key, build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, empty_runs));
                ctx.mtp_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_mtp_key == plan_key && plan_key != 0 && ctx.tail_mtp_plan.chunk_M == cur_M) {
                plan = &ctx.tail_mtp_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                std::vector<KvWriteRun> pass_runs = single_contiguous ? std::vector<KvWriteRun>{} : runs;
                ctx.tail_mtp_plan = build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, pass_runs);
                ctx.tail_mtp_key = plan_key;
                plan = &ctx.tail_mtp_plan;
            }
        }
        last_nl = plan->neuron_layout;

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        if (plan->includes_lm_head) {
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_M) * m.draft_vocab_size * sizeof(uint16_t));
        }

        // Upload e_in & h_in into mapped neuron_ion
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * m.hidden_size * sizeof(uint16_t);
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            auto* dst_e = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.e_in);
            if (use_fused_e_get_rows) {
                dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, dst_e);
            } else {
                std::memcpy(dst_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.e_in, chunk_bytes);

            std::memcpy(m_neu + plan->neuron_layout.h_in,
                        ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            ctx.neuron_ion.flush(plan->neuron_layout.h_in, chunk_bytes);
        } else {
            if (use_fused_e_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * m.hidden_size);
                dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, ctx.host_bf16_in.data());
                ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.e_in);
            } else {
                ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                      chunk_bytes, plan->neuron_layout.e_in);
            }
            ctx.neuron_ion.upload(ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                  chunk_bytes, plan->neuron_layout.h_in);
        }

        // Fill RoPE + Attention mask
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                std::memcpy(chunk_pos.data() + ax * cur_M,
                            ctx.host_pos_buf.data() + ax * m.M + c0, cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        auto fill_rope_mask = [&](uint8_t* base_p) {
            auto* cos_p = reinterpret_cast<float*>(base_p + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_p + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_p + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.mtp_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(l.rope, chunk_pos_ptr, freq_factors_ptr, cur_M, l.head_dim, cos_p, sin_p);
            }
            fill_mask_rows(c0, cur_M, kv_bucket, mask_p);
        };
        uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_rope_mask(m_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
            fill_rope_mask(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        // Launch 1 SINGLE 4-core MULTI_FULLNET for the entire MTP step!
        const uint64_t kv_write_shift =
            single_contiguous ? (runs[0].cell_offset * l.head_dim * 2ULL) : 0ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (aux) {
            req.inputs.push_back({aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
        }
        if (plan->includes_lm_head) {
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            fused_lm_ran = true;
        }
        plan->cmd.fill_request(req);

        auto tp_npu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        if (prof) mtp_npu_us_acc += us_since(tp_npu);
        if (l.is_moe) {
            draft.M = cur_M;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->score_offset, plan->guard_bytes);
                check_route_guard(draft, reinterpret_cast<const float*>(m_neu + plan->score_offset),
                                  plan->score_bytes, plan->guard_bytes);
            } else {
                std::vector<float> guard(plan->guard_bytes / sizeof(float));
                ctx.neuron_ion.download(guard.data(), plan->guard_bytes, plan->score_offset);
                check_route_guard(draft, guard.data(), plan->score_bytes, plan->guard_bytes);
            }
        }

        if (!single_launch_draft) {
            const uint8_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_out) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.layer_neuron.norm, chunk_bytes);
                std::memcpy(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                            m_out + plan->neuron_layout.layer_neuron.norm, chunk_bytes);
            } else {
                ctx.neuron_ion.download(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                                        chunk_bytes, plan->neuron_layout.layer_neuron.norm);
            }
        }
    }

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

    // If lm_head wasn't fused (e.g. catch-up prefill M > 8 with n_outputs == 1), run tiny lm_head on selected rows!
    if (m.has_lm_head && !fused_lm_ran && m.n_outputs > 0) {
        const uint32_t cur_o = m.n_outputs;
        const size_t in_bytes = static_cast<size_t>(cur_o) * m.hidden_size * sizeof(uint16_t);
        ensure_ion(ctx.neuron_ion, align_up_sz(in_bytes, 4096u));
        ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * m.draft_vocab_size * sizeof(uint16_t));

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

    // Materialize logits / d2t / TopK backend sampling / Greedy backend sampling!
    if (m.has_lm_head && fused_lm_ran && m.n_outputs > 0) {
        const size_t draft_elems = static_cast<size_t>(m.n_outputs) * m.draft_vocab_size;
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

        if (!m.has_d2t && m.logits_tensor != nullptr && m.logits_tensor->buffer != nullptr) {
            if (auto* lb = find_buffer(m.logits_tensor->buffer)) {
                PendingLogitsEntry pe;
                pe.kind = PendingLogitsKind::ReadyIon;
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
        } else if (m.has_d2t && d2t_ptr != nullptr && m.logits_tensor != nullptr &&
                   m.topk_rows.empty() && m.sampled_rows.empty()) {
            const size_t full_elems = static_cast<size_t>(m.n_outputs) * m.full_vocab_size;
            ctx.host_f32_out.resize(full_elems);
            apply_d2t_scatter_bf16_to_f32(logits_bf16, d2t_ptr, m.n_outputs,
                                          m.draft_vocab_size, m.full_vocab_size,
                                          ctx.host_f32_out.data());
            write_tensor_from_host(m.logits_tensor, ctx.host_f32_out.data(),
                                   full_elems * sizeof(float), /*keep_shadow=*/true);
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

    if (prof) {
        const double tot_dt = us_since(tp_tot0);
        ctx.prof.mtp_calls++;
        if (m.M == 1u) {
            ctx.prof.mtp_draft_calls++;
            ctx.prof.mtp_draft_npu_us += mtp_npu_us_acc;
            ctx.prof.mtp_draft_total_us += tot_dt;
        } else {
            ctx.prof.mtp_catchup_total_us += tot_dt;
        }
    }
    ctx.stats.mtp_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
