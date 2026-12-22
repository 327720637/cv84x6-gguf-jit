#include "mtp.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "sampling.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

// ============================================================================
// Multi-Layer Shared-KV Bottleneck Assistant MTP Executor (4-Core Single-Launch)
// ============================================================================
// Handles generic multi-layer MTP topologies where:
//   - Optional no-enorm/hnorm bottleneck eh_proj: [M, 2*H_in] -> [M, H_draft]
//   - N >= 1 heterogeneous / KV-shared 4-norm GEGLU/SwiGLU layers reading external
//     target SWA / Full KV caches (read-only, zero KV writes)
//   - Optional dual heads: output_norm -> post_proj (t_h_nextn) + lm_head (t_logits)
//   - Full support for h_nextn_dev scatter, TopK, and Greedy backend sampling.
ggml_status execute_matched_assistant_mtp_graph(BackendContext& ctx,
                                                     const MatchedMtpGraph& m) {
    if (m.layers.empty()) return GGML_STATUS_FAILED;
    for (const auto& l : m.layers) {
        if (l.is_gdn || l.is_moe || !l.kv_shared || !l.k_cache || !l.v_cache) {
            return GGML_STATUS_FAILED;
        }
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(m.eh_proj_w->buffer);
    BufferContext* head_wbuf = find_buffer(m.shared_head_norm_w->buffer);
    if (!wbuf0 || !head_wbuf) return GGML_STATUS_FAILED;
    for (const auto& l : m.layers) {
        if (l.attn_norm_w->buffer != m.eh_proj_w->buffer ||
            l.wq->buffer != m.eh_proj_w->buffer ||
            l.wo->buffer != m.eh_proj_w->buffer ||
            l.w_down->buffer != m.eh_proj_w->buffer) {
            return GGML_STATUS_FAILED;
        }
    }
    if (m.post_proj_w && m.post_proj_w->buffer != m.shared_head_norm_w->buffer) return GGML_STATUS_FAILED;
    if (m.has_lm_head && m.lm_head_w->buffer != m.shared_head_norm_w->buffer) return GGML_STATUS_FAILED;

    const uint32_t H_draft = m.hidden_size;
    const uint32_t H_in = (m.backbone_hidden_size > 0) ? m.backbone_hidden_size : m.hidden_size;
    if ((H_draft % 64u) != 0 || (H_in % 64u) != 0) return GGML_STATUS_FAILED;

    // 1. Discover distinct external KV domains (e.g. SWA head_dim=256, Full head_dim=512)
    struct AssistKvDomain {
        BufferContext* kv_buf = nullptr;
        uint32_t max_seq = 0;
        uint32_t n_kv_streams = 1;
        uint32_t head_dim = 0;
        uint32_t n_kv_heads = 0;
        uint32_t rotary_dim = 0;
        RopeOpSpec rope{};
        const MatchedLlmLayer* ref_layer = nullptr;
        uint8_t tag_k_read = kTagKvKRead;
        uint8_t tag_v_read = kTagKvVRead;
        std::vector<float> freq_factors;
        RopeFreqTable rope_table;
        bool has_mask = false;
        uint32_t mask_cols = 0;
        std::vector<uint16_t> mask_f16;
        bool has_kv_rows = false;
        uint32_t kv_rows_slices = 1;
        std::vector<int32_t> kv_rows;
    };

    std::vector<AssistKvDomain> domains;
    std::vector<uint32_t> layer_domain(m.layers.size(), 0u);
    uint32_t max_ffn = 0;
    uint32_t max_n_heads = 0;
    uint32_t max_n_kv_heads = 0;
    uint32_t max_head_dim = 0;
    uint32_t max_q_dim = 0;

    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& l = m.layers[i];
        BufferContext* kb = find_buffer(l.k_cache->buffer);
        if (!kb || l.v_cache->buffer != l.k_cache->buffer) return GGML_STATUS_FAILED;
        const uint32_t ms = static_cast<uint32_t>(l.k_cache->ne[1]);
        const uint32_t ns = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
        if (ns != 1u) return GGML_STATUS_FAILED;
        const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;

        int found = -1;
        for (size_t d = 0; d < domains.size(); ++d) {
            if (domains[d].kv_buf == kb &&
                domains[d].max_seq == ms &&
                domains[d].head_dim == l.head_dim &&
                domains[d].n_kv_heads == l.n_kv_heads &&
                domains[d].rotary_dim == rdim &&
                domains[d].rope.mode == l.rope.mode &&
                domains[d].rope.freq_base == l.rope.freq_base &&
                domains[d].rope.freq_factors == l.rope.freq_factors &&
                domains[d].ref_layer->kq_mask == l.kq_mask &&
                domains[d].ref_layer->kv_rows == l.kv_rows) {
                found = static_cast<int>(d);
                break;
            }
        }
        if (found < 0) {
            if (domains.size() >= 2u) return GGML_STATUS_FAILED;
            AssistKvDomain dom;
            dom.kv_buf = kb;
            dom.max_seq = ms;
            dom.n_kv_streams = ns;
            dom.head_dim = l.head_dim;
            dom.n_kv_heads = l.n_kv_heads;
            dom.rotary_dim = rdim;
            dom.rope = l.rope;
            dom.ref_layer = &l;
            if (domains.empty()) {
                dom.tag_k_read = kTagKvKRead;
                dom.tag_v_read = kTagKvVRead;
            } else {
                dom.tag_k_read = 18u;
                dom.tag_v_read = 19u;
            }
            found = static_cast<int>(domains.size());
            domains.push_back(std::move(dom));
        }
        layer_domain[i] = static_cast<uint32_t>(found);
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_n_heads = std::max(max_n_heads, l.n_heads);
        max_n_kv_heads = std::max(max_n_kv_heads, l.n_kv_heads);
        max_head_dim = std::max(max_head_dim, l.head_dim);
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
    }

    // Read positions once from layer 0
    const bool mrope_used = (domains[0].rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * m.M) : m.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(domains[0].rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }

    // Read freq_factors, kq_mask, kv_rows per domain
    for (auto& dom : domains) {
        const float* ff_ptr = nullptr;
        if (dom.rope.freq_factors != nullptr) {
            const size_t ff_n = static_cast<size_t>(ggml_nelements(dom.rope.freq_factors));
            dom.freq_factors.resize(ff_n);
            if (!read_tensor_to_host(dom.rope.freq_factors, dom.freq_factors.data(), ff_n * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            ff_ptr = dom.freq_factors.data();
        }
        build_rope_freq_table(dom.rope, ff_ptr, dom.head_dim, dom.rope_table);

        if (dom.ref_layer->kq_mask != nullptr) {
            dom.has_mask = true;
            dom.mask_cols = static_cast<uint32_t>(dom.ref_layer->kq_mask->ne[0]);
            const size_t ne = static_cast<size_t>(dom.mask_cols) * m.M;
            dom.mask_f16.resize(ne);
            if (!read_tensor_to_host(dom.ref_layer->kq_mask, dom.mask_f16.data(), ne * sizeof(uint16_t))) {
                return GGML_STATUS_FAILED;
            }
        }
        if (dom.ref_layer->kv_rows != nullptr) {
            dom.has_kv_rows = true;
            dom.kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, dom.ref_layer->kv_rows->ne[1]));
            if (!dom.has_mask || dom.ref_layer->kv_rows->ne[0] != dom.mask_cols || (m.M % dom.kv_rows_slices) != 0) {
                return GGML_STATUS_FAILED;
            }
            const size_t ne = static_cast<size_t>(dom.mask_cols) * dom.kv_rows_slices;
            dom.kv_rows.resize(ne);
            if (!read_tensor_to_host(dom.ref_layer->kv_rows, dom.kv_rows.data(), ne * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
        }
    }

    // Resolve eh_proj, post_proj, lm_head weights
    auto resolve_proj = [&](const ggml_tensor* t, BufferContext* buf,
                            bool& is_bf16, RepackedTensorInfo& meta,
                            uint64_t& w_off, uint64_t& q_off) -> bool {
        if (!t) return false;
        if (t->type == GGML_TYPE_BF16) {
            is_bf16 = true;
            w_off = buf->offset_of(t);
            q_off = 0;
            return true;
        }
        is_bf16 = false;
        BufferContext* tb = nullptr;
        if (!resolve_weight_meta(t, tb, meta)) return false;
        w_off = meta.w_offset;
        q_off = meta.q_offset;
        return true;
    };

    bool eh_is_bf16 = false, post_is_bf16 = false, lm_is_bf16 = false;
    RepackedTensorInfo eh_meta{}, post_meta{}, lm_meta{};
    uint64_t eh_w_off = 0, eh_q_off = 0;
    uint64_t post_w_off = 0, post_q_off = 0;
    uint64_t lm_w_off = 0, lm_q_off = 0;
    if (!resolve_proj(m.eh_proj_w, wbuf0, eh_is_bf16, eh_meta, eh_w_off, eh_q_off)) {
        return GGML_STATUS_FAILED;
    }
    if (m.post_proj_w && !resolve_proj(m.post_proj_w, head_wbuf, post_is_bf16, post_meta, post_w_off, post_q_off)) {
        return GGML_STATUS_FAILED;
    }
    if (m.has_lm_head && !resolve_proj(m.lm_head_w, head_wbuf, lm_is_bf16, lm_meta, lm_w_off, lm_q_off)) {
        return GGML_STATUS_FAILED;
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

    // Prepare e_in [M, H_in] BF16 and h_in [M, H_in] BF16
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
        const size_t elems = static_cast<size_t>(m.M) * H_in;
        ctx.host_bf16_in.resize(elems);
        if (m.has_fused_e_get_rows && m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr) {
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
                uint16_t* dst_r = ctx.host_bf16_in.data() + static_cast<size_t>(r) * H_in;
                if (tid < 0 || static_cast<int64_t>(tid) >= m.tok_embd_weight->ne[1]) {
                    std::memset(dst_r, 0, H_in * sizeof(uint16_t));
                    continue;
                }
                eb->read_raw(e_boff + static_cast<uint64_t>(tid) * row_nb, row_raw.data(), row_nb);
                dequantize_raw_to_bf16(row_raw.data(), H_in, embd_gt, dst_r, m.tok_embd_scale);
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.e_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
        }
    }

    // Prepare h_in [M, H_in] BF16
    {
        const size_t elems = static_cast<size_t>(m.M) * H_in;
        ctx.host_bf16_h_in.resize(elems);
        if (m.has_dev_h_get_rows && m.h_nextn_src != nullptr && m.h_rows_ids != nullptr) {
            ctx.host_h_rows_buf.resize(m.M);
            if (!read_tensor_to_host(m.h_rows_ids, ctx.host_h_rows_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_src->ne[1]);
            const uint64_t row_stride_b = static_cast<uint64_t>(m.h_nextn_src->nb[1]);
            const size_t row_f32_bytes = static_cast<size_t>(H_in) * sizeof(float);
            auto* hbuf = (m.h_nextn_src->buffer && !ggml_backend_buffer_is_host(m.h_nextn_src->buffer))
                             ? find_buffer(m.h_nextn_src->buffer)
                             : nullptr;
            if (hbuf) {
                const uint64_t base_off = hbuf->offset_of(m.h_nextn_src);
                const uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(hbuf->ion.map()) : nullptr;
                if (hmap) {
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * H_in;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, H_in * sizeof(uint16_t));
                            continue;
                        }
                        const uint64_t soff = base_off + static_cast<uint64_t>(sr) * row_stride_b;
                        hbuf->ion.invalidate(soff, row_f32_bytes);
                        f32_to_bf16_range(reinterpret_cast<const float*>(hmap + soff), dst_r, H_in);
                    }
                } else {
                    ctx.host_f32_in.resize(H_in);
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * H_in;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, H_in * sizeof(uint16_t));
                            continue;
                        }
                        hbuf->read_raw(base_off + static_cast<uint64_t>(sr) * row_stride_b,
                                       ctx.host_f32_in.data(), row_f32_bytes);
                        f32_to_bf16_range(ctx.host_f32_in.data(), dst_r, H_in);
                    }
                }
            } else if (m.h_nextn_src->data != nullptr) {
                const auto* base_p = static_cast<const uint8_t*>(m.h_nextn_src->data);
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t sr = ctx.host_h_rows_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * H_in;
                    if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                        std::memset(dst_r, 0, H_in * sizeof(uint16_t));
                        continue;
                    }
                    f32_to_bf16_range(reinterpret_cast<const float*>(base_p + static_cast<uint64_t>(sr) * row_stride_b),
                                      dst_r, H_in);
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

    auto dom_max_active_kv = [&](const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M) -> uint32_t {
        if (!dom.has_mask) {
            uint32_t max_col = 0;
            for (uint32_t i = 0; i < cur_M; ++i) {
                int32_t p = ctx.host_pos_buf[c0 + i];
                if (p > 0) max_col = std::max<uint32_t>(max_col, static_cast<uint32_t>(p));
            }
            return std::min(max_col, dom.max_seq - 1u);
        }
        uint32_t max_col = 0;
        const uint32_t rows_per_slice = dom.has_kv_rows ? (m.M / dom.kv_rows_slices) : m.M;
        for (uint32_t i = 0; i < cur_M; ++i) {
            const uint32_t row = c0 + i;
            const uint16_t* mrow = dom.mask_f16.data() + static_cast<size_t>(row) * dom.mask_cols;
            if (dom.has_kv_rows) {
                const uint32_t s = row / rows_per_slice;
                const int32_t* rrow = dom.kv_rows.data() + static_cast<size_t>(s) * dom.mask_cols;
                for (uint32_t c = 0; c < dom.mask_cols; ++c) {
                    if (ggml_fp16_to_fp32(mrow[c]) > -1e30f) {
                        const int32_t cell = rrow[c];
                        if (cell >= 0 && static_cast<uint32_t>(cell) < dom.max_seq) {
                            max_col = std::max(max_col, static_cast<uint32_t>(cell));
                        }
                    }
                }
            } else {
                for (uint32_t c = dom.mask_cols; c-- > 0;) {
                    if (ggml_fp16_to_fp32(mrow[c]) > -1e30f) {
                        max_col = std::max(max_col, std::min(c, dom.max_seq - 1u));
                        break;
                    }
                }
            }
        }
        return max_col;
    };

    auto dom_fill_mask = [&](const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M,
                             uint32_t bucket, float* dst) {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const uint32_t rows_per_slice = dom.has_kv_rows ? (m.M / dom.kv_rows_slices) : m.M;
        for (uint32_t i = 0; i < cur_M; ++i) {
            float* out_row = dst + static_cast<size_t>(i) * bucket;
            std::fill(out_row, out_row + bucket, neg_inf);
            const uint32_t row = c0 + i;
            if (!dom.has_mask) {
                const uint32_t lim = std::min<uint32_t>(bucket, static_cast<uint32_t>(std::max<int32_t>(0, ctx.host_pos_buf[row])) + 1u);
                std::fill(out_row, out_row + lim, 0.0f);
                continue;
            }
            const uint16_t* mrow = dom.mask_f16.data() + static_cast<size_t>(row) * dom.mask_cols;
            if (dom.has_kv_rows) {
                const uint32_t s = row / rows_per_slice;
                const int32_t* rrow = dom.kv_rows.data() + static_cast<size_t>(s) * dom.mask_cols;
                for (uint32_t c = 0; c < dom.mask_cols; ++c) {
                    const float mv = ggml_fp16_to_fp32(mrow[c]);
                    if (mv > -1e30f) {
                        const int32_t cell = rrow[c];
                        if (cell >= 0 && static_cast<uint32_t>(cell) < bucket) {
                            out_row[cell] = mv;
                        }
                    }
                }
            } else {
                const uint32_t lim = std::min(dom.mask_cols, bucket);
                for (uint32_t c = 0; c < lim; ++c) {
                    out_row[c] = ggml_fp16_to_fp32(mrow[c]);
                }
            }
        }
    };

    auto build_assist_plan = [&](uint32_t cur_M,
                                 const std::vector<uint32_t>& dom_buckets,
                                 bool fuse_post_proj,
                                 bool fuse_lm_head) -> CachedMtpPlan {
        // Plan neuron layout covering max Q/attn/FFN across all heterogeneous draft layers
        const uint32_t eff_heads = std::max(max_n_heads, (max_q_dim + max_head_dim - 1u) / max_head_dim);
        MtpNeuronLayout mnl;
        mnl.layer_neuron = plan_neuron_layout(
            cur_M, H_draft, max_ffn, eff_heads, max_n_kv_heads, max_head_dim,
            /*attn_output_gate=*/false, 0, 0, 0, /*allocate_gate_up=*/false);
        uint64_t cur = mnl.layer_neuron.total_bytes;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        mnl.e_in = m.has_enorm_hnorm ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in) : 0ULL;
        mnl.h_in = m.has_enorm_hnorm ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in) : 0ULL;
        mnl.eh_concat = alloc_bf16(static_cast<uint64_t>(cur_M) * (2ULL * H_in));
        const uint64_t post_out_off =
            (fuse_post_proj && m.post_proj_w != nullptr)
                ? alloc_bf16(static_cast<uint64_t>(cur_M) * H_in)
                : 0ULL;
        mnl.total_bytes = cur;

        CachedMtpPlan plan;
        plan.domain_rope_layouts.resize(domains.size());
        uint64_t rope_off = 0;
        for (size_t d = 0; d < domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(cur_M, domains[d].rotary_dim, dom_buckets[d]);
            rl.cos_off += rope_off;
            rl.sin_off += rope_off;
            rl.mask_off += rope_off;
            rope_off += rl.total_bytes;
            plan.domain_rope_layouts[d] = rl;
        }
        plan.rope_total_bytes = rope_off;
        plan.rope_layout = plan.domain_rope_layouts[0];
        plan.post_proj_out_off = post_out_off;

        std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
        std::vector<detail::LayerBindings> bindings;

        // Group 0: MTP Prologue -> layer_neuron.hidden
        MultiCoreCmdBuffer pro_cmd(rt->topology());
        {
            uint16_t pmsg = 0x18;
            MtpPrologueConfig pro;
            pro.M = cur_M;
            pro.hidden_size = H_draft;
            pro.in_hidden_size = H_in;
            pro.has_enorm_hnorm = m.has_enorm_hnorm;
            pro.enorm_eps = m.enorm_eps;
            pro.hnorm_eps = m.hnorm_eps;
            pro.eh_is_bf16 = eh_is_bf16;
            pro.eh_bits = eh_meta.weight_bits;
            pro.eh_group_size = eh_meta.group_size;
            pro.eh_sym_zp = eh_meta.sym_zp_bf16;
            pro.has_eh_bias = (m.eh_proj_b != nullptr);
            pro.tag_act = kTagActNeuron;
            pro.offset_e_in = mnl.e_in;
            pro.offset_h_in = mnl.h_in;
            pro.offset_eh_concat = mnl.eh_concat;
            pro.offset_hidden_out = mnl.layer_neuron.hidden;
            pro.tag_weights = kTagLayerWeights;
            if (m.enorm_w) pro.offset_enorm_w = wbuf0->offset_of(m.enorm_w);
            if (m.hnorm_w) pro.offset_hnorm_w = wbuf0->offset_of(m.hnorm_w);
            pro.offset_eh_w = eh_w_off;
            pro.offset_eh_q = eh_q_off;
            if (m.eh_proj_b) pro.offset_eh_b = wbuf0->offset_of(m.eh_proj_b);
            pro.emit_start_barrier = true;
            pro.emit_end_barrier = true;
            emit_mtp_prologue_4core(pro_cmd, pro, pmsg);
            pro_cmd.finalize();
            cmd_ptrs.push_back(&pro_cmd);
        }

        // Groups 1..N: Heterogeneous KV-shared 4-norm GEGLU/SwiGLU layers
        const size_t layer_cmd_base = cmd_ptrs.size();
        std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
        for (size_t i = 0; i < m.layers.size(); ++i) {
            const auto& l = m.layers[i];
            const uint32_t d = layer_domain[i];
            const auto& dom = domains[d];

            LayerQuantSpec qs;
            LayerWeightOffsets woff;
            woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
            woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
            auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                              uint32_t& bits, uint16_t& sym_zp) {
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
            bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
            bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
            bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
            bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
            if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
            if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
            if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
            if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);
            if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
            if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

            TransformerLayerConfig tcfg;
            tcfg.M = cur_M;
            tcfg.kv_bucket = dom_buckets[d];
            tcfg.max_seq = dom.max_seq;
            tcfg.hidden_size = H_draft;
            tcfg.ffn_size = l.ffn_size;
            tcfg.n_heads = l.n_heads;
            tcfg.n_kv_heads = l.n_kv_heads;
            tcfg.head_dim = l.head_dim;
            tcfg.rotary_dim = dom.rotary_dim;
            tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            tcfg.attn_scale = l.attn_scale;
            tcfg.rms_eps = l.attn_norm_eps;
            tcfg.has_qk_norm = (l.q_norm_w != nullptr);
            tcfg.has_full_qk_norm = l.has_full_qk_norm;
            tcfg.has_v_norm = false; // Read-only KV-shared layer: V is already normalized in target cache!
            tcfg.fa_skip_kv_write = true;
            tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
            tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
            tcfg.has_out_scale = (l.out_scale != nullptr);
            tcfg.ffn_glu_act = l.ffn_glu_act;
            tcfg.has_q_bias = (l.wq_b != nullptr);
            tcfg.has_o_bias = (l.wo_b != nullptr);
            tcfg.fa_tag_kv_k_read = dom.tag_k_read;
            tcfg.fa_tag_kv_v_read = dom.tag_v_read;
            tcfg.fa_tag_kv_k_write = dom.tag_k_read;
            tcfg.fa_tag_kv_v_write = dom.tag_v_read;
            tcfg.skip_start_barrier = true;
            tcfg.use_multi_proj = false;
            tcfg.use_fused_swiglu = ctx.opt_fused_swiglu;
            tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
            tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
            tcfg.quant = qs;
            tcfg.neuron = mnl.layer_neuron;
            tcfg.rope_mask = plan.domain_rope_layouts[d];

            const MultiCoreCmdBuffer* tmpl_ptr = nullptr;
            for (const auto& t : pending) {
                if (t->matches(tcfg, LayerPart::Whole)) {
                    tmpl_ptr = &t->code;
                    break;
                }
            }
            if (!tmpl_ptr) {
                auto t = std::make_shared<DenseLayerTemplate>();
                t->cfg = tcfg;
                t->part = LayerPart::Whole;
                tmpl_ptr = &t->code;
                pending.push_back(std::move(t));
            }
            cmd_ptrs.push_back(tmpl_ptr);

            uint64_t kv_k_off = dom.kv_buf->offset_of(l.k_cache);
            uint64_t kv_v_off = dom.kv_buf->offset_of(l.v_cache);
            bindings.push_back(detail::LayerBindings::attention(woff, kv_k_off, kv_v_off));
        }

        g_thread_pool().parallel_for(pending.size(), 1, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                pending[i]->code = detail::jit_layer_part_4core(
                    pending[i]->cfg, LayerPart::Whole, rt->num_cores(), rt->core_start());
            }
        });

        // Final Head Group: shared_head_norm -> optional post_proj (t_h_nextn) -> optional lm_head (t_logits)
        MultiCoreCmdBuffer head_cmd(rt->topology());
        {
            uint16_t hmsg = 0x18;
            auto next_hmsg = [&]() -> uint16_t {
                uint16_t r = hmsg;
                hmsg = static_cast<uint16_t>(0x18 + ((hmsg - 0x18 + 1) & 0x3F));
                return r;
            };
            RmsNormConfig rn;
            rn.M = cur_M;
            rn.hidden = H_draft;
            rn.eps = m.shared_head_norm_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = mnl.layer_neuron.hidden;
            rn.tag_weight = kTagHeadWeights;
            rn.offset_weight = head_wbuf->offset_of(m.shared_head_norm_w);
            rn.tag_output = kTagActNeuron;
            rn.offset_output = mnl.layer_neuron.norm;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_hmsg();
            emit_rmsnorm_4core(head_cmd, rn);

            if (fuse_post_proj && m.post_proj_w != nullptr) {
                if (post_is_bf16) {
                    Bf16MatMulConfig pm;
                    pm.M = cur_M;
                    pm.K = H_draft;
                    pm.N = H_in;
                    pm.tag_input = kTagActNeuron;
                    pm.offset_input = mnl.layer_neuron.norm;
                    pm.tag_output = kTagActNeuron;
                    pm.offset_output = post_out_off;
                    pm.tag_weight = kTagHeadWeights;
                    pm.offset_weight = post_w_off;
                    pm.has_bias = (m.post_proj_b != nullptr);
                    pm.tag_bias = kTagHeadWeights;
                    if (m.post_proj_b) pm.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                    pm.emit_barriers = false;
                    emit_bf16_matmul_4core(head_cmd, pm);
                } else {
                    Dq2MatMulConfig pm;
                    pm.M = cur_M;
                    pm.K = H_draft;
                    pm.N = H_in;
                    pm.group_size = post_meta.group_size;
                    pm.weight_bits = post_meta.weight_bits;
                    pm.sym_zp_bf16 = post_meta.sym_zp_bf16;
                    pm.tag_input = kTagActNeuron;
                    pm.offset_input = mnl.layer_neuron.norm;
                    pm.tag_output = kTagActNeuron;
                    pm.offset_output = post_out_off;
                    pm.tag_weight = kTagHeadWeights;
                    pm.offset_weight = post_w_off;
                    pm.tag_scale_zp = kTagHeadWeights;
                    pm.offset_scale_zp = post_q_off;
                    pm.allow_k_outer_resident_y = true;
                    pm.emit_barriers = false;
                    emit_dq2_matmul_4core(head_cmd, pm);
                    if (m.post_proj_b) {
                        head_cmd.emit_all_cores_barrier(next_hmsg());
                        BiasAddConfig ba;
                        ba.M = cur_M;
                        ba.N = H_in;
                        ba.tag_input = kTagActNeuron;
                        ba.offset_input = post_out_off;
                        ba.tag_bias = kTagHeadWeights;
                        ba.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                        ba.tag_output = kTagActNeuron;
                        ba.offset_output = post_out_off;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = false;
                        emit_bias_add_4core(head_cmd, ba);
                    }
                }
                head_cmd.emit_all_cores_barrier(next_hmsg());
            }

            if (fuse_lm_head && m.has_lm_head) {
                if (lm_is_bf16) {
                    Bf16MatMulConfig bm;
                    bm.M = cur_M;
                    bm.K = H_draft;
                    bm.N = m.draft_vocab_size;
                    bm.tag_input = kTagActNeuron;
                    bm.offset_input = mnl.layer_neuron.norm;
                    bm.tag_output = kTagLogitsOut;
                    bm.offset_output = 0;
                    bm.tag_weight = kTagHeadWeights;
                    bm.offset_weight = lm_w_off;
                    bm.has_bias = (m.lm_head_b != nullptr);
                    bm.tag_bias = kTagHeadWeights;
                    if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                    bm.emit_barriers = false;
                    emit_bf16_matmul_4core(head_cmd, bm);
                } else {
                    Dq2MatMulConfig lm;
                    lm.M = cur_M;
                    lm.K = H_draft;
                    lm.N = m.draft_vocab_size;
                    lm.group_size = lm_meta.group_size;
                    lm.weight_bits = lm_meta.weight_bits;
                    lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                    lm.tag_input = kTagActNeuron;
                    lm.offset_input = mnl.layer_neuron.norm;
                    lm.tag_output = kTagLogitsOut;
                    lm.offset_output = 0;
                    lm.tag_weight = kTagHeadWeights;
                    lm.offset_weight = lm_w_off;
                    lm.tag_scale_zp = kTagHeadWeights;
                    lm.offset_scale_zp = lm_q_off;
                    lm.emit_barriers = false;
                    emit_dq2_matmul_4core(head_cmd, lm);
                    if (m.lm_head_b) {
                        head_cmd.emit_all_cores_barrier(next_hmsg());
                        BiasAddConfig ba;
                        ba.M = cur_M;
                        ba.N = m.draft_vocab_size;
                        ba.tag_input = kTagLogitsOut;
                        ba.offset_input = 0;
                        ba.tag_bias = kTagHeadWeights;
                        ba.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                        ba.tag_output = kTagLogitsOut;
                        ba.offset_output = 0;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = false;
                        emit_bias_add_4core(head_cmd, ba);
                    }
                }
                head_cmd.emit_all_cores_barrier(next_hmsg());
            }
            head_cmd.finalize();
            cmd_ptrs.push_back(&head_cmd);
        }

        plan.cmd = detail::StaticProgram::upload_groups(
            *rt, cmd_ptrs, ctx.opt_mmap_ion, g_thread_pool(),
            [&](size_t idx, const CoreCmdStream& core, uint8_t* gdma) {
                if (idx >= layer_cmd_base && (idx - layer_cmd_base) < bindings.size()) {
                    bindings[idx - layer_cmd_base].apply(core, gdma);
                }
            });
        plan.neuron_layout = mnl;
        plan.chunk_M = cur_M;
        plan.kv_bucket = dom_buckets[0];
        plan.includes_post_proj = fuse_post_proj && (m.post_proj_w != nullptr);
        plan.includes_lm_head = fuse_lm_head && m.has_lm_head;
        return plan;
    };

    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;
    ctx.last_mask_kv_bucket = 0;

    const uint32_t chunk_cap = std::min(m.M, 256u);
    const bool single_launch = (m.M <= 8u && outids_identity);
    std::vector<uint16_t> collected_norm_bf16;
    if (!single_launch) {
        collected_norm_bf16.assign(static_cast<size_t>(m.M) * H_draft, 0);
    }

    bool fused_lm_ran = false;
    bool fused_post_ran = false;
    MtpNeuronLayout last_nl{};
    uint64_t last_post_off = 0;

    for (uint32_t c0 = 0; c0 < m.M; c0 += chunk_cap) {
        const uint32_t cur_M = std::min(chunk_cap, m.M - c0);
        std::vector<uint32_t> dom_buckets(domains.size(), 64u);
        uint64_t plan_key = m.structural_hash ^ 0x4153535400000000ULL ^ (static_cast<uint64_t>(cur_M) << 32);
        for (size_t d = 0; d < domains.size(); ++d) {
            const uint32_t max_col = dom_max_active_kv(domains[d], c0, cur_M);
            dom_buckets[d] = choose_kv_bucket(max_col + 1u, domains[d].max_seq, cur_M > 16u);
            plan_key = (plan_key ^ (static_cast<uint64_t>(dom_buckets[d]) << (16u * d))) * 0x9e3779b97f4a7c15ULL;
        }
        const bool fuse_here = (c0 == 0u && cur_M == m.M && single_launch);
        plan_key ^= (fuse_here ? 0x1000000000000ULL : 0ULL);

        CachedMtpPlan* plan = nullptr;
        if (cur_M == 1u || cur_M == chunk_cap) {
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
                auto ins = ctx.mtp_plans.emplace(
                    plan_key, build_assist_plan(cur_M, dom_buckets, fuse_here, fuse_here));
                ctx.mtp_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_mtp_key == plan_key && plan_key != 0 && ctx.tail_mtp_plan.chunk_M == cur_M) {
                plan = &ctx.tail_mtp_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                ctx.tail_mtp_plan = build_assist_plan(cur_M, dom_buckets, fuse_here, fuse_here);
                ctx.tail_mtp_key = plan_key;
                plan = &ctx.tail_mtp_plan;
            }
        }
        last_nl = plan->neuron_layout;
        last_post_off = plan->post_proj_out_off;

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_total_bytes);
        if (plan->includes_lm_head) {
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_M) * m.draft_vocab_size * sizeof(uint16_t));
        }

        // Upload e_in & h_in (when !has_enorm_hnorm, pack directly into eh_concat [cur_M, 2*H_in] BF16!)
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (!m.has_enorm_hnorm) {
            const size_t concat_bytes = static_cast<size_t>(cur_M) * (2u * H_in) * sizeof(uint16_t);
            std::vector<uint16_t> tmp_cat;
            uint16_t* dst_cat = nullptr;
            if (m_neu) {
                dst_cat = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.eh_concat);
            } else {
                tmp_cat.resize(static_cast<size_t>(cur_M) * (2u * H_in));
                dst_cat = tmp_cat.data();
            }
            for (uint32_t r = 0; r < cur_M; ++r) {
                uint16_t* row_e = dst_cat + static_cast<size_t>(r) * (2u * H_in);
                uint16_t* row_h = row_e + H_in;
                if (use_fused_e_get_rows) {
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0 + r, 1u,
                                              H_in, m.tok_embd_scale, row_e);
                } else {
                    std::memcpy(row_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0 + r) * H_in,
                                H_in * sizeof(uint16_t));
                }
                std::memcpy(row_h, ctx.host_bf16_h_in.data() + static_cast<size_t>(c0 + r) * H_in,
                            H_in * sizeof(uint16_t));
            }
            if (m_neu) {
                ctx.neuron_ion.flush(plan->neuron_layout.eh_concat, concat_bytes);
            } else {
                ctx.neuron_ion.upload(tmp_cat.data(), concat_bytes, plan->neuron_layout.eh_concat);
            }
        } else {
            const size_t chunk_bytes = static_cast<size_t>(cur_M) * H_in * sizeof(uint16_t);
            if (m_neu) {
                auto* dst_e = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.e_in);
                if (use_fused_e_get_rows) {
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                              H_in, m.tok_embd_scale, dst_e);
                } else {
                    std::memcpy(dst_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * H_in, chunk_bytes);
                }
                ctx.neuron_ion.flush(plan->neuron_layout.e_in, chunk_bytes);
                std::memcpy(m_neu + plan->neuron_layout.h_in,
                            ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * H_in, chunk_bytes);
                ctx.neuron_ion.flush(plan->neuron_layout.h_in, chunk_bytes);
            } else {
                if (use_fused_e_get_rows) {
                    ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * H_in);
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                              H_in, m.tok_embd_scale, ctx.host_bf16_in.data());
                    ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.e_in);
                } else {
                    ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * H_in,
                                          chunk_bytes, plan->neuron_layout.e_in);
                }
                ctx.neuron_ion.upload(ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * H_in,
                                      chunk_bytes, plan->neuron_layout.h_in);
            }
        }

        // Fill RoPE + Attention mask for all KV domains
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
        auto fill_domains_rm = [&](uint8_t* base_p) {
            for (size_t d = 0; d < domains.size(); ++d) {
                const auto& rl = plan->domain_rope_layouts[d];
                auto* cos_p = reinterpret_cast<float*>(base_p + rl.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base_p + rl.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base_p + rl.mask_off);
                compute_ggml_rope_cos_sin_fast(domains[d].rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
                dom_fill_mask(domains[d], c0, cur_M, dom_buckets[d], mask_p);
            }
        };
        uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_domains_rm(m_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_total_bytes);
            fill_domains_rm(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        // Single 4-core NPU launch!
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (const auto& dom : domains) {
            req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(dom.tag_k_read, 0), 0});
            req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(dom.tag_v_read, 0), 0});
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (plan->includes_lm_head) {
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            fused_lm_ran = true;
        }
        if (plan->includes_post_proj) {
            fused_post_ran = true;
        }
        plan->cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        if (!single_launch) {
            const size_t nbytes = static_cast<size_t>(cur_M) * H_draft * sizeof(uint16_t);
            const uint8_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_out) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.layer_neuron.norm, nbytes);
                std::memcpy(collected_norm_bf16.data() + static_cast<size_t>(c0) * H_draft,
                            m_out + plan->neuron_layout.layer_neuron.norm, nbytes);
            } else {
                ctx.neuron_ion.download(collected_norm_bf16.data() + static_cast<size_t>(c0) * H_draft,
                                        nbytes, plan->neuron_layout.layer_neuron.norm);
            }
        }
    }

    // If non-single-launch (e.g. M > 8 or non-identity inp_out_ids), gather selected norm rows
    // and run post_proj + lm_head on cur_o rows!
    std::vector<uint16_t> sel_norm_bf16;
    const uint32_t cur_o = m.n_outputs;
    if (!single_launch && cur_o > 0 && ((m.post_proj_w && !fused_post_ran) || (m.has_lm_head && !fused_lm_ran))) {
        sel_norm_bf16.assign(static_cast<size_t>(cur_o) * H_draft, 0);
        for (uint32_t oi = 0; oi < cur_o; ++oi) {
            const int32_t tok = m.inp_out_ids ? ctx.host_outids_buf[oi] : static_cast<int32_t>(oi);
            if (tok >= 0 && static_cast<uint32_t>(tok) < m.M) {
                std::memcpy(sel_norm_bf16.data() + static_cast<size_t>(oi) * H_draft,
                            collected_norm_bf16.data() + static_cast<size_t>(tok) * H_draft,
                            H_draft * sizeof(uint16_t));
            }
        }
        const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * H_draft * sizeof(uint16_t), 4096u);
        const size_t post_bytes = m.post_proj_w
                                      ? align_up_sz(static_cast<size_t>(cur_o) * H_in * sizeof(uint16_t), 4096u)
                                      : 0u;
        ensure_ion(ctx.neuron_ion, in_bytes + post_bytes);
        if (m.has_lm_head) {
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * m.draft_vocab_size * sizeof(uint16_t));
        }
        ctx.neuron_ion.upload(sel_norm_bf16.data(), static_cast<size_t>(cur_o) * H_draft * sizeof(uint16_t), 0);

        MultiCoreCmdBuffer hcmd(rt->topology());
        uint16_t hmsg = 0x18;
        auto next_hmsg = [&]() -> uint16_t {
            uint16_t r = hmsg;
            hmsg = static_cast<uint16_t>(0x18 + ((hmsg - 0x18 + 1) & 0x3F));
            return r;
        };
        if (m.post_proj_w) {
            if (post_is_bf16) {
                Bf16MatMulConfig pm;
                pm.M = cur_o; pm.K = H_draft; pm.N = H_in;
                pm.tag_input = kTagActNeuron; pm.offset_input = 0;
                pm.tag_output = kTagActNeuron; pm.offset_output = in_bytes;
                pm.tag_weight = kTagHeadWeights; pm.offset_weight = post_w_off;
                pm.has_bias = (m.post_proj_b != nullptr);
                pm.tag_bias = kTagHeadWeights;
                if (m.post_proj_b) pm.offset_bias = head_wbuf->offset_of(m.post_proj_b);
                pm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, pm);
            } else {
                Dq2MatMulConfig pm;
                pm.M = cur_o; pm.K = H_draft; pm.N = H_in;
                pm.group_size = post_meta.group_size;
                pm.weight_bits = post_meta.weight_bits;
                pm.sym_zp_bf16 = post_meta.sym_zp_bf16;
                pm.tag_input = kTagActNeuron; pm.offset_input = 0;
                pm.tag_output = kTagActNeuron; pm.offset_output = in_bytes;
                pm.tag_weight = kTagHeadWeights; pm.offset_weight = post_w_off;
                pm.tag_scale_zp = kTagHeadWeights; pm.offset_scale_zp = post_q_off;
                pm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, pm);
            }
            last_post_off = in_bytes;
            fused_post_ran = true;
        }
        if (m.has_lm_head) {
            if (lm_is_bf16) {
                Bf16MatMulConfig bm;
                bm.M = cur_o; bm.K = H_draft; bm.N = m.draft_vocab_size;
                bm.tag_input = kTagActNeuron; bm.offset_input = 0;
                bm.tag_output = kTagLogitsOut; bm.offset_output = 0;
                bm.tag_weight = kTagHeadWeights; bm.offset_weight = lm_w_off;
                bm.has_bias = (m.lm_head_b != nullptr);
                bm.tag_bias = kTagHeadWeights;
                if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                bm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, bm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = cur_o; lm.K = H_draft; lm.N = m.draft_vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron; lm.offset_input = 0;
                lm.tag_output = kTagLogitsOut; lm.offset_output = 0;
                lm.tag_weight = kTagHeadWeights; lm.offset_weight = lm_w_off;
                lm.tag_scale_zp = kTagHeadWeights; lm.offset_scale_zp = lm_q_off;
                lm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, lm);
            }
            hcmd.emit_all_cores_barrier(next_hmsg());
            fused_lm_ran = true;
        }
        hcmd.finalize();
        auto hprog = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
        MultiFullnetRequest hreq;
        hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (m.has_lm_head) {
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        hprog.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
    }

    // Materialize h_nextn_tensor and optional h_nextn_dev
    if ((m.h_nextn_tensor != nullptr || m.h_nextn_dev != nullptr) && cur_o > 0) {
        const uint32_t out_h = m.post_proj_w ? H_in : H_draft;
        const uint32_t out_rows = m.post_proj_w ? cur_o : m.M;
        const size_t n_elems = static_cast<size_t>(out_rows) * out_h;
        ctx.host_f32_hnextn.resize(n_elems);
        if (m.post_proj_w && fused_post_ran) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_post_off, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_post_off),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), last_post_off);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else if (single_launch) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_nl.layer_neuron.norm, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_nl.layer_neuron.norm),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), last_nl.layer_neuron.norm);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else {
            bf16_to_f32_vec(collected_norm_bf16.data(), ctx.host_f32_hnextn.data(), n_elems);
        }
        if (m.h_nextn_tensor != nullptr) {
            write_tensor_from_host(m.h_nextn_tensor, ctx.host_f32_hnextn.data(),
                                   n_elems * sizeof(float), /*cache_only=*/true);
        }
        if (m.h_nextn_dev != nullptr && m.h_nextn_dev_idxs != nullptr) {
            const uint32_t idxs_n = static_cast<uint32_t>(std::min<int64_t>(out_rows, ggml_nelements(m.h_nextn_dev_idxs)));
            ctx.host_h_idxs_buf.resize(idxs_n);
            if (read_tensor_to_host(m.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), idxs_n * sizeof(int64_t))) {
                auto* hbuf = m.h_nextn_dev->buffer ? find_buffer(m.h_nextn_dev->buffer) : nullptr;
                const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_dev->ne[1]);
                const uint64_t stride_b = static_cast<uint64_t>(m.h_nextn_dev->nb[1]);
                const size_t row_b = static_cast<size_t>(out_h) * sizeof(float);
                if (hbuf) {
                    const uint64_t boff = hbuf->offset_of(m.h_nextn_dev);
                    uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                    for (uint32_t r = 0; r < idxs_n; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = boff + static_cast<uint64_t>(dst_r) * stride_b;
                        if (hmap) {
                            std::memcpy(hmap + doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * out_h, row_b);
                            hbuf->ion.flush(doff, row_b);
                        } else {
                            hbuf->write_raw(doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * out_h, row_b);
                        }
                    }
                    std::lock_guard<std::mutex> lk(hbuf->mu);
                    hbuf->host_shadows.erase(boff);
                }
            }
        }
    }

    // Materialize logits + TopK + Greedy backend sampling
    if (m.has_lm_head && fused_lm_ran && cur_o > 0) {
        const size_t draft_elems = static_cast<size_t>(cur_o) * m.draft_vocab_size;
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
        if (m.logits_tensor != nullptr && m.logits_tensor->buffer != nullptr) {
            if (auto* lb = find_buffer(m.logits_tensor->buffer)) {
                PendingLogitsEntry pe;
                pe.kind = PendingLogitsKind::ReadyIon;
                pe.backend_ctx = &ctx;
                pe.gen = ctx.pending_logits_gen;
                pe.n_outputs = cur_o;
                pe.hidden_size = H_draft;
                pe.vocab_size = m.draft_vocab_size;
                pe.structural_hash = m.structural_hash;
                const uint64_t loff = lb->offset_of(m.logits_tensor);
                std::lock_guard<std::mutex> lk(lb->mu);
                lb->host_shadows.erase(loff);
                lb->pending_logits[loff] = std::move(pe);
            }
        }
        if (!m.topk_rows.empty()) {
            std::vector<SampleCand> cands;
            std::vector<int32_t> cand_ids;
            std::vector<float> cand_logits;
            for (const auto& tk : m.topk_rows) {
                const uint32_t r = std::min(tk.row_idx, cur_o - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                const size_t k = static_cast<size_t>(std::max<int32_t>(1, tk.k));
                bf16_topk_neon(row_p, m.draft_vocab_size, k, cands);
                cand_ids.resize(cands.size());
                cand_logits.resize(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    cand_ids[i] = cands[i].id;
                    cand_logits[i] = cands[i].logit;
                }
                write_tensor_from_host(tk.candidates_tensor, cand_ids.data(),
                                       cand_ids.size() * sizeof(int32_t), /*cache_only=*/true);
                write_tensor_from_host(tk.logits_tensor, cand_logits.data(),
                                       cand_logits.size() * sizeof(float), /*cache_only=*/true);
            }
        }
        if (!m.sampled_rows.empty()) {
            std::vector<SampleCand> top1;
            for (const auto& tgt : m.sampled_rows) {
                const uint32_t r = std::min(tgt.row_idx, cur_o - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                bf16_topk_neon(row_p, m.draft_vocab_size, 1u, top1);
                int32_t tok = top1.empty() ? 0 : top1[0].id;
                float val = top1.empty() ? 0.0f : top1[0].logit;
                if (tgt.is_temp0_greedy) {
                    if (tgt.candidates) {
                        write_tensor_from_host(tgt.candidates, &tok, sizeof(int32_t), /*cache_only=*/true);
                    }
                    if (tgt.logits_tensor) {
                        write_tensor_from_host(tgt.logits_tensor, &val, sizeof(float), /*cache_only=*/true);
                    }
                    write_tensor_from_host(tgt.token_tensor, &tok, sizeof(int32_t), /*cache_only=*/true);
                } else {
                    if (tgt.candidates && tgt.candidates->type == GGML_TYPE_I32) {
                        const size_t cn = static_cast<size_t>(ggml_nelements(tgt.candidates));
                        std::vector<int32_t> cbuf(cn);
                        if (static_cast<size_t>(tok) < cn &&
                            read_tensor_to_host(tgt.candidates, cbuf.data(), cn * sizeof(int32_t))) {
                            tok = cbuf[static_cast<size_t>(tok)];
                        }
                    }
                    write_tensor_from_host(tgt.token_tensor, &tok, sizeof(int32_t), /*cache_only=*/true);
                }
            }
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
