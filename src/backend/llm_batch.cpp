#include "llm_batch.hpp"
#include "conversion.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <mutex>

namespace cv84x6::backend {

void LlmBatch::observe(const MatchedLlmLayer& l) {
    if (l.is_gdn) {
        ++n_gdn_layers;
        if (!first_gdn) first_gdn = &l;
        if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
        gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
    } else {
        if (!first_fa) first_fa = &l;
        if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
    }
}

bool LlmBatch::prepare_attention(BackendContext& ctx, const MatchedLlmGraph& g) {
    if (!first_fa || !kv_buf) return false;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return false;

    max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once so llama-server --cache-ram prompt-cache save/restore works!
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_tensor_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const auto& l : g.layers) {
                if (l.is_gdn) continue;
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_tensor_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = max_seq;
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = n_kv_streams;
                    kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read k_idxs [M] I64 (supports multi-stream, unified-KV, and non-contiguous mixed batches!)
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return false;
    }
    for (uint32_t m = 0; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[m]) >= static_cast<uint64_t>(max_seq) * n_kv_streams) {
            return false;
        }
    }

    mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return false;
    }
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return false;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Read kq_mask (and optional kv_rows) from llama.cpp for exact multi-seq / CB masking!
    has_kq_mask = (first_fa->kq_mask != nullptr);
    has_kv_rows = (first_fa->kv_rows != nullptr);
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(first_fa->kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * g.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(first_fa->kq_mask, ctx.host_mask_f16.data(),
                                 mask_elems * sizeof(uint16_t))) {
            return false;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->kv_rows->ne[1]));
        if (first_fa->kv_rows->ne[0] != mask_cols || g.M % kv_rows_slices) return false;
        const size_t r_elems = static_cast<size_t>(first_fa->kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(first_fa->kv_rows, ctx.host_kv_rows_buf.data(),
                                 r_elems * sizeof(int32_t))) {
            return false;
        }
    }
    shifted = n_kv_streams == 1u && !env_flag("CV84X6_NO_KV_CHRONO") &&
        kv_buf->remember_positions(max_seq, ctx.host_kidxs_buf, ctx.host_pos_buf);

    mask_view.emplace(ctx.host_kidxs_buf.data(),
                      has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                      has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                      max_seq, mask_cols, g.M, kv_rows_slices);
    return true;
}

void LlmBatch::mirror_attention_from(BackendContext& dst_ctx, const BackendContext& src_ctx,
                                     const LlmBatch& src, const MatchedLlmGraph& g) {
    max_seq = src.max_seq;
    n_kv_streams = src.n_kv_streams;
    kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;
    mrope_used = src.mrope_used;
    has_kq_mask = src.has_kq_mask;
    has_kv_rows = src.has_kv_rows;
    mask_cols = src.mask_cols;
    kv_rows_slices = src.kv_rows_slices;
    shifted = src.shifted;
    dst_ctx.host_kidxs_buf = src_ctx.host_kidxs_buf;
    dst_ctx.host_pos_buf = src_ctx.host_pos_buf;
    if (src.freq_factors_ptr) {
        dst_ctx.host_freq_factors = src_ctx.host_freq_factors;
        freq_factors_ptr = dst_ctx.host_freq_factors.data();
    } else {
        freq_factors_ptr = nullptr;
    }
    if (has_kv_rows) dst_ctx.host_kv_rows_buf = src_ctx.host_kv_rows_buf;
    mask_view.emplace(dst_ctx.host_kidxs_buf.data(),
                      has_kq_mask ? src_ctx.host_mask_f16.data() : nullptr,
                      has_kv_rows ? dst_ctx.host_kv_rows_buf.data() : nullptr,
                      max_seq, mask_cols, g.M, kv_rows_slices);
}

bool LlmEmbeddings::prepare(BackendContext& ctx, const MatchedLlmGraph& g) {
    use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    if (use_fused_get_rows) {
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return false;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        ctx.host_bf16_in.resize(inp_elems);
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return false;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }
    return true;
}

bool LlmBatch::prepare_outputs(BackendContext& ctx, const MatchedLlmGraph& g) {
    // Dispatch has already staged this request before the CPU prefix. Only
    // the identity selection can use a decode plan that emits every row.
    outids_identity = (g.n_outputs == g.M);
    if (g.inp_out_ids) {
        if (ctx.host_outids_buf.size() != g.n_outputs) return false;
        // For M=N=1 the only in-range row is zero.
        if (outids_identity && g.n_outputs > 1) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (static_cast<uint32_t>(ctx.host_outids_buf[i]) != i) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Stream decomposition for FA
    graph_fa_streams = (n_kv_streams > 1u) ? first_fa->fa_n_streams : 1u;
    graph_fa_tps = g.M / std::max<uint32_t>(1u, graph_fa_streams);
    if (graph_fa_streams * graph_fa_tps != g.M) return false;
    return true;
}

void LlmBatch::prepare_rope(BackendContext& ctx, uint32_t rotary_dim) {
    half_R = rotary_dim / 2u;
    if (ctx.opt_incr_rope) {
        if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
            build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
        }
    }
}

uint32_t LlmBatch::last_active_kv(const std::vector<uint32_t>& tokens) const {
    return mask().last(tokens.size(), [&](size_t i) { return tokens[i]; });
}

void LlmBatch::fill_mask(const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) const {
    for (size_t i = 0; i < tokens.size(); ++i) mask().fill(tokens[i], bucket, out + i * bucket);
}

void LlmBatch::upload_wy(BackendContext& ctx, const NeuronLayout& layout) const {
    if (n_gdn_layers == 0) return;
    detail::stage_gdn_wy_constants(
        ctx.cached_gdn_wy_bytes, layout.gdn_wy_const,
        [&](const void* src, size_t bytes, uint64_t off) {
            ctx.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
        });
}

bool LlmBatch::equal_streams(const BackendContext& ctx) const {
    bool is_equal_multistream = (n_kv_streams > 1u && graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
    if (is_equal_multistream) {
        for (uint32_t s = 0; s < graph_fa_streams; ++s) {
            const int64_t k0 = ctx.host_kidxs_buf[s * graph_fa_tps];
            const uint32_t strm0 = static_cast<uint32_t>(k0 / max_seq);
            for (uint32_t ii = 1; ii < graph_fa_tps; ++ii) {
                const int64_t ki = ctx.host_kidxs_buf[s * graph_fa_tps + ii];
                if (ki != k0 + static_cast<int64_t>(ii) || static_cast<uint32_t>(ki / max_seq) != strm0) {
                    is_equal_multistream = false;
                    break;
                }
            }
            if (!is_equal_multistream) break;
        }
    }
    return is_equal_multistream;
}

} // namespace cv84x6::backend
