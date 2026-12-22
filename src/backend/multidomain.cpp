#include "multidomain.hpp"
#include "next_token.hpp"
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

// Generic Multi-Domain Heterogeneous Transformer Executor
// Supports:
//   - Heterogeneous per-layer head_dim / n_kv_heads / ffn_size / RoPE theta & freq_factors
//   - Multiple independent KV caches & buffers (e.g. sliding-window + full attention)
//   - Cross-layer KV sharing (read-only shared-KV layers with skip_kv_write)
//   - Mid-graph dynamic row pruning (2-segment prefill skipping KV-shared suffix on non-output tokens)
//   - Gated per-layer residual input projection (model_proj + proj_norm + zero-ION host tok_embd)
//   - 4-Norm sandwich, unweighted V-RMSNorm, k_eq_v, layer-end scalar out_scale, final logit softcapping
//   - 1-launch B=1..8 batched decode + chunked prefill + DeferredHead + --backend-sampling

bool is_multidomain_llm(const MatchedLlmGraph& g) {
    if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) return true;
    const MatchedLlmLayer* ref_fa = nullptr;
    for (const auto& l : g.layers) {
        if (l.is_gdn) continue;
        if (l.kv_shared) return true;
        if (!ref_fa) {
            ref_fa = &l;
        } else if (l.head_dim != ref_fa->head_dim ||
                   l.n_kv_heads != ref_fa->n_kv_heads ||
                   l.n_heads != ref_fa->n_heads ||
                   l.k_cache->buffer != ref_fa->k_cache->buffer ||
                   l.k_cache->ne[1] != ref_fa->k_cache->ne[1] ||
                   l.kq_mask != ref_fa->kq_mask ||
                   l.rope.mode != ref_fa->rope.mode ||
                   l.rope.n_dims != ref_fa->rope.n_dims ||
                   l.rope.freq_base != ref_fa->rope.freq_base ||
                   l.rope.freq_scale != ref_fa->rope.freq_scale ||
                   l.rope.ext_factor != ref_fa->rope.ext_factor ||
                   l.rope.attn_factor != ref_fa->rope.attn_factor ||
                   l.rope.freq_factors != ref_fa->rope.freq_factors) {
            return true;
        }
    }
    return false;
}

ggml_status execute_matched_multidomain_llm_graph(BackendContext& ctx,
                                                              const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify all layers are FA (no GDN mixed with multi-domain tags) and share wbuf0
    for (const auto& l : g.layers) {
        if (l.is_gdn || l.is_moe || l.is_hc) return GGML_STATUS_FAILED;
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // ------------------------------------------------------------------------
    // 1. Discover distinct KV / RoPE / Mask domains (up to 2 domains fit in 26 tags for B=1..8)
    // ------------------------------------------------------------------------
    struct KvDomain {
        BufferContext* kv_buf = nullptr;
        const ggml_tensor* k_cache_buf_owner = nullptr;
        uint32_t max_seq = 0;
        uint32_t n_kv_streams = 1;
        uint32_t n_kv_heads = 0;
        uint32_t head_dim = 0;
        uint32_t rotary_dim = 0;
        uint64_t kv_stream_bytes = 0;
        RopeOpSpec rope;
        RopeFreqTable rope_table;
        std::vector<float> freq_factors;
        bool has_owner = false;
        const MatchedLlmLayer* owner_layer = nullptr;
        const MatchedLlmLayer* shared_layer = nullptr;
        std::vector<int64_t> k_idxs;
        bool has_full_mask = false;
        uint32_t full_mask_cols = 0;
        std::vector<uint16_t> full_mask_f16;
        bool has_full_kv_rows = false;
        uint32_t full_kv_rows_slices = 1;
        std::vector<int32_t> full_kv_rows;
        bool has_pruned_mask = false;
        uint32_t pruned_mask_cols = 0;
        std::vector<uint16_t> pruned_mask_f16;
        bool has_pruned_kv_rows = false;
        uint32_t pruned_kv_rows_slices = 1;
        std::vector<int32_t> pruned_kv_rows;
        std::vector<int64_t> pruned_k_idxs;
    };

    std::vector<KvDomain> domains;
    std::vector<uint32_t> layer_domain(g.layers.size(), 0u);
    uint32_t max_ffn = 0, max_n_heads = 0, max_n_kv_heads = 0, max_head_dim = 0;
    bool any_attn_gate = false, any_sep_attn_gate = false;

    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_n_heads = std::max(max_n_heads, l.n_heads);
        max_n_kv_heads = std::max(max_n_kv_heads, l.n_kv_heads);
        max_head_dim = std::max(max_head_dim, l.head_dim);
        any_attn_gate |= l.attn_output_gate;
        any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);

        BufferContext* lkv = find_buffer(l.k_cache->buffer);
        if (!lkv) return GGML_STATUS_FAILED;
        const uint32_t l_max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
        const uint32_t l_n_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));

        const uint32_t l_rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
        int found = -1;
        for (size_t d = 0; d < domains.size(); ++d) {
            const bool mask_compat =
                l.kv_shared || !domains[d].has_owner || domains[d].owner_layer->kq_mask == l.kq_mask;
            if (domains[d].kv_buf == lkv &&
                domains[d].max_seq == l_max_seq &&
                domains[d].n_kv_heads == l.n_kv_heads &&
                domains[d].head_dim == l.head_dim &&
                domains[d].rotary_dim == l_rdim &&
                domains[d].rope.mode == l.rope.mode &&
                domains[d].rope.freq_base == l.rope.freq_base &&
                domains[d].rope.freq_scale == l.rope.freq_scale &&
                domains[d].rope.ext_factor == l.rope.ext_factor &&
                domains[d].rope.attn_factor == l.rope.attn_factor &&
                domains[d].rope.freq_factors == l.rope.freq_factors &&
                mask_compat) {
                found = static_cast<int>(d);
                break;
            }
        }
        if (found < 0) {
            KvDomain dom;
            dom.kv_buf = lkv;
            dom.max_seq = l_max_seq;
            dom.n_kv_streams = l_n_streams;
            dom.n_kv_heads = l.n_kv_heads;
            dom.head_dim = l.head_dim;
            dom.rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            dom.kv_stream_bytes = static_cast<uint64_t>(l.n_kv_heads) * l_max_seq * l.head_dim * 2ULL;
            dom.rope = l.rope;
            found = static_cast<int>(domains.size());
            domains.push_back(std::move(dom));
        }
        layer_domain[i] = static_cast<uint32_t>(found);
        auto& dom = domains[static_cast<size_t>(found)];
        if (!l.kv_shared && !dom.owner_layer) {
            dom.has_owner = true;
            dom.owner_layer = &l;
        } else if (l.kv_shared && !dom.shared_layer) {
            dom.shared_layer = &l;
        }
    }
    if (domains.empty() || domains.size() > 2u) return GGML_STATUS_FAILED;

    // Register head-major KV cache layouts once per distinct KV buffer
    for (auto& dom : domains) {
        std::lock_guard<std::mutex> lk(dom.kv_buf->mu);
        if (dom.kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_bytes = static_cast<uint64_t>(dom.n_kv_streams) * dom.kv_stream_bytes;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.kv_shared || layer_domain[i] >= domains.size() ||
                    domains[layer_domain[i]].kv_buf != dom.kv_buf) {
                    continue;
                }
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = dom.kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = static_cast<uint32_t>(kt->ne[1]);
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = static_cast<uint32_t>(std::max<int64_t>(1, kt->ne[2]));
                    dom.kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read RoPE positions [g.M] (or 4*g.M for M-RoPE)
    const MatchedLlmLayer& ref_pos_layer = domains[0].owner_layer ? *domains[0].owner_layer : g.layers[0];
    const bool mrope_used = (ref_pos_layer.rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(ref_pos_layer.rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }

    // Read optional prune_ids & inp_prune_keep & inp_out_ids
    std::vector<int32_t> prune_ids_host;
    bool prune_is_identity = (g.prune_ids == nullptr);
    const uint32_t post_prune_M = (g.prune_ids != nullptr) ? g.post_prune_M : g.M;
    if (g.prune_ids != nullptr && post_prune_M > 0) {
        prune_ids_host.resize(post_prune_M);
        if (!read_tensor_to_host(g.prune_ids, prune_ids_host.data(), post_prune_M * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        prune_is_identity = (post_prune_M == g.M);
        if (prune_is_identity) {
            for (uint32_t i = 0; i < g.M; ++i) {
                if (prune_ids_host[i] != static_cast<int32_t>(i)) {
                    prune_is_identity = false;
                    break;
                }
            }
        }
    } else if (g.prune_ids != nullptr && post_prune_M == 0) {
        prune_is_identity = false;
    }

    std::vector<int32_t> prune_keep_host;
    bool keep_is_identity = (g.inp_prune_keep == nullptr);
    if (g.inp_prune_keep != nullptr && g.n_outputs > 0) {
        prune_keep_host.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_prune_keep, prune_keep_host.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        keep_is_identity = (g.n_outputs == post_prune_M);
        if (keep_is_identity) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (prune_keep_host[i] != static_cast<int32_t>(i)) {
                    keep_is_identity = false;
                    break;
                }
            }
        }
    }

    ctx.host_outids_buf.clear();
    bool outids_identity = (g.inp_out_ids == nullptr) || (g.n_outputs == g.M);
    if (g.inp_out_ids != nullptr && g.n_outputs > 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Read per-domain k_idxs, masks, kv_rows, and RoPE freq tables
    bool all_unified_kv = true;
    uint32_t graph_fa_streams = 1u;
    for (auto& dom : domains) {
        if (dom.n_kv_streams > 1u) {
            all_unified_kv = false;
            const MatchedLlmLayer* ref_l = dom.owner_layer ? dom.owner_layer : dom.shared_layer;
            if (ref_l) graph_fa_streams = std::max(graph_fa_streams, ref_l->fa_n_streams);
        }
        const float* ff_ptr = nullptr;
        if (dom.rope.freq_factors != nullptr) {
            size_t ff_n = static_cast<size_t>(ggml_nelements(dom.rope.freq_factors));
            dom.freq_factors.resize(ff_n);
            if (!read_tensor_to_host(dom.rope.freq_factors, dom.freq_factors.data(), ff_n * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            ff_ptr = dom.freq_factors.data();
        }
        build_rope_freq_table(dom.rope, ff_ptr, dom.head_dim, dom.rope_table);

        if (dom.has_owner && dom.owner_layer) {
            dom.k_idxs.resize(g.M);
            if (!read_tensor_to_host(dom.owner_layer->k_idxs, dom.k_idxs.data(), g.M * sizeof(int64_t))) {
                return GGML_STATUS_FAILED;
            }
            for (uint32_t m = 0; m < g.M; ++m) {
                if (dom.k_idxs[m] < 0 ||
                    static_cast<uint64_t>(dom.k_idxs[m]) >= static_cast<uint64_t>(dom.max_seq) * dom.n_kv_streams) {
                    return GGML_STATUS_FAILED;
                }
            }
            if (dom.owner_layer->kq_mask != nullptr) {
                dom.has_full_mask = true;
                dom.full_mask_cols = static_cast<uint32_t>(dom.owner_layer->kq_mask->ne[0]);
                const size_t ne = static_cast<size_t>(dom.full_mask_cols) * g.M;
                dom.full_mask_f16.resize(ne);
                if (!read_tensor_to_host(dom.owner_layer->kq_mask, dom.full_mask_f16.data(), ne * sizeof(uint16_t))) {
                    return GGML_STATUS_FAILED;
                }
            }
            if (dom.owner_layer->kv_rows != nullptr) {
                dom.has_full_kv_rows = true;
                dom.full_kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, dom.owner_layer->kv_rows->ne[1]));
                const size_t ne = static_cast<size_t>(dom.owner_layer->kv_rows->ne[0]) * dom.full_kv_rows_slices;
                dom.full_kv_rows.resize(ne);
                if (!read_tensor_to_host(dom.owner_layer->kv_rows, dom.full_kv_rows.data(), ne * sizeof(int32_t))) {
                    return GGML_STATUS_FAILED;
                }
            }
        }
        if (dom.shared_layer && post_prune_M > 0) {
            const ggml_tensor* smask = dom.shared_layer->kq_mask;
            if (smask != nullptr && (!dom.owner_layer || smask != dom.owner_layer->kq_mask)) {
                dom.has_pruned_mask = true;
                dom.pruned_mask_cols = static_cast<uint32_t>(smask->ne[0]);
                const size_t ne = static_cast<size_t>(dom.pruned_mask_cols) * post_prune_M;
                dom.pruned_mask_f16.resize(ne);
                if (!read_tensor_to_host(smask, dom.pruned_mask_f16.data(), ne * sizeof(uint16_t))) {
                    return GGML_STATUS_FAILED;
                }
            }
            const ggml_tensor* srows = dom.shared_layer->kv_rows;
            if (srows != nullptr) {
                dom.has_pruned_kv_rows = true;
                dom.pruned_kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, srows->ne[1]));
                const size_t ne = static_cast<size_t>(srows->ne[0]) * dom.pruned_kv_rows_slices;
                dom.pruned_kv_rows.resize(ne);
                if (!read_tensor_to_host(srows, dom.pruned_kv_rows.data(), ne * sizeof(int32_t))) {
                    return GGML_STATUS_FAILED;
                }
            }
            if (!dom.k_idxs.empty() && !prune_ids_host.empty()) {
                dom.pruned_k_idxs.resize(post_prune_M);
                for (uint32_t p = 0; p < post_prune_M; ++p) {
                    const uint32_t src_i = std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(0, prune_ids_host[p])), g.M - 1u);
                    dom.pruned_k_idxs[p] = dom.k_idxs[src_i];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Pack any F32/F16 auxiliary PLE projection weights into ONE cached BF16 ION buffer (Tag 16)
    // ------------------------------------------------------------------------
    std::unordered_map<const ggml_tensor*, uint64_t> aux_bf16_offs;
    uint64_t aux_bf16_base = 0;
    {
        std::vector<const ggml_tensor*> aux_list;
        auto maybe_add_aux = [&](const ggml_tensor* t) {
            if (t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16)) {
                aux_list.push_back(t);
            }
        };
        if (g.has_gated_ple) {
            maybe_add_aux(g.gated_ple_model_proj_w);
            for (const auto& l : g.layers) {
                if (l.has_gated_ple) {
                    maybe_add_aux(l.gated_ple_gate_w);
                    maybe_add_aux(l.gated_ple_proj_w);
                }
            }
        }
        if (!aux_list.empty()) {
            uint64_t total_aux = 0;
            for (const ggml_tensor* t : aux_list) {
                aux_bf16_offs[t] = total_aux;
                total_aux += align_up_sz(static_cast<size_t>(ggml_nelements(t)) * sizeof(uint16_t), 4096u);
            }
            const uint64_t pack_key = 0x504C454200000000ULL ^ g.structural_hash;
            std::lock_guard<std::mutex> lk(wbuf0->mu);
            auto it = wbuf0->transposed_conv_w.find(pack_key);
            if (it == wbuf0->transposed_conv_w.end()) {
                IonBuffer packed = rt->alloc_ion(total_aux);
                std::vector<float> tmp_f32;
                std::vector<uint16_t> tmp_bf16;
                for (const ggml_tensor* t : aux_list) {
                    const size_t ne = static_cast<size_t>(ggml_nelements(t));
                    tmp_bf16.resize(ne);
                    if (t->type == GGML_TYPE_F32) {
                        tmp_f32.resize(ne);
                        wbuf0->read_raw(wbuf0->offset_of(t), tmp_f32.data(), ne * sizeof(float));
                        f32_to_bf16_vec(tmp_f32.data(), tmp_bf16.data(), ne);
                    } else {
                        std::vector<uint16_t> tmp_f16(ne);
                        wbuf0->read_raw(wbuf0->offset_of(t), tmp_f16.data(), ne * sizeof(uint16_t));
                        for (size_t k = 0; k < ne; ++k) {
                            tmp_bf16[k] = f32_to_bf16(ggml_fp16_to_fp32(tmp_f16[k]));
                        }
                    }
                    packed.upload(tmp_bf16.data(), ne * sizeof(uint16_t), aux_bf16_offs[t]);
                }
                aux_bf16_base = packed.device_addr();
                wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed));
            } else {
                aux_bf16_base = it->second.device_addr();
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. Prepare host token embeddings & zero-ION per-layer token embeddings
    // ------------------------------------------------------------------------
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_get_rows) {
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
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
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    GgmlType ple_embd_gt{};
    std::vector<int32_t> ple_tok_ids_host;
    bool ple_tok_broadcast_1 = false;
    const uint32_t ple_total_dim = g.has_gated_ple
                                       ? (static_cast<uint32_t>(g.layers.size()) * g.gated_ple_dim)
                                       : 0u;
    if (g.has_gated_ple) {
        if (!g.gated_ple_tok_embd_w || !g.gated_ple_tok_embd_ids ||
            !(g.gated_ple_tok_embd_w->buffer == nullptr || ggml_backend_buffer_is_host(g.gated_ple_tok_embd_w->buffer)) ||
            g.gated_ple_tok_embd_w->data == nullptr || !ggml_is_contiguous(g.gated_ple_tok_embd_w) ||
            !map_ggml_embd_type(g.gated_ple_tok_embd_w->type, ple_embd_gt)) {
            return GGML_STATUS_FAILED;
        }
        const size_t n_ple_ids = static_cast<size_t>(ggml_nelements(g.gated_ple_tok_embd_ids));
        if (n_ple_ids != 1u && n_ple_ids != g.M) return GGML_STATUS_FAILED;
        ple_tok_broadcast_1 = (n_ple_ids == 1u);
        ple_tok_ids_host.resize(n_ple_ids);
        if (!read_tensor_to_host(g.gated_ple_tok_embd_ids, ple_tok_ids_host.data(), n_ple_ids * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    auto upload_ple_tok_rows = [&](const NeuronLayout& nl, const std::vector<uint32_t>& tok_list) {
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
    };

    auto upload_hidden_rows = [&](const NeuronLayout& nl, const std::vector<uint32_t>& tok_list) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t total_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        std::vector<int32_t> ids;
        if (use_fused_get_rows) {
            ids.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ids[i] = tok_ids_ptr[tok_list[i]];
        }
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            auto* dst = reinterpret_cast<uint16_t*>(m_neu + nl.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, ids.data(), cur_M,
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
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, ids.data(), cur_M,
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
    };

    // Resolve any head weight (quantized DQ2 or native BF16)
    auto resolve_head_w = [&](uint64_t& w_off, uint64_t& q_off, uint32_t& bits,
                              uint32_t& gs, uint16_t& sym_zp) -> bool {
        if (g.lm_head_w->type == GGML_TYPE_BF16) {
            w_off = wbuf0->offset_of(g.lm_head_w);
            q_off = 0;
            bits = 16u;
            gs = 32u;
            sym_zp = 0;
            return true;
        }
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return false;
        w_off = hmeta.w_offset;
        q_off = hmeta.q_offset;
        bits = hmeta.weight_bits;
        gs = hmeta.group_size;
        sym_zp = hmeta.sym_zp_bf16;
        return true;
    };

    // ------------------------------------------------------------------------
    // 4. Multi-Domain Plan Builder (caches compiled MultiCoreCmdBuffers by domain geometry + buckets)
    // ------------------------------------------------------------------------
    static constexpr uint8_t kDomReadTags[2] = {5u, 6u};
    static constexpr uint8_t kDomSingleWriteTags[2] = {7u, 8u};
    static constexpr uint8_t kDomUnifiedWriteTags[2][8] = {
        {22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u},
        {7u,  8u,  11u, 13u, 14u, 15u, 17u, 18u},
    };
    static constexpr uint8_t kDomMsReadTags[2][4] = {
        {5u, 19u, 20u, 21u},
        {6u, 26u, 27u, 28u},
    };
    static constexpr uint8_t kDomMsWriteTags[2][4] = {
        {22u, 23u, 24u, 25u},
        {7u,  8u,  11u, 13u},
    };

    struct MultiDomainPlanReq {
        size_t layer_begin = 0;
        size_t layer_end = 0;
        uint32_t cur_M = 1;
        uint32_t fa_n_streams = 1;
        bool per_token_write = false;
        bool per_stream_read = false;
        bool use_stride_read = false;
        bool include_ple_prologue = false;
        bool include_head = false;
        std::vector<uint32_t> dom_kv_buckets;
        std::vector<std::vector<KvWriteRun>> dom_write_runs;
    };

    auto build_md_plan = [&](const MultiDomainPlanReq& mreq) -> CachedLlmPlan {
        CachedLlmPlan plan;
        const bool fused_glu = ctx.opt_fused_swiglu &&
            std::all_of(g.layers.begin() + static_cast<ptrdiff_t>(mreq.layer_begin),
                        g.layers.begin() + static_cast<ptrdiff_t>(mreq.layer_end),
                        [](const auto& l) {
                            return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                                   ggml_is_quantized(l.w_up->type);
                        });
        NeuronLayout nlayout = plan_neuron_layout(
            mreq.cur_M, g.hidden_size, max_ffn,
            max_n_heads ? max_n_heads : 8u,
            max_n_kv_heads ? max_n_kv_heads : 1u,
            max_head_dim ? max_head_dim : 256u,
            any_attn_gate,
            /*gdn=*/0u, 0u, 0u,
            /*allocate_gate_up=*/!fused_glu,
            any_sep_attn_gate,
            g.has_gated_ple ? g.gated_ple_dim : 0u,
            g.has_gated_ple ? static_cast<uint32_t>(g.layers.size()) : 0u);

        // Pack all domains' RopeMaskLayouts sequentially inside Tag 10
        plan.domain_rope_layouts.resize(domains.size());
        uint64_t rope_cursor = 0;
        for (size_t d = 0; d < domains.size(); ++d) {
            RopeMaskLayout rl = plan_rope_mask_layout(mreq.cur_M, domains[d].rotary_dim, mreq.dom_kv_buckets[d]);
            rl.cos_off += rope_cursor;
            rl.sin_off += rope_cursor;
            rl.mask_off += rope_cursor;
            if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
            plan.domain_rope_layouts[d] = rl;
            rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
        }
        plan.total_rope_bytes = rope_cursor;
        plan.rope_layout = plan.domain_rope_layouts[0];

        std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
        MultiCoreCmdBuffer ple_cmd(rt->topology());
        MultiCoreCmdBuffer embd_norm_cmd(rt->topology());
        if (mreq.layer_begin == 0 && g.has_embd_norm) {
            RmsNormConfig en;
            en.M = mreq.cur_M;
            en.hidden = g.hidden_size;
            en.eps = g.embd_norm_eps;
            en.has_weight = false;
            en.tag_input = kTagActNeuron;
            en.tag_output = kTagActNeuron;
            en.offset_input = nlayout.hidden;
            en.offset_output = nlayout.hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = 0x18;
            emit_rmsnorm_4core(embd_norm_cmd, en);
            embd_norm_cmd.finalize();
            cmd_ptrs.push_back(&embd_norm_cmd);
        }

        if (mreq.include_ple_prologue && g.has_gated_ple) {
            GatedPlePrologueConfig pcfg;
            pcfg.M = mreq.cur_M;
            pcfg.hidden_size = g.hidden_size;
            pcfg.ple_dim = g.gated_ple_dim;
            pcfg.n_layers = static_cast<uint32_t>(g.layers.size());
            pcfg.proj_eps = g.gated_ple_proj_norm_eps;
            pcfg.proj_norm_scale = g.gated_ple_proj_norm_scale;
            pcfg.tag_act = kTagActNeuron;
            pcfg.offset_hidden = nlayout.hidden;
            pcfg.offset_ple_tok_embd = nlayout.ple_tok_embd;
            pcfg.offset_ple_inp = nlayout.ple_inp;
            pcfg.tag_norm_w = kTagLayerWeights;
            pcfg.offset_norm_w = wbuf0->offset_of(g.gated_ple_proj_norm_w);
            const ggml_tensor* mpw = g.gated_ple_model_proj_w;
            if (mpw->type == GGML_TYPE_BF16) {
                pcfg.proj_bits = 16u;
                pcfg.tag_proj_w = kTagLayerWeights;
                pcfg.offset_proj_w = wbuf0->offset_of(mpw);
            } else if (aux_bf16_offs.count(mpw)) {
                pcfg.proj_bits = 16u;
                pcfg.tag_proj_w = 16u;
                pcfg.offset_proj_w = aux_bf16_offs.at(mpw);
            } else {
                BufferContext* tb = nullptr;
                RepackedTensorInfo mi;
                if (!resolve_weight_meta(mpw, tb, mi)) {
                    throw std::runtime_error("cv84x6-ggml: missing gated PLE model_proj meta");
                }
                pcfg.proj_bits = mi.weight_bits;
                pcfg.group_size = mi.group_size;
                pcfg.proj_sym_zp = mi.sym_zp_bf16;
                pcfg.tag_proj_w = kTagLayerWeights;
                pcfg.tag_proj_q = kTagLayerWeights;
                pcfg.offset_proj_w = mi.w_offset;
                pcfg.offset_proj_q = mi.q_offset;
            }
            uint16_t pmsg = 0x18;
            emit_gated_ple_prologue_4core(ple_cmd, pcfg, pmsg);
            ple_cmd.finalize();
            cmd_ptrs.push_back(&ple_cmd);
        }

        const size_t layer_cmd_base = cmd_ptrs.size();
        std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
        std::vector<detail::LayerBindings> bindings;
        bindings.reserve(mreq.layer_end - mreq.layer_begin);

        auto bind_any_w = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                              uint32_t& bits, uint16_t& sym_zp, uint32_t& gs, uint8_t& out_tag) {
            out_tag = kTagLayerWeights;
            if (t->type == GGML_TYPE_BF16) {
                ow = wbuf0->offset_of(t);
                oq = 0;
                bits = 16u;
                sym_zp = 0;
                return;
            }
            auto it_aux = aux_bf16_offs.find(t);
            if (it_aux != aux_bf16_offs.end()) {
                ow = it_aux->second;
                oq = 0;
                bits = 16u;
                sym_zp = 0;
                out_tag = 16u;
                return;
            }
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            if (!resolve_weight_meta(t, tb, mi)) {
                throw std::runtime_error("cv84x6-ggml: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            gs = mi.group_size;
        };

        for (size_t i = mreq.layer_begin; i < mreq.layer_end; ++i) {
            const auto& l = g.layers[i];
            const uint32_t d = layer_domain[i];
            const auto& dom = domains[d];

            LayerQuantSpec qs;
            LayerWeightOffsets woff;
            woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
            woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
            if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
            if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
            if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);

            uint8_t dummy_tag = kTagLayerWeights;
            bind_any_w(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, qs.group_size, dummy_tag);
            if (l.attn_output_gate && l.attn_gate_w != nullptr) {
                bind_any_w(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                           qs.attn_gate_bits, qs.attn_gate_sym_zp, qs.group_size, dummy_tag);
                if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
            }
            if (!l.kv_shared) {
                bind_any_w(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, qs.group_size, dummy_tag);
                if (!l.k_eq_v) {
                    bind_any_w(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, qs.group_size, dummy_tag);
                }
            }
            bind_any_w(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, qs.group_size, dummy_tag);
            bind_any_w(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, qs.group_size, dummy_tag);
            bind_any_w(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, qs.group_size, dummy_tag);
            bind_any_w(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, qs.group_size, dummy_tag);

            uint8_t ple_gate_tag = kTagLayerWeights;
            uint8_t ple_proj_tag = kTagLayerWeights;
            if (l.has_gated_ple) {
                bind_any_w(l.gated_ple_gate_w, woff.ple_gate_w, woff.ple_gate_q,
                           qs.ple_gate_bits, qs.ple_gate_sym_zp, qs.group_size, ple_gate_tag);
                bind_any_w(l.gated_ple_proj_w, woff.ple_proj_w, woff.ple_proj_q,
                           qs.ple_proj_bits, qs.ple_proj_sym_zp, qs.group_size, ple_proj_tag);
                woff.ple_post_norm_w = wbuf0->offset_of(l.gated_ple_post_norm_w);
                woff.ple_inp_off = static_cast<uint64_t>(l.gated_ple_slice_idx) * g.gated_ple_dim * 2ULL;
            }

            if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
            if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
            if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
            if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
            if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

            TransformerLayerConfig tcfg;
            tcfg.M = mreq.cur_M;
            tcfg.kv_bucket = mreq.dom_kv_buckets[d];
            tcfg.max_seq = dom.max_seq;
            tcfg.hidden_size = g.hidden_size;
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
            tcfg.has_v_norm = l.has_v_norm;
            tcfg.v_norm_eps = l.v_norm_eps;
            tcfg.k_eq_v = l.k_eq_v;
            tcfg.fa_skip_kv_write = l.kv_shared;
            tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
            tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
            tcfg.has_out_scale = (l.out_scale != nullptr);
            tcfg.ffn_glu_act = l.ffn_glu_act;
            tcfg.has_q_bias = (l.wq_b != nullptr);
            tcfg.has_k_bias = (l.wk_b != nullptr);
            tcfg.has_v_bias = (l.wv_b != nullptr);
            tcfg.has_o_bias = (l.wo_b != nullptr);
            tcfg.attn_output_gate = l.attn_output_gate;
            tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
            tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
            tcfg.has_gated_ple = l.has_gated_ple;
            tcfg.ple_dim = g.gated_ple_dim;
            tcfg.ple_total_dim = ple_total_dim;
            tcfg.ple_glu_act = l.gated_ple_glu_act;
            tcfg.ple_gate_tag = ple_gate_tag;
            tcfg.ple_proj_tag = ple_proj_tag;

            tcfg.fa_n_streams = mreq.fa_n_streams;
            tcfg.fa_per_token_kv_write = mreq.per_token_write && !l.kv_shared;
            tcfg.fa_per_stream_kv_read = mreq.per_stream_read;
            tcfg.fa_kv_read_stream_stride = (mreq.use_stride_read && dom.n_kv_streams > 1u) ? dom.kv_stream_bytes : 0ULL;
            tcfg.fa_tag_kv_k_read = kDomReadTags[d];
            tcfg.fa_tag_kv_v_read = kDomReadTags[d];
            tcfg.fa_tag_kv_k_write = kDomSingleWriteTags[d];
            tcfg.fa_tag_kv_v_write = kDomSingleWriteTags[d];
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                tcfg.fa_kv_read_tags[s] = (mreq.per_stream_read && s < 4u)
                                              ? kDomMsReadTags[d][s]
                                              : kDomReadTags[d];
                tcfg.fa_kv_write_tags[s] = mreq.per_stream_read
                                               ? ((s < 4u) ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d])
                                               : kDomUnifiedWriteTags[d][s];
            }
            if (!l.kv_shared && d < mreq.dom_write_runs.size()) {
                tcfg.fa_kv_write_runs = mreq.dom_write_runs[d];
            }

            tcfg.use_multi_proj = ctx.opt_multi_proj;
            tcfg.use_fused_swiglu = fused_glu;
            tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
            tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
            tcfg.quant = qs;
            tcfg.neuron = nlayout;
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
            auto lb = detail::LayerBindings::attention(woff, kv_k_off, kv_v_off);
            if (l.has_gated_ple && ple_gate_tag != kTagLayerWeights) {
                lb.set(PatchRole::Weight, ple_gate_tag, woff.ple_gate_w, kSlotGatedPleGateProj);
            }
            if (l.has_gated_ple && ple_proj_tag != kTagLayerWeights) {
                lb.set(PatchRole::Weight, ple_proj_tag, woff.ple_proj_w, kSlotGatedPleProj);
            }
            bindings.push_back(std::move(lb));
        }

        g_thread_pool().parallel_for(pending.size(), 1, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                pending[i]->code = detail::jit_layer_part_4core(
                    pending[i]->cfg, LayerPart::Whole, rt->num_cores(), rt->core_start());
            }
        });

        MultiCoreCmdBuffer head_cmd(rt->topology());
        if (mreq.include_head && g.has_output_norm && g.has_lm_head) {
            uint64_t hw_off = 0, hq_off = 0;
            uint32_t hbits = 4, hgs = 32;
            uint16_t hzp = 0;
            if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) {
                throw std::runtime_error("cv84x6-ggml: missing lm_head meta");
            }
            OutputHeadConfig hc;
            hc.M = mreq.cur_M;
            hc.hidden_size = g.hidden_size;
            hc.vocab_size = g.vocab_size;
            hc.lm_head_bits = hbits;
            hc.group_size = hgs;
            hc.lm_head_sym_zp = hzp;
            hc.rms_eps = g.output_norm_eps;
            hc.has_output_bias = (g.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = nlayout.hidden;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = nlayout.norm;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
            hc.offset_lm_head_w = hw_off;
            hc.offset_lm_head_q = hq_off;
            if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_softcap = g.logit_softcap;
            head_cmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            cmd_ptrs.push_back(&head_cmd);
        }

        plan.cmd = detail::StaticProgram::upload_groups(
            *rt, cmd_ptrs, ctx.opt_mmap_ion, g_thread_pool(),
            [&](size_t idx, const CoreCmdStream& core, uint8_t* gdma) {
                if (idx >= layer_cmd_base && (idx - layer_cmd_base) < bindings.size()) {
                    bindings[idx - layer_cmd_base].apply(core, gdma);
                }
            });
        plan.neuron_layout = nlayout;
        plan.chunk_M = mreq.cur_M;
        plan.kv_bucket = mreq.dom_kv_buckets[0];
        plan.includes_head = mreq.include_head && g.has_output_norm && g.has_lm_head;
        plan.n_groups = static_cast<uint32_t>(cmd_ptrs.size());
        return plan;
    };

    // Helper: fill Tag 10 rope_mask_ion for ALL domains
    auto fill_all_domains_rope_mask = [&](const CachedLlmPlan& plan,
                                          const int32_t* pos_ptr,
                                          const std::vector<uint32_t>& tok_list,
                                          uint32_t cur_M,
                                          const std::vector<uint32_t>& dom_buckets,
                                          bool use_pruned_masks) {
        auto fill_into = [&](uint8_t* base_buf) {
            for (size_t d = 0; d < domains.size(); ++d) {
                const auto& dom = domains[d];
                const auto& rl = plan.domain_rope_layouts[d];
                auto* cos_p = reinterpret_cast<float*>(base_buf + rl.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base_buf + rl.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base_buf + rl.mask_off);
                compute_ggml_rope_cos_sin_fast(dom.rope_table, pos_ptr, cur_M, cos_p, sin_p);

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
    };

    auto compute_dom_buckets = [&](const std::vector<uint32_t>& tok_list, bool use_pruned_masks,
                                   bool use_256_align) -> std::vector<uint32_t> {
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
    };

    // Invalidate prior unconsumed lazy logits
    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;

    NextTokenRows nextn{ctx, g, wbuf0};
    auto run_sampling_if_needed = [&](const uint16_t* bf16_logits_ptr) {
        if (!g.sampling_tail.valid || !g.sampling_tail.sampled_token) return;
        execute_bf16_sampling_chain(ctx, g, bf16_logits_ptr, g.vocab_size);
    };
    auto finish_greedy_rows = [&](uint32_t n_rows_avail, uint32_t vocab) {
        if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
        const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
        const uint16_t* logits_base = nullptr;
        const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped) {
            ctx.logits_ion.invalidate(0, total_bf16_bytes);
            logits_base = mapped;
        } else {
            ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
            logits_base = ctx.host_bf16_out.data();
        }
        for (const auto& sr : g.sampled_rows) {
            const uint32_t r = std::min(sr.row_idx, n_rows_avail - 1u);
            const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
            uint32_t best = argmax_bf16_neon(row_ptr, vocab);
            int32_t tok = static_cast<int32_t>(best);
            float max_logit = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
            if (sr.is_temp0_greedy) {
                if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), true);
            } else if (sr.candidates) {
                size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) && best < nc) {
                    tok = cands[best];
                }
            }
            if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            ctx.stats.backend_argmax_hits++;
        }
    };

    // ------------------------------------------------------------------------
    // 5. FAST 1-LAUNCH BATCHED DECODE PATH (M = 1..8, unified KV or <=4 streams)
    // ------------------------------------------------------------------------
    bool all_write_shifts_aligned = true;
    for (const auto& dom : domains) {
        if (!dom.has_owner) continue;
        for (uint32_t m = 0; m < g.M; ++m) {
            const uint32_t strm = static_cast<uint32_t>(dom.k_idxs[m] / dom.max_seq);
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[m] % dom.max_seq);
            const uint64_t ws = static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            if ((ws & 255ULL) != 0ULL) all_write_shifts_aligned = false;
        }
    }
    bool decode_streams_identity = !all_unified_kv && (graph_fa_streams == g.M) &&
                                   (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams);
    if (decode_streams_identity) {
        for (const auto& dom : domains) {
            if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
            for (uint32_t s = 0; s < g.M; ++s) {
                if (static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) != s) {
                    decode_streams_identity = false;
                    break;
                }
            }
            if (!decode_streams_identity) break;
        }
    }
    const bool eligible_md_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (all_unified_kv || (graph_fa_streams == g.M && (decode_streams_identity || g.M <= 4u))) &&
        all_write_shifts_aligned &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M &&
        outids_identity && prune_is_identity && keep_is_identity;

    if (eligible_md_decode) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        const auto dom_bkts = compute_dom_buckets(all_toks, /*use_pruned_masks=*/false, /*use_256_align=*/false);
        const bool use_stride_read = !all_unified_kv && decode_streams_identity;
        const bool per_stream_read = !all_unified_kv && !use_stride_read;
        const bool per_token_write = (g.M > 1u);

        uint64_t plan_key = g.structural_hash ^ 0x4D444543ULL;
        plan_key ^= (static_cast<uint64_t>(g.M) << 32);
        plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
        plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
        plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
        for (size_t d = 0; d < domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        }

        CachedLlmPlan* plan = nullptr;
        auto it = ctx.decode_plans.find(plan_key);
        if (it != ctx.decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.decode_plans.size() >= BackendContext::kMaxDecodePlans && !ctx.decode_lru.empty()) {
                uint64_t evict = ctx.decode_lru.front();
                ctx.decode_lru.pop_front();
                ctx.decode_plans.erase(evict);
            }
            MultiDomainPlanReq mreq;
            mreq.layer_begin = 0;
            mreq.layer_end = g.layers.size();
            mreq.cur_M = g.M;
            mreq.fa_n_streams = g.M;
            mreq.per_token_write = per_token_write;
            mreq.per_stream_read = per_stream_read;
            mreq.use_stride_read = use_stride_read;
            mreq.include_ple_prologue = g.has_gated_ple;
            mreq.include_head = true;
            mreq.dom_kv_buckets = dom_bkts;
            auto ins = ctx.decode_plans.emplace(plan_key, build_md_plan(mreq));
            ctx.decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));

        upload_hidden_rows(plan->neuron_layout, all_toks);
        upload_ple_tok_rows(plan->neuron_layout, all_toks);
        fill_all_domains_rope_mask(*plan, ctx.host_pos_buf.data(), all_toks, g.M, dom_bkts, false);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (per_stream_read) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        req.inputs.push_back({wb, make_tagged_addr(kDomMsWriteTags[d][s], 0), 0});
                    }
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    if (per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            const uint32_t strm = (dom.n_kv_streams > 1u)
                                                      ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                                      : 0u;
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                            const uint64_t wb = dom.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            req.inputs.push_back({wb, make_tagged_addr(kDomUnifiedWriteTags[d][s], 0), 0});
                        }
                    } else {
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        req.inputs.push_back({wb, make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                    }
                }
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (aux_bf16_base != 0) {
            req.inputs.push_back({aux_bf16_base, make_tagged_addr(16u, 0), 0});
        }
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        plan->cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        nextn.publish(plan->neuron_layout);

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.logit_softcap = g.logit_softcap;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), g.M - 1u);
            const size_t row_off = static_cast<size_t>(r) * g.vocab_size;
            const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                : nullptr;
            if (mapped_logits) {
                ctx.logits_ion.invalidate(row_off * sizeof(uint16_t), row_bytes);
                run_sampling_if_needed(mapped_logits + row_off);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off * sizeof(uint16_t));
                run_sampling_if_needed(ctx.host_bf16_out.data());
            }
        } else if (!g.sampled_rows.empty()) {
            finish_greedy_rows(g.M, g.vocab_size);
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // 6. GENERAL PREFILL PATH (1-Segment Unified OR 2-Segment Mid-Graph Prune-Shared!)
    // ------------------------------------------------------------------------
    bool prefill_use_stride_read = false;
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
        if (!prefill_use_stride_read && graph_fa_streams > 4u) return GGML_STATUS_FAILED;
    }

    const bool do_2seg_prune = (g.prune_before_layer > 0 &&
                                static_cast<size_t>(g.prune_before_layer) < g.layers.size() &&
                                !prune_is_identity);
    const size_t seg1_end = do_2seg_prune ? static_cast<size_t>(g.prune_before_layer) : g.layers.size();

    const bool need_h_nextn_all = (g.h_nextn_dev != nullptr);
    const bool want_all_outputs = (!do_2seg_prune && g.inp_out_ids == nullptr && g.inp_prune_keep == nullptr) || need_h_nextn_all;

    std::vector<uint16_t> pruned_hidden_bf16;
    std::vector<uint16_t> pruned_ple_inp_bf16;
    if (do_2seg_prune && post_prune_M > 0) {
        pruned_hidden_bf16.assign(static_cast<size_t>(post_prune_M) * g.hidden_size, 0);
        if (g.has_gated_ple) {
            pruned_ple_inp_bf16.assign(static_cast<size_t>(post_prune_M) * ple_total_dim, 0);
        }
    }
    if ((g.has_output_norm || g.has_lm_head) && (g.n_outputs > 0 || want_all_outputs)) {
        const uint32_t collect_rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    auto lookup_or_build_md_prefill = [&](uint64_t plan_key, const MultiDomainPlanReq& mreq,
                                          bool use_lru) -> CachedLlmPlan* {
        if (use_lru) {
            auto it = ctx.prefill_plans.find(plan_key);
            if (it != ctx.prefill_plans.end()) {
                ctx.stats.plan_cache_hits++;
                return &it->second;
            }
            ctx.stats.plan_cache_misses++;
            if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                uint64_t evict = ctx.prefill_lru.front();
                ctx.prefill_lru.pop_front();
                ctx.prefill_plans.erase(evict);
            }
            auto ins = ctx.prefill_plans.emplace(plan_key, build_md_plan(mreq));
            ctx.prefill_lru.push_back(plan_key);
            return &ins.first->second;
        }
        if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
            ctx.stats.plan_cache_hits++;
            return &ctx.tail_prefill_plan;
        }
        ctx.stats.plan_cache_misses++;
        ctx.tail_prefill_plan = build_md_plan(mreq);
        ctx.tail_prefill_key = plan_key;
        return &ctx.tail_prefill_plan;
    };

    // Segment 1: layers [0 .. seg1_end) on all g.M input tokens (chunked)
    const uint32_t chunk_cap = all_unified_kv ? 256u : std::max<uint32_t>(1u, 256u / graph_fa_streams);
    const uint32_t total_steps = all_unified_kv ? g.M : (g.M / graph_fa_streams);
    for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
        const uint32_t cur_tps = std::min(chunk_cap, total_steps - c0);
        const uint32_t cur_M = all_unified_kv ? cur_tps : (graph_fa_streams * cur_tps);
        std::vector<uint32_t> tok_list;
        tok_list.reserve(cur_M);
        if (all_unified_kv) {
            for (uint32_t i = 0; i < cur_M; ++i) tok_list.push_back(c0 + i);
        } else {
            const uint32_t tps_total = g.M / graph_fa_streams;
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) tok_list.push_back(s * tps_total + c0 + i);
            }
        }

        const auto dom_bkts = compute_dom_buckets(tok_list, /*use_pruned_masks=*/false, /*use_256_align=*/all_unified_kv);
        std::vector<std::vector<KvWriteRun>> dom_runs(domains.size());
        bool all_single_contig = all_unified_kv;
        for (size_t d = 0; d < domains.size(); ++d) {
            if (!domains[d].has_owner) continue;
            if (all_unified_kv) {
                auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return domains[d].k_idxs[tok_list[i]];
                });
                const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * domains[d].head_dim * 2ULL);
                if (runs.size() == 1u && (ws0 & 255ULL) == 0ULL) {
                    // Single contiguous aligned write: use shifted write tag!
                } else {
                    all_single_contig = false;
                    dom_runs[d] = std::move(runs);
                }
            }
        }
        // If any domain needs explicit write_runs, pass explicit write_runs for all owning domains
        if (all_unified_kv && !all_single_contig) {
            for (size_t d = 0; d < domains.size(); ++d) {
                if (!domains[d].has_owner || !dom_runs[d].empty()) continue;
                dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return domains[d].k_idxs[tok_list[i]];
                });
            }
        }

        uint64_t plan_key = g.structural_hash ^ 0x4D505231ULL;
        plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(seg1_end) << 44);
        plan_key ^= (static_cast<uint64_t>(all_unified_kv ? 0u : graph_fa_streams) << 52);
        plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 56);
        for (size_t d = 0; d < domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            for (const auto& r : dom_runs[d]) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        MultiDomainPlanReq mreq;
        mreq.layer_begin = 0;
        mreq.layer_end = seg1_end;
        mreq.cur_M = cur_M;
        mreq.fa_n_streams = all_unified_kv ? 1u : graph_fa_streams;
        mreq.per_token_write = (!all_unified_kv && graph_fa_streams > 1u);
        mreq.per_stream_read = (!all_unified_kv && !prefill_use_stride_read);
        mreq.use_stride_read = (!all_unified_kv && prefill_use_stride_read);
        mreq.include_ple_prologue = g.has_gated_ple;
        mreq.include_head = false;
        mreq.dom_kv_buckets = dom_bkts;
        mreq.dom_write_runs = dom_runs;

        const bool use_lru = (all_single_contig && cur_tps == chunk_cap);
        CachedLlmPlan* plan = lookup_or_build_md_prefill(plan_key, mreq, use_lru);

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes);
        upload_hidden_rows(plan->neuron_layout, tok_list);
        upload_ple_tok_rows(plan->neuron_layout, tok_list);

        std::vector<int32_t> chunk_pos(mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = tok_list[idx];
            if (!mrope_used) {
                chunk_pos[idx] = ctx.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
            }
        }
        fill_all_domains_rope_mask(*plan, chunk_pos.data(), tok_list, cur_M, dom_bkts, false);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dom = domains[d];
            if (!all_unified_kv && prefill_use_stride_read) {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint32_t tps_total = g.M / graph_fa_streams;
                    for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                        const uint32_t t0 = s * tps_total + c0;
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
                for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                    const uint32_t t0 = s * tps_total + c0;
                    const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = (graph_fa_streams > 1u) ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d];
                        req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(kDomReadTags[d], 0), 0});
                if (dom.has_owner) {
                    const uint64_t w_shift = all_single_contig
                                                 ? (static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq) * dom.head_dim * 2ULL)
                                                 : 0ULL;
                    req.inputs.push_back({dom.kv_buf->base_addr + w_shift, make_tagged_addr(kDomSingleWriteTags[d], 0), 0});
                }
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

        // Collect outputs from Segment 1
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        auto download_row = [&](uint64_t base_off, uint32_t local_idx, size_t row_b, void* dst) {
            const uint64_t off = base_off + static_cast<uint64_t>(local_idx) * row_b;
            if (m_neu) {
                ctx.neuron_ion.invalidate(off, row_b);
                std::memcpy(dst, m_neu + off, row_b);
            } else {
                ctx.neuron_ion.download(dst, row_b, off);
            }
        };

        if (do_2seg_prune) {
            if (post_prune_M > 0) {
                const size_t ple_row_bytes = static_cast<size_t>(ple_total_dim) * sizeof(uint16_t);
                for (uint32_t p = 0; p < post_prune_M; ++p) {
                    const int32_t tgt = prune_ids_host[p];
                    for (uint32_t local = 0; local < cur_M; ++local) {
                        if (static_cast<int32_t>(tok_list[local]) == tgt) {
                            download_row(plan->neuron_layout.hidden, local, h_row_bytes,
                                         pruned_hidden_bf16.data() + static_cast<size_t>(p) * g.hidden_size);
                            if (g.has_gated_ple) {
                                download_row(plan->neuron_layout.ple_inp, local, ple_row_bytes,
                                             pruned_ple_inp_bf16.data() + static_cast<size_t>(p) * ple_total_dim);
                            }
                            break;
                        }
                    }
                }
            }
        } else if ((g.has_output_norm || g.has_lm_head) && !ctx.pending_hidden_bf16.empty()) {
            if (want_all_outputs) {
                for (uint32_t local = 0; local < cur_M; ++local) {
                    download_row(plan->neuron_layout.hidden, local, h_row_bytes,
                                 ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[local]) * g.hidden_size);
                }
            } else {
                const auto& sel_ids = !prune_keep_host.empty() ? prune_keep_host : ctx.host_outids_buf;
                for (uint32_t oi = 0; oi < g.n_outputs && oi < sel_ids.size(); ++oi) {
                    const int32_t tgt = sel_ids[oi];
                    for (uint32_t local = 0; local < cur_M; ++local) {
                        if (static_cast<int32_t>(tok_list[local]) == tgt) {
                            download_row(plan->neuron_layout.hidden, local, h_row_bytes,
                                         ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size);
                            break;
                        }
                    }
                }
            }
        }
    }

    // Segment 2: layers [prune_before_layer .. L) on ONLY post_prune_M tokens (all KV-shared read-only!)
    if (do_2seg_prune && post_prune_M > 0) {
        const uint32_t seg2_streams = all_unified_kv ? 1u : graph_fa_streams;
        const uint32_t seg2_tps_total = post_prune_M / seg2_streams;
        const uint32_t seg2_cap = all_unified_kv ? 256u : std::max<uint32_t>(1u, 256u / seg2_streams);
        std::vector<uint16_t> seg2_out_bf16(static_cast<size_t>(post_prune_M) * g.hidden_size, 0);

        for (uint32_t p0 = 0; p0 < seg2_tps_total; p0 += seg2_cap) {
            const uint32_t cur_tps = std::min(seg2_cap, seg2_tps_total - p0);
            const uint32_t cur_M = seg2_streams * cur_tps;
            std::vector<uint32_t> p_list;
            p_list.reserve(cur_M);
            for (uint32_t s = 0; s < seg2_streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) p_list.push_back(s * seg2_tps_total + p0 + i);
            }

            const auto dom_bkts = compute_dom_buckets(p_list, /*use_pruned_masks=*/true, /*use_256_align=*/false);

            uint64_t plan_key = g.structural_hash ^ 0x4D505232ULL;
            plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(seg1_end) << 44);
            plan_key ^= (static_cast<uint64_t>(all_unified_kv ? 0u : seg2_streams) << 52);
            plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 56);
            for (size_t d = 0; d < domains.size(); ++d) {
                plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            }

            MultiDomainPlanReq mreq;
            mreq.layer_begin = seg1_end;
            mreq.layer_end = g.layers.size();
            mreq.cur_M = cur_M;
            mreq.fa_n_streams = seg2_streams;
            mreq.per_token_write = false;
            mreq.per_stream_read = (!all_unified_kv && !prefill_use_stride_read);
            mreq.use_stride_read = (!all_unified_kv && prefill_use_stride_read);
            mreq.include_ple_prologue = false;
            mreq.include_head = false;
            mreq.dom_kv_buckets = dom_bkts;

            CachedLlmPlan* plan = lookup_or_build_md_prefill(plan_key, mreq, /*use_lru=*/(cur_M <= 8u));
            ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes);

            // Upload pruned hidden + pruned ple_inp rows for p_list
            const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
            const size_t ple_row_bytes = static_cast<size_t>(ple_total_dim) * sizeof(uint16_t);
            uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    const uint32_t p = p_list[idx];
                    std::memcpy(m_neu + plan->neuron_layout.hidden + static_cast<size_t>(idx) * h_row_bytes,
                                pruned_hidden_bf16.data() + static_cast<size_t>(p) * g.hidden_size, h_row_bytes);
                    if (g.has_gated_ple) {
                        std::memcpy(m_neu + plan->neuron_layout.ple_inp + static_cast<size_t>(idx) * ple_row_bytes,
                                    pruned_ple_inp_bf16.data() + static_cast<size_t>(p) * ple_total_dim, ple_row_bytes);
                    }
                }
                ctx.neuron_ion.flush(plan->neuron_layout.hidden, static_cast<size_t>(cur_M) * h_row_bytes);
                if (g.has_gated_ple) {
                    ctx.neuron_ion.flush(plan->neuron_layout.ple_inp, static_cast<size_t>(cur_M) * ple_row_bytes);
                }
            } else {
                std::vector<uint16_t> h_tmp(static_cast<size_t>(cur_M) * g.hidden_size);
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(h_tmp.data() + static_cast<size_t>(idx) * g.hidden_size,
                                pruned_hidden_bf16.data() + static_cast<size_t>(p_list[idx]) * g.hidden_size, h_row_bytes);
                }
                ctx.neuron_ion.upload(h_tmp.data(), h_tmp.size() * sizeof(uint16_t), plan->neuron_layout.hidden);
                if (g.has_gated_ple) {
                    std::vector<uint16_t> p_tmp(static_cast<size_t>(cur_M) * ple_total_dim);
                    for (uint32_t idx = 0; idx < cur_M; ++idx) {
                        std::memcpy(p_tmp.data() + static_cast<size_t>(idx) * ple_total_dim,
                                    pruned_ple_inp_bf16.data() + static_cast<size_t>(p_list[idx]) * ple_total_dim, ple_row_bytes);
                    }
                    ctx.neuron_ion.upload(p_tmp.data(), p_tmp.size() * sizeof(uint16_t), plan->neuron_layout.ple_inp);
                }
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
                    for (uint32_t s = 0; s < seg2_streams; ++s) {
                        const uint32_t orig_m = std::min<uint32_t>(
                            static_cast<uint32_t>(std::max<int32_t>(0, prune_ids_host[s * seg2_tps_total + p0])), g.M - 1u);
                        const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[orig_m] / dom.max_seq) : s;
                        const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                        req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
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

    // ------------------------------------------------------------------------
    // 7. Output Head (DeferredHead / ReadyIon / h_nextn_dev / --backend-sampling)
    // ------------------------------------------------------------------------
    nextn.prefill(need_h_nextn_all);
    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        uint64_t hw_off = 0, hq_off = 0;
        uint32_t hbits = 4, hgs = 32;
        uint16_t hzp = 0;
        if (!resolve_head_w(hw_off, hq_off, hbits, hgs, hzp)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hw_off;
        pe.lm_head_q_off = hq_off;
        pe.lm_head_bits = hbits;
        pe.lm_head_gs = hgs;
        pe.lm_head_sym_zp = hzp;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_softcap = g.logit_softcap;

        const bool want_single_tail =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr && g.n_outputs >= 1u && g.n_outputs <= 256u);
        const bool want_multi_rows =
            (!want_single_tail && !g.sampled_rows.empty() && g.n_outputs >= 1u && g.n_outputs <= 256u);
        if (want_single_tail || want_multi_rows) {
            const uint32_t cur_o = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t));
            const uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;
            if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = cur_o;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hbits;
                hc.group_size = hgs;
                hc.lm_head_sym_zp = hzp;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hw_off;
                hc.offset_lm_head_q = hq_off;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = cur_o;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (want_single_tail) {
                const uint32_t r = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), cur_o - 1u);
                const size_t row_off = static_cast<size_t>(r) * g.vocab_size;
                const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
                const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                    ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                    : nullptr;
                if (mapped_logits) {
                    ctx.logits_ion.invalidate(row_off * sizeof(uint16_t), row_bytes);
                    run_sampling_if_needed(mapped_logits + row_off);
                } else {
                    ctx.host_bf16_out.resize(g.vocab_size);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off * sizeof(uint16_t));
                    run_sampling_if_needed(ctx.host_bf16_out.data());
                }
            } else {
                finish_greedy_rows(cur_o, g.vocab_size);
            }
            pe.kind = PendingLogitsKind::ReadyIon;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        } else {
            ctx.pending_head_unconsumed = true;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
