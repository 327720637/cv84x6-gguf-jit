#include "multidomain.hpp"
#include "multidomain_request.hpp"
#include "conversion.hpp"
#include "sequence.hpp"

#include <algorithm>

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
    if (g.has_parallel_dense_moe) return true;
    if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) return true;
    bool any_attn_gate = false;
    const MatchedLlmLayer* ref_fa = nullptr;
    for (const auto& l : g.layers) {
        if (l.is_gdn || l.is_shortconv) continue;
        if (l.kv_shared || !l.has_rope) return true;
        any_attn_gate |= l.attn_output_gate;
        if (!ref_fa) {
            ref_fa = &l;
        } else if (l.head_dim != ref_fa->head_dim ||
                   l.n_kv_heads != ref_fa->n_kv_heads ||
                   l.n_heads != ref_fa->n_heads ||
                   l.k_cache->buffer != ref_fa->k_cache->buffer ||
                   l.k_cache->ne[1] != ref_fa->k_cache->ne[1] ||
                   l.kq_mask != ref_fa->kq_mask ||
                   l.has_rope != ref_fa->has_rope ||
                   l.rope.mode != ref_fa->rope.mode ||
                   l.rope.n_dims != ref_fa->rope.n_dims ||
                   l.rope.freq_base != ref_fa->rope.freq_base ||
                   l.rope.freq_scale != ref_fa->rope.freq_scale ||
                   l.rope.ext_factor != ref_fa->rope.ext_factor ||
                   l.rope.attn_factor != ref_fa->rope.attn_factor ||
                   l.rope.n_ctx_orig != ref_fa->rope.n_ctx_orig ||
                   l.rope.beta_fast != ref_fa->rope.beta_fast ||
                   l.rope.beta_slow != ref_fa->rope.beta_slow ||
                   l.rope.freq_factors != ref_fa->rope.freq_factors) {
            return true;
        }
    }
    if (g.has_embd_norm && any_attn_gate && !g.has_shortconv && !g.has_moe && !g.has_hc) return true;
    return false;
}

bool is_multidomain_moe_llm(const MatchedLlmGraph& g) {
    if (!g.has_moe || g.has_shortconv || g.has_hc || g.has_linear_hc) return false;
    for (const auto& l : g.layers) {
        if (l.is_gdn || l.is_gdp || l.is_shortconv) return false;
    }
    return is_multidomain_llm(g);
}

ggml_status execute_matched_multidomain_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;
    MultiDomainRequest request{ctx, g, rt, wbuf0};
    if (!request.discover()) return GGML_STATUS_FAILED;
    if (!request.prepare_masks()) return GGML_STATUS_FAILED;
    if (!request.stage_inputs()) return GGML_STATUS_FAILED;
    ctx.begin_logits_generation();
    return request.run();
}

bool MultiDomainRequest::discover() {
    // Verify all layers are FA (no GDN/ShortConv/HC mixed with multi-domain tags) and share wbuf0
    for (const auto& l : g.layers) {
        if (l.is_gdn || l.is_shortconv || l.is_hc) return false;
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
        if (l.is_parallel_dense_moe) {
            if (!l.parallel_moe.dense_down_w || !l.parallel_moe.moe.down_exps_w) return false;
            if (l.parallel_moe.dense_down_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
            if (l.parallel_moe.moe.down_exps_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
        } else if (l.is_moe) {
            if (!l.moe.down_exps_w || l.moe.down_exps_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
        } else {
            if (!l.w_down || l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return false;
        }
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return false;
    }

    if (g.has_parallel_dense_moe || g.has_moe) {
        pmoe_w.resize(g.layers.size());
        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& l = g.layers[i];
            if (!l.is_parallel_dense_moe && !l.is_moe) continue;
            const auto& moe = l.is_parallel_dense_moe ? l.parallel_moe.moe : l.moe;
            if (!resolve_moe_layer_weights(l, wbuf0, pmoe_w[i])) return false;
            max_ffn_exp = std::max(max_ffn_exp, moe.ffn_exp_size);
            max_top_k = std::max(max_top_k, moe.top_k);
            max_experts = std::max(max_experts, moe.n_experts);
            if (!pmoe_w[i].gate_sliced.enabled() || !pmoe_w[i].up_sliced.enabled() ||
                !pmoe_w[i].down_sliced.enabled()) {
                all_pmoe_sliced = false;
            }
        }
        pmoe_aux = &ensure_moe_aux_pack(wbuf0, *rt, g);
    }

    layer_domain.resize(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_n_heads = std::max(max_n_heads, l.n_heads);
        max_n_kv_heads = std::max(max_n_kv_heads, l.n_kv_heads);
        max_head_dim = std::max(max_head_dim, l.head_dim);
        any_attn_gate |= l.attn_output_gate;
        any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
        any_fused_qkv |= (l.wqkv != nullptr);

        BufferContext* lkv = find_buffer(l.k_cache->buffer);
        if (!lkv) return false;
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
                domains[d].has_rope == l.has_rope &&
                (!l.has_rope || (
                    domains[d].rope.mode == l.rope.mode &&
                    domains[d].rope.freq_base == l.rope.freq_base &&
                    domains[d].rope.freq_scale == l.rope.freq_scale &&
                    domains[d].rope.ext_factor == l.rope.ext_factor &&
                    domains[d].rope.attn_factor == l.rope.attn_factor &&
                    domains[d].rope.n_ctx_orig == l.rope.n_ctx_orig &&
                    domains[d].rope.beta_fast == l.rope.beta_fast &&
                    domains[d].rope.beta_slow == l.rope.beta_slow &&
                    domains[d].rope.freq_factors == l.rope.freq_factors)) &&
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
            dom.has_rope = l.has_rope;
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
    if (domains.empty() || domains.size() > 2u) return false;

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
    return true;
}

bool MultiDomainRequest::prepare_masks() {
    const MatchedLlmLayer* ref_pos_layer = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && l.has_rope && l.rope.pos != nullptr) {
            ref_pos_layer = &l;
            break;
        }
    }
    if (ref_pos_layer) {
        mrope_used = (ref_pos_layer->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
        const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
        ctx.host_pos_buf.resize(pos_elems);
        if (!read_tensor_to_host(ref_pos_layer->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
            return false;
        }
    } else {
        mrope_used = false;
        ctx.host_pos_buf.assign(g.M, 0);
    }

    // Read optional prune_ids & inp_prune_keep & inp_out_ids
    if (g.prune_ids != nullptr && post_prune_M > 0) {
        prune_ids_host.resize(post_prune_M);
        if (!read_tensor_to_host(g.prune_ids, prune_ids_host.data(), post_prune_M * sizeof(int32_t))) {
            return false;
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

    if (g.inp_prune_keep != nullptr && g.n_outputs > 0) {
        prune_keep_host.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_prune_keep, prune_keep_host.data(), g.n_outputs * sizeof(int32_t))) {
            return false;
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
    if (g.inp_out_ids != nullptr && g.n_outputs > 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return false;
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
    for (auto& dom : domains) {
        if (dom.n_kv_streams > 1u) {
            all_unified_kv = false;
            const MatchedLlmLayer* ref_l = dom.owner_layer ? dom.owner_layer : dom.shared_layer;
            if (ref_l) graph_fa_streams = std::max(graph_fa_streams, ref_l->fa_n_streams);
        }
        if (dom.has_rope) {
            const float* ff_ptr = nullptr;
            if (dom.rope.freq_factors != nullptr) {
                size_t ff_n = static_cast<size_t>(ggml_nelements(dom.rope.freq_factors));
                dom.freq_factors.resize(ff_n);
                if (!read_tensor_to_host(dom.rope.freq_factors, dom.freq_factors.data(), ff_n * sizeof(float))) {
                    return false;
                }
                ff_ptr = dom.freq_factors.data();
            }
            build_rope_freq_table(dom.rope, ff_ptr, dom.head_dim, dom.rope_table);
        }

        if (dom.has_owner && dom.owner_layer) {
            dom.k_idxs.resize(g.M);
            if (!read_tensor_to_host(dom.owner_layer->k_idxs, dom.k_idxs.data(), g.M * sizeof(int64_t))) {
                return false;
            }
            for (uint32_t m = 0; m < g.M; ++m) {
                if (dom.k_idxs[m] < 0 ||
                    static_cast<uint64_t>(dom.k_idxs[m]) >= static_cast<uint64_t>(dom.max_seq) * dom.n_kv_streams) {
                    return false;
                }
            }
            if (dom.owner_layer->kq_mask != nullptr) {
                dom.has_full_mask = true;
                dom.full_mask_cols = static_cast<uint32_t>(dom.owner_layer->kq_mask->ne[0]);
                const size_t ne = static_cast<size_t>(dom.full_mask_cols) * g.M;
                dom.full_mask_f16.resize(ne);
                if (!read_tensor_to_host(dom.owner_layer->kq_mask, dom.full_mask_f16.data(), ne * sizeof(uint16_t))) {
                    return false;
                }
            }
            if (dom.owner_layer->kv_rows != nullptr) {
                dom.has_full_kv_rows = true;
                dom.full_kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, dom.owner_layer->kv_rows->ne[1]));
                const size_t ne = static_cast<size_t>(dom.owner_layer->kv_rows->ne[0]) * dom.full_kv_rows_slices;
                dom.full_kv_rows.resize(ne);
                if (!read_tensor_to_host(dom.owner_layer->kv_rows, dom.full_kv_rows.data(), ne * sizeof(int32_t))) {
                    return false;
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
                    return false;
                }
            }
            const ggml_tensor* srows = dom.shared_layer->kv_rows;
            if (srows != nullptr) {
                dom.has_pruned_kv_rows = true;
                dom.pruned_kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, srows->ne[1]));
                const size_t ne = static_cast<size_t>(srows->ne[0]) * dom.pruned_kv_rows_slices;
                dom.pruned_kv_rows.resize(ne);
                if (!read_tensor_to_host(srows, dom.pruned_kv_rows.data(), ne * sizeof(int32_t))) {
                    return false;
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
    return true;
}

bool MultiDomainRequest::stage_inputs() {
    // ------------------------------------------------------------------------
    // 2. Pack any F32/F16 auxiliary PLE projection weights into ONE cached BF16 ION buffer (Tag 16)
    // ------------------------------------------------------------------------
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
    if (!ctx.use_stage_in_ion && !input.prepare(ctx, g)) return false;
    if (g.has_gated_ple) {
        if (!g.gated_ple_tok_embd_w || !g.gated_ple_tok_embd_ids ||
            !(g.gated_ple_tok_embd_w->buffer == nullptr || ggml_backend_buffer_is_host(g.gated_ple_tok_embd_w->buffer)) ||
            g.gated_ple_tok_embd_w->data == nullptr || !ggml_is_contiguous(g.gated_ple_tok_embd_w) ||
            !map_ggml_embd_type(g.gated_ple_tok_embd_w->type, ple_embd_gt)) {
            return false;
        }
        const size_t n_ple_ids = static_cast<size_t>(ggml_nelements(g.gated_ple_tok_embd_ids));
        if (n_ple_ids != 1u && n_ple_ids != g.M) return false;
        ple_tok_broadcast_1 = (n_ple_ids == 1u);
        ple_tok_ids_host.resize(n_ple_ids);
        if (!read_tensor_to_host(g.gated_ple_tok_embd_ids, ple_tok_ids_host.data(), n_ple_ids * sizeof(int32_t))) {
            return false;
        }
    }
    return true;
}

ggml_status MultiDomainRequest::run() {
    if (g.has_parallel_dense_moe || g.has_moe) {
        return run_parallel_moe();
    }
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
    const bool has_head = g.has_output_norm && g.has_lm_head;
    const bool eligible_md_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (all_unified_kv || (graph_fa_streams == g.M && (decode_streams_identity || g.M <= 4u))) &&
        all_write_shifts_aligned &&
        (has_head || ctx.stage_output_keep_in_ion) &&
        (!has_head || g.n_outputs == g.M) &&
        outids_identity && prune_is_identity && keep_is_identity;
    return eligible_md_decode ? decode(decode_streams_identity) : prefill();
}

ggml_status MultiDomainRequest::decode(bool decode_streams_identity) {
    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    const auto dom_bkts = compute_dom_buckets(all_toks, /*use_pruned_masks=*/false, /*use_256_align=*/false);
    const bool use_stride_read = !all_unified_kv && decode_streams_identity;
    const bool per_stream_read = !all_unified_kv && !use_stride_read;
    const bool per_token_write = (g.M > 1u);

    const bool include_embd_norm = !ctx.use_stage_in_ion && g.has_embd_norm && input.use_fused_get_rows;
    const bool include_head = !ctx.stage_output_keep_in_ion && g.has_output_norm && g.has_lm_head;
    uint64_t plan_key = g.structural_hash ^ 0x4D444543ULL;
    plan_key ^= (static_cast<uint64_t>(g.M) << 32);
    plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
    plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
    plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
    plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 51);
    plan_key ^= (static_cast<uint64_t>(include_head ? 1u : 0u) << 52);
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
        mreq.include_embd_norm = include_embd_norm;
        mreq.include_ple_prologue = g.has_gated_ple;
        mreq.include_head = include_head;
        mreq.dom_kv_buckets = dom_bkts;
        auto ins = ctx.decode_plans.emplace(plan_key, build_md_plan(mreq));
        ctx.decode_lru.push_back(plan_key);
        plan = &ins.first->second;
    }

    ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    if (include_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t), BackendContext::ScratchPolicy::AttentionOnly);
    }

    upload_hidden_rows(plan->neuron_layout, all_toks);
    upload_ple_tok_rows(plan->neuron_layout, all_toks);
    fill_all_domains_rope_mask(*plan, ctx.host_pos_buf.data(), all_toks, g.M, dom_bkts, false);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dom = domains[d];
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = (dom.n_kv_streams > 1u)
                                          ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s)
                                          : 0u;
                const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                req.inputs.push_back({rb, make_tagged_addr(kDomMsReadTags[d][s], 0), 0});
                if (dom.has_owner) {
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                    const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    const uint8_t wtag = per_token_write ? kDomMsWriteTags[d][s] : kDomSingleWriteTags[d];
                    req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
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
    if (include_head) {
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    plan->cmd.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    nextn.publish(plan->neuron_layout);

    PendingLogitsEntry pe;
    pe.kind = PendingLogitsKind::ReadyIon;
    pe.n_outputs = g.M;
    pe.hidden_size = g.hidden_size;
    pe.vocab_size = g.vocab_size;
    pe.structural_hash = g.structural_hash;
    pe.logit_scale = g.logit_scale;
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

} // namespace cv84x6::backend
