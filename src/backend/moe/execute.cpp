#include "execute.hpp"
#include "recurrent_move.hpp"
#include "backend/context.hpp"
#include "backend/conversion.hpp"
#include "ops.hpp"
#include "backend/next_token.hpp"
#include "backend/sampling.hpp"
#include "backend/sequence.hpp"
#include "backend/workers.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

ggml_status execute_matched_moe_llm_graph(BackendContext& ctx,
                                               const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify single-buffer weights and support arbitrary mixed Dense + Sparse MoE schedules
    bool any_dense = false;
    bool any_dense_needs_gate_up = false;
    uint32_t max_dense_ffn = 0;
    size_t first_moe_idx = g.layers.size();
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.is_moe) {
            if (l.moe.down_exps_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
            if (first_moe_idx == g.layers.size()) first_moe_idx = i;
        } else {
            if (!l.w_gate || !l.w_up || !l.w_down ||
                l.w_gate->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_up->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_down->buffer != g.layers[0].attn_norm_w->buffer) {
                return GGML_STATUS_FAILED;
            }
            any_dense = true;
            max_dense_ffn = std::max(max_dense_ffn, l.ffn_size);
            if (!ctx.opt_fused_swiglu || (l.ffn_size % 64u) != 0 ||
                !ggml_is_quantized(l.w_gate->type) || !ggml_is_quantized(l.w_up->type)) {
                any_dense_needs_gate_up = true;
            }
        }
    }
    if (first_moe_idx == g.layers.size()) return GGML_STATUS_FAILED;
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    size_t n_gdn_layers = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t max_ffn_exp = 0, max_ffn_shexp = 0, max_top_k = 0, max_experts = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    bool any_sep_attn_gate = false;
    bool all_fast_tag_shift = !any_dense;
    bool all_moe_sliced = true;

    std::vector<ResolvedMoeWeights> moe_w(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_moe) {
            if (!resolve_moe_layer_weights(l, wbuf0, moe_w[i])) return GGML_STATUS_FAILED;
            max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
            max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
            max_top_k = std::max(max_top_k, l.moe.top_k);
            max_experts = std::max(max_experts, l.moe.n_experts);
            if (l.moe.top_k > 8u || moe_w[i].stride_gate != moe_w[i].stride_up) {
                all_fast_tag_shift = false;
            }
            if (moe_w[i].gate_sliced.enabled() || moe_w[i].up_sliced.enabled() || moe_w[i].down_sliced.enabled()) {
                all_fast_tag_shift = false; // A strided tag cannot address even one sliced projection.
            }
            if (!moe_w[i].gate_sliced.enabled() || !moe_w[i].up_sliced.enabled() || !moe_w[i].down_sliced.enabled()) {
                all_moe_sliced = false;
            }
        }
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
            if (rotary_dim == 0) {
                rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            }
        }
    }
    const uint32_t plan_ffn_size = std::max(max_ffn_exp, max_dense_ffn);
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return GGML_STATUS_FAILED;

    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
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
        return GGML_STATUS_FAILED;
    }
    for (uint32_t m = 0; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[m]) >= static_cast<uint64_t>(max_seq) * n_kv_streams) {
            return GGML_STATUS_FAILED;
        }
    }

    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Read kq_mask (and optional kv_rows) from llama.cpp for exact multi-seq / CB masking!
    const bool has_kq_mask = (first_fa->kq_mask != nullptr);
    const bool has_kv_rows = (first_fa->kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(first_fa->kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * g.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(first_fa->kq_mask, ctx.host_mask_f16.data(),
                                 mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->kv_rows->ne[1]));
        if (first_fa->kv_rows->ne[0] != mask_cols || g.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(first_fa->kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(first_fa->kv_rows, ctx.host_kv_rows_buf.data(),
                                 r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool shifted = n_kv_streams == 1u && !env_flag("CV84X6_NO_KV_CHRONO") &&
        kv_buf->remember_positions(max_seq, ctx.host_kidxs_buf, ctx.host_pos_buf);

    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, g.M, kv_rows_slices);
    auto compute_max_active_kv_for_tokens = [&](const std::vector<uint32_t>& tokens) {
        return mask_view.last(tokens.size(), [&](size_t i) { return tokens[i]; });
    };
    auto fill_mask_rows_for_tokens = [&](const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) {
        for (size_t i = 0; i < tokens.size(); ++i) mask_view.fill(tokens[i], bucket, out + i * bucket);
    };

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

    // Prepare unified Aux ION pack (Tag 13: transposed GDN conv_w + BF16 alpha/beta/router)
    const MoeAuxPack& aux = ensure_moe_aux_pack(wbuf0, *rt, g);
    const uint64_t aux_base = aux.aux_ion.device_addr();

    RecurrentBatch state;
    if (!state.prepare(ctx, rt, rec_buf, g, first_gdn, n_gdn_layers, gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    const auto gdn_n_seqs = state.gdn_n_seqs;
    const auto gdn_rs_head = state.gdn_rs_head;
    const auto gdn_conv4_base = state.gdn_conv4_base;
    const auto gdn_conv4_slot_bytes = state.gdn_conv4_slot_bytes;
    const auto gdn_rec_slot_bytes = state.gdn_rec_slot_bytes;
    std::vector<uint64_t> gdn_conv4_layer_offs(g.layers.size(), 0);
    for (size_t i = 0, gi = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_gdn) gdn_conv4_layer_offs[i] = state.gdn_conv4_layer_offs[gi++];
    }
    const uint64_t gdn_conv4_run_base = gdn_conv4_base + static_cast<uint64_t>(gdn_rs_head) * gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (rec_buf ? rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(gdn_rs_head) * gdn_rec_slot_bytes;

    // Fused direct-to-BF16 GET_ROWS on tok_embd (zero F32 intermediate!)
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

    ctx.host_outids_buf.clear();
    bool outids_identity = (g.n_outputs == g.M);
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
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

    // Stream decomposition for FA
    const uint32_t graph_fa_streams = (n_kv_streams > 1u) ? first_fa->fa_n_streams : 1u;
    const uint32_t graph_fa_tps = g.M / std::max<uint32_t>(1u, graph_fa_streams);
    if (graph_fa_streams * graph_fa_tps != g.M) return GGML_STATUS_FAILED;

    const uint32_t half_R = rotary_dim / 2u;
    if (ctx.opt_incr_rope) {
        if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
            build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
        }
    }

    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;

    NextTokenRows nextn{ctx, g, wbuf0};
    auto run_moe_sampling_tail = [&](uint32_t n_rows_avail) {
        if (!g.sampling_tail.valid || g.sampling_tail.sampled_token == nullptr || n_rows_avail == 0) return;
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_rows_avail - 1u);
        const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
        const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped_logits =
            ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped_logits) {
            ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
            execute_bf16_sampling_chain(ctx, g, mapped_logits + row_off_elems, g.vocab_size);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
            execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
        }
    };

    auto finish_moe_greedy_argmax_rows = [&](uint32_t n_rows_avail, uint32_t vocab) {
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
    };

    const size_t n_layers = g.layers.size();
    std::vector<float> host_router_scores;

    // Helper: assemble & upload (zero-copy direct-to-mapped-ION when opt_mmap_ion!) a MoE wave into slot `buf_slot`
    auto assemble_and_make_moe_req = [&](int buf_slot,
                                         const MoeFfnPrefillConfig& pc,
                                         const MoeRouteResult& route,
                                         MultiCoreCmdBuffer& cmd_tmp,
                                         MultiFullnetRequest& out_req,
                                         double& out_jit_ms,
                                         double& out_up_ms,
                                         size_t& out_bdc_b,
                                         size_t& out_gdma_b,
                                         bool do_prof,
                                         const MultiCoreCmdBuffer* tail = nullptr) {
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double t0 = do_prof ? now_ms() : 0.0;
        const bool use_direct_mmap = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
        const uint32_t nc = rt->num_cores();
        auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
        auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];

        out_req = MultiFullnetRequest{};
        out_req.num_cores = nc;
        out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

        if (use_direct_mmap) {
            std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
            estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
            for (uint32_t c = 0; c < nc; ++c) {
                ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u) + (tail ? tail->core(c).bdc_size() : 0));
                ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u) + (tail ? tail->core(c).gdma_size() : 0));
                uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
                uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
                cmd_tmp.core(c).bind_external_buffers(
                    bp, bdc_pool[c].size() - (tail ? tail->core(c).bdc_size() : 0),
                    gp, gdma_pool[c].size() - (tail ? tail->core(c).gdma_size() : 0));
            }
            emit_moe_ffn_prefill_4core(
                cmd_tmp, pc, route, /*finalize_in_workers=*/true,
                [&](uint32_t c, size_t b_sz, size_t g_sz) {
                    // The CB attention stage uses the same activation/weight tags.
                    // Append it as an independent command group before flushing,
                    // preserving all intra-group dependencies and end barriers.
                    if (tail) {
                        const auto& next = tail->core(c);
                        std::memcpy(static_cast<uint8_t*>(bdc_pool[c].map()) + b_sz,
                                    next.bdc_data(), next.bdc_size());
                        std::memcpy(static_cast<uint8_t*>(gdma_pool[c].map()) + g_sz,
                                    next.gdma_data(), next.gdma_size());
                        b_sz += next.bdc_size();
                        g_sz += next.gdma_size();
                    }
                    bdc_pool[c].flush(0, b_sz);
                    gdma_pool[c].flush(0, g_sz);
                });
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = cmd_tmp.core(c).bdc_size();
                const size_t g_sz = cmd_tmp.core(c).gdma_size();
                out_bdc_b += b_sz;
                out_gdma_b += g_sz;
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
                if (tail) {
                    const auto& next = tail->core(c);
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(next.bdc_cmd_count()), static_cast<int32_t>(next.gdma_cmd_count()),
                        static_cast<uint32_t>(next.bdc_size()), static_cast<uint32_t>(next.gdma_size())});
                    out_bdc_b += next.bdc_size();
                    out_gdma_b += next.gdma_size();
                }
                cmd_tmp.core(c).unbind_external_buffers();
            }
            if (do_prof) out_jit_ms += now_ms() - t0;
        } else {
            for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
            cmd_tmp.reset();
            emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);
            const double t1 = do_prof ? now_ms() : 0.0;
            if (do_prof) out_jit_ms += t1 - t0;
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = cmd_tmp.core(c).bdc_size();
                const size_t g_sz = cmd_tmp.core(c).gdma_size();
                out_bdc_b += b_sz;
                out_gdma_b += g_sz;
                ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
                ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
                bdc_pool[c].upload(cmd_tmp.core(c).bdc_data(), b_sz, 0);
                gdma_pool[c].upload(cmd_tmp.core(c).gdma_data(), g_sz, 0);
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
            }
            if (do_prof) out_up_ms += now_ms() - t1;
        }
    };

    // ========================================================================
    // The pending history is applied once at the start of a request,
    // then retained only by its final chunk. Separate-stream read tag 19
    // aliases the K replay tag at B=8, so use layer-local prefill there.
    auto make_cb = [&](bool first = true, bool last = true) {
        MoeAttnCbParams params;
        if (state.gdn_is_replay) {
            params.keep = state.gdn_replay_keep && last;
            if (first) std::copy_n(state.gdn_replay_n_rep, gdn_n_seqs, params.accepted.begin());
            params.replay_key = detail::recurrent_plan_key(gdn_n_seqs, 0, state.gdn_replay_n_pend,
                                                           params.keep, params.accepted.data());
        }
        return params;
    };
    const bool verify = state.gdn_is_replay && gdn_n_seqs == 1 && n_kv_streams == 1 &&
                        g.M >= 2 && g.M <= GqaAttentionConfig::kMaxTagStreams &&
                        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;
    const bool eligible_moe_cb_decode = !state.gdn_is_replay &&
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (n_kv_streams == 1u || graph_fa_tps == 1u) &&
        (n_gdn_layers == 0 || gdn_n_seqs == g.M) &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;

    // FAST PATH 1A: 1-Launch On-Chip Iterative Top-K + GDMA_gather MoE Decode.
    //   - Chains ALL N layers (Attn/GDN + RouterTopK + OnChip GDMA_gather MoE) + OutputHead
    //     into ONE SINGLE MULTI_FULLNET launch (eliminates 40x launch wall & Host route!)
    //   - 100% compatible with 1/2/4-core & CV84X6_CORE_LIST; set CV84X6_MOE_HOST_ROUTE=1 to disable.
    // ========================================================================
    // At high occupancy grouping equal experts wins over repeated reads.
    // Use the one-launch route only for sparse small batches by default.
    const bool cb_gather = verify || (eligible_moe_cb_decode && !env_flag("CV84X6_MOE_CB_HOST_TOPK") &&
        !env_flag("CV84X6_MOE_NO_CB_GATHER") && (env_flag("CV84X6_MOE_CB_GATHER") ||
        (g.M <= 4 && std::all_of(g.layers.begin(), g.layers.end(), [&](const auto& l) {
            return !l.is_moe || uint64_t(g.M) * l.moe.top_k * 2 < l.moe.n_experts;
        }))));
    if (((g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u) || cb_gather) &&
        all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE")) {
        // Keep each layer's raw scores and selected weights until the single
        // sync. A shared scratch row would only let us validate the last layer.
        const size_t score_bytes = align_up_sz(g.M * max_experts * sizeof(float), 64u);
        const size_t guard_stride = score_bytes + align_up_sz(g.M * max_top_k * kEuBytes, 64u);
        const size_t guard_bytes = n_layers * guard_stride;
        std::vector<uint32_t> tokens(g.M);
        for (uint32_t row = 0; row < g.M; ++row) tokens[row] = row;
        const bool per_stream_read = cb_gather && n_kv_streams > 1u;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(tokens) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(g.M) << 32) ^
                            (static_cast<uint64_t>(per_stream_read) << 38) ^
                            (static_cast<uint64_t>(p2_tn) << 44) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                            0x4D4F4547ULL ^ make_cb().replay_key; // "MOEG"
        plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);

        CachedMoeOnChipPlan* plan = nullptr;
        auto it = ctx.moe_onchip_plans.find(plan_key);
        if (it != ctx.moe_onchip_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_onchip_plans.size() >= BackendContext::kMaxDecodePlans &&
                !ctx.moe_onchip_lru.empty()) {
                uint64_t ev = ctx.moe_onchip_lru.front();
                ctx.moe_onchip_lru.pop_front();
                ctx.moe_onchip_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                g.M, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                g.M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, rotary_dim, kv_bucket, false, compact.rows);
            const uint64_t moe_base = nlayout.total_bytes;

            // Workers emit contiguous layer groups. The residual barrier
            // at each layer boundary makes the groups independent at JIT
            // time. The firmware consumes them in order in one submission.
            const size_t parts = std::min<size_t>(4, n_layers);
            std::vector<MultiCoreCmdBuffer> fragments;
            fragments.reserve(parts);
            for (size_t i = 0; i < parts; ++i) fragments.emplace_back(rt->topology());

            auto emit_layer = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg, size_t i) {
                auto cb0 = make_cb();
                cb0.fa_n_streams = g.M;
                cb0.fa_per_stream_kv_read = per_stream_read;
                cb0.fa_per_token_kv_write = cb_gather;
                cb0.gdn_n_seqs = gdn_n_seqs;
                cb0.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                cb0.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                const auto& l = g.layers[i];
                const auto& ao = aux.layers[i];
                const auto& mw = moe_w[i];

                // 1. Attention (FA or GDN) + ResidualAdd1 + Post-Attn RMSNorm
                cb0.skip_start_barrier = (i > 0u);
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, i, g.M, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[i], cb0, tcfg);
                if (l.is_gdn) {
                    tcfg.gdn_conv_w_tag = 13u;
                    tcfg.weights.conv_w = ao.gdn_conv_w_off;
                }
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);

                if (!l.is_moe) {
                    emit_transformer_ffn_4core(cmd, tcfg, msg);
                    return;
                }

                // 2. On-Chip Router + Gating + Exact Iterative Top-K + Renorm -> scratch
                auto rtk = make_router_topk(g, aux, i, nlayout);
                rtk.M = g.M;
                rtk.tag_scratch = kTagActNeuron;
                rtk.offset_router_scores = moe_base + mscratch.total_bytes + i * guard_stride;
                // No packed input is needed for GDMA gather. Reuse its
                // [M,K,H] BF16 storage for [M,K,8] u32 index vectors.
                rtk.offset_top_idx_eu = moe_base + mscratch.packed_in;
                rtk.offset_top_w_eu = rtk.offset_router_scores + score_bytes;
                rtk.emit_end_barrier = true;
                auto omc = make_gather_ffn(g, i, mw, nlayout, mscratch, rtk, p2_tn, true);
                emit_moe_routed_rows(cmd, rtk, omc, msg);
            };

            auto emit_head = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
                BufferContext* hb = nullptr;
                RepackedTensorInfo hmeta;
                if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
                }
                OutputHeadConfig hc;
                hc.M = g.M;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.skip_start_barrier = true;
                hc.tag_input = kTagActNeuron;
                hc.offset_input = nlayout.hidden;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = nlayout.norm;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                emit_output_head_4core(cmd, hc, msg);
            };
            g_thread_pool().parallel_for(parts, 1, [&](size_t begin, size_t end) {
                for (size_t part = begin; part < end; ++part) {
                    auto& cmd = fragments[part];
                    uint16_t msg = 0x18;
                    for (size_t i = n_layers * part / parts; i < n_layers * (part + 1) / parts; ++i)
                        emit_layer(cmd, msg, i);
                    if (part + 1 == parts) emit_head(cmd, msg);
                    cmd.finalize();
                }
            });
            std::vector<const MultiCoreCmdBuffer*> groups;
            for (const auto& cmd : fragments) groups.push_back(&cmd);

            CachedMoeOnChipPlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            // Unrolled expert gathers grow with batch size. Bound completed
            // images by bytes as well as count, retaining at least the active
            // plan. No previous submission is in flight here.
            constexpr size_t budget = 512u * 1024u * 1024u;
            size_t total = detail::StaticProgramLayout(groups).bytes;
            for (const auto& entry : ctx.moe_onchip_plans) total += entry.second.cmd.storage.size();
            while (total > budget && !ctx.moe_onchip_lru.empty()) {
                auto evict = ctx.moe_onchip_plans.find(ctx.moe_onchip_lru.front());
                ctx.moe_onchip_lru.pop_front();
                if (evict != ctx.moe_onchip_plans.end()) {
                    total -= evict->second.cmd.storage.size();
                    ctx.moe_onchip_plans.erase(evict);
                }
            }
            built.cmd = detail::StaticProgram::upload_groups(
                *rt, groups, ctx.opt_mmap_ion, g_thread_pool(),
                [](size_t, const CoreCmdStream&, uint8_t*) {});

            auto ins = ctx.moe_onchip_plans.emplace(plan_key, std::move(built));
            ctx.moe_onchip_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
        ensure_ion(ctx.neuron_ion, need_neuron + guard_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * g.M * sizeof(uint16_t));

        // Write BF16 hidden state directly into mapped neuron_ion
        const size_t tok_bytes = static_cast<size_t>(g.hidden_size) * g.M * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(g.hidden_size * g.M);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion
        const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const bool simple_causal_m1 = g.M == 1u && !compact.rows && n_kv_streams == 1u &&
            mask_view.simple_decode(local_c0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    local_c0 == ctx.last_mask_pos + 1u &&
                    local_c0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[local_c0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(local_c0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = local_c0;
            } else {
                if (compact.rows) {
                    compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                        mapped_rope + plan->rope_layout.kv_rows_off));
                } else {
                    fill_mask_rows_for_tokens(tokens, kv_bucket, mask_p);
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(tokens, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }

        const uint64_t addrs_hash =
            ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
            (ctx.logits_ion.device_addr() << 13) ^ (kv_buf->base_addr << 3) ^
            (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^
            (wbuf0->base_addr << 17) ^ aux_base;
        if (plan->payload_addrs_hash != addrs_hash || plan->payload_tpl.empty()) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            plan->payload_kv_r_idx = static_cast<int32_t>(req.inputs.size());
            if (per_stream_read) {
                for (uint32_t row = 0; row < g.M; ++row)
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kMoeMultiKvReadTags[row], 0), 0});
            } else {
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            }
            plan->payload_kv_w_idx = static_cast<int32_t>(req.inputs.size());
            if (cb_gather) {
                for (uint32_t row = 0; row < g.M; ++row)
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kMoeMultiKvWriteTags[row], 0), 0});
            } else {
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            if (n_gdn_layers > 0) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                state.bind_pending(req);
            }
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            plan->cmd.fill_request(req);
            plan->payload_tpl = build_multi_fullnet_payload(req);
            plan->payload_per_core_sz = plan->payload_tpl.size() / rt->num_cores();
            plan->payload_addrs_hash = addrs_hash;
        }

        const uint32_t pl_nc = rt->num_cores();
        auto patch_u64 = [&](int32_t idx, uint64_t val) {
            const size_t rel = 4u + static_cast<size_t>(idx) * 20u;
            for (uint32_t c = 0; c < pl_nc; ++c) {
                std::memcpy(plan->payload_tpl.data() + static_cast<size_t>(c) * plan->payload_per_core_sz + rel,
                            &val, sizeof(val));
            }
        };
        for (uint32_t row = 0; row < g.M; ++row) {
            const uint64_t stream = ctx.host_kidxs_buf[row] / max_seq;
            const uint64_t cell = ctx.host_kidxs_buf[row] % max_seq;
            const uint64_t read = kv_buf->base_addr + stream * kv_stream_bytes;
            const uint64_t write = read + cell * first_fa->head_dim * 2ULL;
            if (!cb_gather) {
                patch_u64(plan->payload_kv_r_idx, read);
                patch_u64(plan->payload_kv_r_idx + 1, read);
                patch_u64(plan->payload_kv_w_idx, write);
                patch_u64(plan->payload_kv_w_idx + 1, write);
            } else {
                if (per_stream_read) patch_u64(plan->payload_kv_r_idx + row, read);
                patch_u64(plan->payload_kv_w_idx + row, write);
            }
        }

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
        rt->launch_async(plan->payload_tpl);
        rt->sync();
        ctx.stats.multi_fullnet_launches++;
        const double total_ms = (do_prof || do_wf) ? (now_ms() - t0) : 0.0;

        const float* guard;
        if (mapped_neuron) {
            ctx.neuron_ion.invalidate(need_neuron, guard_bytes);
            guard = reinterpret_cast<const float*>(mapped_neuron + need_neuron);
        } else {
            host_router_scores.resize(guard_bytes / sizeof(float));
            ctx.neuron_ion.download(host_router_scores.data(), guard_bytes, need_neuron);
            guard = host_router_scores.data();
        }
        check_route_guard(g, guard, score_bytes, guard_stride);

        if (do_prof || do_wf) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] decode M=%u ONCHIP-1LAUNCH p2tn=%u bf16_gdn=%d sym2b=%d: "
                         "1-launch total=%.3fms (%.2f tok/s)\n",
                         g.M, p2_tn, gdn_fp32 ? 0 : 1, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1,
                         total_ms, (total_ms > 0.0) ? (g.M * 1000.0 / total_ms) : 0.0);
        }

        // One-shot isolated microsecond silicon waterfall probe when CV84X6_MOE_WATERFALL=2
        if (!state.gdn_is_replay && g.M == 1 && env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_onchip && local_c0 >= 8u) {
            const uint64_t kv_read_base = kv_buf->base_addr + (ctx.host_kidxs_buf[0] / max_seq) * kv_stream_bytes;
            const uint64_t kv_write_base = kv_read_base + uint64_t(local_c0) * first_fa->head_dim * 2ULL;
            ctx.probed_onchip = true;
            auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
                detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
                MultiFullnetRequest rq = base_req;
                up.fill_request(rq);
                rt->launch_sync(rq);
                auto ts0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                return us / reps;
            };
            MultiFullnetRequest brq;
            brq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            brq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            brq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            brq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
            brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
            brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
            brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            if (n_gdn_layers > 0) {
                brq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                brq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            // A probe reruns lm_head with synthetic activations. Keep the
            // pending graph result intact until GGML materializes its logits.
            auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
            brq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

            const uint64_t moe_base = plan->neuron_layout.total_bytes;
            double launch_ovh_us = 0.0, rtk_us = 0.0, moe_full_us = 0.0, moe_routed_us = 0.0, head_us = 0.0;
            {
                MultiCoreCmdBuffer noop(rt->topology());
                noop.emit_all_cores_barrier(0x18);
                noop.finalize();
                launch_ovh_us = bench_cmd(noop, brq, 20);
            }
            {
                const auto& l = g.layers[first_moe_idx];
                const auto& ao = aux.layers[first_moe_idx];
                MultiCoreCmdBuffer rc(rt->topology());
                uint16_t m = 0x18;
                MoeRouterTopKConfig rtk;
                rtk.hidden_size = g.hidden_size; rtk.n_experts = l.moe.n_experts; rtk.top_k = l.moe.top_k;
                rtk.gating_func = l.moe.gating_func; rtk.normalize_weights = l.moe.normalize_weights;
                rtk.norm_eps = l.moe.norm_eps; rtk.clamp_min = l.moe.clamp_min; rtk.weights_scale = l.moe.weights_scale;
                rtk.has_exp_probs_bias = ao.has_exp_probs_b;
                rtk.tag_input = kTagActNeuron; rtk.offset_input = plan->neuron_layout.norm;
                if (ao.router_is_bf16) {
                    rtk.weight_is_quantized = false; rtk.tag_weight = 13u; rtk.offset_weight = ao.router_w_bf16_off;
                } else {
                    BufferContext* tb = nullptr; RepackedTensorInfo rm;
                    resolve_weight_meta(l.moe.gate_inp_w, tb, rm);
                    rtk.weight_is_quantized = true; rtk.weight_bits = rm.weight_bits;
                    rtk.group_size = rm.group_size; rtk.sym_zp_bf16 = rm.sym_zp_bf16;
                    rtk.tag_weight = kTagLayerWeights; rtk.tag_scale_zp = kTagLayerWeights;
                    rtk.offset_weight = rm.w_offset; rtk.offset_scale_zp = rm.q_offset;
                }
                rtk.tag_aux = 13u; rtk.offset_iota_u32 = aux.iota_u32_off; rtk.offset_exp_probs_bias = ao.exp_probs_b_off;
                rtk.tag_scratch = kTagActNeuron;
                rtk.offset_router_scores = moe_base + plan->moe_scratch.router_scores;
                rtk.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
                rtk.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
                emit_moe_router_topk_4core(rc, rtk, m);
                rc.finalize();
                rtk_us = bench_cmd(rc, brq, 10);
            }
            {
                const auto& l = g.layers[first_moe_idx];
                const auto& mw = moe_w[first_moe_idx];
                auto make_omc = [&](bool with_sh) {
                    MoeFfnOnChipDecodeConfig omc;
                    omc.hidden_size = g.hidden_size; omc.ffn_exp_size = l.moe.ffn_exp_size;
                    omc.n_experts = l.moe.n_experts; omc.top_k = l.moe.top_k;
                    omc.group_size = mw.group_size;
                    omc.gate_bits = mw.gate_bits; omc.up_bits = mw.up_bits; omc.down_bits = mw.down_bits;
                    omc.gate_sym_zp = mw.gate_sym_zp; omc.up_sym_zp = mw.up_sym_zp; omc.down_sym_zp = mw.down_sym_zp;
                    omc.tag_weights = kTagLayerWeights;
                    omc.gate_sliced = mw.gate_sliced; omc.up_sliced = mw.up_sliced; omc.down_sliced = mw.down_sliced;
                    omc.tag_routing = kTagActNeuron;
                    omc.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
                    omc.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
                    omc.has_shared_expert = with_sh && mw.has_shared;
                    omc.has_shared_gate = with_sh && mw.has_shared_gate;
                    omc.ffn_shexp_size = l.moe.ffn_shexp_size;
                    omc.shexp_gate_bits = mw.sh_gate_bits; omc.shexp_up_bits = mw.sh_up_bits; omc.shexp_down_bits = mw.sh_down_bits;
                    omc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; omc.shexp_up_sym_zp = mw.sh_up_sym_zp; omc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                    omc.tag_shexp_weights = kTagLayerWeights;
                    omc.offset_shexp_gate_w = mw.sh_gate_w; omc.offset_shexp_gate_q = mw.sh_gate_q;
                    omc.offset_shexp_up_w = mw.sh_up_w;     omc.offset_shexp_up_q = mw.sh_up_q;
                    omc.offset_shexp_down_w = mw.sh_down_w; omc.offset_shexp_down_q = mw.sh_down_q;
                    omc.offset_shexp_gate_inp = mw.sh_gate_inp;
                    omc.shared_gate_bf16 = mw.sh_gate_bf16;
                    omc.tag_act = kTagActNeuron;
                    omc.offset_norm_x = plan->neuron_layout.norm;
                    omc.offset_hidden = plan->neuron_layout.proj_tmp;
                    omc.offset_moe_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
                    omc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
                    omc.fuse_residual_add = true; omc.max_phase2_tn = p2_tn;
                    return omc;
                };
                MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
                uint16_t m1 = 0x18, m2 = 0x18;
                emit_moe_ffn_decode_onchip_4core(c_full, make_omc(true), m1); c_full.finalize();
                emit_moe_ffn_decode_onchip_4core(c_routed, make_omc(false), m2); c_routed.finalize();
                moe_full_us = bench_cmd(c_full, brq, 10);
                moe_routed_us = bench_cmd(c_routed, brq, 10);
            }
            {
                BufferContext* hb = nullptr; RepackedTensorInfo hmeta;
                if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    OutputHeadConfig hc;
                    hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                    hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                    hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                    if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                    hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    head_us = bench_cmd(hcmd, brq, 5);
                }
            }
            const double pure_rtk_us = std::max(0.0, rtk_us - launch_ovh_us);
            const double pure_moe_r_us = std::max(0.0, moe_routed_us - launch_ovh_us);
            const double pure_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
            const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
            const double attn_est_ms = std::max(0.0, total_ms - (launch_ovh_us + pure_head_us +
                                                                 n_layers * (pure_rtk_us + pure_moe_r_us + pure_shexp_us)) / 1000.0);
            std::fprintf(stderr,
                         "[cv84x6-moe-waterfall] M=1 ONCHIP-1LAUNCH p2tn=%u sym2b=%d: "
                         "total=%.2fms | attn+gdn_est=%.2fms | router+topk=%.1fus(x%zu=%.2fms) | "
                         "moe_gather_routed=%.1fus(x%zu=%.2fms) | shexp=%.1fus(x%zu=%.2fms) | "
                         "lm_head=%.1fus | launch_ovh=%.1fus(x1=%.2fms)\n",
                         p2_tn, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1, total_ms,
                         attn_est_ms,
                         pure_rtk_us, n_layers, pure_rtk_us * n_layers / 1000.0,
                         pure_moe_r_us, n_layers, pure_moe_r_us * n_layers / 1000.0,
                         pure_shexp_us, n_layers, pure_shexp_us * n_layers / 1000.0,
                         pure_head_us, launch_ovh_us, launch_ovh_us / 1000.0);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(g.M);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(g.M, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // FAST PATH 1B: Decode (M == 1) Legacy Host-Route Tag-Shifted Sparse MoE!
    //   (Fallback when CV84X6_MOE_HOST_ROUTE=1 or 3D weights are not N-sliced)
    // ========================================================================
    if (!state.gdn_is_replay && g.M == 1u && g.has_output_norm && g.has_lm_head &&
        g.n_outputs == 1u && all_fast_tag_shift && !all_moe_sliced) {
        const std::vector<uint32_t> tok0 = {0u};
        const uint32_t max_active_col = compute_max_active_kv_for_tokens(tok0);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq);
        const MoeDecodeMode dec_mode = parse_moe_decode_mode();
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool single_grp = !env_flag("CV84X6_MOE_NO_SINGLE_GRP");
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        const bool eu_pad_rw = (dec_mode != MoeDecodeMode::Legacy);

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(dec_mode) << 40) ^
                            (static_cast<uint64_t>(p2_tn) << 44) ^
                            (static_cast<uint64_t>(single_grp ? 1u : 0u) << 56) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                            0x4D4F4544ULL;

        CachedMoeDecodePlan* plan = nullptr;
        auto it = ctx.moe_decode_plans.find(plan_key);
        if (it != ctx.moe_decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_decode_plans.size() >= BackendContext::kMaxDecodePlans &&
                !ctx.moe_decode_lru.empty()) {
                uint64_t ev = ctx.moe_decode_lru.front();
                ctx.moe_decode_lru.pop_front();
                ctx.moe_decode_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                1u, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                1u, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(1u, rotary_dim, kv_bucket);
            const uint64_t moe_base = nlayout.total_bytes;
            const uint64_t routing_w_off = rlayout.total_bytes;

            CachedMoeDecodePlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.routing_w_off = routing_w_off;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            built.use_fast_tag_shift = true;
            built.routing_w_eu_padded = eu_pad_rw;
            built.decode_mode = dec_mode;
            built.launch_cmds.resize(n_layers + 1u);
            built.gu_tags.resize(n_layers + 1u);
            built.down_tags.resize(n_layers + 1u);

            MoeAttnCbParams cb0;
            cb0.gdn_n_seqs = 1u;
            cb0.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb0.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            cb0.skip_start_barrier = false;

            // Launch 0: Attn_0 + ResNorm_0 + Router_0
            {
                MultiCoreCmdBuffer cmd(rt->topology());
                uint16_t msg = 0x18;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, 0, 1u, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[0], cb0, tcfg);
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_moe_layer_router_step(cmd, g, 0, 1u, nlayout, aux, msg);
                cmd.finalize();
                if (g.layers[0].is_gdn) {
                    cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[0].gdn_conv_w_off, kSlotGdnConvW);
                }
                built.launch_cmds[0] = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
            }

            // Launches 1 .. n_layers-1: MoE_FFN_{step-1} + Attn_{step} + ResNorm_{step} + Router_{step}
            //   Merged into ONE SINGLE cmd_group when single_grp == true!
            // Launch n_layers: MoE_FFN_{n_layers-1} + OutputNorm + LM_Head
            for (size_t step = 1; step <= n_layers; ++step) {
                const size_t prev_l = step - 1u;
                const bool has_next_attn = (step < n_layers);
                const bool next_is_gdn = has_next_attn && g.layers[step].is_gdn;

                std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
                std::array<uint8_t, 8> dn_t = next_is_gdn
                                                  ? std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 5, 6}
                                                  : std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 14, 15};
                built.gu_tags[step] = gu_t;
                built.down_tags[step] = dn_t;

                const auto& pl = g.layers[prev_l];
                const auto& mw = moe_w[prev_l];
                MoeFfnDecodeConfig mc;
                mc.hidden_size = g.hidden_size;
                mc.ffn_exp_size = pl.moe.ffn_exp_size;
                mc.group_size = mw.group_size;
                mc.gate_bits = mw.gate_bits;
                mc.up_bits = mw.up_bits;
                mc.down_bits = mw.down_bits;
                mc.gate_sym_zp = mw.gate_sym_zp;
                mc.up_sym_zp = mw.up_sym_zp;
                mc.down_sym_zp = mw.down_sym_zp;
                mc.slots.resize(pl.moe.top_k);
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    auto& sl = mc.slots[s];
                    sl.tag_gate_w = gu_t[s];
                    sl.tag_gate_q = gu_t[s];
                    sl.tag_up_w = gu_t[s];
                    sl.tag_up_q = gu_t[s];
                    sl.tag_down_w = dn_t[s];
                    sl.tag_down_q = dn_t[s];
                    sl.offset_gate_w = mw.gate_w;
                    sl.offset_gate_q = mw.gate_q;
                    sl.offset_up_w = mw.up_w;
                    sl.offset_up_q = mw.up_q;
                    sl.offset_down_w = mw.down_w;
                    sl.offset_down_q = mw.down_q;
                }
                mc.tag_routing_w = kTagRopeMask;
                mc.offset_routing_w = routing_w_off;
                mc.routing_w_eu_padded = eu_pad_rw;
                mc.has_shared_expert = mw.has_shared;
                mc.has_shared_gate = mw.has_shared_gate;
                mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                mc.shexp_gate_bits = mw.sh_gate_bits;
                mc.shexp_up_bits = mw.sh_up_bits;
                mc.shexp_down_bits = mw.sh_down_bits;
                mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
                mc.shexp_up_sym_zp = mw.sh_up_sym_zp;
                mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                mc.tag_shexp_weights = kTagLayerWeights;
                mc.offset_shexp_gate_w = mw.sh_gate_w;
                mc.offset_shexp_gate_q = mw.sh_gate_q;
                mc.offset_shexp_up_w = mw.sh_up_w;
                mc.offset_shexp_up_q = mw.sh_up_q;
                mc.offset_shexp_down_w = mw.sh_down_w;
                mc.offset_shexp_down_q = mw.sh_down_q;
                mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                mc.shared_gate_bf16 = mw.sh_gate_bf16;
                mc.tag_act = kTagActNeuron;
                mc.offset_norm_x = nlayout.norm;
                mc.offset_hidden = nlayout.hidden;
                mc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
                mc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
                mc.offset_ep_partial = moe_base + mscratch.ep_partial;
                mc.fuse_residual_add = true;
                mc.decode_mode = dec_mode;
                mc.max_phase2_tn = p2_tn;
                mc.emit_start_barrier = !single_grp;
                mc.emit_end_barrier = true;
                mc.base_msg_id = 0x18;

                if (has_next_attn && single_grp) {
                    // Single cmd_group super-fusion: MoE_FFN_{step-1} + Attn_{step} + Router_{step}!
                    MultiCoreCmdBuffer merged(rt->topology());
                    emit_moe_ffn_decode_4core(merged, mc);
                    uint16_t msg = 0x20;
                    MoeAttnCbParams cbn = cb0;
                    cbn.skip_start_barrier = true;
                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(ctx, g, step, 1u, kv_bucket, max_seq,
                                            n_heads, n_kv_heads, head_dim, rotary_dim,
                                            nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                            aux, gdn_conv4_layer_offs[step], cbn, tcfg);
                    emit_transformer_attn_and_resnorm_4core(merged, tcfg, msg);
                    emit_moe_layer_router_step(merged, g, step, 1u, nlayout, aux, msg);
                    merged.finalize();
                    if (g.layers[step].is_gdn) {
                        merged.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                    }
                    built.launch_cmds[step] = detail::StaticProgram::upload(*rt, merged, ctx.opt_mmap_ion);
                } else {
                    MultiCoreCmdBuffer moe_cmd(rt->topology());
                    emit_moe_ffn_decode_4core(moe_cmd, mc);
                    moe_cmd.finalize();

                    MultiCoreCmdBuffer tail_cmd(rt->topology());
                    if (has_next_attn) {
                        uint16_t msg = 0x18;
                        TransformerLayerConfig tcfg;
                        fill_moe_attn_layer_cfg(ctx, g, step, 1u, kv_bucket, max_seq,
                                                n_heads, n_kv_heads, head_dim, rotary_dim,
                                                nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                                aux, gdn_conv4_layer_offs[step], cb0, tcfg);
                        emit_transformer_attn_and_resnorm_4core(tail_cmd, tcfg, msg);
                        emit_moe_layer_router_step(tail_cmd, g, step, 1u, nlayout, aux, msg);
                        tail_cmd.finalize();
                        if (g.layers[step].is_gdn) {
                            tail_cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                        }
                    } else {
                        BufferContext* hb = nullptr;
                        RepackedTensorInfo hmeta;
                        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                            throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
                        }
                        OutputHeadConfig hc;
                        hc.M = 1u;
                        hc.hidden_size = g.hidden_size;
                        hc.vocab_size = g.vocab_size;
                        hc.lm_head_bits = hmeta.weight_bits;
                        hc.group_size = hmeta.group_size;
                        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                        hc.rms_eps = g.output_norm_eps;
                        hc.has_output_bias = (g.lm_head_b != nullptr);
                        hc.skip_start_barrier = single_grp;
                        hc.tag_input = kTagActNeuron;
                        hc.offset_input = nlayout.hidden;
                        hc.tag_norm_tmp = kTagActNeuron;
                        hc.offset_norm_tmp = nlayout.norm;
                        hc.tag_head_weights = kTagLayerWeights;
                        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                        hc.offset_lm_head_w = hmeta.w_offset;
                        hc.offset_lm_head_q = hmeta.q_offset;
                        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                        hc.tag_logits = kTagLogitsOut;
                        hc.offset_logits = 0;
                        tail_cmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    }
                    std::vector<const MultiCoreCmdBuffer*> grp_ptrs = {&moe_cmd, &tail_cmd};
                    built.launch_cmds[step] = detail::StaticProgram::upload(*rt, grp_ptrs, ctx.opt_mmap_ion);
                }
            }

            auto ins = ctx.moe_decode_plans.emplace(plan_key, std::move(built));
            ctx.moe_decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
        const size_t rw_bytes = plan->routing_w_eu_padded
                                    ? align_up_sz(static_cast<size_t>(max_top_k) * kEuBytes, 256u)
                                    : align_up_sz(static_cast<size_t>(max_top_k) * sizeof(float), 256u);
        const size_t need_rope = static_cast<size_t>(plan->routing_w_off + rw_bytes);
        ensure_ion(ctx.neuron_ion, need_neuron);
        ensure_ion(ctx.rope_mask_ion, need_rope);
        ensure_ion(ctx.router_ion, static_cast<size_t>(plan->max_experts) * sizeof(float));
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * sizeof(uint16_t));

        // Write single-token BF16 hidden state directly into mapped neuron_ion (zero S2D ioctl!)
        const size_t tok_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, 1u,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, 1u,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion (with 4B incremental update!)
        const uint32_t strm0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / max_seq);
        const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const bool simple_causal_m1 = n_kv_streams == 1u &&
            mask_view.simple_decode(local_c0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          1u, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    local_c0 == ctx.last_mask_pos + 1u &&
                    local_c0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[local_c0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(local_c0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = local_c0;
            } else {
                fill_mask_rows_for_tokens(tok0, kv_bucket, mask_p);
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          1u, first_fa->head_dim, cos_p, sin_p);
            }
            fill_mask_rows_for_tokens(tok0, kv_bucket, mask_p);
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }

        const uint64_t kv_read_base = kv_buf->base_addr + static_cast<uint64_t>(strm0) * kv_stream_bytes;
        const uint64_t kv_write_base = kv_read_base + static_cast<uint64_t>(local_c0) * first_fa->head_dim * 2ULL;

        // Build/refresh prebuilt zero-alloc MULTI_FULLNET payload templates when base ION addrs change
        const uint64_t addrs_hash =
            ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
            (ctx.router_ion.device_addr() << 7) ^ (ctx.logits_ion.device_addr() << 13) ^
            (kv_buf->base_addr << 3) ^ (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^
            (wbuf0->base_addr << 17) ^ aux_base;
        if (plan->payload_addrs_hash != addrs_hash || plan->payload_tpls.size() != n_layers + 1u) {
            plan->payload_tpls.resize(n_layers + 1u);
            plan->payload_per_core_sz.resize(n_layers + 1u);
            plan->payload_kv_r_idx.assign(n_layers + 1u, -1);
            plan->payload_kv_w_idx.assign(n_layers + 1u, -1);
            plan->payload_exp_idx.assign(n_layers + 1u, -1);
            for (size_t step = 0; step <= n_layers; ++step) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (step > 0) {
                    const auto& pl = g.layers[step - 1u];
                    plan->payload_exp_idx[step] = static_cast<int32_t>(req.inputs.size());
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->gu_tags[step][s], 0), 0});
                        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->down_tags[step][s], 0), 0});
                    }
                }
                if (step < n_layers) {
                    if (g.layers[step].is_gdn) {
                        req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    } else {
                        plan->payload_kv_r_idx[step] = static_cast<int32_t>(req.inputs.size());
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                        plan->payload_kv_w_idx[step] = static_cast<int32_t>(req.inputs.size());
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                    req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                } else {
                    req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                }
                plan->launch_cmds[step].fill_request(req);
                plan->payload_tpls[step] = build_multi_fullnet_payload(req);
                plan->payload_per_core_sz[step] = plan->payload_tpls[step].size() / rt->num_cores();
            }
            plan->payload_addrs_hash = addrs_hash;
        }

        const uint32_t pl_nc = rt->num_cores();
        auto patch_payload_input_u64 = [pl_nc](std::vector<uint8_t>& pl_buf, size_t per_core_sz,
                                               int32_t inp_idx, uint64_t val) {
            const size_t rel = 4u + static_cast<size_t>(inp_idx) * 20u;
            for (uint32_t c = 0; c < pl_nc; ++c) {
                std::memcpy(pl_buf.data() + static_cast<size_t>(c) * per_core_sz + rel, &val, sizeof(val));
            }
        };

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
        double t_launch0_ms = 0.0, t_route_ms = 0.0, t_steps_ms = 0.0;
        double t_d2s_ms = 0.0, t_topk_ms = 0.0, t_s2d_ms = 0.0, t_gdn_steps_ms = 0.0, t_fa_steps_ms = 0.0, t_head_step_ms = 0.0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch 0: Attn_0 + ResNorm_0 + Router_0
        {
            const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
            auto& p0 = plan->payload_tpls[0];
            if (plan->payload_kv_r_idx[0] >= 0) {
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0], kv_read_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0] + 1, kv_read_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0], kv_write_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0] + 1, kv_write_base);
            }
            rt->launch_async(p0);
            rt->sync();
            ctx.stats.multi_fullnet_launches++;
            if (do_prof || do_wf) t_launch0_ms += now_ms() - t0;
        }

        // Launches 1 .. n_layers (Zero-alloc prebuilt payload super-fusion!)
        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        std::array<float, 64> rw_eu_tmp{};

        for (size_t step = 1; step <= n_layers; ++step) {
            const double tr0 = (do_prof || do_wf) ? now_ms() : 0.0;
            const size_t prev_l = step - 1u;
            const auto& pl = g.layers[prev_l];
            const auto& mw = moe_w[prev_l];
            const uint32_t E = pl.moe.n_experts;

            const float* scores_ptr = nullptr;
            if (mapped_router) {
                ctx.router_ion.invalidate(0, static_cast<size_t>(E) * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(E);
                ctx.router_ion.download(host_router_scores.data(), static_cast<size_t>(E) * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }
            const double tr_d2s = do_wf ? now_ms() : 0.0;
            if (do_wf) t_d2s_ms += tr_d2s - tr0;

            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = pl.moe.top_k;
            rp.gating_func = pl.moe.gating_func;
            rp.normalize_weights = pl.moe.normalize_weights;
            rp.norm_eps = pl.moe.norm_eps;
            rp.clamp_min = pl.moe.clamp_min;
            rp.weights_scale = pl.moe.weights_scale;
            const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                    rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = aux.layers[prev_l].exp_probs_b_host.empty()
                                        ? nullptr
                                        : aux.layers[prev_l].exp_probs_b_host.data();
            MoeRouteResult route = moe_route_tokens(scores_ptr, 1u, rp,
                                                    /*scores_are_probs=*/npu_gated, bias_ptr);
            const double tr_topk = do_wf ? now_ms() : 0.0;
            if (do_wf) t_topk_ms += tr_topk - tr_d2s;

            if (plan->routing_w_eu_padded) {
                const size_t n_f32 = static_cast<size_t>(pl.moe.top_k) * 8u;
                float* dst_rw = mapped_rope
                                    ? reinterpret_cast<float*>(mapped_rope + plan->routing_w_off)
                                    : rw_eu_tmp.data();
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    const float wv = route.expert_weights[s];
                    for (uint32_t lane = 0; lane < 8u; ++lane) dst_rw[s * 8u + lane] = wv;
                }
                if (mapped_rope) {
                    ctx.rope_mask_ion.flush(plan->routing_w_off, n_f32 * sizeof(float));
                } else {
                    ctx.rope_mask_ion.upload(rw_eu_tmp.data(), n_f32 * sizeof(float),
                                             static_cast<size_t>(plan->routing_w_off));
                }
            } else {
                ctx.rope_mask_ion.upload(route.expert_weights.data(),
                                         static_cast<size_t>(pl.moe.top_k) * sizeof(float),
                                         static_cast<size_t>(plan->routing_w_off));
            }

            auto& pstep = plan->payload_tpls[step];
            const size_t pcsz = plan->payload_per_core_sz[step];
            const int32_t exp_i0 = plan->payload_exp_idx[step];
            for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                const uint64_t eid = route.expert_ids[s];
                patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s),
                                        wbuf0->base_addr + eid * mw.stride_gate);
                patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s + 1u),
                                        wbuf0->base_addr + eid * mw.stride_down);
            }
            if (plan->payload_kv_r_idx[step] >= 0) {
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step], kv_read_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step] + 1, kv_read_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step], kv_write_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step] + 1, kv_write_base);
            }
            const double tr1 = (do_prof || do_wf) ? now_ms() : 0.0;
            if (do_prof || do_wf) {
                t_route_ms += tr1 - tr0;
                if (do_wf) t_s2d_ms += tr1 - tr_topk;
            }

            rt->launch_async(pstep);
            rt->sync();
            ctx.stats.multi_fullnet_launches++;
            if (do_prof || do_wf) {
                const double dt = now_ms() - tr1;
                t_steps_ms += dt;
                if (do_wf) {
                    if (step == n_layers) t_head_step_ms += dt;
                    else if (g.layers[step].is_gdn) t_gdn_steps_ms += dt;
                    else t_fa_steps_ms += dt;
                }
            }
        }
        if (do_prof || do_wf) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] decode M=1 mode=%d p2tn=%u bf16_gdn=%d sgrp=%d: "
                         "launch0=%.3fms route=%.3fms(d2s=%.3f,topk=%.3f,s2d+patch=%.3f) "
                         "steps=%.3fms(gdn+moe=%.3f,fa+moe=%.3f,head+moe=%.3f) total=%.3fms\n",
                         static_cast<int>(dec_mode), p2_tn, gdn_fp32 ? 0 : 1, single_grp ? 1 : 0,
                         t_launch0_ms, t_route_ms, t_d2s_ms, t_topk_ms, t_s2d_ms,
                         t_steps_ms, t_gdn_steps_ms, t_fa_steps_ms, t_head_step_ms,
                         t_launch0_ms + t_route_ms + t_steps_ms);
        }

        // One-shot isolated microsecond silicon waterfall probe when CV84X6_MOE_WATERFALL=2
        // (times isolated GDN, FA, Router, MoE-Routed-P1, MoE-Routed-P2, SharedExp, LM-Head safely
        //  on dummy scratch outputs without disturbing real KV/GDN state!)
        if (env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_host && local_c0 >= 8u) {
            ctx.probed_host = true;
            auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
                detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
                MultiFullnetRequest rq = base_req;
                up.fill_request(rq);
                rt->launch_sync(rq); // warmup
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                return us / reps;
            };
            MultiFullnetRequest base_rq;
            base_rq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            base_rq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            base_rq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            base_rq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
            base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
            base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
            base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            if (n_gdn_layers > 0) {
                base_rq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                base_rq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            base_rq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            // A probe reruns lm_head with synthetic activations. Keep the
            // pending graph result intact until GGML materializes its logits.
            auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
            base_rq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

            // 1. Router only
            double router_us = 0.0;
            {
                MultiCoreCmdBuffer rc(rt->topology());
                uint16_t m = 0x18;
                emit_moe_layer_router_step(rc, g, 0, 1u, plan->neuron_layout, aux, m);
                rc.finalize();
                router_us = bench_cmd(rc, base_rq, 10);
            }
            // 2. Full MoE FFN (routed + shared) vs Routed-only vs Shared-only
            double moe_full_us = 0.0, moe_routed_us = 0.0, moe_shexp_us = 0.0;
            {
                const auto& pl = g.layers[0];
                const auto& mw = moe_w[0];
                MultiFullnetRequest mrq;
                mrq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                mrq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                mrq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
                std::array<uint8_t, 8> dn_t = {24, 25, 26, 27, 28, 29, 14, 15};
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_gate,
                                          make_tagged_addr(gu_t[s], 0), 0});
                    mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_down,
                                          make_tagged_addr(dn_t[s], 0), 0});
                }
                auto make_mc = [&](bool with_sh) {
                    MoeFfnDecodeConfig mc;
                    mc.hidden_size = g.hidden_size;
                    mc.ffn_exp_size = pl.moe.ffn_exp_size;
                    mc.group_size = mw.group_size;
                    mc.gate_bits = mw.gate_bits;
                    mc.up_bits = mw.up_bits;
                    mc.down_bits = mw.down_bits;
                    mc.gate_sym_zp = mw.gate_sym_zp;
                    mc.up_sym_zp = mw.up_sym_zp;
                    mc.down_sym_zp = mw.down_sym_zp;
                    mc.slots.resize(pl.moe.top_k);
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        mc.slots[s].tag_gate_w = gu_t[s]; mc.slots[s].tag_gate_q = gu_t[s];
                        mc.slots[s].tag_up_w = gu_t[s];   mc.slots[s].tag_up_q = gu_t[s];
                        mc.slots[s].tag_down_w = dn_t[s]; mc.slots[s].tag_down_q = dn_t[s];
                        mc.slots[s].offset_gate_w = mw.gate_w; mc.slots[s].offset_gate_q = mw.gate_q;
                        mc.slots[s].offset_up_w = mw.up_w;     mc.slots[s].offset_up_q = mw.up_q;
                        mc.slots[s].offset_down_w = mw.down_w; mc.slots[s].offset_down_q = mw.down_q;
                    }
                    mc.tag_routing_w = kTagRopeMask;
                    mc.offset_routing_w = plan->routing_w_off;
                    mc.routing_w_eu_padded = plan->routing_w_eu_padded;
                    mc.has_shared_expert = with_sh && mw.has_shared;
                    mc.has_shared_gate = with_sh && mw.has_shared_gate;
                    mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                    mc.shexp_gate_bits = mw.sh_gate_bits; mc.shexp_up_bits = mw.sh_up_bits; mc.shexp_down_bits = mw.sh_down_bits;
                    mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; mc.shexp_up_sym_zp = mw.sh_up_sym_zp; mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                    mc.tag_shexp_weights = kTagLayerWeights;
                    mc.offset_shexp_gate_w = mw.sh_gate_w; mc.offset_shexp_gate_q = mw.sh_gate_q;
                    mc.offset_shexp_up_w = mw.sh_up_w;     mc.offset_shexp_up_q = mw.sh_up_q;
                    mc.offset_shexp_down_w = mw.sh_down_w; mc.offset_shexp_down_q = mw.sh_down_q;
                    mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                    mc.shared_gate_bf16 = mw.sh_gate_bf16;
                    mc.tag_act = kTagActNeuron;
                    mc.offset_norm_x = plan->neuron_layout.norm;
                    mc.offset_hidden = plan->neuron_layout.proj_tmp; // scratch, doesn't touch real hidden!
                    mc.offset_moe_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.packed_swiglu;
                    mc.offset_shexp_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.shexp_swiglu;
                    mc.offset_ep_partial = plan->neuron_layout.total_bytes + plan->moe_scratch.ep_partial;
                    mc.fuse_residual_add = true;
                    mc.decode_mode = dec_mode;
                    mc.max_phase2_tn = p2_tn;
                    mc.emit_start_barrier = false;
                    mc.emit_end_barrier = true;
                    return mc;
                };
                MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
                emit_moe_ffn_decode_4core(c_full, make_mc(true));   c_full.finalize();
                emit_moe_ffn_decode_4core(c_routed, make_mc(false)); c_routed.finalize();
                moe_full_us = bench_cmd(c_full, mrq, 10);
                moe_routed_us = bench_cmd(c_routed, mrq, 10);
                moe_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
            }
            // 3. OutputHead (OutputNorm + lm_head)
            double head_us = 0.0;
            {
                BufferContext* hb = nullptr;
                RepackedTensorInfo hmeta;
                if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    OutputHeadConfig hc;
                    hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                    hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                    hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                    if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                    hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    head_us = bench_cmd(hcmd, base_rq, 5);
                }
            }
            // 4. Pure launch overhead (empty 1-barrier cmd)
            double launch_ovh_us = 0.0;
            {
                MultiCoreCmdBuffer noop(rt->topology());
                noop.emit_all_cores_barrier(0x18);
                noop.finalize();
                launch_ovh_us = bench_cmd(noop, base_rq, 20);
            }
            const size_t n_fa_layers = n_layers - n_gdn_layers;
            const double pure_router_us = std::max(0.0, router_us - launch_ovh_us);
            const double pure_moe_routed_us = std::max(0.0, moe_routed_us - launch_ovh_us);
            const double pure_moe_full_us = std::max(0.0, moe_full_us - launch_ovh_us);
            const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
            const size_t gdn_steps = (n_gdn_layers > 0 && g.layers[0].is_gdn) ? (n_gdn_layers - 1u) : n_gdn_layers;
            const size_t fa_steps = (n_fa_layers > 0 && !g.layers[0].is_gdn) ? (n_fa_layers - 1u) : n_fa_layers;
            const double per_gdn_attn_us =
                (gdn_steps > 0u) ? ((t_gdn_steps_ms * 1000.0) / gdn_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
            const double per_fa_attn_us =
                (fa_steps > 0u) ? ((t_fa_steps_ms * 1000.0) / fa_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
            std::fprintf(stderr,
                         "[cv84x6-moe-waterfall] M=1 mode=%d p2tn=%u bf16_gdn=%d: "
                         "per_layer_pure: gdn_attn=%.1fus(x%zu=%.2fms) fa_attn=%.1fus(x%zu=%.2fms) "
                         "router=%.1fus(x%zu=%.2fms) moe_routed=%.1fus(x%zu=%.2fms) "
                         "shexp=%.1fus(x%zu=%.2fms) lm_head=%.1fus host_route=%.2fms launch_ovh=%.1fus(x%zu=%.2fms)\n",
                         static_cast<int>(dec_mode), p2_tn, gdn_fp32 ? 0 : 1,
                         per_gdn_attn_us, n_gdn_layers, per_gdn_attn_us * n_gdn_layers / 1000.0,
                         per_fa_attn_us, n_fa_layers, per_fa_attn_us * n_fa_layers / 1000.0,
                         pure_router_us, n_layers, pure_router_us * n_layers / 1000.0,
                         pure_moe_routed_us, n_layers, pure_moe_routed_us * n_layers / 1000.0,
                         moe_shexp_us, n_layers, moe_shexp_us * n_layers / 1000.0,
                         pure_head_us, t_route_ms,
                         launch_ovh_us, n_layers + 1u, launch_ovh_us * (n_layers + 1u) / 1000.0);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = 1u;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(1u);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(1u, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // FAST PATH 2: Continuous Batching Batched Decode (B = 2..8)!
    //   - Deduplicated expert-union bucketing: shared experts read ONCE for m in {2..8} tokens!
    //   - Full B x weight reuse on GDN/FA/SharedExp/Router/lm_head!
    //   - Static pre-uploaded SharedExp launched async while ARM 4 cores route & build routed MoE!
    //   - 16 collision-free KV tags + Multi-slot BF16 GDN + Multi-row --backend-sampling!
    // ========================================================================
    if (eligible_moe_cb_decode) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
        const bool per_stream_read = (n_kv_streams > 1u);
        const bool per_token_write = true;
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        // In CB decode (B<=8), static pre-uploaded SharedExp launched async right after Router
        // overlaps NPU SharedExp execution with ARM route + Wave-0 JIT (measured -4.5ms/step on Qwen3.6 B=8)!
        const bool static_shexp = !env_flag("CV84X6_MOE_CB_NO_STATIC_SHEXP");
        // At larger B the extra command-copy traffic can cost more than the
        // submission it replaces. Preserve FIFO overlap for those batches.
        const bool device_topk = all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                                 !env_flag("CV84X6_MOE_CB_HOST_TOPK");
        const size_t id_base = align_up_sz(static_cast<size_t>(g.M) * max_experts * sizeof(float), 64u);
        const size_t weight_base = id_base + static_cast<size_t>(g.M) * max_top_k * kEuBytes;
        const size_t route_bytes = device_topk ? weight_base + (weight_base - id_base) : id_base;
        const bool pair_cb = g.M <= 4u && ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD") &&
                             !env_flag("CV84X6_MOE_NO_CB_PAIR");

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(g.M) << 32) ^
                            (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 50) ^
                            (static_cast<uint64_t>(static_shexp ? 1u : 0u) << 51) ^
                            (static_cast<uint64_t>(pair_cb) << 52) ^
                            (static_cast<uint64_t>(device_topk) << 53) ^
                            0x4D4F4543ULL;
        plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);

        CachedMoePrefillAttnPlan* plan = nullptr;
        auto it = ctx.moe_prefill_plans.find(plan_key);
        if (it != ctx.moe_prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                !ctx.moe_prefill_lru.empty()) {
                uint64_t ev = ctx.moe_prefill_lru.front();
                ctx.moe_prefill_lru.pop_front();
                ctx.moe_prefill_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                g.M, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                g.M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, rotary_dim, kv_bucket, false, compact.rows);

            CachedMoePrefillAttnPlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.chunk_M = g.M;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            built.fa_n_streams = g.M;
            built.fa_per_stream_kv_read = per_stream_read;
            built.fa_per_token_kv_write = per_token_write;
            built.has_head = true;
            built.attn_router_cmds.resize(n_layers);
            built.shexp_cmds.resize(n_layers);
            built.cb_tails.resize(n_layers);

            MoeAttnCbParams cb;
            cb.fa_n_streams = g.M;
            cb.fa_per_stream_kv_read = per_stream_read;
            cb.fa_per_token_kv_write = per_token_write;
            cb.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;

            for (size_t i = 0; i < n_layers; ++i) {
                MultiCoreCmdBuffer cmd(rt->topology());
                uint16_t msg = 0x18;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, i, g.M, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[i], cb, tcfg);
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                if (!g.layers[i].is_moe) {
                    emit_transformer_ffn_4core(cmd, tcfg, msg);
                } else if (device_topk) {
                    auto rtk = make_router_topk(g, aux, i, nlayout);
                    rtk.M = g.M;
                    rtk.tag_scratch = 11u;
                    rtk.offset_top_idx_eu = id_base;
                    rtk.offset_top_w_eu = weight_base;
                    emit_moe_router_topk_4core(cmd, rtk, msg);
                } else {
                    emit_moe_layer_router_step(cmd, g, i, g.M, nlayout, aux, msg);
                }
                cmd.finalize();
                if (g.layers[i].is_gdn) {
                    cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[i].gdn_conv_w_off, kSlotGdnConvW);
                }
                if (pair_cb && i > 0u && g.layers[i - 1u].is_moe) {
                    built.cb_tails[i] = std::move(cmd);
                } else {
                    built.attn_router_cmds[i] = detail::StaticProgram::share(*rt, cmd, ctx.opt_mmap_ion);
                }

                if (g.layers[i].is_moe && static_shexp && moe_w[i].has_shared) {
                    const auto sc = shared_expert_config(g, i, moe_w[i], g.M, nlayout, mscratch);
                    MultiCoreCmdBuffer shc(rt->topology());
                    emit_moe_shared_expert_prefill_4core(shc, sc);
                    shc.finalize();
                    built.shexp_cmds[i] = detail::StaticProgram::share(*rt, shc, ctx.opt_mmap_ion);
                }
            }

            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                return GGML_STATUS_FAILED;
            }
            OutputHeadConfig hc;
            hc.M = g.M;
            hc.hidden_size = g.hidden_size;
            hc.vocab_size = g.vocab_size;
            hc.lm_head_bits = hmeta.weight_bits;
            hc.group_size = hmeta.group_size;
            hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
            hc.rms_eps = g.output_norm_eps;
            hc.has_output_bias = (g.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = nlayout.hidden;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = nlayout.norm;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
            hc.offset_lm_head_w = hmeta.w_offset;
            hc.offset_lm_head_q = hmeta.q_offset;
            if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            built.head_cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);

            auto ins = ctx.moe_prefill_plans.emplace(plan_key, std::move(built));
            ctx.moe_prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const uint64_t moe_base = plan->neuron_layout.total_bytes;
        ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.router_ion, route_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));
        ctx.last_mask_kv_bucket = 0;

        // Write [B, hidden] BF16 hidden states directly into mapped neuron_ion
        const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE + multi-seq attention mask into mapped rope_mask_ion
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    mapped_rope + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                      g.M, first_fa->head_dim, cos_p, sin_p);
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        auto make_cb_attn_req = [&](size_t li) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            if (g.layers[li].is_gdn) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else {
                if (per_stream_read) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                        req.inputs.push_back({kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes,
                                              make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    }
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                }
                for (uint32_t s = 0; s < g.M; ++s) {
                    uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                    uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % max_seq);
                    uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                                       static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                    req.inputs.push_back({kv_buf->base_addr + w_shift,
                                          make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            }
            req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            if (plan->attn_router_cmds[li]) plan->attn_router_cmds[li]->fill_request(req);
            return req;
        };

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
        const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
        double tp_jit = 0.0, tp_up = 0.0, tp_npu = 0.0;
        size_t tot_buckets = 0, tot_bdc_b = 0, tot_gdma_b = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch Layer 0 Attn + Router
        {
            const double t0 = do_prof ? now_ms() : 0.0;
            rt->launch_sync(make_cb_attn_req(0));
            ctx.stats.multi_fullnet_launches++;
            if (do_prof) tp_npu += now_ms() - t0;
        }

        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        MultiCoreCmdBuffer moe_cmd(rt->topology());

        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l = g.layers[i];
            if (!l.is_moe) {
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_sync(make_cb_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches++;
                } else {
                    MultiFullnetRequest hreq;
                    hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                    plan->head_cmd.fill_request(hreq);
                    rt->launch_sync(hreq);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
                continue;
            }
            const auto& mw = moe_w[i];
            const uint32_t E = l.moe.n_experts;

            // Overlap: launch static SharedExp_i on NPU IMMEDIATELY while CPU routes & builds routed buckets!
            const bool launched_static_sh = static_shexp && mw.has_shared && plan->shexp_cmds[i];
            if (launched_static_sh) {
                MultiFullnetRequest sreq;
                sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                plan->shexp_cmds[i]->fill_request(sreq);
                rt->launch_async(sreq);
                ctx.stats.multi_fullnet_launches++;
            }

            const double tr0 = do_prof ? now_ms() : 0.0;
            const float* scores_ptr = nullptr;
            const size_t sc_cnt = route_bytes / sizeof(float);
            if (mapped_router) {
                ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(sc_cnt);
                ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }

            MoeRouteResult route;
            if (device_topk) {
                if (!std::all_of(scores_ptr, scores_ptr + static_cast<size_t>(g.M) * E,
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("non-finite batched MoE route");
                }
                const auto* data = reinterpret_cast<const uint8_t*>(scores_ptr);
                route = moe_bucket_topk(data + id_base, data + weight_base, g.M, E, l.moe.top_k, 16u);
            } else {
                MoeRoutingParams rp;
                rp.n_experts = E;
                rp.top_k = l.moe.top_k;
                rp.gating_func = l.moe.gating_func;
                rp.normalize_weights = l.moe.normalize_weights;
                rp.norm_eps = l.moe.norm_eps;
                rp.clamp_min = l.moe.clamp_min;
                rp.weights_scale = l.moe.weights_scale;
                const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                        rp.gating_func == MoeGatingFunc::Sigmoid);
                const float* bias_ptr = aux.layers[i].exp_probs_b_host.empty()
                                            ? nullptr
                                            : aux.layers[i].exp_probs_b_host.data();
                route = moe_route_tokens(scores_ptr, g.M, rp,
                                                        /*scores_are_probs=*/npu_gated, bias_ptr,
                                                        /*max_bucket_tm=*/16u);
            }
            tot_buckets += route.buckets.size();
            if (do_prof) tp_jit += now_ms() - tr0;

            MoeFfnPrefillConfig pc;
            pc.M = g.M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.up_bits = mw.up_bits;
            pc.down_bits = mw.down_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w;
            pc.base_gate_q = mw.gate_q;
            pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w;
            pc.base_up_q = mw.up_q;
            pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w;
            pc.base_down_q = mw.down_q;
            pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w;
            pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w;
            pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w;
            pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = plan->neuron_layout.norm;
            pc.offset_hidden = plan->neuron_layout.hidden;
            pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + plan->moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + plan->moe_scratch.shexp_gate_f;
            pc.emit_stage1_gather = true;
            pc.emit_shared_expert = !launched_static_sh;
            pc.emit_stage4_scatter = true;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = true;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            // Static shared expert work can overlap host routing in either mode.
            // Pair with the next attention group, leaving the large head resident.
            const auto* tail = (pair_cb && i + 1u < n_layers && !plan->attn_router_cmds[i + 1u])
                                   ? &plan->cb_tails[i + 1u]
                                   : nullptr;
            MultiFullnetRequest mreq;
            assemble_and_make_moe_req(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                      tp_jit, tp_up, tot_bdc_b, tot_gdma_b, do_prof, tail);

            const double tn0 = do_prof ? now_ms() : 0.0;
            if (tail) {
                auto bindings = make_cb_attn_req(i + 1u);
                mreq.inputs = std::move(bindings.inputs);
                mreq.outputs = std::move(bindings.outputs);
                rt->launch_sync(mreq);
                ctx.stats.multi_fullnet_launches++;
            } else if (i + 1u < n_layers) {
                rt->launch_async(mreq);
                rt->launch_sync(make_cb_attn_req(i + 1u));
                ctx.stats.multi_fullnet_launches += 2;
            } else {
                rt->launch_async(mreq);
                MultiFullnetRequest hreq;
                hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                plan->head_cmd.fill_request(hreq);
                rt->launch_sync(hreq);
                ctx.stats.multi_fullnet_launches += 2;
            }
            if (do_prof) tp_npu += now_ms() - tn0;
        }
        if (do_prof) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] cb_decode B=%u: jit+route=%.2fms upload=%.2fms npu=%.2fms "
                         "total=%.2fms avg_uniq_exp=%.1f/layer bdc=%.1fMB gdma=%.1fMB\n",
                         g.M, tp_jit, tp_up, tp_npu, tp_jit + tp_up + tp_npu,
                         static_cast<double>(tot_buckets) / static_cast<double>(n_layers),
                         tot_bdc_b / 1e6, tot_gdma_b / 1e6);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(g.M);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(g.M, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // PREFILL / MULTI-STREAM PREFILL / MIXED PREFILL+DECODE PATH:
    //   - Zero-copy direct-to-mapped-ION 4-core parallel command assembly + flush!
    //   - Static SharedExp async launch + 2-Wave CPU/NPU pipelining!
    //   - 64-lane vectorized double-buffered Stage 4 Scatter-Reduce + 16-lane Gather!
    //   - Supports single-stream, equal multi-stream (llama-perplexity n_seq=4!), & mixed batches!
    // ========================================================================
    ctx.last_mask_kv_bucket = 0;
    const bool need_h_nextn_all = g.h_nextn_dev || (state.gdn_is_replay && g.h_nextn_tensor);
    const bool want_all_outputs = !g.inp_out_ids || need_h_nextn_all;
    if (g.has_output_norm || g.has_lm_head) {
        const size_t rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(rows * g.hidden_size, 0);
    }

    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    const bool static_shexp = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");

    // Check equal multi-stream contiguous layout (e.g. llama-perplexity default n_seq=4!)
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

    // Check single-stream contiguous layout
    bool is_single_contiguous = n_kv_streams == 1u &&
        (!has_kv_rows || (!shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), mask_cols)) ||
         env_flag("CV84X6_NO_COMPACT_KV"));
    if (is_single_contiguous) {
        const int64_t k0 = ctx.host_kidxs_buf[0];
        for (uint32_t m = 1; m < g.M; ++m) {
            if (ctx.host_kidxs_buf[m] != k0 + static_cast<int64_t>(m)) {
                is_single_contiguous = false;
                break;
            }
        }
    }

    auto build_prefill_attn_plan = [&](uint32_t cur_M, uint32_t kv_bucket,
                                       const MoeAttnCbParams& cb) -> CachedMoePrefillAttnPlan {
        NeuronLayout nlayout = plan_neuron_layout(
            cur_M, g.hidden_size, plan_ffn_size,
            n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
            any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
            any_sep_attn_gate);
        MoeScratchLayout mscratch = plan_moe_scratch_layout(
            cur_M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp, /*reuse_input_rows=*/true);
        RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, rotary_dim, kv_bucket, cb.fa_causal_suffix, cb.index_streams);

        CachedMoePrefillAttnPlan p;
        p.neuron_layout = nlayout;
        p.moe_scratch = mscratch;
        p.rope_layout = rlayout;
        p.chunk_M = cur_M;
        p.kv_bucket = kv_bucket;
        p.max_experts = max_experts;
        p.fa_n_streams = cb.fa_n_streams;
        p.fa_per_stream_kv_read = cb.fa_per_stream_kv_read;
        p.fa_per_token_kv_write = cb.fa_per_token_kv_write;
        p.attn_router_cmds.resize(n_layers);
        p.shexp_cmds.resize(n_layers);
        p.attn_bases.resize(n_layers);
        p.shared_bases.resize(n_layers);

        // This layout describes the bytes written by a program. Compute it
        // also for layers borrowed from a previous KV window, which skip JIT.
        p.prefill_selection.resize(n_layers);
        if (cur_M >= 64 && g.hidden_size >= 1024 && !env_flag("CV84X6_MOE_NO_SELECT_ROWS")) {
            for (size_t i = 0; i < n_layers; ++i) {
                if (!g.layers[i].is_moe) continue;
                const auto& moe = g.layers[i].moe;
                if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                    aux.layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16 &&
                    moe.n_experts >= 64 && moe.n_experts <= 1024) {
                    p.prefill_selection[i] = moe.top_k;
                    p.prefill_iota_offset = align_up_sz(size_t(cur_M) * max_experts * 4, 64);
                }
            }
        }

        // Recurrent layers and shared experts have no dependency on the KV
        // window. Share their immutable programs with a live, compatible plan.
        // No separate cache holds ION after the last referencing plan expires.
        p.prefill_owner = {g.structural_hash, cur_M, cb.gdn_n_seqs,
            cb.gdn_conv_slot_stride, cb.gdn_rec_slot_stride, gdn_fp32, static_shexp,
            cb.skip_start_barrier, nlayout.total_bytes, mscratch.total_bytes,
            aux.aux_ion.device_addr(), gdn_conv4_base, cb.replay_key};
        for (const auto& kv : ctx.moe_prefill_plans) {
            const auto& other = kv.second;
            if (other.prefill_owner != p.prefill_owner || other.attn_router_cmds.size() != n_layers ||
                other.prefill_selection != p.prefill_selection || other.prefill_iota_offset != p.prefill_iota_offset)
                continue;
            for (size_t i = 0; i < n_layers; ++i) {
                if (g.layers[i].is_gdn) {
                    p.attn_router_cmds[i] = other.attn_router_cmds[i];
                    p.attn_bases[i] = other.attn_bases[i];
                }
            }
            p.shexp_cmds = other.shexp_cmds;
            p.shared_bases = other.shared_bases;
            break;
        }
        // An attention/router or shared-expert submission has independent
        // address tags. Compile and upload once per distinct relative layout.
        // A layer with even one different offset gets its own program.
        const bool rebase = !env_flag("CV84X6_MOE_NO_REBASE");
        using Key = detail::MoeProgramKey;
        using Program = CachedMoePrefillAttnPlan::Program;
        struct Attn {
            TransformerLayerConfig t;
            MoeRouterConfig r;
            uint64_t conv;
        };
        std::vector<Attn> attn(n_layers);
        std::vector<MoeFfnPrefillConfig> shared(n_layers);
        auto compile = [&](std::vector<Program>& programs, auto prepare, auto emit) {
            std::vector<Key> keys;
            std::vector<size_t> unique, owner(n_layers, n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                if (programs[i]) continue;
                Key key;
                if (!prepare(i, key)) continue;
                const auto it = rebase ? std::find(keys.begin(), keys.end(), key) : keys.end();
                if (it == keys.end()) {
                    keys.push_back(std::move(key));
                    unique.push_back(i);
                } else {
                    owner[i] = unique[it - keys.begin()];
                }
            }
            // Bound host memory in the heterogeneous case. bmlib uploads
            // stay serialized on the submitting thread.
            size_t bytes = 0;
            for (size_t base = 0; base < unique.size(); base += kCoreNum) {
                const size_t count = std::min<size_t>(kCoreNum, unique.size() - base);
                std::array<MultiCoreCmdBuffer, kCoreNum> cmds;
                g_thread_pool().parallel_for(count, 1, [&](size_t begin, size_t end) {
                    for (size_t j = begin; j < end; ++j) {
                        cmds[j] = MultiCoreCmdBuffer(rt->topology());
                        emit(unique[base + j], cmds[j]);
                    }
                });
                for (size_t j = 0; j < count; ++j) {
                    auto& prog = programs[unique[base + j]];
                    prog = detail::StaticProgram::share(*rt, cmds[j], ctx.opt_mmap_ion);
                    bytes += prog->storage.size();
                }
            }
            size_t reused = 0;
            for (size_t i = 0; i < n_layers; ++i) {
                if (owner[i] == n_layers) continue;
                programs[i] = programs[owner[i]];
                ++reused;
            }
            if (env_flag("CV84X6_MOE_PROFILE") && !unique.empty()) {
                std::fprintf(stderr, "[cv84x6-moe-plan] %s M=%u kv=%u unique=%zu reused=%zu bytes=%zu\n",
                             &programs == &p.shexp_cmds ? "shared" : "attn", cur_M, kv_bucket,
                             unique.size(), reused, bytes);
            }
        };
        compile(p.attn_router_cmds, [&](size_t i, Key& key) {
            auto& x = attn[i];
            fill_moe_attn_layer_cfg(ctx, g, i, cur_M, kv_bucket, max_seq,
                                    n_heads, n_kv_heads, head_dim, rotary_dim,
                                    nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                    aux, gdn_conv4_layer_offs[i], cb, x.t);
            if (!g.layers[i].is_moe) {
                x.conv = aux.layers[i].gdn_conv_w_off;
                if (rebase) {
                    key.fields = {UINT64_MAX, static_cast<uint64_t>(i)};
                }
                return true;
            }
            x.r = moe_router_config(g, i, cur_M, nlayout, aux);
            x.r.select_k = p.prefill_selection[i];
            x.r.offset_iota_u32 = p.prefill_iota_offset;
            x.conv = aux.layers[i].gdn_conv_w_off;
            if (rebase) key = Key::attention(x.t, x.r, x.conv, p.attn_bases[i]);
            return true;
        }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
            auto& x = attn[i];
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, x.t, msg);
            if (!g.layers[i].is_moe) {
                emit_transformer_ffn_4core(cmd, x.t, msg);
            } else {
                x.r.barrier_msg_id = msg;
                emit_moe_router_4core(cmd, x.r);
            }
            cmd.finalize();
            if (x.t.is_gdn) cmd.patch_addresses(PatchRole::Weight, 13u, x.conv, kSlotGdnConvW);
        });
        if (static_shexp) {
            compile(p.shexp_cmds, [&](size_t i, Key& key) {
                if (!g.layers[i].is_moe || !moe_w[i].has_shared) return false;
                shared[i] = shared_expert_config(g, i, moe_w[i], cur_M, nlayout, mscratch);
                if (rebase) key = Key::shared(shared[i], p.shared_bases[i]);
                return true;
            }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
                emit_moe_shared_expert_prefill_4core(cmd, shared[i]);
                cmd.finalize();
            });
        }
        return p;
    };

    // Execute one prefill chunk of tokens `tok_list` (length cur_M) with a given plan and attn_req builder
    auto run_moe_prefill_chunk = [&](const std::vector<uint32_t>& tok_list,
                                     CachedMoePrefillAttnPlan* plan,
                                     const std::function<MultiFullnetRequest(size_t)>& make_attn_req,
                                     const detail::PrefillRows* packed = nullptr) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const uint32_t kv_bucket = plan->kv_bucket;
        const uint64_t moe_base = plan->neuron_layout.total_bytes;
        ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        if (plan->prefill_iota_offset) {
            std::vector<uint32_t> iota(plan->max_experts);
            for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
            ensure_ion(ctx.router_ion, plan->prefill_iota_offset + iota.size() * sizeof(uint32_t));
            ctx.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), plan->prefill_iota_offset);
        } else {
            ensure_ion(ctx.router_ion, static_cast<size_t>(cur_M) * plan->max_experts * sizeof(float));
        }

        if (n_gdn_layers > 0) {
            if (ctx.cached_gdn_wy_bytes.empty()) {
                fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
            }
            if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() ||
                ctx.gdn_wy_offset != plan->neuron_layout.gdn_wy_const) {
                ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                      plan->neuron_layout.gdn_wy_const);
                ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
                ctx.gdn_wy_offset = plan->neuron_layout.gdn_wy_const;
            }
        }

        // Upload chunk BF16 hidden states directly into mapped neuron_ion
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        bool contiguous_toks = true;
        for (uint32_t i = 1; i < cur_M; ++i) {
            if (tok_list[i] != tok_list[0] + i) { contiguous_toks = false; break; }
        }
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                if (contiguous_toks) {
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + tok_list[0],
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                } else {
                    std::vector<int32_t> gids(cur_M);
                    for (uint32_t i = 0; i < cur_M; ++i) gids[i] = tok_ids_ptr[tok_list[i]];
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gids.data(),
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                }
            } else if (contiguous_toks) {
                std::memcpy(dst, ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                            chunk_bytes);
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            std::vector<uint16_t> tmp_in(static_cast<size_t>(cur_M) * g.hidden_size);
            if (use_fused_get_rows) {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp_in.data());
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(tmp_in.data() + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.upload(tmp_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE + exact attention mask for `tok_list` directly into mapped rope_mask_ion
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used && contiguous_toks) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + tok_list[0];
        } else if (!mrope_used) {
            chunk_pos.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) chunk_pos[i] = ctx.host_pos_buf[tok_list[i]];
            chunk_pos_ptr = chunk_pos.data();
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t axis = 0; axis < 4u; ++axis) {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    chunk_pos[axis * cur_M + i] = ctx.host_pos_buf[axis * g.M + tok_list[i]];
                }
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                          cur_M, first_fa->head_dim, cos_p, sin_p);
            }
            if (packed) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(mapped_rope + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
            else fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                      cur_M, first_fa->head_dim, cos_p, sin_p);
            if (packed) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
            else fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        double tp_attn0 = 0.0, tp_route = 0.0, tp_jit_w0 = 0.0, tp_jit_w1 = 0.0, tp_upload = 0.0, tp_npu = 0.0;
        size_t tot_buckets = 0, tot_bdc_bytes = 0, tot_gdma_bytes = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch Layer 0 Attention + Router
        {
            const double t0 = do_prof ? now_ms() : 0.0;
            rt->launch_sync(make_attn_req(0));
            ctx.stats.multi_fullnet_launches++;
            if (do_prof) tp_attn0 += now_ms() - t0;
        }

        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        MultiCoreCmdBuffer moe_cmd(rt->topology());

        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l = g.layers[i];
            if (!l.is_moe) {
                if (i + 1u < n_layers) {
                    const double tn0 = do_prof ? now_ms() : 0.0;
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches++;
                    if (do_prof) tp_npu += now_ms() - tn0;
                }
                continue;
            }
            const auto& mw = moe_w[i];
            const uint32_t E = l.moe.n_experts;

            // 1. Launch static SharedExp_i on NPU IMMEDIATELY (overlaps with CPU routing + Wave 0 assembly!)
            const bool launched_static_sh = static_shexp && mw.has_shared && plan->shexp_cmds[i];
            if (launched_static_sh) {
                MultiFullnetRequest sreq;
                sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({wbuf0->base_addr + plan->shared_bases[i], make_tagged_addr(kTagLayerWeights, 0), 0});
                plan->shexp_cmds[i]->fill_request(sreq);
                rt->launch_async(sreq);
                ctx.stats.multi_fullnet_launches++;
            }

            // 2. Host Top-K routing + bucketing
            const double tr0 = do_prof ? now_ms() : 0.0;
            const float* scores_ptr = nullptr;
            const uint32_t select_k = plan->prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? 2 * select_k + 1 : E);
            if (mapped_router) {
                ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(sc_cnt);
                ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }

            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = l.moe.top_k;
            rp.gating_func = l.moe.gating_func;
            rp.normalize_weights = l.moe.normalize_weights;
            rp.norm_eps = l.moe.norm_eps;
            rp.clamp_min = l.moe.clamp_min;
            rp.weights_scale = l.moe.weights_scale;
            const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                    rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = aux.layers[i].exp_probs_b_host.empty()
                                        ? nullptr
                                        : aux.layers[i].exp_probs_b_host.data();
            MoeRouteResult route = select_k
                ? moe_route_selected(scores_ptr, cur_M, rp, 2048u)
                : moe_route_tokens(scores_ptr, cur_M, rp, npu_gated, bias_ptr, 2048u);
            tot_buckets += route.buckets.size();
            if (do_prof) tp_route += now_ms() - tr0;

            MoeFfnPrefillConfig pc;
            pc.M = cur_M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.up_bits = mw.up_bits;
            pc.down_bits = mw.down_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w;
            pc.base_gate_q = mw.gate_q;
            pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w;
            pc.base_up_q = mw.up_q;
            pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w;
            pc.base_down_q = mw.down_q;
            pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w;
            pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w;
            pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w;
            pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = plan->neuron_layout.norm;
            pc.offset_hidden = plan->neuron_layout.hidden;
            pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + plan->moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + plan->moe_scratch.shexp_gate_f;
            if (vec_s4 && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                upload_moe_routes(ctx, route, moe_base, plan->moe_scratch, pc);
            }
            pc.emit_shared_expert = !launched_static_sh;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = true;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            // 3. Wave-split CPU/NPU async overlap when >= 16 buckets:
            //    Wave 0 (slot 0): Gather + first 1/4 buckets by default -> launch_async IMMEDIATELY!
            //    Wave 1 (slot 1): remaining buckets + 64-lane Batched Scatter-Reduce built WHILE NPU runs Wave 0!
            //    Next layer Attn_{i+1}+Router_{i+1} is queued directly onto TPU coprocessor FIFO ring behind Wave 1!
            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            if (do_wave_split) {
                const uint32_t split_idx = static_cast<uint32_t>(
                    std::max<size_t>(2u, route.buckets.size() / wave_div));
                MoeFfnPrefillConfig w0 = pc;
                w0.bucket_begin = 0u;
                w0.bucket_end = split_idx;
                w0.emit_stage1_gather = true;
                w0.emit_stage4_scatter = false;

                MultiFullnetRequest req0;
                assemble_and_make_moe_req(0, w0, route, moe_cmd, req0,
                                          tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                rt->launch_async(req0);
                ctx.stats.multi_fullnet_launches++;

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = split_idx;
                w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                w1.emit_stage1_gather = false;
                w1.emit_shared_expert = false;
                w1.emit_stage4_scatter = true;

                MultiFullnetRequest req1;
                assemble_and_make_moe_req(1, w1, route, moe_cmd, req1,
                                          tp_jit_w1, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_async(req1);
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches += 2;
                } else {
                    rt->launch_sync(req1);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
            } else {
                MultiFullnetRequest mreq;
                assemble_and_make_moe_req(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                          tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_async(mreq);
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches += 2;
                } else {
                    rt->launch_sync(mreq);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
            }
        }
        if (do_prof) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] prefill M=%u wave=%d mmap=%d vecs4=%d cbzb=%d sh=%d: "
                         "attn0=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms up=%.2fms npu_wait=%.2fms "
                         "total=%.2fms buckets=%zu bdc=%.1fMB gdma=%.1fMB\n",
                         cur_M, wave_split_en ? 1 : 0, (ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD")) ? 1 : 0,
                         vec_s4 ? 1 : 0, cb_zb ? 1 : 0, static_shexp ? 1 : 0,
                         tp_attn0, tp_route, tp_jit_w0, tp_jit_w1, tp_upload, tp_npu,
                         tp_attn0 + tp_route + tp_jit_w0 + tp_jit_w1 + tp_upload + tp_npu,
                         tot_buckets, tot_bdc_bytes / 1e6, tot_gdma_bytes / 1e6);
        }

        // Collect output hidden states for this chunk
        if (g.has_output_norm || g.has_lm_head) {
            if (want_all_outputs) {
                if (contiguous_toks) {
                    ctx.neuron_ion.download(
                        ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                        static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t),
                        plan->neuron_layout.hidden);
                } else {
                    std::vector<uint16_t> tmp_h(static_cast<size_t>(cur_M) * g.hidden_size);
                    ctx.neuron_ion.download(tmp_h.data(), tmp_h.size() * sizeof(uint16_t),
                                            plan->neuron_layout.hidden);
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                    tmp_h.data() + static_cast<size_t>(i) * g.hidden_size,
                                    static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                    }
                }
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    const int32_t tok = ctx.host_outids_buf[oi];
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        if (static_cast<int32_t>(tok_list[i]) == tok) {
                            ctx.neuron_ion.download(
                                ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t),
                                plan->neuron_layout.hidden +
                                    static_cast<size_t>(i) * g.hidden_size * sizeof(uint16_t));
                            break;
                        }
                    }
                }
            }
        }
    };

    if (is_equal_multistream && (n_gdn_layers == 0 || gdn_n_seqs == graph_fa_streams)) {
        // Equal Multi-Stream Prefill (e.g. llama-perplexity default n_seq=4!)
        const uint32_t max_tps_chunk = std::max<uint32_t>(1u, 1024u / graph_fa_streams);
        for (uint32_t t0 = 0; t0 < graph_fa_tps; t0 += max_tps_chunk) {
            const uint32_t cur_tps = std::min(max_tps_chunk, graph_fa_tps - t0);
            const uint32_t cur_M = graph_fa_streams * cur_tps;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list[s * cur_tps + ii] = s * graph_fa_tps + t0 + ii;
                }
            }
            const uint32_t max_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, max_seq);
            const uint64_t plan_key = g.structural_hash ^
                                      (static_cast<uint64_t>(cur_M) << 32) ^
                                      (static_cast<uint64_t>(graph_fa_streams) << 44) ^
                                      (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                      (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                      0x4D4F454DULL ^ make_cb(t0 == 0, t0 + cur_tps == graph_fa_tps).replay_key;
            CachedMoePrefillAttnPlan* plan = nullptr;
            auto it = ctx.moe_prefill_plans.find(plan_key);
            if (it != ctx.moe_prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                    !ctx.moe_prefill_lru.empty()) {
                    uint64_t ev = ctx.moe_prefill_lru.front();
                    ctx.moe_prefill_lru.pop_front();
                    ctx.moe_prefill_plans.erase(ev);
                }
                auto cb = make_cb(t0 == 0, t0 + cur_tps == graph_fa_tps);
                cb.fa_n_streams = graph_fa_streams;
                cb.fa_per_stream_kv_read = true;
                cb.fa_per_token_kv_write = true;
                cb.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
                cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(cur_M, kv_bucket, cb));
                ctx.moe_prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
            auto make_ms_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                        const int64_t k_first = ctx.host_kidxs_buf[tok_list[s * cur_tps]];
                        const uint32_t strm = static_cast<uint32_t>(k_first / max_seq);
                        const uint32_t local_c = static_cast<uint32_t>(k_first % max_seq);
                        const uint64_t r_base = kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes;
                        const uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                        req.inputs.push_back({r_base, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        req.inputs.push_back({w_base, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, plan, make_ms_req);
        }
    } else if (is_single_contiguous && kv_rows_slices == 1u && (n_gdn_layers == 0 || gdn_n_seqs == 1u)) {
        // Single-Stream Contiguous Prefill (pp64 / pp256 / pp512 / pp1024 / pp2048!)
        const uint32_t chunk_cap = std::min<uint32_t>(g.M, 2048u);
        const uint32_t start_pos = static_cast<uint32_t>(ctx.host_kidxs_buf[0]);
        for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
            const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
            const uint32_t cur_kv_start = start_pos + c0;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) tok_list[i] = c0 + i;
            const uint32_t max_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, max_seq, cur_M >= 256u && !has_kv_rows);
            const bool causal = !has_kv_rows && detail::causal_suffix(cur_M, cur_kv_start, kv_bucket,
                has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * mask_cols : nullptr, mask_cols);
            const uint64_t plan_key = g.structural_hash ^
                                      (static_cast<uint64_t>(cur_M) << 32) ^
                                      (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                      (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                      (static_cast<uint64_t>(static_shexp ? 1u : 0u) << 57) ^
                                      (static_cast<uint64_t>(causal) << 58) ^
                                      0x4D4F4550ULL ^ make_cb(c0 == 0, c0 + cur_M == g.M).replay_key;

            CachedMoePrefillAttnPlan* plan = nullptr;
            auto cb = make_cb(c0 == 0, c0 + cur_M == g.M);
            cb.fa_causal_suffix = causal;
            cb.gdn_n_seqs = 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            if (cur_M == chunk_cap) {
                auto it = ctx.moe_prefill_plans.find(plan_key);
                if (it != ctx.moe_prefill_plans.end()) {
                    plan = &it->second;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                        !ctx.moe_prefill_lru.empty()) {
                        uint64_t ev = ctx.moe_prefill_lru.front();
                        ctx.moe_prefill_lru.pop_front();
                        ctx.moe_prefill_plans.erase(ev);
                    }
                    auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(cur_M, kv_bucket, cb));
                    ctx.moe_prefill_lru.push_back(plan_key);
                    plan = &ins.first->second;
                }
            } else {
                if (ctx.tail_moe_prefill_key == plan_key && !ctx.tail_moe_prefill_plan.attn_router_cmds.empty()) {
                    plan = &ctx.tail_moe_prefill_plan;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    ctx.tail_moe_prefill_plan = build_prefill_attn_plan(cur_M, kv_bucket, cb);
                    ctx.tail_moe_prefill_key = plan_key;
                    plan = &ctx.tail_moe_prefill_plan;
                }
            }

            const uint64_t kv_write_shift = static_cast<uint64_t>(cur_kv_start) * first_fa->head_dim * 2ULL;
            auto make_attn_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, plan, make_attn_req);
        }
    } else if (n_kv_streams == 1u) {
        // A shared KV address space does not imply a single recurrent state.
        // Slice along time, keeping the same GDN slots in each chunk.
        // Explicit write runs stay physical even with compacted KV reads.
        const uint32_t nseq = n_gdn_layers ? gdn_n_seqs : kv_rows_slices;
        if (!nseq || g.M % nseq != 0u) return GGML_STATUS_FAILED;
        const uint32_t tps = g.M / nseq;
        const uint32_t step = nseq == 1u ? tps : std::max(1u, 1024u / nseq);
        for (uint32_t t = 0; t < tps; t += step) {
            const uint32_t count = std::min(tps - t, step);
            const uint32_t cur_M = nseq * count;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t seq = 0; seq < nseq; ++seq) {
                for (uint32_t i = 0; i < count; ++i) {
                    tok_list[seq * count + i] = seq * tps + t + i;
                }
            }
            auto packed = has_kv_rows && kv_rows_slices == nseq &&
                          !env_flag("CV84X6_NO_COMPACT_KV")
                ? detail::PrefillRows::make(nseq, g.M, max_seq, tok_list,
                                            ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), mask_cols)
                : detail::PrefillRows{};
            if (shifted) kv_buf->order_rows(packed.view, &packed.columns);
            const uint32_t need = packed.view.rows ? packed.view.longest
                                                   : compute_max_active_kv_for_tokens(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
            const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return ctx.host_kidxs_buf[tok_list[i]];
            });
            auto cb = make_cb(t == 0, t + count == tps);
            cb.index_streams = packed.view.rows;
            cb.fa_n_streams = std::max(1u, cb.index_streams);
            cb.fa_kv_write_runs = runs;
            cb.gdn_n_seqs = n_gdn_layers ? nseq : 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            CachedMoePrefillAttnPlan tmp_plan = build_prefill_attn_plan(cur_M, kv_bucket, cb);
            auto make_mixed_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                tmp_plan.bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, &tmp_plan, make_mixed_req, packed.view.rows ? &packed : nullptr);
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    nextn.prefill(need_h_nextn_all);

    // Lazy Output Head (supports single-row stochastic & multi-row --backend-sampling!)
    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hmeta.w_offset;
        pe.lm_head_q_off = hmeta.q_offset;
        pe.lm_head_bits = hmeta.weight_bits;
        pe.lm_head_gs = hmeta.group_size;
        pe.lm_head_sym_zp = hmeta.sym_zp_bf16;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_softcap = g.logit_softcap;

        const bool need_immediate_head =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) ||
            !g.sampled_rows.empty();
        if (need_immediate_head) {
            const uint32_t n_out = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(n_out) * g.hidden_size * sizeof(uint16_t), 4096u);
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(n_out) * g.vocab_size * sizeof(uint16_t));
            const uint64_t h_hash = g.structural_hash ^ (static_cast<uint64_t>(n_out) << 32) ^ 0x48454144ULL;
            if (ctx.head_plan.M != n_out || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = n_out;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = n_out;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(n_out) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
                run_moe_sampling_tail(n_out);
            } else {
                finish_moe_greedy_argmax_rows(n_out, g.vocab_size);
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
