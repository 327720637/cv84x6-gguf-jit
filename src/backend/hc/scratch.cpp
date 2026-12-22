#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

void HcRequest::prepare_scratch() {
    scratch.neuron = plan_neuron_layout(
        M, g.hidden_size, graph.max_ffn_exp,
        graph.n_heads ? graph.n_heads : 16u, graph.n_kv_heads ? graph.n_kv_heads : 2u, graph.head_dim ? graph.head_dim : 256u,
        graph.any_attn_gate, graph.gdn_nk, graph.gdn_nv, graph.gdn_hd, /*allocate_gate_up=*/false);
    scratch.moe = plan_moe_scratch_layout(
        M, g.hidden_size, graph.max_ffn_exp, graph.max_top_k, graph.max_ffn_shexp, /*reuse_input_rows=*/M >= 8u);
    scratch.hc = plan_qwen4_scratch_layout(
        M, g.hidden_size, g.hc_mult, g.hc_low_rank,
        ple_emb_dim, graph.ple_hist, history.gdn_n_seqs, graph.idx_n_heads, graph.idx_head_dim);
    scratch.moe_base = scratch.neuron.total_bytes;
    scratch.q4_base = scratch.moe_base + scratch.moe.total_bytes;

    bool identity_out_ids = (g.n_outputs == M);
    if (identity_out_ids && !ctx.host_outids_buf.empty()) {
        if (ctx.host_outids_buf.size() != M) {
            identity_out_ids = false;
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                if (ctx.host_outids_buf[m] != static_cast<int32_t>(m)) {
                    identity_out_ids = false;
                    break;
                }
            }
        }
    }
    const bool fast_decode_m1 = M == 1u && g.hc_head.active && g.has_lm_head && g.n_outputs == 1u && graph.all_fast_tag_shift;
    const bool batched_cb_decode =
        M >= 2u && M <= GqaAttentionConfig::kMaxTagStreams &&
        !use_qsa_sparse && history.gdn_n_seqs == M &&
        g.hc_head.active && g.has_lm_head && identity_out_ids &&
        graph.all_fast_tag_shift && !env_flag("CV84X6_NO_BATCHED_1LAUNCH");

    // Retain the input layout for fallback and prefill. The scaled gather
    // view changes only address generation in the 1-launch decode program.
    scratch.gather = (fast_decode_m1 || batched_cb_decode) && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                  !env_flag("CV84X6_NO_HC_GATHER") && g.layers.front().is_gdn &&
                  g.layers.size() <= 64 && parse_moe_decode_mode() == MoeDecodeMode::ZeroBubble;
    if (scratch.gather) {
        scratch.views.resize(g.layers.size());
        for (size_t i = 0; i < scratch.views.size(); ++i) {
            const auto& w = graph.moe_w[i];
            const auto& m = g.layers[i].moe;
            const uint32_t h = g.hidden_size, n = m.ffn_exp_size;
            if (w.gate_sliced.enabled() || w.up_sliced.enabled() || w.down_sliced.enabled() ||
                aux.layers[i].has_exp_probs_b || m.gating_func != MoeGatingFunc::Softmax ||
                m.norm_eps != 0 || m.clamp_min * m.n_experts > 0.5f ||
                !detail::ExpertGatherView::plan({{
                    {n, h, w.gate_bits, w.gate_sym_zp, w.gate_w, w.gate_q, w.stride_gate},
                    {n, h, w.up_bits, w.up_sym_zp, w.up_w, w.up_q, w.stride_up},
                    {h, n, w.down_bits, w.down_sym_zp, w.down_w, w.down_q, w.stride_down}}},
                    m.n_experts, w.group_size, scratch.views[i])) {
                scratch.gather = false;
                break;
            }
        }
    }
    scratch.fast_decode = fast_decode_m1 || (batched_cb_decode && scratch.gather);
    // Before sparse selection begins, all layers can run at once. Keep
    // each index key alive until the final fence. Sparse steps must wait
    // for the selected IDs after each index projection.
    scratch.one_launch = scratch.gather && !use_qsa_sparse;
    scratch.raw_base = align_up_sz(scratch.q4_base + scratch.hc.total_bytes, 64u);
    scratch.raw_stride = scratch.one_launch ? align_up_sz(static_cast<size_t>(M) * graph.idx_head_dim * 2u, 64u) : 0;
    scratch.guard_base = scratch.raw_base + g.layers.size() * scratch.raw_stride;
    scratch.route_score_bytes = align_up_sz(static_cast<size_t>(M) * graph.max_experts * sizeof(float), 64u);
    const size_t route_w_bytes = align_up_sz(static_cast<size_t>(M) * graph.max_top_k * kEuBytes, 64u);
    scratch.guard_stride = scratch.route_score_bytes + route_w_bytes;
    scratch.guard_bytes = scratch.gather ? scratch.guard_stride * g.layers.size() : 0;
    scratch.half_R = graph.rotary_dim / 2u;
    scratch.qsa_sparse_kv_b = (graph.n_qsa_layers > 0)
                                         ? align_up(graph.qsa_top_k + graph.qsa_kpool - 1u, 64u)
                                         : 0u;
    scratch.n_pool_aligned = (graph.n_qsa_layers > 0)
                                        ? align_up(std::max<uint32_t>(graph.n_pool, 64u), 64u)
                                        : 0u;
    // The pool mask has its own binding. Sparse decode only needs the
    // gathered window; a growing archive must not move the route weights
    // and force the entire decode plan to be rebuilt.
    const uint32_t mask_span = scratch.fast_decode && use_qsa_sparse ? scratch.qsa_sparse_kv_b : kv_bucket_full;
    const uint32_t max_mask_cols = std::max({64u, scratch.half_R, mask_span, scratch.qsa_sparse_kv_b});
    scratch.rope = plan_rope_mask_layout(M, graph.rotary_dim, max_mask_cols);
    scratch.routing_w_off = scratch.rope.total_bytes;
    const size_t rw_bytes = align_up_sz(static_cast<size_t>(graph.max_top_k) * kEuBytes, 256u);

    ctx.ensure_ion(ctx.neuron_ion, scratch.guard_base + scratch.guard_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(scratch.routing_w_off + rw_bytes));
    ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(M) * graph.max_experts * sizeof(float));
    if (g.has_lm_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(std::max<uint32_t>(1u, g.n_outputs)) * g.vocab_size * sizeof(uint16_t));
    }

    // Upload GDN WY constants once for prefill (n_seq_tokens > 8)
    if (graph.n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, history.gdn_n_seqs)) > 8u) {
        if (ctx.cached_gdn_wy_bytes.empty()) {
            fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
        }
        if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() || ctx.gdn_wy_offset != scratch.neuron.gdn_wy_const) {
            ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                  static_cast<size_t>(scratch.neuron.gdn_wy_const));
            ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
            ctx.gdn_wy_offset = scratch.neuron.gdn_wy_const;
        }
    }

    // Upload input embeddings [M, hidden] BF16 -> nlayout.hidden, and PLE emb [M, ple_emb_dim] BF16 -> q4.ple_emb
    {
        const size_t in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
        if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
            uint8_t* np = static_cast<uint8_t*>(ctx.neuron_ion.map());
            std::memcpy(np + scratch.neuron.hidden, ctx.host_bf16_in.data(), in_bytes);
            ctx.neuron_ion.flush(static_cast<size_t>(scratch.neuron.hidden), in_bytes);
            if (!host_ple_bf16.empty()) {
                const size_t pb = host_ple_bf16.size() * sizeof(uint16_t);
                std::memcpy(np + scratch.q4_base + scratch.hc.ple_emb, host_ple_bf16.data(), pb);
                ctx.neuron_ion.flush(static_cast<size_t>(scratch.q4_base + scratch.hc.ple_emb), pb);
            }
        } else {
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(scratch.neuron.hidden));
            if (!host_ple_bf16.empty()) {
                ctx.neuron_ion.upload(host_ple_bf16.data(), host_ple_bf16.size() * sizeof(uint16_t),
                                      static_cast<size_t>(scratch.q4_base + scratch.hc.ple_emb));
            }
        }
    }

    // Upload RoPE cos/sin [M, half_R] F32 (and dense mask when !use_qsa_sparse)
    {
        std::vector<float> hcos(static_cast<size_t>(M) * scratch.half_R);
        std::vector<float> hsin(static_cast<size_t>(M) * scratch.half_R);
        compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), M, hcos.data(), hsin.data());
        const size_t cs_bytes = static_cast<size_t>(M) * scratch.half_R * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
            uint8_t* rp = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
            std::memcpy(rp + scratch.rope.cos_off, hcos.data(), cs_bytes);
            std::memcpy(rp + scratch.rope.sin_off, hsin.data(), cs_bytes);
            const size_t c_off = static_cast<size_t>(scratch.rope.cos_off);
            const size_t s_off = static_cast<size_t>(scratch.rope.sin_off);
            const size_t lo = std::min(c_off, s_off);
            const size_t hi = std::max(c_off, s_off) + cs_bytes;
            ctx.rope_mask_ion.flush(lo, hi - lo);
        } else {
            ctx.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(scratch.rope.cos_off));
            ctx.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(scratch.rope.sin_off));
        }
    }

    // Build KV write runs for FA layers (works for M=1 decode, M>1 prefill, and multi-seq CB!)
    for (uint32_t m = 0; m < M;) {
        uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[m]);
        uint32_t len = 1u;
        while (m + len < M &&
               static_cast<uint64_t>(ctx.host_kidxs_buf[m + len]) == cell0 + len &&
               ((cell0 % graph.max_seq) + len) < graph.max_seq) {
            ++len;
        }
        scratch.fa_kv_write_runs.push_back(KvWriteRun{m, len, cell0 % graph.max_seq});
        m += len;
    }
}

void HcRequest::build_exact_qsa_dense_mask(uint32_t m_start, uint32_t cur_m, uint32_t kv_b, float* dst) {
    std::fill(dst, dst + static_cast<size_t>(cur_m) * kv_b, -1e9f);
    if (graph.n_qsa_layers > 0) {
        const uint32_t col_limit = std::min(qsa_n_kv, kv_b);
        for (uint32_t i = 0; i < cur_m; ++i) {
            const uint32_t m = m_start + i;
            float* row = dst + static_cast<size_t>(i) * kv_b;
            const uint16_t* pmrow = graph.host_pool_mask_f16.data() + static_cast<size_t>(m) * graph.n_pool;
            for (uint32_t p = 0; p < graph.n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    for (uint32_t j = 0; j < graph.qsa_kpool; ++j) {
                        int32_t c = graph.host_pool_idxs[static_cast<size_t>(p) * graph.qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                            row[static_cast<uint32_t>(c)] = 0.0f;
                        }
                    }
                }
            }
            const int32_t* trow = graph.host_tail_idxs.data() + static_cast<size_t>(m) * (graph.qsa_kpool - 1u);
            for (uint32_t j = 0; j < graph.qsa_kpool - 1u; ++j) {
                int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                    row[static_cast<uint32_t>(c)] = 0.0f;
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < cur_m; ++i) {
            uint32_t pos = static_cast<uint32_t>(ctx.host_kidxs_buf[m_start + i] % graph.max_seq);
            float* row = dst + static_cast<size_t>(i) * kv_b;
            for (uint32_t c = 0; c <= pos && c < kv_b; ++c) row[c] = 0.0f;
        }
    }
}

} // namespace cv84x6::backend
