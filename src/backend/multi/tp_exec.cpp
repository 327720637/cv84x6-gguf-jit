// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "tp_rank_tensor.hpp"
#include "backend/conversion.hpp"
#include "backend/multidomain.hpp"
#include "backend/sampling.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

void TpProfileStats::dump_if_enabled() const {
    if (!enabled) return;
    if (dec_calls > 0) {
        const double n = static_cast<double>(dec_calls);
        const double tot = dec_prep_us + dec_npu_attn_us + dec_ar_attn_us +
                           dec_npu_ffn_us + dec_ar_ffn_us + dec_npu_head_us + dec_logits_us;
        std::fprintf(stderr,
                     "[cv84x6-tp-prof-dec] calls=%llu avg_M=%.2f | avg_us: total=%.1f "
                     "prep=%.1f npu_attn=%.1f ar_attn=%.1f npu_ffn=%.1f ar_ffn=%.1f "
                     "npu_head=%.1f logits=%.1f (ar_pct=%.1f%%)\n",
                     static_cast<unsigned long long>(dec_calls),
                     static_cast<double>(dec_tokens) / n,
                     tot / n,
                     dec_prep_us / n,
                     dec_npu_attn_us / n,
                     dec_ar_attn_us / n,
                     dec_npu_ffn_us / n,
                     dec_ar_ffn_us / n,
                     dec_npu_head_us / n,
                     dec_logits_us / n,
                     tot > 0.0 ? (100.0 * (dec_ar_attn_us + dec_ar_ffn_us) / tot) : 0.0);
    }
    if (pp_calls > 0) {
        const double n = static_cast<double>(pp_calls);
        std::fprintf(stderr,
                     "[cv84x6-tp-prof-pp] calls=%llu total_toks=%llu | avg_ms: "
                     "prep=%.2f compute_overlapped=%.2f ar_tail=%.2f head=%.2f\n",
                     static_cast<unsigned long long>(pp_calls),
                     static_cast<unsigned long long>(pp_tokens),
                     pp_prep_us / (n * 1000.0),
                     pp_compute_us / (n * 1000.0),
                     pp_ar_tail_us / (n * 1000.0),
                     pp_head_us / (n * 1000.0));
    }
}

MultiTpCache::MultiTpCache() {
    prof.enabled = env_flag("CV84X6_TP_PROFILE");
}

MultiTpCache::~MultiTpCache() {
    prof.dump_if_enabled();
    if (env_int("CV84X6_TP_PROFILE", 0) >= 2 && prof.dec_calls > 0) {
        const double n = static_cast<double>(prof.dec_calls);
        std::fprintf(stderr,
                     "[cv84x6-tp-prof-prep] calls=%llu | avg_us: remap=%.1f resolve=%.1f "
                     "batch_attn=%.1f aux=%.1f state=%.1f rope_io=%.1f write_rm=%.1f patch=%.1f\n",
                     static_cast<unsigned long long>(prof.dec_calls),
                     remap_last_us / n, tp_resolve_us / n, tp_batch_attn_us / n, tp_aux_us / n,
                     tp_state_us / n, tp_rope_io_us / n, tp_write_rm_us / n, tp_patch_us / n);
    }
}

MultiTpCache& ensure_tp_cache(BackendContext& ctx) {
    if (!ctx.tp_cache) {
        ctx.tp_cache = std::make_shared<MultiTpCache>();
    }
    return *ctx.tp_cache;
}

PreparedLaunch make_tp_prepared_launch(const MultiFullnetRequest& req) {
    PreparedLaunch pl;
    build_multi_fullnet_payload_into(req, pl.fullnet_payload);
    pl.num_cores = req.num_cores;
    pl.fullnet_per_core_sz = req.num_cores ? (pl.fullnet_payload.size() / req.num_cores) : 0;
    return pl;
}

void allreduce_same_off(DeviceLink& link, const std::vector<IonBuffer*>& bufs, size_t off, size_t n_elems) {
    std::array<size_t, 16> offs{};
    const size_t n = bufs.size();
    for (size_t r = 0; r < n; ++r) offs[r] = off;
    link.allreduce_bf16_sum(bufs.data(), offs.data(), n, n_elems);
}

// Build TransformerLayerConfig for a single layer on rank `r` (Dense TP).
void fill_tp_dense_layer_cfg(const BackendContext& sc,
                             const MatchedLlmGraph& sg,
                             size_t i,
                             uint32_t M,
                             uint32_t kv_bucket,
                             uint32_t max_seq,
                             uint32_t n_heads,
                             uint32_t n_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             const NeuronLayout& nlayout,
                             const RopeMaskLayout& rlayout,
                             BufferContext* wbuf,
                             BufferContext* kv_buf,
                             BufferContext* rec_buf,
                             uint64_t gdn_conv4_off,
                             uint64_t gdn_conv_w_off,
                             const LlmPlanExecConfig& pcfg,
                             bool fused_swiglu,
                             TransformerLayerConfig& tcfg,
                             uint64_t& out_gdn_conv_w_off) {
    const auto& l = sg.layers[i];
    LayerQuantSpec qs;
    qs.is_gdn = l.is_gdn;
    LayerWeightOffsets woff;
    woff.attn_norm_w = wbuf->offset_of(l.attn_norm_w);
    woff.ffn_norm_w = wbuf->offset_of(l.ffn_norm_w);

    BufferContext* tmp_b = nullptr;
    RepackedTensorInfo mi;
    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
        if (t && t->type == GGML_TYPE_BF16) {
            ow = wbuf->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        if (!resolve_weight_meta(t, tmp_b, mi)) {
            throw std::runtime_error("cv84x6-tp: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        qs.group_size = mi.group_size;
    };

    bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
    bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
    bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = kv_bucket;
    tcfg.max_seq = max_seq;
    tcfg.hidden_size = sg.hidden_size;
    tcfg.ffn_size = l.ffn_size;
    tcfg.n_heads = n_heads ? n_heads : 16u;
    tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
    tcfg.head_dim = head_dim ? head_dim : 128u;
    tcfg.rotary_dim = rotary_dim;
    tcfg.rms_eps = l.attn_norm_eps;
    tcfg.is_gdn = l.is_gdn;
    tcfg.gdn_chunkwise_wy = true;
    tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(sg);
    tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
    tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
    tcfg.gdn_head_dim = l.gdn_head_dim;
    tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
    tcfg.fa_n_streams = pcfg.fa_n_streams;
    tcfg.fa_per_token_kv_write = pcfg.fa_per_token_kv_write;
    tcfg.fa_per_stream_kv_read = pcfg.fa_per_stream_kv_read;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.fa_kv_read_tags[s] = pcfg.fa_per_stream_kv_read ? kMultiKvReadTags[s] : kTagKvKRead;
        tcfg.fa_kv_write_tags[s] = pcfg.fa_per_token_kv_write ? kMultiKvWriteTags[s] : kTagKvKWrite;
        tcfg.fa_kv_write_sub256_offs[s] = pcfg.fa_kv_write_sub256_offs[s];
    }
    tcfg.fa_kv_write_runs = pcfg.fa_kv_write_runs;
    tcfg.fa_causal_suffix = pcfg.fa_causal_suffix;
    tcfg.gdn_n_seqs = pcfg.gdn_n_seqs;
    tcfg.gdn_conv_slot_stride = pcfg.gdn_conv_slot_stride;
    tcfg.gdn_rec_slot_stride = pcfg.gdn_rec_slot_stride;
    tcfg.gdn_rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
    tcfg.gdn_is_replay = pcfg.gdn_is_replay;
    tcfg.gdn_replay_keep = pcfg.gdn_replay_keep;
    tcfg.gdn_replay_n_pend = pcfg.gdn_replay_n_pend;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.gdn_replay_n_rep[s] = pcfg.gdn_replay_n_rep[s];
    }
    tcfg.gdn_spk_slot_stride = pcfg.gdn_spk_slot_stride;
    tcfg.gdn_spv_slot_stride = pcfg.gdn_spv_slot_stride;
    tcfg.gdn_spgb_slot_stride = pcfg.gdn_spgb_slot_stride;
    tcfg.use_multi_proj = sc.opt_multi_proj;
    tcfg.use_fused_swiglu = fused_swiglu;
    tcfg.use_fused_res_norm = sc.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = sc.opt_k_outer;
    tcfg.ffn_glu_act = l.ffn_glu_act;
    tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
    tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
    tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
    tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
    tcfg.has_out_scale = (l.out_scale != nullptr);
    if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf->offset_of(l.attn_post_norm_w);
    if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf->offset_of(l.ffn_post_norm_w);
    if (l.out_scale) woff.out_scale = wbuf->offset_of(l.out_scale);
    tcfg.neuron = nlayout;
    tcfg.rope_mask = rlayout;

    out_gdn_conv_w_off = 0;
    if (l.is_gdn) {
        bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp);
        bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp);
        bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp);
        bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp);
        bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp);
        woff.neg_a = wbuf->offset_of(l.gdn_ssm_a);
        woff.dt_bias = wbuf->offset_of(l.gdn_dt_bias);
        woff.ssm_norm_w = wbuf->offset_of(l.gdn_ssm_norm);
        woff.conv_w = gdn_conv_w_off;
        tcfg.gdn_conv_w_tag = 16u;
        out_gdn_conv_w_off = gdn_conv_w_off;
        tcfg.gdn_conv_layer_offset = pcfg.gdn_is_replay ? rec_buf->offset_of(l.gdn_conv_states_all) : gdn_conv4_off;
        tcfg.gdn_rec_layer_offset = rec_buf->offset_of(l.gdn_ssm_states_all);
        if (pcfg.gdn_is_replay) {
            tcfg.gdn_spk_layer_offset = rec_buf->offset_of(l.gdn_spk);
            tcfg.gdn_spv_layer_offset = rec_buf->offset_of(l.gdn_spv);
            tcfg.gdn_spgb_layer_offset = rec_buf->offset_of(l.gdn_spgb);
        }
    } else {
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf->offset_of(l.attn_gate_b);
        }
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        if (!l.k_eq_v) {
            bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        }
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.q_norm_w) woff.q_norm_w = wbuf->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf->offset_of(l.wo_b);
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.has_v_norm = l.has_v_norm;
        tcfg.v_norm_eps = l.v_norm_eps;
        tcfg.k_eq_v = l.k_eq_v;
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_rope = l.has_rope;
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);
    }
    tcfg.quant = qs;
    tcfg.weights = woff;
}

namespace {
struct TpVocabSlices {
    uint32_t vocab;
    uint32_t ranks;
    bool replicated;
    uint32_t align = is_aligned_shardable(vocab, ranks, 16u) ? 16u : 1u;

    uint32_t length(uint32_t rank) const {
        if (replicated) return rank == 0 ? vocab : 0;
        return aligned_shard_len(vocab, ranks, rank, align);
    }
    uint32_t offset(uint32_t rank) const {
        return replicated ? 0 : aligned_shard_offset(vocab, ranks, rank, align);
    }
};
} // namespace

const uint16_t* gather_tp_logits(BackendContext& ctx, MultiDeviceGroup& group, uint32_t n_rows,
                                 uint32_t full_vocab, uint32_t vocab_rank) {
    const bool replicated_head = vocab_rank == full_vocab;
    const TpVocabSlices slices{full_vocab, static_cast<uint32_t>(ctx.multi_sub_ctxs.size()), replicated_head};
    // Gather full [n_rows, V] BF16 for host stochastic sampling tail
    const size_t total_elems = static_cast<size_t>(n_rows) * full_vocab;
    ctx.host_bf16_out.resize(total_elems);
    auto gather_rank = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const uint32_t v_len = slices.length(r);
        const uint32_t v_off = slices.offset(r);
        if (v_len == 0u) return;
        const size_t re = static_cast<size_t>(n_rows) * v_len;
        const uint16_t* mapped = sc.opt_mmap_ion
                                     ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                     : nullptr;
        const uint16_t* src = nullptr;
        if (mapped) {
            sc.logits_ion.invalidate(0, re * sizeof(uint16_t));
            src = mapped;
        } else {
            sc.host_bf16_out.resize(re);
            sc.logits_ion.download(sc.host_bf16_out.data(), re * sizeof(uint16_t), 0);
            src = sc.host_bf16_out.data();
        }
        for (uint32_t row = 0; row < n_rows; ++row) {
            std::memcpy(ctx.host_bf16_out.data() + static_cast<size_t>(row) * full_vocab + v_off,
                        src + static_cast<size_t>(row) * v_len,
                        static_cast<size_t>(v_len) * sizeof(uint16_t));
        }
    };
    if (replicated_head) {
        gather_rank(0u);
    } else {
        group.parallel_run(gather_rank);
    }
    return ctx.host_bf16_out.data();
}

// Publish sharded BF16 logits residing in each multi_sub_ctxs[r]->logits_ion ([n_rows, len(r)]).
void publish_tp_sharded_logits(BackendContext& ctx,
                               MultiDeviceGroup& group,
                               const MatchedLlmGraph& g,
                               uint32_t n_rows,
                               uint32_t vocab_rank,
                               bool is_moe_head) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    const uint32_t full_vocab = g.vocab_size;
    const bool replicated_head = (vocab_rank == full_vocab);
    const size_t active_ranks = replicated_head ? 1u : n_ranks;
    const TpVocabSlices slices{full_vocab, static_cast<uint32_t>(n_ranks), replicated_head};

    // 1. Fast parallel greedy sampling directly across active logits_ions (zero full-vocab gather!)
    const bool pure_greedy = !g.sampled_rows.empty() &&
                             (!g.sampling_tail.valid ||
                              (g.sampling_tail.stages.size() == 1u &&
                               g.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                              g.sampled_is_temp0_greedy);
    if (pure_greedy && n_rows > 0 && vocab_rank > 0) {
        const size_t n_targets = g.sampled_rows.size();
        std::vector<std::vector<uint32_t>> r_best_idx(active_ranks, std::vector<uint32_t>(n_targets, 0));
        std::vector<std::vector<float>> r_best_val(active_ranks, std::vector<float>(n_targets, -1e30f));

        auto scan_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const uint32_t v_len = slices.length(r);
            const uint32_t v_off = slices.offset(r);
            if (v_len == 0u) return;
            const size_t rank_elems = static_cast<size_t>(n_rows) * v_len;
            const uint16_t* base = nullptr;
            const uint16_t* mapped = sc.opt_mmap_ion
                                         ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                         : nullptr;
            if (mapped) {
                sc.logits_ion.invalidate(0, rank_elems * sizeof(uint16_t));
                base = mapped;
            } else {
                sc.host_bf16_out.resize(rank_elems);
                sc.logits_ion.download(sc.host_bf16_out.data(), rank_elems * sizeof(uint16_t), 0);
                base = sc.host_bf16_out.data();
            }
            for (size_t t = 0; t < n_targets; ++t) {
                const uint32_t row = std::min(g.sampled_rows[t].row_idx, n_rows - 1u);
                const uint16_t* rp = base + static_cast<size_t>(row) * v_len;
                const uint32_t local_best = argmax_bf16_neon(rp, v_len);
                r_best_idx[r][t] = v_off + local_best;
                r_best_val[r][t] = (local_best < v_len) ? bf16_to_f32(rp[local_best]) : -1e30f;
            }
        };
        if (replicated_head) {
            scan_rank(0u);
        } else {
            group.parallel_run(scan_rank);
        }

        for (size_t t = 0; t < n_targets; ++t) {
            uint32_t best_id = r_best_idx[0][t];
            float best_val = r_best_val[0][t];
            for (size_t r = 1; r < active_ranks; ++r) {
                if (r_best_val[r][t] > best_val) {
                    best_val = r_best_val[r][t];
                    best_id = r_best_idx[r][t];
                }
            }
            const auto& sr = g.sampled_rows[t];
            int32_t tok = static_cast<int32_t>(best_id);
            if (sr.is_temp0_greedy) {
                if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &best_val, sizeof(float), true);
            } else if (sr.candidates) {
                const size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) && best_id < nc) {
                    tok = cands[best_id];
                }
            }
            if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            ctx.stats.backend_argmax_hits++;
        }
    } else if (g.sampling_tail.valid && ctx.opt_stoch_sampling && n_rows > 0) {
        const auto* logits = gather_tp_logits(ctx, group, n_rows, full_vocab, vocab_rank);
        const uint32_t ridx = g.sampled_rows.empty()
                                  ? (n_rows - 1u)
                                  : std::min(g.sampled_rows[0].row_idx, n_rows - 1u);
        const uint16_t* row_bf16 = logits + static_cast<size_t>(ridx) * full_vocab;
        (void)is_moe_head;
        execute_bf16_sampling_chain(ctx, g, row_bf16, full_vocab);
        ctx.stats.backend_stoch_hits++;
    }

    // 2. Attach zero-copy lazy PendingLogitsKind::ReadyMultiIon to g.logits_tensor!
    if (g.logits_tensor && g.logits_tensor->buffer) {
        if (auto* lb = find_buffer(g.logits_tensor->buffer)) {
            PendingLogitsEntry e;
            e.kind = PendingLogitsKind::ReadyMultiIon;
            e.backend_ctx = &ctx;
            e.gen = ctx.pending_logits_gen;
            e.n_outputs = n_rows;
            e.hidden_size = g.hidden_size;
            e.vocab_size = full_vocab;
            e.multi_vocab_rank = vocab_rank;
            e.structural_hash = g.structural_hash;
            const uint64_t loff = lb->offset_of(g.logits_tensor);
            std::lock_guard<std::mutex> lk(lb->mu);
            lb->host_shadows.erase(loff);
            lb->pending_logits[loff] = std::move(e);
        }
    }
}

// Run sharded OutputHead (V/N per rank) on pre-collected [n_rows, H] BF16 hidden rows in parallel.
void run_tp_sharded_prefill_head(BackendContext& ctx,
                                 MultiDeviceGroup& group,
                                 const MatchedLlmGraph& g,
                                 const std::vector<MatchedLlmGraph>& rank_g,
                                 const std::vector<BufferContext*>& rank_wbuf,
                                 const uint16_t* hidden_bf16,
                                 uint32_t n_rows,
                                 bool is_moe_head) {
    if (!g.has_output_norm || !g.has_lm_head || n_rows == 0) return;
    auto& cache = ensure_tp_cache(ctx);
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (cache.head_plans.size() != n_ranks) cache.head_plans.resize(n_ranks);

    const uint32_t vocab_rank = rank_g[0].vocab_size;
    const size_t in_bytes = static_cast<size_t>(n_rows) * g.hidden_size * sizeof(uint16_t);
    const size_t norm_off = align_up_sz(in_bytes, 4096u);
    const size_t need_neu = norm_off + align_up_sz(in_bytes, 4096u);

    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& rg = rank_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        BufferContext* wb = rank_wbuf[r];

        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp: missing sharded lm_head repacked meta");
        }
        const uint64_t whash = rg.structural_hash ^ (hmeta.w_offset * 0x9e3779b97f4a7c15ULL);
        auto& hp = cache.head_plans[r];
        if (hp.M != n_rows || hp.hidden_size != rg.hidden_size ||
            hp.vocab_rank != rg.vocab_size || hp.weight_hash != whash || hp.fuse_res) {
            OutputHeadConfig hc;
            hc.M = n_rows;
            hc.hidden_size = rg.hidden_size;
            hc.vocab_size = rg.vocab_size;
            hc.lm_head_bits = hmeta.weight_bits;
            hc.group_size = hmeta.group_size;
            hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
            hc.rms_eps = rg.output_norm_eps;
            hc.has_output_bias = (rg.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = 0;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = norm_off;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wb->offset_of(rg.output_norm_w);
            hc.offset_lm_head_w = hmeta.w_offset;
            hc.offset_lm_head_q = hmeta.q_offset;
            if (rg.lm_head_b) hc.offset_output_b = wb->offset_of(rg.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_scale = rg.logit_scale;
            hc.logit_softcap = rg.logit_softcap;
            MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            hp.cmd = detail::StaticProgram::upload(*rt, hcmd, sc.opt_mmap_ion);
            hp.M = n_rows;
            hp.hidden_size = rg.hidden_size;
            hp.vocab_rank = rg.vocab_size;
            hp.weight_hash = whash;
            hp.fuse_res = false;
        }

        const size_t need_log = static_cast<size_t>(n_rows) * rg.vocab_size * sizeof(uint16_t);
        sc.ensure_ion(sc.neuron_ion, need_neu);
        sc.ensure_ion(sc.logits_ion, need_log);
        uint8_t* m_neu = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
        if (m_neu) {
            std::memcpy(m_neu, hidden_bf16, in_bytes);
            sc.neuron_ion.flush(0, in_bytes);
        } else {
            sc.neuron_ion.upload(hidden_bf16, in_bytes, 0);
        }

        MultiFullnetRequest hreq;
        hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({wb->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        hp.cmd.fill_request(hreq);
        rt->launch_sync(hreq);
        sc.stats.multi_fullnet_launches++;
    });

    publish_tp_sharded_logits(ctx, group, g, n_rows, vocab_rank, is_moe_head);
}

// Helper: pack transposed GDN conv weights into wbuf->transposed_conv_w on rank `r`.
void pack_rank_conv_weights(BareRuntime& rt,
                            BufferContext* wbuf,
                            const MatchedLlmGraph& sg,
                            size_t n_gdn_layers,
                            uint32_t gdn_conv_dim,
                            uint64_t& out_base,
                            std::vector<uint64_t>& out_offs) {
    out_base = 0;
    out_offs.clear();
    if (n_gdn_layers == 0) return;
    const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ sg.structural_hash;
    std::lock_guard<std::mutex> lk(wbuf->mu);
    const size_t per_w = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
    auto it = wbuf->transposed_conv_w.find(pack_key);
    if (it == wbuf->transposed_conv_w.end()) {
        IonBuffer packed_ib = rt.alloc_ion(n_gdn_layers * per_w);
        std::vector<float> raw(4ULL * gdn_conv_dim);
        std::vector<float> tmaj(4ULL * gdn_conv_dim);
        size_t gi = 0;
        for (const auto& l : sg.layers) {
            if (!l.is_gdn) continue;
            wbuf->read_raw(wbuf->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
            for (uint32_t c = 0; c < gdn_conv_dim; ++c) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    tmaj[static_cast<size_t>(k) * gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                }
            }
            packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
            ++gi;
        }
        out_base = packed_ib.device_addr();
        wbuf->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
    } else {
        out_base = it->second.device_addr();
    }
    out_offs.reserve(n_gdn_layers);
    for (size_t gi = 0; gi < n_gdn_layers; ++gi) out_offs.push_back(gi * per_w);
}

ggml_status execute_multi_tp_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    if (!ctx.ensure_multi_sub_ctxs()) return GGML_STATUS_FAILED;
    MultiDeviceGroup* group = ctx.dev_ctx->ensure_multi_group();
    if (!group) return GGML_STATUS_FAILED;

    BufferContext* wbuf_virt = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf_virt || !wbuf_virt->multi) return GGML_STATUS_FAILED;
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (n_ranks < 2u) return GGML_STATUS_FAILED;

    const bool force_host = force_host_xfer_env();
    ctx.multi_link.set_force_host_xfer(force_host);
    if (force_host && group->c2c_allreduce_ready()) {
        group->refresh_c2c_topology(true);
    }
    const bool ffn_only = wbuf_virt->multi->tp_ffn_only;

    auto tp_rm0 = (env_int("CV84X6_TP_PROFILE", 0) >= 2 && g.M == 1u)
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
    auto& tp_cache = ensure_tp_cache(ctx);
    const void* fa_k_data = nullptr;
    const void* fa_k_buf = nullptr;
    const void* gdn_s_data = nullptr;
    const void* gdn_s_buf = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !fa_k_data && l.k_cache) {
            fa_k_data = l.k_cache->data;
            fa_k_buf = l.k_cache->buffer;
        }
        if (l.is_gdn && !gdn_s_data && l.gdn_ssm_states_all) {
            gdn_s_data = l.gdn_ssm_states_all->data;
            gdn_s_buf = l.gdn_ssm_states_all->buffer;
        }
        if (fa_k_data && gdn_s_data) break;
    }
    auto& gc = tp_cache.graph_cache;
    const bool graph_cache_hit =
        !env_flag("CV84X6_NO_TP_GRAPH_CACHE") &&
        gc.rank_g.size() == n_ranks &&
        gc.structural_hash == g.structural_hash &&
        gc.wbuf_virt == wbuf_virt &&
        gc.attn_norm0_data == g.layers[0].attn_norm_w->data &&
        gc.first_fa_k_data == fa_k_data &&
        gc.first_fa_k_buf == fa_k_buf &&
        gc.first_gdn_s_data == gdn_s_data &&
        gc.first_gdn_s_buf == gdn_s_buf &&
        gc.lm_head_data == (g.lm_head_w ? g.lm_head_w->data : nullptr) &&
        gc.n_layers == g.layers.size() &&
        gc.ffn_only == ffn_only &&
        gc.has_lm_head == g.has_lm_head &&
        gc.has_output_norm == g.has_output_norm &&
        gc.has_fused_get_rows == g.has_fused_get_rows;
    if (graph_cache_hit) {
        // Refresh all per-step dynamic runtime fields (zero placement hash lookups!)
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& rg = gc.rank_g[r];
            rg.M = g.M;
            rg.n_outputs = g.n_outputs;
            rg.has_fused_get_rows = g.has_fused_get_rows;
            rg.input_embd = g.input_embd;
            rg.tok_embd_weight = g.tok_embd_weight;
            rg.tok_embd_ids = g.tok_embd_ids;
            rg.tok_embd_scale = g.tok_embd_scale;
            rg.inp_out_ids = g.inp_out_ids;
            rg.prune_ids = g.prune_ids;
            rg.inp_prune_keep = g.inp_prune_keep;
            rg.prune_before_layer = g.prune_before_layer;
            rg.post_prune_M = g.post_prune_M;
            rg.crop_before_last_ffn = g.crop_before_last_ffn;
            rg.ple_rows_ids = g.ple_rows_ids;
            rg.gated_ple_tok_embd_ids = g.gated_ple_tok_embd_ids;
            rg.has_output_norm = g.has_output_norm;
            rg.has_lm_head = g.has_lm_head;
            rg.embedding_output = g.embedding_output;
            rg.logits_tensor = g.logits_tensor;
            rg.sampled_rows = g.sampled_rows;
            rg.sampling_tail = g.sampling_tail;
            rg.h_nextn_tensor = g.h_nextn_tensor;
            rg.h_nextn_dev = nextn_store_on_rank_zero(g.h_nextn_dev);
            rg.h_nextn_dev_idxs = g.h_nextn_dev_idxs;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& sl = g.layers[i];
                auto& dl = rg.layers[i];
                dl.k_cache_view = sl.k_cache_view;
                dl.k_idxs = sl.k_idxs;
                dl.v_idxs = sl.v_idxs;
                dl.kq_mask = sl.kq_mask;
                dl.kv_rows = sl.kv_rows;
                dl.fa_n_streams = sl.fa_n_streams;
                dl.fa_n_tps = sl.fa_n_tps;
                dl.rope = sl.rope;
                dl.gdn_rs_head = sl.gdn_rs_head;
                dl.gdn_rs_zero = sl.gdn_rs_zero;
                dl.gdn_s_copy = sl.gdn_s_copy;
                dl.gdn_rs_in_place = sl.gdn_rs_in_place;
                dl.gdn_n_seqs = sl.gdn_n_seqs;
                dl.gdn_n_seq_tokens = sl.gdn_n_seq_tokens;
                dl.gdn_is_replay = sl.gdn_is_replay;
                dl.gdn_replay_keep = sl.gdn_replay_keep;
                dl.gdn_replay_n_pend = sl.gdn_replay_n_pend;
                dl.gdn_rep_n = sl.gdn_rep_n;
                dl.gdn_rep_cols = sl.gdn_rep_cols;
                if (dl.qsa.active) {
                    dl.qsa.idx_k_idxs = sl.qsa.idx_k_idxs;
                    dl.qsa.pool_cells = sl.qsa.pool_cells;
                    dl.qsa.pool_idxs = sl.qsa.pool_idxs;
                    dl.qsa.pool_mask = sl.qsa.pool_mask;
                    dl.qsa.tail_idxs = sl.qsa.tail_idxs;
                    dl.qsa.new_pool_idxs = sl.qsa.new_pool_idxs;
                    dl.qsa.new_pool_rep = sl.qsa.new_pool_rep;
                    dl.qsa.new_pool_pos = sl.qsa.new_pool_pos;
                    dl.qsa.rope = sl.qsa.rope;
                }
                dl.layer_out = sl.layer_out;
            }
        }
    } else {
        gc = TpCachedGraphEntry{};
        gc.structural_hash = g.structural_hash;
        gc.wbuf_virt = wbuf_virt;
        gc.attn_norm0_data = g.layers[0].attn_norm_w->data;
        gc.first_fa_k_data = fa_k_data;
        gc.first_fa_k_buf = fa_k_buf;
        gc.first_gdn_s_data = gdn_s_data;
        gc.first_gdn_s_buf = gdn_s_buf;
        gc.lm_head_data = g.lm_head_w ? g.lm_head_w->data : nullptr;
        gc.n_layers = g.layers.size();
        gc.ffn_only = ffn_only;
        gc.has_lm_head = g.has_lm_head;
        gc.has_output_norm = g.has_output_norm;
        gc.has_fused_get_rows = g.has_fused_get_rows;
        gc.rank_g.resize(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            gc.rank_g[r] = remap_matched_graph_for_rank(
                g, r, 0, g.layers.size(), /*include_head=*/true, 0x54504558ULL);
            gc.rank_g[r].h_nextn_dev = nextn_store_on_rank_zero(g.h_nextn_dev);
        }
        // Defense-in-depth runtime verification: ensure every TP attention layer preserves
        // exact global Q->KV head pairing and matching KV cache slice widths across all ranks.
        if (!ffn_only) {
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& gl = g.layers[i];
                if (gl.is_gdn) continue;
                const GqaShardDecision dec =
                    validate_tp_gqa_sharding(gl.n_heads, gl.n_kv_heads, static_cast<uint32_t>(n_ranks));
                if (!dec.valid) {
                    std::fprintf(stderr, "[cv84x6-tp] ERROR: layer %zu %s\n", i, dec.reason.c_str());
                    gc.rank_g.clear();
                    return GGML_STATUS_FAILED;
                }
                const uint32_t exp_q = gl.n_heads / static_cast<uint32_t>(n_ranks);
                const uint32_t n_kv_slices = static_cast<uint32_t>(n_ranks) / std::max<uint32_t>(1u, dec.kv_group_rep);
                const uint32_t exp_kv = gl.n_kv_heads / n_kv_slices;
                const int64_t exp_kv_ne0 = static_cast<int64_t>(exp_kv) * static_cast<int64_t>(gl.head_dim);
                for (size_t r = 0; r < n_ranks; ++r) {
                    const auto& rl = gc.rank_g[r].layers[i];
                    if (rl.n_heads != exp_q || rl.n_kv_heads != exp_kv ||
                        (rl.k_cache && rl.k_cache->ne[0] != exp_kv_ne0) ||
                        (rl.v_cache && rl.v_cache->ne[0] != exp_kv_ne0)) {
                        std::fprintf(stderr,
                                     "[cv84x6-tp] ERROR: layer %zu rank %zu sharding mismatch "
                                     "(Q=%u/%u KV=%u/%u k_ne0=%lld v_ne0=%lld exp_kv_ne0=%lld)\n",
                                     i, r, rl.n_heads, exp_q, rl.n_kv_heads, exp_kv,
                                     rl.k_cache ? static_cast<long long>(rl.k_cache->ne[0]) : -1LL,
                                     rl.v_cache ? static_cast<long long>(rl.v_cache->ne[0]) : -1LL,
                                     static_cast<long long>(exp_kv_ne0));
                        gc.rank_g.clear();
                        return GGML_STATUS_FAILED;
                    }
                }
            }
        }
    }
    if (env_int("CV84X6_TP_PROFILE", 0) >= 2 && g.M == 1u) {
        tp_cache.remap_last_us += us_since(tp_rm0);
    }
    const auto& rank_g = gc.rank_g;

    if (g.has_hc) {
        return execute_tp_hc(ctx, *group, g, rank_g, ffn_only);
    }
    if (g.has_parallel_dense_moe || is_multidomain_moe_llm(g)) {
        return execute_tp_pmoe(ctx, *group, g, rank_g, ffn_only);
    }
    if (g.has_moe) {
        return execute_tp_moe(ctx, *group, g, rank_g, ffn_only);
    }
    if (is_multidomain_llm(g)) {
        return execute_tp_multidomain(ctx, *group, g, rank_g, ffn_only);
    }
    return execute_tp_dense(ctx, *group, g, rank_g, ffn_only);
}

#endif

} // namespace cv84x6::backend
