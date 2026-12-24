#include "execute.hpp"
#include "sharding.hpp"
#include "backend/buffer.hpp"
#include "backend/dense.hpp"
#include "backend/dense_request.hpp"
#include "backend/moe/execute.hpp"
#include "backend/moe/request.hpp"
#include "backend/multidomain.hpp"
#include "backend/multidomain_request.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

namespace {

const ggml_tensor* remap_tensor_for_rank(const ggml_tensor* t, size_t rank) {
    if (!t || !t->buffer) return t;
    BufferContext* bc = find_buffer(t->buffer);
    if (!bc || !bc->multi) return t;
    return bc->multi->rank_tensor(t, bc->offset_of(t), rank);
}

MatchedLlmLayer remap_layer_for_rank(const MatchedLlmLayer& src, size_t rank) {
    MatchedLlmLayer l = src;
    auto R = [&](const ggml_tensor*& p) { p = remap_tensor_for_rank(p, rank); };

    R(l.attn_norm_w);
    R(l.wq);
    R(l.wq_b);
    R(l.wk);
    R(l.wk_b);
    R(l.wv);
    R(l.wv_b);
    R(l.wqkv);
    R(l.wqkv_b);
    R(l.q_norm_w);
    R(l.k_norm_w);
    R(l.attn_gate_w);
    R(l.attn_gate_b);
    R(l.k_cache);
    R(l.v_cache);
    l.k_cache_view = nullptr;
    R(l.wo);
    R(l.wo_b);
    R(l.attn_post_norm_w);

    R(l.gdn_wqkv);
    R(l.gdn_wz);
    R(l.gdn_wqkv_z);
    R(l.gdn_walpha);
    R(l.gdn_wbeta);
    R(l.gdn_wbeta_alpha);
    R(l.gdn_conv_w);
    R(l.gdn_dt_bias);
    R(l.gdn_ssm_a);
    R(l.gdn_ssm_norm);
    R(l.gdn_wout);
    R(l.gdn_conv_states_all);
    R(l.gdn_ssm_states_all);
    R(l.gdn_spk);
    R(l.gdn_spv);
    R(l.gdn_spgb);

    R(l.ffn_norm_w);
    R(l.w_up);
    R(l.w_gate);
    R(l.w_down);
    R(l.ffn_post_norm_w);
    R(l.out_scale);

    if (l.is_moe) {
        R(l.moe.gate_inp_w);
        R(l.moe.exp_probs_b);
        R(l.moe.gate_exps_w);
        R(l.moe.up_exps_w);
        R(l.moe.gate_up_exps_w);
        R(l.moe.down_exps_w);
        R(l.moe.router_pre_norm_w);
        R(l.moe.shexp_gate_w);
        R(l.moe.shexp_up_w);
        R(l.moe.shexp_down_w);
        R(l.moe.shexp_gate_inp_w);
    }

    if (l.is_hc) {
        auto remap_hc = [&](MatchedHcMix& hm) {
            if (!hm.active) return;
            R(hm.w_norm);
            R(hm.w_down);
            R(hm.w_inject);
            R(hm.w_down_inject);
            R(hm.w_up);
        };
        remap_hc(l.hc_attn);
        remap_hc(l.hc_ffn);
    }
    if (l.ple.active) {
        R(l.ple.ple_key);
        R(l.ple.ple_value);
        R(l.ple.ple_norm_key);
        R(l.ple.ple_norm_query);
        R(l.ple.ple_norm_conv);
        R(l.ple.ple_conv1d);
        R(l.ple.ple_conv_states_all);
    }
    if (l.qsa.active) {
        R(l.qsa.index_q_proj);
        R(l.qsa.index_q_norm);
        R(l.qsa.index_k_proj);
        R(l.qsa.index_k_norm);
        R(l.qsa.idx_cache);
    }

    // Recompute local sharded dimensions from the rank's synthetic tensor shapes.
    if (!l.is_gdn) {
        if (l.wo && l.head_dim > 0) {
            l.n_heads = static_cast<uint32_t>(l.wo->ne[0]) / l.head_dim;
        }
        if (l.wk && l.head_dim > 0) {
            l.n_kv_heads = static_cast<uint32_t>(l.wk->ne[1]) / l.head_dim;
        }
    } else {
        if (l.gdn_wout && l.gdn_head_dim > 0) {
            l.gdn_num_v_heads = static_cast<uint32_t>(l.gdn_wout->ne[0]) / l.gdn_head_dim;
        }
        const uint32_t v_dim = l.gdn_num_v_heads * l.gdn_head_dim;
        if (l.gdn_wqkv_z && l.gdn_head_dim > 0) {
            const uint32_t qkvz_dim = static_cast<uint32_t>(l.gdn_wqkv_z->ne[1]);
            if (qkvz_dim > 2u * v_dim) {
                l.gdn_num_k_heads = ((qkvz_dim - 2u * v_dim) / 2u) / l.gdn_head_dim;
            }
        } else if (l.gdn_wqkv && l.gdn_head_dim > 0) {
            const uint32_t conv_dim = static_cast<uint32_t>(l.gdn_wqkv->ne[1]);
            if (conv_dim > v_dim) {
                l.gdn_num_k_heads = ((conv_dim - v_dim) / 2u) / l.gdn_head_dim;
            }
        }
    }
    if (l.is_moe) {
        if (l.moe.down_exps_w) {
            l.moe.ffn_exp_size = static_cast<uint32_t>(l.moe.down_exps_w->ne[0]);
        }
        if (l.moe.has_shared_expert && l.moe.shexp_down_w) {
            l.moe.ffn_shexp_size = static_cast<uint32_t>(l.moe.shexp_down_w->ne[0]);
        }
    } else if (l.w_down) {
        l.ffn_size = static_cast<uint32_t>(l.w_down->ne[0]);
    }
    return l;
}

struct PpChunkSpec {
    std::vector<uint32_t> tok_list;
    bool contiguous = false;
    uint32_t c0 = 0;
    bool equal_multistream = false;
    uint32_t streams = 1;
    uint32_t tps = 0;
    uint32_t t0 = 0;
    bool is_first = false;
    bool is_last = false;
    uint32_t fixed_kv_bucket = 0; // Shared graph-wide KV bucket avoids per-chunk JIT plan misses!
};

uint32_t choose_pp_micro_chunk(uint32_t M, bool is_moe) {
    const int env_c = env_int("CV84X6_PP_CHUNK", 0);
    if (env_c >= 16) {
        return std::min<uint32_t>(M, static_cast<uint32_t>(env_c));
    }
    if (is_moe) {
        // Sparse MoE (e.g. 256 experts, top-8): splitting too finely inflates per-expert weight reads
        // and launch count proportionally. Keep C=512 for M>=1024 (4 chunks at M=2048, 0 extra reads)
        // and C=256 for M>=512.
        if (M >= 1024u) return 512u;
        if (M >= 512u) return 256u;
        if (M >= 256u) return 128u;
        return std::max<uint32_t>(32u, M / 2u);
    }
    if (M >= 2048u) return 256u;
    if (M >= 512u) return 128u;
    if (M >= 256u) return 64u;
    return std::max<uint32_t>(16u, M / 4u);
}

// Run one micro-chunk through a Dense pipeline stage.
void run_dense_pp_stage_chunk(DenseRequest& req, const PpChunkSpec& ck, uint32_t full_chunk_cap) {
    auto& ctx = req.ctx;
    const auto& g = req.g;
    const auto& batch = req.batch;
    const auto& state = req.state;
    const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());

    if (ck.equal_multistream) {
        const bool per_stream_tags = (ck.streams > 1u);
        const uint32_t max_active_col = batch.last_active_kv(ck.tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, batch.max_seq);
        const uint64_t chunk_rep_key = detail::recurrent_plan_key(
            state.gdn_n_seqs, 0, state.gdn_replay_n_pend, state.gdn_replay_keep && ck.is_last,
            ck.is_first ? state.gdn_replay_n_rep : nullptr);
        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(ck.streams) << 44) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(per_stream_tags ? 3ULL : 1ULL) << 56) ^
                                  chunk_rep_key;
        CachedLlmPlan* plan = nullptr;
        auto it = ctx.prefill_plans.find(plan_key);
        if (it != ctx.prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                uint64_t evict = ctx.prefill_lru.front();
                ctx.prefill_lru.pop_front();
                ctx.prefill_plans.erase(evict);
            }
            LlmPlanExecConfig pcfg;
            pcfg.M = cur_M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = batch.max_seq;
            pcfg.fuse_head = false;
            pcfg.fa_n_streams = ck.streams;
            pcfg.fa_per_token_kv_write = per_stream_tags;
            pcfg.fa_per_stream_kv_read = true;
            pcfg.gdn_n_seqs = (batch.n_gdn_layers > 0) ? ck.streams : 1u;
            pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = state.gdn_is_replay;
            pcfg.gdn_replay_keep = state.gdn_replay_keep && ck.is_last;
            pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
            if (ck.is_first) {
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
                }
            }
            pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
            bool need_ext = false;
            CachedLlmPlan built = build_llm_plan(
                ctx, *req.rt, g, pcfg, state.gdn_conv4_layer_offs, req.gdn_conv_w_offs, need_ext);
            auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
            ctx.prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        batch.upload_wy(ctx, plan->neuron_layout);
        req.write_chunk_hidden_gathered(plan, ck.tok_list);

        std::vector<int32_t> chunk_pos(batch.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = ck.tok_list[idx];
            if (!batch.mrope_used) {
                chunk_pos[idx] = ctx.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) {
                    chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
                }
            }
        }
        req.write_chunk_rope_and_mask(plan, chunk_pos.data(), ck.tok_list, cur_M, kv_bucket);

        MultiFullnetRequest mreq;
        mreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (uint32_t s = 0; s < ck.streams; ++s) {
            const uint32_t tok0 = ck.tok_list[s * ck.tps];
            const uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] / batch.max_seq);
            const uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] % batch.max_seq);
            const uint64_t r_base = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes;
            const uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
            mreq.inputs.push_back({r_base, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
            if (per_stream_tags) {
                mreq.inputs.push_back({w_base, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
            } else {
                mreq.inputs.push_back({w_base, make_tagged_addr(kTagKvKWrite, 0), 0});
                mreq.inputs.push_back({w_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
        }
        mreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        mreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.bind_recurrent(mreq);
        ctx.stats.multi_fullnet_launches += plan->launch_prefill(*req.rt, mreq, *req.wbuf0);
        req.collect_chunk_hidden(plan, ck.tok_list, /*contiguous=*/false, 0u, cur_M);
        return;
    }

    // Single-stream contiguous or shared-KV chunk
    const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
        return ctx.host_kidxs_buf[ck.tok_list[i]];
    });
    const bool single_contiguous = (runs.size() == 1u);
    auto packed = (batch.has_kv_rows && (!batch.n_gdn_layers || batch.kv_rows_slices == state.gdn_n_seqs) &&
                   !(batch.kv_rows_slices == 1 && !batch.shifted &&
                     !detail::displaced_slice(ctx.host_kv_rows_buf.data(), batch.mask_cols)) &&
                   !env_flag("CV84X6_NO_COMPACT_KV"))
                      ? detail::PrefillRows::make(batch.kv_rows_slices, g.M, batch.max_seq, ck.tok_list,
                                                  ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                                  batch.mask_cols)
                      : detail::PrefillRows{};
    if (packed.view.rows && batch.shifted) batch.kv_buf->order_rows(packed.view, &packed.columns);
    const uint32_t need = packed.view.rows ? packed.view.longest : batch.last_active_kv(ck.tok_list) + 1u;
    const bool use_256_bucket = single_contiguous && !batch.has_kv_rows && state.gdn_n_seqs == 1u;
    const uint32_t kv_bucket = (ck.fixed_kv_bucket > 0 && !packed.view.rows)
                                   ? ck.fixed_kv_bucket
                                   : choose_kv_bucket(need, batch.max_seq, use_256_bucket);
    const bool causal = use_256_bucket && !state.gdn_is_replay &&
                        detail::causal_suffix(cur_M, runs.front().cell_offset, kv_bucket,
                                              batch.has_kq_mask
                                                  ? ctx.host_mask_f16.data() + static_cast<size_t>(ck.c0) * batch.mask_cols
                                                  : nullptr,
                                              batch.mask_cols);
    const uint32_t chunk_seqs = (batch.n_gdn_layers && !ck.contiguous) ? state.gdn_n_seqs : 1u;
    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(cur_M) << 32) ^
                        (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(causal) << 58) ^
                        detail::recurrent_plan_key(chunk_seqs, packed.view.rows, state.gdn_replay_n_pend,
                                                   state.gdn_replay_keep && ck.is_last,
                                                   ck.is_first ? state.gdn_replay_n_rep : nullptr);
    if (!single_contiguous) {
        plan_key ^= 0x52554E53ULL;
        for (const auto& r : runs) {
            plan_key = (plan_key ^ (uint64_t(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
            plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
        }
    }

    auto build_cfg = [&]() {
        LlmPlanExecConfig pcfg;
        // Keep one fused multi-layer launch per pipeline stage (avoids 4x per-layer launch overhead at C=256).
        pcfg.share_recurrent_runs = false;
        pcfg.M = cur_M;
        pcfg.kv_bucket = kv_bucket;
        pcfg.max_seq = batch.max_seq;
        pcfg.fuse_head = false;
        pcfg.fa_causal_suffix = causal;
        pcfg.gdn_n_seqs = chunk_seqs;
        pcfg.index_streams = packed.view.rows;
        pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
        if (!single_contiguous) {
            pcfg.fa_kv_write_runs = runs;
        } else if (pcfg.fa_n_streams > 1u) {
            pcfg.fa_kv_write_runs = {{0, cur_M, 0}};
        }
        pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
        pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
        pcfg.gdn_is_replay = state.gdn_is_replay;
        pcfg.gdn_replay_keep = state.gdn_replay_keep && ck.is_last;
        pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
        if (ck.is_first) {
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
            }
        }
        pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
        pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
        pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
        return pcfg;
    };

    CachedLlmPlan* plan = nullptr;
    if (single_contiguous && cur_M == full_chunk_cap) {
        auto it = ctx.prefill_plans.find(plan_key);
        if (it != ctx.prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                uint64_t evict = ctx.prefill_lru.front();
                ctx.prefill_lru.pop_front();
                ctx.prefill_plans.erase(evict);
            }
            bool need_ext = false;
            CachedLlmPlan built = build_llm_plan(
                ctx, *req.rt, g, build_cfg(), state.gdn_conv4_layer_offs, req.gdn_conv_w_offs, need_ext);
            auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
            ctx.prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
    } else {
        if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
            plan = &ctx.tail_prefill_plan;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            bool need_ext = false;
            ctx.tail_prefill_plan = build_llm_plan(
                ctx, *req.rt, g, build_cfg(), state.gdn_conv4_layer_offs, req.gdn_conv_w_offs, need_ext);
            ctx.tail_prefill_key = plan_key;
            plan = &ctx.tail_prefill_plan;
        }
    }

    ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    batch.upload_wy(ctx, plan->neuron_layout);
    if (ck.contiguous) {
        req.write_chunk_hidden_contiguous(plan, ck.c0, cur_M);
    } else {
        req.write_chunk_hidden_gathered(plan, ck.tok_list);
    }

    std::vector<int32_t> chunk_pos;
    const int32_t* chunk_pos_ptr = nullptr;
    if (!batch.mrope_used && ck.contiguous) {
        chunk_pos_ptr = ctx.host_pos_buf.data() + ck.c0;
    } else if (!batch.mrope_used) {
        chunk_pos.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) chunk_pos[i] = ctx.host_pos_buf[ck.tok_list[i]];
        chunk_pos_ptr = chunk_pos.data();
    } else {
        chunk_pos.resize(4u * cur_M);
        for (uint32_t ax = 0; ax < 4u; ++ax) {
            for (uint32_t i = 0; i < cur_M; ++i) {
                chunk_pos[ax * cur_M + i] = ctx.host_pos_buf[ax * g.M + ck.tok_list[i]];
            }
        }
        chunk_pos_ptr = chunk_pos.data();
    }
    req.write_chunk_rope_and_mask(plan, chunk_pos_ptr, ck.tok_list, cur_M, kv_bucket,
                                  packed.view.rows ? &packed : nullptr);

    const uint64_t kv_write_shift =
        single_contiguous ? (runs[0].cell_offset * batch.first_fa->head_dim * 2ULL) : 0ULL;
    MultiFullnetRequest mreq;
    mreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
    mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
    mreq.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
    mreq.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
    mreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    mreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    req.bind_recurrent(mreq);
    ctx.stats.multi_fullnet_launches += plan->launch_prefill(*req.rt, mreq, *req.wbuf0);
    req.collect_chunk_hidden(plan, ck.tok_list, ck.contiguous, ck.c0, cur_M);
}

// Run one micro-chunk through a MoE pipeline stage.
void run_moe_pp_stage_chunk(MoeRequest& req,
                            const MoeRequest::PrefillConfig& config,
                            const PpChunkSpec& ck,
                            uint32_t full_chunk_cap) {
    auto& ctx = req.ctx;
    const auto& g = req.g;
    const auto& batch = req.batch;
    const auto& state = req.state;
    const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());

    if (ck.equal_multistream) {
        const uint32_t max_col = batch.last_active_kv(ck.tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, batch.max_seq);
        const auto cb0 = req.make_cb(ck.is_first, ck.is_last);
        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(ck.streams) << 44) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(config.gdn_fp32 ? 1u : 0u) << 56) ^
                                  0x4D4F454DULL ^ cb0.replay_key;
        CachedMoePrefillAttnPlan* plan = nullptr;
        auto it = ctx.moe_prefill_plans.find(plan_key);
        if (it != ctx.moe_prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.moe_prefill_lru.empty()) {
                uint64_t ev = ctx.moe_prefill_lru.front();
                ctx.moe_prefill_lru.pop_front();
                ctx.moe_prefill_plans.erase(ev);
            }
            auto cb = cb0;
            cb.fa_n_streams = ck.streams;
            cb.fa_per_stream_kv_read = true;
            cb.fa_per_token_kv_write = true;
            cb.gdn_n_seqs = (batch.n_gdn_layers > 0) ? state.gdn_n_seqs : 1u;
            cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            auto ins = ctx.moe_prefill_plans.emplace(plan_key, req.build_prefill_attn_plan(config, cur_M, kv_bucket, cb));
            ctx.moe_prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
        auto make_ms_req = [&](size_t li) {
            MultiFullnetRequest mreq;
            mreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            mreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            mreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            mreq.inputs.push_back({req.aux_base, make_tagged_addr(13u, 0), 0});
            if (g.layers[li].is_gdn) {
                mreq.inputs.push_back({req.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                mreq.inputs.push_back({req.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                state.bind_pending(mreq);
            } else {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const int64_t k_first = ctx.host_kidxs_buf[ck.tok_list[s * ck.tps]];
                    const uint32_t strm = static_cast<uint32_t>(k_first / batch.max_seq);
                    const uint32_t local_c = static_cast<uint32_t>(k_first % batch.max_seq);
                    const uint64_t r_base = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes;
                    const uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
                    mreq.inputs.push_back({r_base, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    mreq.inputs.push_back({w_base, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            }
            mreq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            plan->bind_prefill(li, mreq);
            return mreq;
        };
        req.run_moe_prefill_chunk(config, ck.tok_list, plan, make_ms_req);
        return;
    }

    const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
        return ctx.host_kidxs_buf[ck.tok_list[i]];
    });
    const bool single_contiguous = (runs.size() == 1u) && ck.contiguous && batch.kv_rows_slices == 1u &&
                                   (batch.n_gdn_layers == 0 || state.gdn_n_seqs == 1u);
    if (single_contiguous) {
        const uint32_t cur_kv_start = static_cast<uint32_t>(runs[0].cell_offset);
        const uint32_t max_col = batch.last_active_kv(ck.tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, batch.max_seq, cur_M >= 256u && !batch.has_kv_rows);
        const bool causal = !batch.has_kv_rows &&
                            detail::causal_suffix(cur_M, cur_kv_start, kv_bucket,
                                                  batch.has_kq_mask
                                                      ? ctx.host_mask_f16.data() + static_cast<size_t>(ck.c0) * batch.mask_cols
                                                      : nullptr,
                                                  batch.mask_cols);
        auto cb = req.make_cb(ck.is_first, ck.is_last);
        cb.fa_causal_suffix = causal;
        cb.gdn_n_seqs = 1u;
        cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
        cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(config.gdn_fp32 ? 1u : 0u) << 56) ^
                                  (static_cast<uint64_t>(config.static_shexp ? 1u : 0u) << 57) ^
                                  (static_cast<uint64_t>(causal) << 58) ^
                                  0x4D4F4550ULL ^ cb.replay_key;
        CachedMoePrefillAttnPlan* plan = nullptr;
        if (cur_M == full_chunk_cap) {
            auto it = ctx.moe_prefill_plans.find(plan_key);
            if (it != ctx.moe_prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.moe_prefill_lru.empty()) {
                    uint64_t ev = ctx.moe_prefill_lru.front();
                    ctx.moe_prefill_lru.pop_front();
                    ctx.moe_prefill_plans.erase(ev);
                }
                auto ins = ctx.moe_prefill_plans.emplace(plan_key, req.build_prefill_attn_plan(config, cur_M, kv_bucket, cb));
                ctx.moe_prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_moe_prefill_key == plan_key && !ctx.tail_moe_prefill_plan.attn_router_cmds.empty()) {
                plan = &ctx.tail_moe_prefill_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                ctx.tail_moe_prefill_plan = req.build_prefill_attn_plan(config, cur_M, kv_bucket, cb);
                ctx.tail_moe_prefill_key = plan_key;
                plan = &ctx.tail_moe_prefill_plan;
            }
        }
        const uint64_t kv_write_shift = static_cast<uint64_t>(cur_kv_start) * batch.first_fa->head_dim * 2ULL;
        auto make_attn_req = [&](size_t li) {
            MultiFullnetRequest mreq;
            mreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            mreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            mreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            mreq.inputs.push_back({req.aux_base, make_tagged_addr(13u, 0), 0});
            if (g.layers[li].is_gdn) {
                mreq.inputs.push_back({req.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                mreq.inputs.push_back({req.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                state.bind_pending(mreq);
            } else {
                mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                mreq.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                mreq.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            mreq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            plan->bind_prefill(li, mreq);
            return mreq;
        };
        req.run_moe_prefill_chunk(config, ck.tok_list, plan, make_attn_req);
        return;
    }

    // Shared-KV / mixed chunk
    const uint32_t nseq = batch.n_gdn_layers ? state.gdn_n_seqs : batch.kv_rows_slices;
    auto packed = (batch.has_kv_rows && batch.kv_rows_slices == nseq && !env_flag("CV84X6_NO_COMPACT_KV"))
                      ? detail::PrefillRows::make(nseq, g.M, batch.max_seq, ck.tok_list,
                                                  ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), batch.mask_cols)
                      : detail::PrefillRows{};
    if (batch.shifted) batch.kv_buf->order_rows(packed.view, &packed.columns);
    const uint32_t need = packed.view.rows ? packed.view.longest : batch.last_active_kv(ck.tok_list) + 1u;
    const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);
    auto cb = req.make_cb(ck.is_first, ck.is_last);
    cb.index_streams = packed.view.rows;
    cb.fa_n_streams = std::max(1u, cb.index_streams);
    cb.fa_kv_write_runs = runs;
    cb.gdn_n_seqs = batch.n_gdn_layers ? nseq : 1u;
    cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
    cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
    CachedMoePrefillAttnPlan tmp_plan = req.build_prefill_attn_plan(config, cur_M, kv_bucket, cb);
    auto make_mixed_req = [&](size_t li) {
        MultiFullnetRequest mreq;
        mreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        mreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        mreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        mreq.inputs.push_back({req.aux_base, make_tagged_addr(13u, 0), 0});
        if (g.layers[li].is_gdn) {
            mreq.inputs.push_back({req.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            mreq.inputs.push_back({req.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            state.bind_pending(mreq);
        } else {
            mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
            mreq.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
        }
        mreq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        tmp_plan.bind_prefill(li, mreq);
        return mreq;
    };
    req.run_moe_prefill_chunk(config, ck.tok_list, &tmp_plan, make_mixed_req, packed.view.rows ? &packed : nullptr);
}

// Run one micro-chunk through a Multi-Domain (e.g. SWA + Full NoPE) pipeline stage.
void run_multidomain_pp_stage_chunk(MultiDomainRequest& req,
                                    const PpChunkSpec& ck,
                                    uint32_t full_chunk_cap,
                                    const std::vector<uint32_t>& shared_dom_bkts) {
    auto& ctx = req.ctx;
    const auto& g = req.g;
    const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());
    const bool unified = req.all_unified_kv;
    const auto dom_bkts = (!shared_dom_bkts.empty() && shared_dom_bkts.size() == req.domains.size())
                              ? shared_dom_bkts
                              : req.compute_dom_buckets(ck.tok_list, /*use_pruned_masks=*/false,
                                                        /*use_256_align=*/unified);

    std::vector<std::vector<KvWriteRun>> dom_runs(req.domains.size());
    bool all_single_contig = unified;
    for (size_t d = 0; d < req.domains.size(); ++d) {
        if (!req.domains[d].has_owner) continue;
        if (unified) {
            auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return req.domains[d].k_idxs[ck.tok_list[i]];
            });
            const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * req.domains[d].head_dim * 2ULL);
            if (!(runs.size() == 1u && (ws0 & 255ULL) == 0ULL)) {
                all_single_contig = false;
                dom_runs[d] = std::move(runs);
            }
        }
    }
    if (unified && !all_single_contig) {
        for (size_t d = 0; d < req.domains.size(); ++d) {
            if (!req.domains[d].has_owner || !dom_runs[d].empty()) continue;
            dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return req.domains[d].k_idxs[ck.tok_list[i]];
            });
        }
    }

    const bool include_embd_norm = !ctx.use_stage_in_ion && g.has_embd_norm && req.input.use_fused_get_rows;
    uint64_t plan_key = g.structural_hash ^ 0x4D505031ULL;
    plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(g.layers.size()) << 44);
    plan_key ^= (static_cast<uint64_t>(unified ? 0u : req.graph_fa_streams) << 52);
    plan_key ^= (static_cast<uint64_t>(req.prefill_use_stride_read ? 1u : 0u) << 56);
    plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 57);
    for (size_t d = 0; d < req.domains.size(); ++d) {
        plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        for (const auto& r : dom_runs[d]) {
            plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
            plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
        }
    }

    MultiDomainPlanReq mreq;
    mreq.layer_begin = 0;
    mreq.layer_end = g.layers.size();
    mreq.cur_M = cur_M;
    mreq.fa_n_streams = unified ? 1u : req.graph_fa_streams;
    mreq.per_token_write = (!unified && req.graph_fa_streams > 1u);
    mreq.per_stream_read = (!unified && !req.prefill_use_stride_read);
    mreq.use_stride_read = (!unified && req.prefill_use_stride_read);
    mreq.include_embd_norm = include_embd_norm;
    mreq.include_ple_prologue = false;
    mreq.include_head = false;
    mreq.dom_kv_buckets = dom_bkts;
    mreq.dom_write_runs = dom_runs;

    const bool use_lru = (all_single_contig && cur_M == full_chunk_cap);
    CachedLlmPlan* plan = req.lookup_or_build_md_prefill(plan_key, mreq, use_lru);

    ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
    req.upload_hidden_rows(plan->neuron_layout, ck.tok_list);

    std::vector<int32_t> chunk_pos(req.mrope_used ? (4u * cur_M) : cur_M);
    for (uint32_t idx = 0; idx < cur_M; ++idx) {
        const uint32_t m = ck.tok_list[idx];
        if (!req.mrope_used) {
            chunk_pos[idx] = ctx.host_pos_buf[m];
        } else {
            for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
        }
    }
    req.fill_all_domains_rope_mask(*plan, chunk_pos.data(), ck.tok_list, cur_M, dom_bkts, false);

    MultiFullnetRequest fnreq;
    fnreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    for (size_t d = 0; d < req.domains.size(); ++d) {
        const auto& dom = req.domains[d];
        if (!unified && req.prefill_use_stride_read) {
            fnreq.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
            if (dom.has_owner) {
                const uint32_t tps_total = g.M / req.graph_fa_streams;
                for (uint32_t s = 0; s < req.graph_fa_streams; ++s) {
                    const uint32_t t0 = s * tps_total + ck.t0;
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                              : 0u;
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                    const uint64_t wb = dom.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                        static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    const uint8_t wtag = (req.graph_fa_streams > 1u)
                                             ? MultiDomainRequest::kDomUnifiedWriteTags[d][s]
                                             : MultiDomainRequest::kDomSingleWriteTags[d];
                    fnreq.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                }
            }
        } else if (!unified) {
            const uint32_t tps_total = g.M / req.graph_fa_streams;
            for (uint32_t s = 0; s < req.graph_fa_streams; ++s) {
                const uint32_t t0 = s * tps_total + ck.t0;
                const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s;
                const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                fnreq.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                if (dom.has_owner) {
                    const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                    const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                    const uint8_t wtag = (req.graph_fa_streams > 1u)
                                             ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                             : MultiDomainRequest::kDomSingleWriteTags[d];
                    fnreq.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                }
            }
        } else {
            fnreq.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
            if (dom.has_owner) {
                const uint64_t w_shift = all_single_contig
                                             ? (static_cast<uint64_t>(dom.k_idxs[ck.tok_list[0]] % dom.max_seq) * dom.head_dim * 2ULL)
                                             : 0ULL;
                fnreq.inputs.push_back({dom.kv_buf->base_addr + w_shift,
                                        make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
            }
        }
    }
    fnreq.inputs.push_back({req.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    fnreq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    plan->cmd.fill_request(fnreq);
    req.rt->launch_sync(fnreq);
    ctx.stats.multi_fullnet_launches++;

    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
        return;
    }

    if ((g.has_output_norm || g.has_lm_head) && !ctx.pending_hidden_bf16.empty()) {
        const size_t h_row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        auto download_row = [&](uint32_t local_idx, void* dst) {
            const uint64_t off = plan->neuron_layout.hidden + static_cast<uint64_t>(local_idx) * h_row_bytes;
            if (m_neu) {
                ctx.neuron_ion.invalidate(off, h_row_bytes);
                std::memcpy(dst, m_neu + off, h_row_bytes);
            } else {
                ctx.neuron_ion.download(dst, h_row_bytes, off);
            }
        };
        if (req.want_all_outputs) {
            for (uint32_t local = 0; local < cur_M; ++local) {
                download_row(local, ctx.pending_hidden_bf16.data() +
                                        static_cast<size_t>(ck.tok_list[local]) * g.hidden_size);
            }
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs && oi < ctx.host_outids_buf.size(); ++oi) {
                const int32_t tgt = ctx.host_outids_buf[oi];
                for (uint32_t local = 0; local < cur_M; ++local) {
                    if (static_cast<int32_t>(ck.tok_list[local]) == tgt) {
                        download_row(local, ctx.pending_hidden_bf16.data() +
                                                static_cast<size_t>(oi) * g.hidden_size);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace

MatchedLlmGraph remap_matched_graph_for_rank(const MatchedLlmGraph& g,
                                             size_t rank,
                                             size_t layer_begin,
                                             size_t layer_end,
                                             bool include_head,
                                             uint64_t hash_salt) {
    MatchedLlmGraph out = g;
    out.layers.clear();
    out.layers.reserve(layer_end - layer_begin);
    for (size_t i = layer_begin; i < layer_end; ++i) {
        out.layers.push_back(remap_layer_for_rank(g.layers[i], rank));
    }
    out.structural_hash = g.structural_hash ^ hash_salt ^ (static_cast<uint64_t>(rank + 1u) * 0x9e3779b97f4a7c15ULL);
    out.final_hidden_tensor = nullptr;
    if (include_head) {
        out.output_norm_w = remap_tensor_for_rank(g.output_norm_w, rank);
        out.lm_head_w = remap_tensor_for_rank(g.lm_head_w, rank);
        out.lm_head_b = remap_tensor_for_rank(g.lm_head_b, rank);
        if (out.hc_head.active) {
            out.hc_head.w_norm = remap_tensor_for_rank(g.hc_head.w_norm, rank);
            out.hc_head.w_down = remap_tensor_for_rank(g.hc_head.w_down, rank);
            out.hc_head.w_inject = remap_tensor_for_rank(g.hc_head.w_inject, rank);
            out.hc_head.w_down_inject = remap_tensor_for_rank(g.hc_head.w_down_inject, rank);
            out.hc_head.w_up = remap_tensor_for_rank(g.hc_head.w_up, rank);
        }
        if (out.lm_head_w) {
            out.vocab_size = static_cast<uint32_t>(out.lm_head_w->ne[1]);
        }
    } else {
        out.has_output_norm = false;
        out.has_lm_head = false;
        out.output_norm_w = nullptr;
        out.lm_head_w = nullptr;
        out.lm_head_b = nullptr;
        out.logits_tensor = nullptr;
        out.sampled_rows.clear();
        out.sampling_tail.valid = false;
        out.h_nextn_tensor = nullptr;
        out.h_nextn_dev = nullptr;
    }
    return out;
}

void sync_host_batch_to_sub_ctx(const BackendContext& parent, BackendContext& sub) {
    sub.host_pos_buf = parent.host_pos_buf;
    sub.host_kidxs_buf = parent.host_kidxs_buf;
    sub.host_mask_f16 = parent.host_mask_f16;
    sub.host_kv_rows_buf = parent.host_kv_rows_buf;
    sub.host_outids_buf = parent.host_outids_buf;
    sub.host_freq_factors = parent.host_freq_factors;
    sub.host_scopy_buf = parent.host_scopy_buf;
    sub.host_rep_n_buf = parent.host_rep_n_buf;
    sub.host_tok_ids_buf = parent.host_tok_ids_buf;
    sub.llm_rope_table = parent.llm_rope_table;
    sub.qsa_rope_table = parent.qsa_rope_table;
}

ggml_status execute_multi_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    if (!ctx.dev_ctx || !ctx.dev_ctx->is_multi_virtual || g.layers.empty()) {
        return GGML_STATUS_FAILED;
    }

    BufferContext* wbuf_virt = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf_virt || !wbuf_virt->multi) return GGML_STATUS_FAILED;
    wbuf_virt->multi->finalize_layout();
    if (g.has_hc && wbuf_virt->multi->mode != MultiChipMode::Tp) {
        return GGML_STATUS_FAILED;
    }

    for (const auto& l : g.layers) {
        if (!l.is_gdn && l.k_cache && l.k_cache->buffer) {
            if (auto* kb = find_buffer(l.k_cache->buffer); kb && kb->multi && !kb->multi->finalized) {
                kb->multi->finalize_layout();
            }
        }
        if (l.qsa.active && l.qsa.idx_cache && l.qsa.idx_cache->buffer) {
            if (auto* ib = find_buffer(l.qsa.idx_cache->buffer); ib && ib->multi && !ib->multi->finalized) {
                ib->multi->finalize_layout();
            }
        }
        if (l.ple.active && l.ple.ple_conv_states_all && l.ple.ple_conv_states_all->buffer) {
            if (auto* pb = find_buffer(l.ple.ple_conv_states_all->buffer); pb && pb->multi && !pb->multi->finalized) {
                pb->multi->finalize_layout();
            }
        }
    }
    for (const auto& l : g.layers) {
        if (l.is_gdn && l.gdn_ssm_states_all && l.gdn_ssm_states_all->buffer) {
            if (auto* rb = find_buffer(l.gdn_ssm_states_all->buffer); rb && rb->multi && !rb->multi->finalized) {
                rb->multi->finalize_layout();
            }
        }
    }

    const MultiChipMode mode = wbuf_virt->multi->mode;
    if (mode == MultiChipMode::Tp) {
        return execute_multi_tp_graph(ctx, g);
    }
    return execute_multi_pp_graph(ctx, g);
}

ggml_status execute_multi_pp_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    if (!ctx.ensure_multi_sub_ctxs()) return GGML_STATUS_FAILED;
    MultiDeviceGroup* group = ctx.dev_ctx->ensure_multi_group();
    if (!group) return GGML_STATUS_FAILED;

    BufferContext* wbuf_virt = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf_virt || !wbuf_virt->multi) return GGML_STATUS_FAILED;
    auto& wmulti = *wbuf_virt->multi;
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (n_ranks < 2u || wmulti.stage_layer_begin.size() != n_ranks) return GGML_STATUS_FAILED;

    ctx.multi_link.set_force_host_xfer(force_host_xfer_env());

    // Build per-stage remapped MatchedLlmGraphs
    std::vector<MatchedLlmGraph> stage_g(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        const size_t lb = wmulti.stage_layer_begin[r];
        const size_t le = std::min(wmulti.stage_layer_end[r], g.layers.size());
        if (lb >= le) return GGML_STATUS_FAILED;
        stage_g[r] = remap_matched_graph_for_rank(
            g, r, lb, le, /*include_head=*/(r + 1u == n_ranks), 0x50504558ULL);
    }

    const bool is_multidomain = !g.has_moe && !g.has_hc && is_multidomain_llm(g);

    // Small-batch Decode / Verify (M <= 8): sequential pipeline reusing full Dense/MoE/MultiDomain decode engines!
    if (g.M <= GqaAttentionConfig::kMaxTagStreams) {
        const size_t handoff_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            sc.use_stage_in_ion = (r > 0u);
            sc.stage_output_keep_in_ion = (r + 1u < n_ranks);
            if (r > 0u) {
                auto& prev = *ctx.multi_sub_ctxs[r - 1u];
                sc.dev_ctx->ensure_runtime();
                sc.ensure_ion(sc.stage_in_ion, handoff_bytes);
                ctx.multi_link.copy_d2d(sc.stage_in_ion, 0,
                                        prev.neuron_ion, prev.stage_out_hidden_off,
                                        handoff_bytes);
            }
            ggml_status st = stage_g[r].has_moe
                                 ? execute_matched_moe_llm_graph(sc, stage_g[r])
                                 : (is_multidomain
                                        ? execute_matched_multidomain_llm_graph(sc, stage_g[r])
                                        : execute_matched_dense_graph(sc, stage_g[r]));
            sc.use_stage_in_ion = false;
            sc.stage_output_keep_in_ion = false;
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Multi-Domain Prefill (M > 8): Micro-Batched Overlapped Ping-Pong Pipeline across N chips!
    if (is_multidomain) {
        if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) {
            return GGML_STATUS_FAILED;
        }
        const uint32_t chunk_cap = choose_pp_micro_chunk(g.M, /*is_moe=*/false);
        std::vector<std::unique_ptr<MultiDomainRequest>> md_stages(n_ranks);
        auto clear_md_flags = [&]() {
            for (size_t r = 0; r < n_ranks; ++r) {
                ctx.multi_sub_ctxs[r]->use_stage_in_ion = false;
                ctx.multi_sub_ctxs[r]->stage_output_keep_in_ion = false;
            }
        };
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& sg = stage_g[r];
            BareRuntime* rt = sc.dev_ctx->ensure_runtime();
            if (!rt) { clear_md_flags(); return GGML_STATUS_FAILED; }
            BufferContext* wbuf_r = find_buffer(sg.layers[0].attn_norm_w->buffer);
            if (!wbuf_r) { clear_md_flags(); return GGML_STATUS_FAILED; }
            sc.use_stage_in_ion = (r > 0u);
            sc.stage_output_keep_in_ion = (r + 1u < n_ranks);
            sc.last_mask_kv_bucket = 0;
            auto req = std::make_unique<MultiDomainRequest>(MultiDomainRequest{sc, sg, rt, wbuf_r});
            if (!req->discover() || !req->prepare_masks() || !req->stage_inputs()) {
                clear_md_flags();
                return GGML_STATUS_FAILED;
            }
            if (!req->all_unified_kv) {
                if ((sg.M % req->graph_fa_streams) != 0) { clear_md_flags(); return GGML_STATUS_FAILED; }
                const uint32_t tps_chk = sg.M / req->graph_fa_streams;
                bool streams_id = (req->graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
                if (streams_id) {
                    for (const auto& dom : req->domains) {
                        if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                        for (uint32_t s = 0; s < req->graph_fa_streams; ++s) {
                            if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                                streams_id = false;
                                break;
                            }
                        }
                        if (!streams_id) break;
                    }
                }
                req->prefill_use_stride_read = streams_id;
                if (!req->prefill_use_stride_read && req->graph_fa_streams > 4u) {
                    clear_md_flags();
                    return GGML_STATUS_FAILED;
                }
            }
            req->want_all_outputs = (sg.inp_out_ids == nullptr) || req->need_h_nextn_all;
            if (r + 1u == n_ranks) {
                sc.begin_logits_generation();
                if ((sg.has_output_norm || sg.has_lm_head) && (sg.n_outputs > 0 || req->want_all_outputs)) {
                    const uint32_t collect_rows = req->want_all_outputs ? sg.M : sg.n_outputs;
                    sc.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * sg.hidden_size, 0);
                }
            }
            md_stages[r] = std::move(req);
        }

        const bool unified = md_stages[0]->all_unified_kv;
        const uint32_t streams = unified ? 1u : md_stages[0]->graph_fa_streams;
        const uint32_t tps_total = unified ? g.M : (g.M / streams);
        const uint32_t tps_cap = unified ? chunk_cap : std::max<uint32_t>(1u, chunk_cap / streams);
        const uint32_t eff_cap = unified ? tps_cap : (streams * tps_cap);

        std::vector<PpChunkSpec> chunks;
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_cap) {
            const uint32_t cur_tps = std::min(tps_cap, tps_total - t0);
            PpChunkSpec ck;
            ck.contiguous = unified;
            ck.c0 = t0;
            ck.t0 = t0;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.equal_multistream = !unified;
            ck.is_first = (t0 == 0u);
            ck.is_last = (t0 + cur_tps >= tps_total);
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            if (unified) {
                for (uint32_t i = 0; i < cur_tps; ++i) ck.tok_list.push_back(t0 + i);
            } else {
                for (uint32_t s = 0; s < streams; ++s) {
                    for (uint32_t i = 0; i < cur_tps; ++i) ck.tok_list.push_back(s * tps_total + t0 + i);
                }
            }
            chunks.push_back(std::move(ck));
        }

        // Precompute shared per-rank domain buckets across all tokens when unified (maximizes plan cache hits!)
        std::vector<std::vector<uint32_t>> stage_shared_bkts(n_ranks);
        if (unified) {
            std::vector<uint32_t> all_toks(g.M);
            for (uint32_t i = 0; i < g.M; ++i) all_toks[i] = i;
            for (size_t r = 0; r < n_ranks; ++r) {
                stage_shared_bkts[r] = md_stages[r]->compute_dom_buckets(all_toks, false, /*use_256_align=*/true);
            }
        }

        uint32_t max_ck_M = 0;
        for (const auto& ck : chunks) max_ck_M = std::max(max_ck_M, static_cast<uint32_t>(ck.tok_list.size()));
        const size_t max_handoff_bytes = static_cast<size_t>(max_ck_M) * g.hidden_size * sizeof(uint16_t);
        for (size_t r = 1; r < n_ranks; ++r) {
            ctx.multi_sub_ctxs[r]->ensure_ion(ctx.multi_sub_ctxs[r]->stage_in_ion, max_handoff_bytes);
        }

        const size_t K = chunks.size();
        try {
            for (size_t step = 0; step < K + n_ranks - 1u; ++step) {
                group->parallel_run([&](size_t r) {
                    if (step < r || step - r >= K) return;
                    run_multidomain_pp_stage_chunk(*md_stages[r], chunks[step - r], eff_cap, stage_shared_bkts[r]);
                });
                for (size_t r = n_ranks - 1u; r >= 1u; --r) {
                    if (step < (r - 1u) || step - (r - 1u) >= K) continue;
                    const auto& ck = chunks[step - (r - 1u)];
                    const size_t bytes = ck.tok_list.size() * g.hidden_size * sizeof(uint16_t);
                    auto& src_sc = *ctx.multi_sub_ctxs[r - 1u];
                    auto& dst_sc = *ctx.multi_sub_ctxs[r];
                    ctx.multi_link.copy_d2d(dst_sc.stage_in_ion, 0,
                                            src_sc.neuron_ion, src_sc.stage_out_hidden_off,
                                            bytes);
                }
            }
        } catch (...) {
            clear_md_flags();
            throw;
        }
        clear_md_flags();

        ggml_status head_st = md_stages[n_ranks - 1u]->output();
        if (head_st != GGML_STATUS_SUCCESS) return head_st;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Prefill (M > 8): Micro-Batched Overlapped Ping-Pong Pipeline across N chips!
    const bool is_moe = g.has_moe;
    const uint32_t chunk_cap = choose_pp_micro_chunk(g.M, is_moe);

    // Prepare per-stage runtime state (LlmBatch, RecurrentBatch, aux weights) in parallel
    struct StageDenseState {
        std::unique_ptr<DenseRequest> req;
    };
    struct StageMoeState {
        MoeLayers layers;
        LlmBatch batch;
        RecurrentBatch state;
        const MoeAuxPack* aux = nullptr;
        std::unique_ptr<MoeRequest> req;
        MoeRequest::PrefillConfig cfg{};
    };

    std::vector<StageDenseState> d_stages(is_moe ? 0 : n_ranks);
    std::vector<StageMoeState> m_stages(is_moe ? n_ranks : 0);
    std::vector<bool> stage_ok(n_ranks, false);

    // Prepare host-side attention/input/output metadata sequentially (avoids concurrent reads on
    // rank-0 virtual compute buffer), while running heavy per-rank ION work safely per stage.
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& sg = stage_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        if (!rt) continue;
        BufferContext* wbuf_r = find_buffer(sg.layers[0].attn_norm_w->buffer);
        if (!wbuf_r) continue;

        sc.use_stage_in_ion = (r > 0u);
        sc.stage_output_keep_in_ion = (r + 1u < n_ranks);
        sc.last_mask_kv_bucket = 0;

        if (!is_moe) {
            auto req = std::make_unique<DenseRequest>(DenseRequest{sc, sg, rt, wbuf_r, sc.profile, false});
            for (const auto& l : sg.layers) req->batch.observe(l);
            if (!req->batch.prepare_attention(sc, sg)) continue;
            if (!req->state.prepare(sc, rt, req->batch.rec_buf, sg, req->batch.first_gdn,
                                    req->batch.n_gdn_layers, req->batch.gdn_conv_dim)) {
                continue;
            }
            req->pack_conv_weights();
            if (r == 0u && !req->batch.input.prepare(sc, sg)) continue;
            if (!req->batch.prepare_outputs(sc, sg)) continue;
            const uint32_t rot = (req->batch.first_fa && req->batch.first_fa->rope.n_dims > 0)
                                     ? static_cast<uint32_t>(req->batch.first_fa->rope.n_dims)
                                     : (req->batch.first_fa ? req->batch.first_fa->head_dim : 128u);
            req->batch.prepare_rope(sc, rot);
            if (r + 1u == n_ranks) {
                sc.begin_logits_generation();
                const uint32_t collect_rows = req->want_all_outputs ? sg.M : sg.n_outputs;
                sc.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * sg.hidden_size, 0);
            }
            d_stages[r].req = std::move(req);
            stage_ok[r] = true;
        } else {
            auto& ms = m_stages[r];
            if (!ms.layers.resolve(sc, sg, wbuf_r, ms.batch)) continue;
            if (!ms.batch.prepare_attention(sc, sg)) continue;
            ms.aux = &ensure_moe_aux_pack(wbuf_r, *rt, sg);
            if (!ms.state.prepare(sc, rt, ms.batch.rec_buf, sg, ms.batch.first_gdn,
                                  ms.batch.n_gdn_layers, ms.batch.gdn_conv_dim)) {
                continue;
            }
            if (r == 0u && !ms.batch.input.prepare(sc, sg)) continue;
            if (!ms.batch.prepare_outputs(sc, sg)) continue;
            ms.batch.prepare_rope(sc, ms.layers.rotary_dim);
            ms.req = std::make_unique<MoeRequest>(MoeRequest{sc, sg, rt, wbuf_r, ms.layers, ms.batch, ms.state, *ms.aux});
            ms.req->gdn_conv4_layer_offs.resize(sg.layers.size());
            for (size_t i = 0, gi = 0; i < sg.layers.size(); ++i) {
                if (sg.layers[i].is_gdn) ms.req->gdn_conv4_layer_offs[i] = ms.state.gdn_conv4_layer_offs[gi++];
            }
            ms.req->gdn_conv4_run_base =
                ms.state.gdn_conv4_base + static_cast<uint64_t>(ms.state.gdn_rs_head) * ms.state.gdn_conv4_slot_bytes;
            ms.req->gdn_rec_run_base =
                (ms.batch.rec_buf ? ms.batch.rec_buf->base_addr : 0ULL) +
                static_cast<uint64_t>(ms.state.gdn_rs_head) * ms.state.gdn_rec_slot_bytes;

            const bool need_h_nextn_all = sg.h_nextn_dev || (ms.state.gdn_is_replay && sg.h_nextn_tensor);
            const bool want_all = !sg.inp_out_ids || need_h_nextn_all;
            ms.cfg.want_all_outputs = want_all;
            ms.cfg.gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
            ms.cfg.static_shexp = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
            ms.cfg.wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
            ms.cfg.wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
            ms.cfg.vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
            ms.cfg.cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
            if (r + 1u == n_ranks) {
                sc.begin_logits_generation();
                const size_t rows = want_all ? sg.M : sg.n_outputs;
                sc.pending_hidden_bf16.assign(rows * sg.hidden_size, 0);
            }
            stage_ok[r] = true;
        }
    }

    auto clear_stage_flags = [&]() {
        for (size_t r = 0; r < n_ranks; ++r) {
            ctx.multi_sub_ctxs[r]->use_stage_in_ion = false;
            ctx.multi_sub_ctxs[r]->stage_output_keep_in_ion = false;
        }
    };
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!stage_ok[r]) {
            clear_stage_flags();
            return GGML_STATUS_FAILED;
        }
    }

    // Build micro-chunk schedule using stage 0's batch metadata
    const auto& ref_ctx = *ctx.multi_sub_ctxs[0];
    const LlmBatch& ref_batch = is_moe ? m_stages[0].batch : d_stages[0].req->batch;
    const RecurrentBatch& ref_state = is_moe ? m_stages[0].state : d_stages[0].req->state;

    std::vector<PpChunkSpec> chunks;
    uint32_t effective_chunk_cap = chunk_cap;
    if (ref_batch.equal_streams(ref_ctx) &&
        (ref_batch.n_gdn_layers == 0 || ref_state.gdn_n_seqs == ref_batch.graph_fa_streams)) {
        const uint32_t streams = ref_batch.graph_fa_streams;
        const uint32_t tps_total = ref_batch.graph_fa_tps;
        const uint32_t tps_cap = std::max<uint32_t>(1u, chunk_cap / std::max<uint32_t>(1u, streams));
        effective_chunk_cap = streams * tps_cap;
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_cap) {
            const uint32_t cur_tps = std::min(tps_cap, tps_total - t0);
            PpChunkSpec ck;
            ck.equal_multistream = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.t0 = t0;
            ck.is_first = (t0 == 0u);
            ck.is_last = (t0 + cur_tps >= tps_total);
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    ck.tok_list.push_back(s * tps_total + t0 + ii);
                }
            }
            chunks.push_back(std::move(ck));
        }
    } else if (ref_batch.n_kv_streams == 1u) {
        const uint32_t nseq = ref_batch.n_gdn_layers ? ref_state.gdn_n_seqs : ref_batch.kv_rows_slices;
        if (nseq > 1u && (g.M % nseq) == 0u) {
            const uint32_t tps = g.M / nseq;
            const uint32_t step = std::max<uint32_t>(1u, chunk_cap / nseq);
            effective_chunk_cap = nseq * step;
            for (uint32_t t0 = 0; t0 < tps; t0 += step) {
                const uint32_t cur_tps = std::min(step, tps - t0);
                PpChunkSpec ck;
                ck.contiguous = false;
                ck.is_first = (t0 == 0u);
                ck.is_last = (t0 + cur_tps >= tps);
                ck.tok_list.reserve(static_cast<size_t>(nseq) * cur_tps);
                for (uint32_t s = 0; s < nseq; ++s) {
                    for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                        ck.tok_list.push_back(s * tps + t0 + ii);
                    }
                }
                chunks.push_back(std::move(ck));
            }
        } else {
            effective_chunk_cap = chunk_cap;
            std::vector<uint32_t> all_toks(g.M);
            for (uint32_t i = 0; i < g.M; ++i) all_toks[i] = i;
            const uint32_t graph_need = ref_batch.last_active_kv(all_toks) + 1u;
            const uint32_t shared_kv_bucket =
                choose_kv_bucket(graph_need, ref_batch.max_seq, !ref_batch.has_kv_rows && ref_state.gdn_n_seqs == 1u);
            for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
                const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
                PpChunkSpec ck;
                ck.contiguous = true;
                ck.c0 = c0;
                ck.is_first = (c0 == 0u);
                ck.is_last = (c0 + cur_M >= g.M);
                ck.fixed_kv_bucket = shared_kv_bucket;
                ck.tok_list.resize(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
                chunks.push_back(std::move(ck));
            }
        }
    } else {
        clear_stage_flags();
        return GGML_STATUS_FAILED;
    }

    // Pre-allocate stage_in_ion for ranks 1..N-1 to the max micro-chunk size
    uint32_t max_ck_M = 0;
    for (const auto& ck : chunks) max_ck_M = std::max(max_ck_M, static_cast<uint32_t>(ck.tok_list.size()));
    const size_t max_handoff_bytes = static_cast<size_t>(max_ck_M) * g.hidden_size * sizeof(uint16_t);
    for (size_t r = 1; r < n_ranks; ++r) {
        ctx.multi_sub_ctxs[r]->ensure_ion(ctx.multi_sub_ctxs[r]->stage_in_ion, max_handoff_bytes);
    }

    // Overlapped micro-batch pipeline: step = 0 .. K + N - 2
    // At each step, all active stages run concurrently across N physical chips!
    const size_t K = chunks.size();
    try {
        for (size_t step = 0; step < K + n_ranks - 1u; ++step) {
            group->parallel_run([&](size_t r) {
                if (step < r || step - r >= K) return;
                const auto& ck = chunks[step - r];
                if (!is_moe) {
                    run_dense_pp_stage_chunk(*d_stages[r].req, ck, effective_chunk_cap);
                } else {
                    run_moe_pp_stage_chunk(*m_stages[r].req, m_stages[r].cfg, ck, effective_chunk_cap);
                }
            });

            // Inter-stage DeviceLink handoff from right to left (zero clobber)
            for (size_t r = n_ranks - 1u; r >= 1u; --r) {
                if (step < (r - 1u) || step - (r - 1u) >= K) continue;
                const auto& ck = chunks[step - (r - 1u)];
                const size_t bytes = ck.tok_list.size() * g.hidden_size * sizeof(uint16_t);
                auto& src_sc = *ctx.multi_sub_ctxs[r - 1u];
                auto& dst_sc = *ctx.multi_sub_ctxs[r];
                ctx.multi_link.copy_d2d(dst_sc.stage_in_ion, 0,
                                        src_sc.neuron_ion, src_sc.stage_out_hidden_off,
                                        bytes);
            }
        }
    } catch (...) {
        clear_stage_flags();
        throw;
    }

    clear_stage_flags();

    // Final stage output head (lazy DeferredHead or direct sampling / greedy)
    ggml_status head_st = GGML_STATUS_SUCCESS;
    if (!is_moe) {
        auto& last_req = *d_stages[n_ranks - 1u].req;
        last_req.nextn.prefill(last_req.need_h_nextn_all);
        head_st = last_req.nextn.finish_prefill(*last_req.rt, NextTokenRows::HeadPolicy::Dense);
    } else {
        auto& last_ms = m_stages[n_ranks - 1u];
        const bool need_h_nextn_all =
            stage_g[n_ranks - 1u].h_nextn_dev || (last_ms.state.gdn_is_replay && stage_g[n_ranks - 1u].h_nextn_tensor);
        last_ms.req->nextn.prefill(need_h_nextn_all);
        head_st = last_ms.req->nextn.finish_prefill(*last_ms.req->rt, NextTokenRows::HeadPolicy::MoE);
    }
    if (head_st != GGML_STATUS_SUCCESS) return head_st;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
