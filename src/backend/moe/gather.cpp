#include "request.hpp"
#include "expert_gather.hpp"
#include "backend/workers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

// Device Top-K and GDMA gather share one launch across all layers.

CachedMoeOnChipPlan* MoeRequest::gather_plan(const GatherConfig& config, const detail::DecodeRows& compact) {
    const bool emit_lm_head = g.has_output_norm && g.has_lm_head && g.n_outputs == g.M;
    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(config.kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(g.M) << 32) ^
                        (static_cast<uint64_t>(config.per_stream_read) << 38) ^
                        (static_cast<uint64_t>(config.p2_tn) << 44) ^
                        (static_cast<uint64_t>(config.gdn_fp32 ? 1u : 0u) << 57) ^
                        0x4D4F4547ULL ^ make_cb().replay_key; // "MOEG"
    plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);
    plan_key ^= (static_cast<uint64_t>(emit_lm_head ? 1u : 0u) << 61);
    for (uint32_t r = 0; r < g.M && r < GqaAttentionConfig::kMaxTagStreams; ++r) {
        if (config.kv_w_sub256[r] != 0u) {
            plan_key ^= (static_cast<uint64_t>(config.kv_w_sub256[r]) + (static_cast<uint64_t>(r) << 8)) *
                        0xbf58476d1ce4e5b9ULL;
            plan_key = (plan_key << 13) | (plan_key >> 51);
        }
    }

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

        NeuronLayout nlayout = layers.neuron_layout(g.M, g.hidden_size);
        MoeScratchLayout mscratch = plan_moe_scratch_layout(
            g.M, g.hidden_size, layers.max_ffn_exp, layers.max_top_k, layers.max_ffn_shexp);
        RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, layers.rotary_dim, config.kv_bucket, false, compact.rows);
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
            cb0.fa_per_stream_kv_read = config.per_stream_read;
            cb0.fa_per_token_kv_write = config.cb_gather;
            cb0.fa_kv_write_sub256_offs = config.kv_w_sub256;
            cb0.gdn_n_seqs = state.gdn_n_seqs;
            cb0.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            cb0.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            cb0.shortconv_n_seqs = state.sc_n_seqs;
            cb0.shortconv_slot_stride = state.sc_slot_bytes;
            const auto& l = g.layers[i];
            const auto& ao = aux.layers[i];
            const auto& mw = layers.moe_w[i];

            // 1. Attention (FA or GDN) + ResidualAdd1 + Post-Attn RMSNorm
            cb0.skip_start_barrier = (i > 0u);
            TransformerLayerConfig tcfg;
            fill_moe_attn_layer_cfg(ctx, g, i, g.M, config.kv_bucket, batch.max_seq,
                                    layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                    nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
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
            rtk.offset_router_scores = moe_base + mscratch.total_bytes + i * config.guard_stride;
            // No packed input is needed for GDMA gather. Reuse its
            // [M,K,H] BF16 storage for [M,K,8] u32 index vectors.
            rtk.offset_top_idx_eu = moe_base + mscratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + config.score_bytes;
            rtk.emit_end_barrier = true;
            auto omc = make_gather_ffn(g, i, mw, nlayout, mscratch, rtk, config.p2_tn, true);
            emit_moe_routed_rows(cmd, rtk, omc, msg);
        };

        auto emit_head = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            if (!emit_lm_head) return;
            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) {
                throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
            }
            auto hc = nextn.head_config(hmeta, g.M, nlayout.hidden, nlayout.norm);
            hc.skip_start_barrier = true;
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
        built.kv_bucket = config.kv_bucket;
        built.max_experts = layers.max_experts;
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
    return plan;
}

ggml_status MoeRequest::gather_decode(bool cb_gather) {
    // Keep each layer's raw scores and selected weights until the single
    // sync. A shared scratch row would only let us validate the last layer.
    const size_t score_bytes = align_up_sz(g.M * layers.max_experts * sizeof(float), 64u);
    const size_t guard_stride = score_bytes + align_up_sz(g.M * layers.max_top_k * kEuBytes, 64u);
    const size_t guard_bytes = n_layers * guard_stride;
    std::vector<uint32_t> tokens(g.M);
    for (uint32_t row = 0; row < g.M; ++row) tokens[row] = row;
    const bool per_stream_read = cb_gather && batch.n_kv_streams > 1u;
    auto compact = compact_decode_rows(ctx, g.M, batch.n_kv_streams, batch.max_seq, batch.mask_cols,
                                       batch.has_kv_rows, batch.kv_rows_slices, batch.shifted);
    if (batch.shifted) batch.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : batch.last_active_kv(tokens) + 1u;
    const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);
    const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");

    std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams> kv_w_sub256{};
    for (uint32_t row = 0; row < g.M && row < GqaAttentionConfig::kMaxTagStreams; ++row) {
        const uint64_t stream = ctx.host_kidxs_buf[row] / batch.max_seq;
        const uint64_t cell = ctx.host_kidxs_buf[row] % batch.max_seq;
        const uint64_t raw_w = batch.kv_buf->base_addr + stream * batch.kv_stream_bytes +
                               cell * batch.first_fa->head_dim * 2ULL;
        kv_w_sub256[row] = static_cast<uint16_t>(raw_w & 255ULL);
    }

    const GatherConfig config{kv_bucket, p2_tn, cb_gather, per_stream_read, gdn_fp32, score_bytes, guard_stride,
                              kv_w_sub256};
    auto* plan = gather_plan(config, compact);

    const bool has_head = g.has_output_norm && g.has_lm_head && g.n_outputs == g.M;
    const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
    ctx.ensure_ion(ctx.neuron_ion, need_neuron + guard_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    if (has_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * g.M * sizeof(uint16_t));
    }

    uint8_t* mapped_neuron = write_decode_input(plan->neuron_layout);

    // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion
    const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % batch.max_seq);
    const uint64_t kv_epoch = batch.kv_buf->clear_epoch.load(std::memory_order_relaxed);
    const bool simple_causal_m1 = g.M == 1u && !compact.rows && batch.n_kv_streams == 1u &&
        batch.mask().simple_decode(local_c0, ctx.host_pos_buf[0]);
    uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (mapped_rope) {
        auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      g.M, batch.first_fa->head_dim, cos_p, sin_p);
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
                flush_incr_rope_mask(ctx.rope_mask_ion, plan->rope_layout, batch.half_R, local_c0);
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
                batch.fill_mask(tokens, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
            ctx.last_mask_kv_bucket = 0;
        }
    } else {
        const bool can_incr_mask =
            simple_causal_m1 &&
            ctx.opt_incr_rope &&
            ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
            ctx.last_mask_kv_epoch == kv_epoch &&
            ctx.last_mask_kv_bucket == kv_bucket &&
            local_c0 == ctx.last_mask_pos + 1u &&
            local_c0 < kv_bucket &&
            ctx.host_rope_buf.size() >= plan->rope_layout.total_bytes;
        if (!can_incr_mask) {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        }
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      g.M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (simple_causal_m1) {
            if (can_incr_mask) {
                mask_p[local_c0] = 0.0f;
                const size_t total_b = plan->rope_layout.total_bytes;
                if (total_b <= 65536u) {
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), total_b, 0);
                } else {
                    const size_t cs_lo = std::min<size_t>(plan->rope_layout.cos_off, plan->rope_layout.sin_off);
                    const size_t cs_hi = std::max<size_t>(plan->rope_layout.cos_off, plan->rope_layout.sin_off) +
                                         static_cast<size_t>(batch.half_R) * sizeof(float);
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data() + cs_lo, cs_hi - cs_lo, cs_lo);
                    const size_t m_off = static_cast<size_t>(plan->rope_layout.mask_off) +
                                         static_cast<size_t>(local_c0) * sizeof(float);
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data() + m_off, sizeof(float), m_off);
                }
            } else {
                for (uint32_t k = 0; k < kv_bucket; ++k) {
                    mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                }
                ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), plan->rope_layout.total_bytes, 0);
            }
            ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
            ctx.last_mask_kv_epoch = kv_epoch;
            ctx.last_mask_kv_bucket = kv_bucket;
            ctx.last_mask_pos = local_c0;
        } else {
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                batch.fill_mask(tokens, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), plan->rope_layout.total_bytes, 0);
            ctx.last_mask_kv_bucket = 0;
        }
    }

    const uint64_t addrs_hash =
        ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
        (ctx.logits_ion.device_addr() << 13) ^ (batch.kv_buf->base_addr << 3) ^
        (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^ (sc_rec_run_base << 19) ^
        (wbuf0->base_addr << 17) ^ aux_base;
    auto fill_gather_req = [&](MultiFullnetRequest& req, bool use_live_kv) {
        req.reset_keep_capacity();
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
        plan->payload_kv_r_idx = static_cast<int32_t>(req.inputs.size());
        if (per_stream_read) {
            for (uint32_t row = 0; row < g.M; ++row) {
                const uint64_t read = use_live_kv
                    ? (batch.kv_buf->base_addr + (ctx.host_kidxs_buf[row] / batch.max_seq) * batch.kv_stream_bytes)
                    : batch.kv_buf->base_addr;
                req.inputs.push_back({read, make_tagged_addr(kMoeMultiKvReadTags[row], 0), 0});
            }
        } else {
            const uint64_t read = use_live_kv
                ? (batch.kv_buf->base_addr + (ctx.host_kidxs_buf[0] / batch.max_seq) * batch.kv_stream_bytes)
                : batch.kv_buf->base_addr;
            req.inputs.push_back({read, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({read, make_tagged_addr(kTagKvVRead, 0), 0});
        }
        plan->payload_kv_w_idx = static_cast<int32_t>(req.inputs.size());
        if (cb_gather) {
            for (uint32_t row = 0; row < g.M; ++row) {
                const uint64_t stream = ctx.host_kidxs_buf[row] / batch.max_seq;
                const uint64_t cell = ctx.host_kidxs_buf[row] % batch.max_seq;
                const uint64_t write = use_live_kv
                    ? ((batch.kv_buf->base_addr + stream * batch.kv_stream_bytes + cell * batch.first_fa->head_dim * 2ULL) & ~255ULL)
                    : batch.kv_buf->base_addr;
                req.inputs.push_back({write, make_tagged_addr(kMoeMultiKvWriteTags[row], 0), 0});
            }
        } else {
            const uint64_t stream = ctx.host_kidxs_buf[0] / batch.max_seq;
            const uint64_t cell = ctx.host_kidxs_buf[0] % batch.max_seq;
            const uint64_t write = use_live_kv
                ? ((batch.kv_buf->base_addr + stream * batch.kv_stream_bytes + cell * batch.first_fa->head_dim * 2ULL) & ~255ULL)
                : batch.kv_buf->base_addr;
            req.inputs.push_back({write, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({write, make_tagged_addr(kTagKvVWrite, 0), 0});
        }
        if (batch.n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            state.bind_pending(req);
        } else if (batch.n_shortconv_layers > 0 && state.has_shortconv_state) {
            req.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        }
        if (has_head) {
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        plan->cmd.fill_request(req);
    };

    if (plan->payload_addrs_hash != addrs_hash || plan->prepared_launch.empty()) {
        fill_gather_req(ctx.launch_req, /*use_live_kv=*/false);
        rt->prepare_launch(ctx.launch_req, plan->prepared_launch);
        plan->payload_addrs_hash = addrs_hash;
    }

    bool patched_ok = true;
    for (uint32_t row = 0; row < g.M; ++row) {
        const uint64_t stream = ctx.host_kidxs_buf[row] / batch.max_seq;
        const uint64_t cell = ctx.host_kidxs_buf[row] % batch.max_seq;
        const uint64_t read = batch.kv_buf->base_addr + stream * batch.kv_stream_bytes;
        const uint64_t write = (read + cell * batch.first_fa->head_dim * 2ULL) & ~255ULL;
        if (!cb_gather) {
            patched_ok = patched_ok &&
                plan->prepared_launch.patch_input_addr(plan->payload_kv_r_idx, read) &&
                plan->prepared_launch.patch_input_addr(plan->payload_kv_r_idx + 1, read) &&
                plan->prepared_launch.patch_input_addr(plan->payload_kv_w_idx, write) &&
                plan->prepared_launch.patch_input_addr(plan->payload_kv_w_idx + 1, write);
        } else {
            if (per_stream_read) {
                patched_ok = patched_ok &&
                    plan->prepared_launch.patch_input_addr(
                        plan->payload_kv_r_idx + static_cast<int32_t>(row), read);
            }
            patched_ok = patched_ok &&
                plan->prepared_launch.patch_input_addr(
                    plan->payload_kv_w_idx + static_cast<int32_t>(row), write);
        }
    }

    const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
    const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
    const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
    if (patched_ok) {
        submit_prepared(plan->prepared_launch);
    } else {
        fill_gather_req(ctx.launch_req, /*use_live_kv=*/true);
        submit(ctx.launch_req);
    }
    const double t_after_npu = (do_prof || do_wf) ? now_ms() : 0.0;
    const double total_ms = (do_prof || do_wf) ? (t_after_npu - t0) : 0.0;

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
    const double guard_ms = (do_prof || do_wf) ? (now_ms() - t_after_npu) : 0.0;

    if (do_prof || do_wf) {
        std::fprintf(stderr,
                     "[cv84x6-moe-prof] decode M=%u ONCHIP-1LAUNCH p2tn=%u bf16_gdn=%d sym2b=%d: "
                     "1-launch total=%.3fms (%.2f tok/s) guard=%.3fms\n",
                     g.M, p2_tn, gdn_fp32 ? 0 : 1, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1,
                     total_ms, (total_ms > 0.0) ? (g.M * 1000.0 / total_ms) : 0.0, guard_ms);
    }

    profile_gather(plan, p2_tn, local_c0, total_ms);
    return finish_decode(plan->neuron_layout);
}

} // namespace cv84x6::backend
