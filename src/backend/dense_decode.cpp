#include "dense_request.hpp"
#include "recurrent_move.hpp"
#include "vision_request.hpp"

#include <cstring>

namespace cv84x6::backend {

ggml_status DenseRequest::decode(bool is_single_seq_verify) {
    auto tp_vtot = (prof && is_single_seq_verify) ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
    auto tp_plan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    auto compact = compact_decode_rows(ctx, g.M, batch.n_kv_streams, batch.max_seq, batch.mask_cols,
                                       batch.has_kv_rows, batch.kv_rows_slices, batch.shifted);
    if (batch.shifted) batch.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : batch.last_active_kv(all_toks) + 1u;
    const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);

    const bool use_multi_tags = (g.M > 1u);
    const bool per_stream_read = (batch.n_kv_streams > 1u);
    const bool per_token_write = use_multi_tags;

    uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
    uint64_t kv_sub256_sig = 0;
    const uint32_t n_w_slots = per_token_write ? g.M : 1u;
    for (uint32_t s = 0; s < n_w_slots && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        const uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
        const uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % batch.max_seq);
        const uint64_t w_shift = static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                                 static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
        kv_w_sub256[s] = static_cast<uint32_t>(w_shift & 255ULL);
        kv_sub256_sig |= (static_cast<uint64_t>(kv_w_sub256[s] >> 4) << (s * 4u));
    }

    uint64_t plan_key = g.structural_hash;
    plan_key ^= static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL;
    plan_key ^= (static_cast<uint64_t>(g.M) << 32);
    plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
    plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
    if (kv_sub256_sig != 0) {
        plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
    }
    plan_key ^= detail::recurrent_plan_key(state.gdn_n_seqs, compact.rows, state.gdn_replay_n_pend,
                                          state.gdn_replay_keep, state.gdn_replay_n_rep);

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
        LlmPlanExecConfig pcfg;
        pcfg.M = g.M;
        pcfg.kv_bucket = kv_bucket;
        pcfg.max_seq = batch.max_seq;
        pcfg.fuse_head = g.has_output_norm && g.has_lm_head;
        pcfg.index_streams = compact.rows;
        pcfg.fa_n_streams = g.M;
        pcfg.fa_per_token_kv_write = per_token_write;
        pcfg.fa_per_stream_kv_read = per_stream_read;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
        }
        pcfg.gdn_n_seqs = (batch.n_gdn_layers > 0) ? state.gdn_n_seqs : 1u;
        pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
        pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
        pcfg.gdn_is_replay = state.gdn_is_replay;
        pcfg.gdn_replay_keep = state.gdn_replay_keep;
        pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
        }
        pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
        pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
        pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;

        bool need_ext = false;
        CachedLlmPlan built = build_llm_plan(
            ctx, *rt, g, pcfg, state.gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
        auto ins = ctx.decode_plans.emplace(plan_key, std::move(built));
        ctx.decode_lru.push_back(plan_key);
        plan = &ins.first->second;
    }
    if (prof && is_dec_fast) ctx.prof.dec_plan_us += us_since(tp_plan);

    auto tp_up = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool has_head = g.has_output_norm && g.has_lm_head;
    ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    if (has_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));
    }

    // Write BF16 hidden states [B, hidden_size] directly into mapped neuron_ion (zero S2D ioctl!)
    const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.stage_in_ion, plan->neuron_layout.hidden, 0, tok_bytes);
        rt->sync_all();
    } else {
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (batch.input.use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (batch.input.use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }
    }
    write_deepstack_rows(plan, nullptr, 0u, g.M);
    if (prof && is_dec_fast) {
        ctx.prof.dec_embd_us += us_since(tp_up);
        tp_up = std::chrono::steady_clock::now();
    }

    // Fill RoPE cos/sin [B, half_R] + attention mask [B, kv_bucket] directly in mapped rope_mask_ion!
    const uint64_t kv_epoch = batch.kv_buf->clear_epoch.load(std::memory_order_relaxed);
    const uint32_t k0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % batch.max_seq);
    const bool simple_causal_m1 = g.M == 1u && !compact.rows && batch.n_kv_streams == 1u &&
        batch.mask().simple_decode(k0, ctx.host_pos_buf[0]);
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
                k0 == ctx.last_mask_pos + 1u &&
                k0 < kv_bucket;
            if (can_incr_mask) {
                mask_p[k0] = 0.0f;
                flush_incr_rope_mask(ctx.rope_mask_ion, plan->rope_layout, batch.half_R, k0);
            } else {
                for (uint32_t k = 0; k < kv_bucket; ++k) {
                    mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
            }
            ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
            ctx.last_mask_kv_epoch = kv_epoch;
            ctx.last_mask_kv_bucket = kv_bucket;
            ctx.last_mask_pos = k0;
        } else {
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    mapped_rope + plan->rope_layout.kv_rows_off));
            } else {
                batch.fill_mask(all_toks, kv_bucket, mask_p);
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
            k0 == ctx.last_mask_pos + 1u &&
            k0 < kv_bucket &&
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
                mask_p[k0] = 0.0f;
                const size_t total_b = plan->rope_layout.total_bytes;
                if (total_b <= 65536u) {
                    // Single PCIe DMA transfer beats two small ioctls for <= 64 KiB
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), total_b, 0);
                } else {
                    const size_t cs_lo = std::min<size_t>(plan->rope_layout.cos_off, plan->rope_layout.sin_off);
                    const size_t cs_hi = std::max<size_t>(plan->rope_layout.cos_off, plan->rope_layout.sin_off) +
                                         static_cast<size_t>(batch.half_R) * sizeof(float);
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data() + cs_lo, cs_hi - cs_lo, cs_lo);
                    const size_t m_off = static_cast<size_t>(plan->rope_layout.mask_off) +
                                         static_cast<size_t>(k0) * sizeof(float);
                    ctx.rope_mask_ion.upload(ctx.host_rope_buf.data() + m_off, sizeof(float), m_off);
                }
            } else {
                for (uint32_t k = 0; k < kv_bucket; ++k) {
                    mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                }
                ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), plan->rope_layout.total_bytes, 0);
            }
            ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
            ctx.last_mask_kv_epoch = kv_epoch;
            ctx.last_mask_kv_bucket = kv_bucket;
            ctx.last_mask_pos = k0;
        } else {
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                batch.fill_mask(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), plan->rope_layout.total_bytes, 0);
            ctx.last_mask_kv_bucket = 0;
        }
    }
    if (prof && is_dec_fast) ctx.prof.dec_rope_us += us_since(tp_up);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    if (per_stream_read) {
        for (uint32_t s = 0; s < g.M; ++s) {
            uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
            req.inputs.push_back({batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes,
                                  make_tagged_addr(kMultiKvReadTags[s], 0), 0});
        }
    } else {
        req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
    }
    if (per_token_write) {
        for (uint32_t s = 0; s < g.M; ++s) {
            uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
            uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % batch.max_seq);
            uint64_t w_shift = (static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                                static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL) & ~255ULL;
            req.inputs.push_back({batch.kv_buf->base_addr + w_shift,
                                  make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
        }
    } else {
        uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / batch.max_seq);
        uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % batch.max_seq);
        uint64_t w_shift = (static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                            static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL) & ~255ULL;
        req.inputs.push_back({batch.kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
    }
    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    bind_recurrent(req);
    VisionHalfPackHandle layer_half_pack;
    VisionHalfPackHandle head_half_pack;
    if (!plan->half_projections.empty()) {
        layer_half_pack = pack_vision_half_cached(*wbuf0, *rt, plan->half_projections, ctx.opt_mmap_ion);
        if (!layer_half_pack.dev_addr) return GGML_STATUS_FAILED;
        req.inputs.push_back({layer_half_pack.dev_addr, make_tagged_addr(/*tag=*/16u, 0), 0});
    }
    if (has_head && g.lm_head_w != nullptr && g.lm_head_w->type == GGML_TYPE_F16) {
        const std::vector<HalfProjection> head_part = {{
            wbuf0->offset_of(g.lm_head_w), 0ULL,
            static_cast<uint32_t>(g.lm_head_w->ne[1]),
            static_cast<uint32_t>(g.lm_head_w->ne[0]),
        }};
        head_half_pack = pack_vision_half_cached(*wbuf0, *rt, head_part, ctx.opt_mmap_ion);
        if (!head_half_pack.dev_addr) return GGML_STATUS_FAILED;
        req.inputs.push_back({head_half_pack.dev_addr, make_tagged_addr(/*tag=*/19u, 0), 0});
    }
    if (has_head) {
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    plan->cmd.fill_request(req);

    auto tp_npu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    if (prof) {
        const double npu_dt = us_since(tp_npu);
        if (is_single_seq_verify) {
            ctx.prof.verify_npu_us += npu_dt;
            if (state.gdn_is_replay && state.gdn_replay_n_rep[0] < 6u) {
                ctx.prof.verify_nrep_calls[state.gdn_replay_n_rep[0]]++;
                ctx.prof.verify_nrep_npu_us[state.gdn_replay_n_rep[0]] += npu_dt;
            }
        } else if (is_dec_fast) {
            ctx.prof.dec_npu_us += npu_dt;
        }
    }

    auto tp_post = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (has_head) {
        nextn.publish(plan->neuron_layout);
        nextn.ready(NextTokenRows::HeadPolicy::Dense);
    } else if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
    } else if (g.final_hidden_tensor != nullptr) {
        nextn.write_stage_hidden_from_ion(plan->neuron_layout, g.M);
    }
    if (prof) {
        if (is_single_seq_verify) {
            ctx.prof.verify_total_us += us_since(tp_vtot);
            ctx.prof.verify_calls++;
            ctx.prof.verify_tokens += g.M;
        } else if (is_dec_fast) {
            ctx.prof.dec_post_us += us_since(tp_post);
            ctx.prof.dec_calls++;
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
