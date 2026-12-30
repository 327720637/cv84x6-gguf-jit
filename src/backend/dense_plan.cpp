#include "dense_plan.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace cv84x6::backend {

// Compile and upload an N-layer plan, including the optional output head.
CachedLlmPlan build_llm_plan(BackendContext& ctx, BareRuntime& rt, const MatchedLlmGraph& g,
                             const LlmPlanExecConfig& pcfg, const std::vector<uint64_t>& gdn_conv4_layer_offs,
                             const std::vector<uint64_t>& gdn_conv_w_offs_in_wbuf_or_rel,
                             bool& out_need_gdn_conv_w_ext_tag) {
    out_need_gdn_conv_w_ext_tag = false;
    const uint32_t M = pcfg.M;
    const uint32_t kv_bucket = pcfg.kv_bucket;
    const uint32_t max_seq = pcfg.max_seq;
    const bool fuse_head = pcfg.fuse_head;

    CachedLlmPlan plan;
    // Inspect dimensions across layers
    uint32_t max_ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    bool any_sep_attn_gate = false;
    bool any_fused_qkv = false;
    for (const auto& l : g.layers) {
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_gdn) {
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
            any_fused_qkv |= (l.wqkv != nullptr);
        }
    }

    // Fused SwiGLU dequantizes gate/up in local memory. Native BF16
    // projections need separate output tensors for the pointwise stage.
    const bool fused_swiglu = ctx.opt_fused_swiglu &&
            std::all_of(g.layers.begin(), g.layers.end(), [](const auto& l) {
                return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                       ggml_is_quantized(l.w_up->type);
            });
    const bool alloc_gate_up = !fused_swiglu;
    NeuronLayout nlayout = plan_neuron_layout(M, g.hidden_size, max_ffn,
                                              n_heads ? n_heads : 16u,
                                              n_kv_heads ? n_kv_heads : 4u,
                                              head_dim ? head_dim : 128u,
                                              any_attn_gate,
                                              gdn_nk, gdn_nv, gdn_hd,
                                              alloc_gate_up,
                                              any_sep_attn_gate,
                                              0u, 0u, false, any_fused_qkv);
    uint32_t rotary_dim = head_dim ? head_dim : 128u;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && l.rope.n_dims > 0) {
            rotary_dim = static_cast<uint32_t>(l.rope.n_dims);
            break;
        }
    }
    RopeMaskLayout rlayout = plan_rope_mask_layout(M, rotary_dim, kv_bucket, pcfg.fa_causal_suffix, pcfg.index_streams);

    // Compile each distinct shape once. A later pass binds tensor addresses
    // while copying the per-core streams straight into their final allocation.
    auto& cache = M == pcfg.gdn_n_seqs ? ctx.recurrent_decode : ctx.recurrent_prefill;
    const bool contiguous = pcfg.share_recurrent_runs && pcfg.gdn_n_seqs == 1 &&
                            !pcfg.fa_per_token_kv_write && !pcfg.fa_per_stream_kv_read && pcfg.fa_n_streams == 1;
    // Equal-length hybrid streams revisit the same projections and GDN
    // programs at several KV spans. Replay and indexed writes are separate
    // schedules and retain their existing launch and cache policy.
    const bool has_active_deepstack = g.has_deepstack && !g.deepstack_zero_padded;
    size_t n_deepstack_layers = 0;
    if (has_active_deepstack) {
        for (const auto& l : g.layers) {
            if (l.deepstack_add != nullptr) ++n_deepstack_layers;
        }
    }
    const uint64_t ds_layer_stride =
        has_active_deepstack ? align_up_sz(static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t), 4096u) : 0ULL;
    const uint64_t ds_base_off = has_active_deepstack ? align_up_sz(nlayout.total_bytes, 4096u) : 0ULL;
    if (has_active_deepstack) {
        nlayout.total_bytes = ds_base_off + n_deepstack_layers * ds_layer_stride;
    }

    const bool equal_streams = pcfg.share_recurrent_runs && pcfg.fa_per_stream_kv_read &&
                               !pcfg.index_streams && pcfg.gdn_n_seqs == pcfg.fa_n_streams;
    const bool long_chunk = M >= 256 && !fuse_head && pcfg.fa_kv_write_runs.empty() &&
                            !has_active_deepstack && (contiguous || equal_streams);
    const bool per_layer = long_chunk && !env_flag("CV84X6_NO_DENSE_LAYER_REBASE");
    const bool split_fa = per_layer && !env_flag("CV84X6_NO_FA_PARTS");
    const bool split_ffn = split_fa && !env_flag("CV84X6_NO_FFN_PARTS");
    // Both counts affect the projection panel size. Keep the two uint32_t
    // dimensions distinct even when the recurrent slot layout is unchanged.
    const uint64_t streams = (uint64_t(pcfg.fa_n_streams) << 32) | pcfg.gdn_n_seqs;
    RecurrentTemplates::Key owner{g.structural_hash, M, streams,
        pcfg.gdn_conv_slot_stride, pcfg.gdn_rec_slot_stride, nlayout.total_bytes,
        nlayout.attn_out, nlayout.gdn_qkv, pcfg.gdn_is_replay, pcfg.gdn_replay_keep, pcfg.gdn_replay_n_pend,
        pcfg.gdn_spk_slot_stride, pcfg.gdn_spv_slot_stride, pcfg.gdn_spgb_slot_stride};
    std::copy_n(pcfg.gdn_replay_n_rep, GqaAttentionConfig::kMaxTagStreams,
                owner.end() - GqaAttentionConfig::kMaxTagStreams);
    const bool use_cache = (gdn_nk || split_fa) && (!pcfg.gdn_is_replay || (long_chunk && !env_flag("CV84X6_NO_REPLAY_CACHE")));
    std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
    std::vector<std::shared_ptr<const DenseLayerTemplate>> recurrent;
    auto get_template = [&](const TransformerLayerConfig& cfg, LayerPart part,
                            bool invariant) -> const MultiCoreCmdBuffer* {
        if (invariant && use_cache && owner == cache.owner) {
            for (const auto& t : cache.layers) {
                if (t->matches(cfg, part)) {
                    if (std::find(recurrent.begin(), recurrent.end(), t) == recurrent.end())
                        recurrent.push_back(t);
                    return &t->code;
                }
            }
        }
        for (const auto& t : pending) {
            if (t->matches(cfg, part)) return &t->code;
        }
        auto t = std::make_shared<DenseLayerTemplate>();
        t->cfg = cfg;
        t->part = part;
        pending.push_back(t);
        if (invariant && use_cache) recurrent.push_back(t);
        return &t->code;
    };
    std::vector<detail::LayerBindings> bindings;
    std::vector<bool> invariant;
    std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
    const size_t max_parts = g.layers.size() * (split_ffn ? 4u : split_fa ? 3u : 1u) + n_deepstack_layers;
    bindings.reserve(max_parts);
    invariant.reserve(max_parts);
    cmd_ptrs.reserve(max_parts + (fuse_head ? 1u : 0u));
    std::vector<MultiCoreCmdBuffer> ds_cmds;
    ds_cmds.reserve(n_deepstack_layers);

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
        if (l.is_gdn && !rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
    }

    const bool gen_f16 = g.has_output_norm && g.has_lm_head && g.lm_head_w != nullptr &&
                         g.lm_head_w->type == GGML_TYPE_F16;
    if (gen_f16) plan.half_paired = false;

    size_t gdn_idx = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        detail::LayerBindings layer;
        LayerQuantSpec qs;
        qs.is_gdn = l.is_gdn;
        uint64_t half_single_slots = 0;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);

        BufferContext* tmp_b = nullptr;
        RepackedTensorInfo mi;
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits,
                          uint16_t& sym_zp, LayerPatchSlot slot) {
            if (t && t->buffer == g.layers.front().attn_norm_w->buffer &&
                (t->type == GGML_TYPE_BF16 ||
                 (t->type == GGML_TYPE_F16 && g.has_output_norm &&
                  (!g.has_lm_head || (gen_f16 && !l.is_gdn))))) {
                ow = wbuf0->offset_of(t);
                if (t->type == GGML_TYPE_F16) {
                    auto& parts = plan.half_projections;
                    const bool pair = !gen_f16;
                    const uint64_t dest = parts.empty() ? 0 : parts.back().end(pair);
                    parts.push_back({ow, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
                    ow = dest;
                    if (pair) qs.half_pair_slots |= uint64_t(1) << slot;
                    else half_single_slots |= uint64_t(1) << slot;
                }
                oq = 0;
                bits = 16u;
                sym_zp = 0;
                return;
            }
            if (!resolve_weight_meta(t, tmp_b, mi)) {
                throw std::runtime_error("cv84x6-ggml: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            qs.group_size = mi.group_size;
        };

        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, kSlotGateProj);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, kSlotUpProj);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, kSlotDownProj);

        TransformerLayerConfig tcfg;
        tcfg.M = M;
        tcfg.max_seq = max_seq;
        tcfg.hidden_size = g.hidden_size;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = n_heads ? n_heads : 16u;
        tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
        tcfg.head_dim = head_dim ? head_dim : 128u;
        tcfg.rotary_dim = rotary_dim;
        tcfg.rms_eps = l.attn_norm_eps;
        tcfg.is_gdn = l.is_gdn;
        tcfg.gdn_chunkwise_wy = true;
        tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(g);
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
        tcfg.use_multi_proj = ctx.opt_multi_proj;
        tcfg.use_fused_swiglu = fused_swiglu;
        tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
        tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
        tcfg.has_out_scale = (l.out_scale != nullptr);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);
        const bool any_post_ffn_op = std::any_of(g.layers.begin(), g.layers.end(), [&](const auto& xl) {
            return xl.ffn_post_norm_w != nullptr || xl.out_scale != nullptr || xl.has_gated_ple ||
                   (has_active_deepstack && xl.deepstack_add != nullptr);
        });
        const bool do_interlayer = ctx.opt_interlayer_fusion && ctx.opt_fused_res_norm && !any_post_ffn_op;
        const bool fuse_head_active = fuse_head && g.has_output_norm && g.has_lm_head;
        const bool is_last_layer = (i + 1u == g.layers.size());
        tcfg.skip_start_barrier = do_interlayer && (i > 0u);
        tcfg.fuse_input_res_norm = do_interlayer && (i > 0u);
        tcfg.skip_end_residual = do_interlayer && (!is_last_layer || fuse_head_active);
        tcfg.neuron = nlayout;

        if (l.is_gdn) {
            bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp, kSlotGdnQkvProj);
            bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp, kSlotGdnZProj);
            bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp, kSlotGdnAlphaProj);
            bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp, kSlotGdnBetaProj);
            bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp, kSlotGdnOutProj);
            woff.neg_a = wbuf0->offset_of(l.gdn_ssm_a);
            woff.dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
            woff.ssm_norm_w = wbuf0->offset_of(l.gdn_ssm_norm);

            uint64_t conv_w_dev = ensure_gdn_conv_w_transposed_addr(wbuf0, l.gdn_conv_w, rt);
            (void)conv_w_dev;
            woff.conv_w = 0;

            tcfg.quant = qs;
            uint64_t conv_st_off = pcfg.gdn_is_replay ? rec_buf->offset_of(l.gdn_conv_states_all)
                                                      : gdn_conv4_layer_offs[gdn_idx];
            uint64_t rec_st_off = rec_buf->offset_of(l.gdn_ssm_states_all);
            layer = detail::LayerBindings::recurrent(woff, conv_st_off, rec_st_off);
            if (pcfg.gdn_is_replay) {
                layer.set(PatchRole::Custom, kTagGdnSpk,
                                rec_buf->offset_of(l.gdn_spk), kSlotGdnSpk);
                layer.set(PatchRole::Custom, kTagGdnSpv,
                                rec_buf->offset_of(l.gdn_spv), kSlotGdnSpv);
                layer.set(PatchRole::Custom, kTagGdnSpgb,
                                rec_buf->offset_of(l.gdn_spgb), kSlotGdnSpgb);
            }
            layer.set(PatchRole::Weight, /*tag=*/16u,
                            gdn_conv_w_offs_in_wbuf_or_rel[gdn_idx], kSlotGdnConvW);
            out_need_gdn_conv_w_ext_tag = true;
            ++gdn_idx;
        } else {
            if (l.wqkv != nullptr) {
                bind_q(l.wqkv, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, kSlotQProj);
                if (l.wqkv_b) woff.q_b = wbuf0->offset_of(l.wqkv_b);
            } else {
                bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, kSlotQProj);
                bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, kSlotKProj);
                if (!l.k_eq_v) {
                    bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, kSlotVProj);
                }
                if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
                if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
                if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
            }
            if (l.attn_output_gate && l.attn_gate_w != nullptr) {
                bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                       qs.attn_gate_bits, qs.attn_gate_sym_zp, kSlotAttnGateProj);
                if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
            }
            bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, kSlotOProj);
            if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
            if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);
            if (l.attn_sinks) woff.attn_sinks = wbuf0->offset_of(l.attn_sinks);

            tcfg.has_qk_norm = (l.q_norm_w != nullptr);
            tcfg.has_attn_sinks = (l.attn_sinks != nullptr);
            tcfg.has_full_qk_norm = l.has_full_qk_norm;
            tcfg.qk_norm_post_rope = l.qk_norm_post_rope;
            tcfg.has_v_norm = l.has_v_norm;
            tcfg.v_norm_eps = l.v_norm_eps;
            tcfg.fused_qkv = (l.wqkv != nullptr);
            tcfg.k_eq_v = l.k_eq_v;
            tcfg.attn_output_gate = l.attn_output_gate;
            tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
            tcfg.attn_output_gate_per_head = (l.attn_output_gate && l.attn_output_gate_per_head);
            tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
            tcfg.has_rope = l.has_rope;
            tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            tcfg.attn_scale = l.attn_scale;
            tcfg.has_q_bias = (l.wqkv != nullptr) ? (l.wqkv_b != nullptr) : (l.wq_b != nullptr);
            tcfg.has_k_bias = (l.wqkv == nullptr) && (l.wk_b != nullptr);
            tcfg.has_v_bias = (l.wqkv == nullptr) && (l.wv_b != nullptr);
            tcfg.has_o_bias = (l.wo_b != nullptr);
            tcfg.quant = qs;

            uint64_t kv_k_off = kv_buf->offset_of(l.k_cache);
            uint64_t kv_v_off = kv_buf->offset_of(l.v_cache);
            layer = detail::LayerBindings::attention(woff, kv_k_off, kv_v_off);
        }

        if (qs.half_pair_slots)
            layer.use_weight_tag(qs.half_pair_slots, kTagLogitsOut);
        if (half_single_slots)
            layer.use_weight_tag(half_single_slots, /*tag=*/16u);
        auto append = [&](LayerPart part) {
            const bool fixed = l.is_gdn || (part != LayerPart::Whole && part != LayerPart::Attention);
            // Only full attention reads the mask or uses the KV span. Keep
            // these fields out of the identity of bucket-independent code.
            tcfg.kv_bucket = fixed ? 0u : kv_bucket;
            tcfg.rope_mask = fixed ? RopeMaskLayout{} : rlayout;
            cmd_ptrs.push_back(get_template(tcfg, part, fixed));
            bindings.push_back(layer);
            invariant.push_back(fixed);
        };
        // All rows still advance the attention cache or recurrent state.
        // No following layer consumes the projections of a discarded tail.
        if (is_last_layer && pcfg.state_only_last && !fuse_head && !has_active_deepstack &&
            !tcfg.is_shortconv) {
            if (l.is_gdn) {
                append(LayerPart::Recurrent);
            } else {
                append(LayerPart::Qkv);
                append(LayerPart::Attention);
            }
            continue;
        }
        if (split_fa && !l.is_gdn) {
            append(LayerPart::Qkv);
            append(LayerPart::Attention);
            append(split_ffn ? LayerPart::OutputNorm : LayerPart::Output);
        } else {
            append(split_ffn ? LayerPart::Recurrent : LayerPart::Whole);
        }
        if (split_ffn) append(LayerPart::Ffn);
        if (has_active_deepstack && l.deepstack_add != nullptr) {
            const size_t ds_idx = ds_cmds.size();
            MultiCoreCmdBuffer ds_cmd(rt.topology());
            ResidualAddConfig ra;
            ra.M = M;
            ra.hidden = g.hidden_size;
            ra.tag_a = kTagActNeuron;
            ra.tag_b = kTagActNeuron;
            ra.tag_output = kTagActNeuron;
            ra.offset_a = nlayout.hidden;
            ra.offset_b = ds_base_off + ds_idx * ds_layer_stride;
            ra.offset_output = nlayout.hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = 0x18;
            emit_residual_add_4core(ds_cmd, ra);
            ds_cmd.finalize();
            ds_cmds.push_back(std::move(ds_cmd));
            cmd_ptrs.push_back(&ds_cmds.back());
            bindings.emplace_back();
            invariant.push_back(false);
        }
    }

    // GDN, projections and attention generate very different numbers of
    // descriptors. Hand out independent templates as workers finish.
    const auto workers = std::min<size_t>(pending.size(), detail::WorkerPool::host_workers());
    std::atomic<size_t> next_template{0};
    if (workers) g_thread_pool().run_ncore(workers, [&](uint32_t) {
        for (;;) {
            const auto i = next_template.fetch_add(1, std::memory_order_relaxed);
            if (i >= pending.size()) break;
            auto& t = *pending[i];
            t.code = detail::jit_layer_part_4core(t.cfg, t.part, rt.num_cores(), rt.core_start());
            if (per_layer || t.cfg.is_gdn) t.used = detail::LayerBindings::usage(t.code);
        }
    });

    MultiCoreCmdBuffer head_cmd(rt.topology());
    if (fuse_head && g.has_output_norm && g.has_lm_head) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-ggml: missing lm_head repacked meta");
        }
        OutputHeadConfig hc;
        hc.M = M;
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
        const bool any_post_ffn_op_h = std::any_of(g.layers.begin(), g.layers.end(), [&](const auto& xl) {
            return xl.ffn_post_norm_w != nullptr || xl.out_scale != nullptr || xl.has_gated_ple ||
                   (has_active_deepstack && xl.deepstack_add != nullptr);
        });
        if (ctx.opt_interlayer_fusion && ctx.opt_fused_res_norm && !any_post_ffn_op_h &&
            (g.logit_softcap > 0.0f || std::fabs(g.logit_scale - 1.0f) <= 1e-6f)) {
            hc.skip_start_barrier = true;
            hc.fuse_input_res_norm = true;
            hc.offset_res_b = nlayout.proj_tmp;
        }
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
        if (g.lm_head_w->type == GGML_TYPE_F16) {
            hc.tag_lm_head_w = 19u;
            hc.offset_lm_head_w = 0;
            hc.offset_lm_head_q = 0;
        } else {
            hc.offset_lm_head_w = hmeta.w_offset;
            hc.offset_lm_head_q = hmeta.q_offset;
        }
        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_scale = g.logit_scale;
        hc.logit_softcap = g.logit_softcap;
        head_cmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        cmd_ptrs.push_back(&head_cmd);
    }

    auto upload = [&](const auto& groups, size_t offset) {
        return detail::StaticProgram::upload_groups(
            rt, groups, ctx.opt_mmap_ion, g_thread_pool(),
            [&](size_t i, const CoreCmdStream& core, uint8_t* gdma) {
                if (offset + i < bindings.size()) bindings[offset + i].apply(core, gdma);
            });
    };
    std::vector<RecurrentRun> next;
    if (per_layer) {
        // Amortize submissions for long contiguous hybrid prompts. Grouped
        // images duplicate some commands, so budget the unshared size across
        // the entire LRU. Keep compact per-layer images under memory pressure.
        size_t free_bytes = 0, total_bytes = 0;
        const bool combine = contiguous && M >= 512 && gdn_nk && split_ffn &&
            !pcfg.gdn_is_replay && !env_flag("CV84X6_NO_GDN_RUN_CACHE") &&
            rt.query_ion_memory(free_bytes, total_bytes) &&
            detail::StaticProgramLayout(cmd_ptrs).bytes <= free_bytes / BackendContext::kMaxPrefillPlans;
        // Reserve half of the firmware payload for headers and tensor tags.
        constexpr size_t max_span = kMaxMultiFullnetPayloadBytes / (2 * kCoreNum * sizeof(CmdGroupDesc));
        // Reuse a single immutable image only when every live displacement
        // agrees, including norms, scale planes, KV and pending replay state.
        std::vector<RecurrentRun> attention;
        size_t unique = 0, bytes = 0;
        for (size_t i = 0, end; i < cmd_ptrs.size(); i = end) {
            end = i + 1;
            if (combine && invariant[i]) {
                while (end < cmd_ptrs.size() && invariant[end] && end - i < max_span) ++end;
                plan.layer_bases.emplace_back(); // Exact offsets within one multi-group image.
            } else {
                auto bind_relative = [&](const auto& layers) {
                    for (const auto& t : layers) {
                        if (&t->code != cmd_ptrs[i]) continue;
                        plan.layer_bases.push_back(bindings[i].rebase(t->used, equal_streams));
                        return true;
                    }
                    return false;
                };
                if (!bind_relative(pending) && !bind_relative(recurrent))
                    throw std::logic_error("unbound prefill template");
            }
            const auto match = [&](const auto& r) {
                return r.code.size() == end - i &&
                       std::equal(r.code.begin(), r.code.end(), cmd_ptrs.begin() + i) &&
                       std::equal(r.bindings.begin(), r.bindings.end(), bindings.begin() + i);
            };
            auto& current = invariant[i] ? next : attention;
            const auto hit = std::find_if(current.begin(), current.end(), match);
            if (hit != current.end()) {
                plan.runs.push_back(hit->image);
                continue;
            }
            RecurrentRun run;
            run.code.assign(cmd_ptrs.begin() + i, cmd_ptrs.begin() + end);
            run.bindings.assign(bindings.begin() + i, bindings.begin() + end);
            if (invariant[i] && owner == cache.owner) {
                const auto prev = std::find_if(cache.runs.begin(), cache.runs.end(), match);
                if (prev != cache.runs.end()) run.image = prev->image;
            }
            if (!run.image) {
                run.image = std::make_shared<detail::StaticProgram>(upload(run.code, i));
                ++unique;
                bytes += run.image->storage.size();
            }
            plan.runs.push_back(run.image);
            current.push_back(std::move(run));
        }
        if (ctx.profile) {
            std::fprintf(stderr, "[cv84x6-dense-plan] M=%u kv=%u new=%zu reused=%zu bytes=%zu\n",
                         M, kv_bucket, unique, plan.runs.size() - unique, bytes);
        }
    } else if (use_cache && pcfg.share_recurrent_runs && !equal_streams && !fuse_head && M >= 256 &&
        pcfg.gdn_n_seqs == 1 && !env_flag("CV84X6_NO_GDN_RUN_CACHE")) {
        // Previous templates live until comparison and upload have succeeded.
        for (size_t first = 0, end; first < g.layers.size(); first = end) {
            const bool is_gdn = g.layers[first].is_gdn;
            end = first + 1;
            while (end < g.layers.size() && g.layers[end].is_gdn == is_gdn) ++end;
            std::vector<const MultiCoreCmdBuffer*> groups(cmd_ptrs.begin() + first, cmd_ptrs.begin() + end);
            if (!is_gdn) {
                plan.runs.push_back(std::make_shared<detail::StaticProgram>(upload(groups, first)));
                continue;
            }
            RecurrentRun run;
            run.code = std::move(groups);
            run.bindings.assign(bindings.begin() + first, bindings.begin() + end);
            if (owner == cache.owner && next.size() < cache.runs.size()) {
                const auto& prev = cache.runs[next.size()];
                if (prev.code == run.code && prev.bindings == run.bindings) run.image = prev.image;
            }
            if (!run.image) run.image = std::make_shared<detail::StaticProgram>(upload(run.code, first));
            plan.runs.push_back(run.image);
            next.push_back(std::move(run));
        }
    } else {
        plan.cmd = upload(cmd_ptrs, 0);
    }
    if (use_cache) {
        cache.runs = std::move(next);
        cache.layers = std::move(recurrent);
        cache.owner = owner;
    }
    plan.neuron_layout = nlayout;
    plan.rope_layout = rlayout;
    plan.chunk_M = M;
    plan.kv_bucket = kv_bucket;
    plan.includes_head = fuse_head && g.has_output_norm && g.has_lm_head;
    plan.n_groups = static_cast<uint32_t>(cmd_ptrs.size());
    return plan;
}

} // namespace cv84x6::backend
