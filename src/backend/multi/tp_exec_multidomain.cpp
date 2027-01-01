// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/multidomain.hpp"
#include "backend/multidomain_request.hpp"
#include "backend/workers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

// ============================================================================
// Multi-Domain Dense TP=N (e.g. SWA + Full NoPE, 4-Norm, Separate Attn Gate)
// Supports both C2C=1 single-launch fused all-layers and C2C=0 DeviceLink!
// ============================================================================

void apply_bf16_rmsnorm_inplace(uint16_t* row, const float* w, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = bf16_to_f32(row[i]);
        ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) {
        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv * w[i]);
    }
}

TpDenseRankPlan build_tp_multidomain_rank_plan(BackendContext& sc,
                                               BareRuntime& rt,
                                               const MultiDomainRequest& md,
                                               const MultiDomainPlanReq& mreq,
                                               bool ffn_only,
                                               bool use_c2c,
                                               size_t n_ranks,
                                               uint32_t rank,
                                               C2cTopologyKind c2c_topo,
                                               const std::vector<bool>& ffn_replicated) {
    const auto& sg = md.g;
    BufferContext* wbuf = md.wbuf0;
    TpDenseRankPlan plan;
    plan.M = mreq.cur_M;
    plan.kv_bucket = mreq.dom_kv_buckets.empty() ? 64u : mreq.dom_kv_buckets[0];
    plan.ffn_only = ffn_only;
    plan.c2c_fused = use_c2c;
    plan.includes_head = mreq.include_head && sg.has_output_norm && sg.has_lm_head;
    plan.vocab_rank = sg.vocab_size;

    const bool fused_glu = sc.opt_fused_swiglu &&
        std::all_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
            return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                   ggml_is_quantized(l.w_up->type);
        });

    plan.neuron_layout = plan_neuron_layout(
        mreq.cur_M, sg.hidden_size, md.max_ffn,
        md.max_n_heads ? md.max_n_heads : 8u,
        md.max_n_kv_heads ? md.max_n_kv_heads : 1u,
        md.max_head_dim ? md.max_head_dim : 128u,
        md.any_attn_gate,
        /*gdn=*/0u, 0u, 0u,
        /*allocate_gate_up=*/!fused_glu,
        md.any_sep_attn_gate);

    plan.domain_rope_layouts.resize(md.domains.size());
    uint64_t rope_cursor = 0;
    for (size_t d = 0; d < md.domains.size(); ++d) {
        RopeMaskLayout rl = plan_rope_mask_layout(mreq.cur_M, md.domains[d].rotary_dim, mreq.dom_kv_buckets[d]);
        rl.cos_off += rope_cursor;
        rl.sin_off += rope_cursor;
        rl.mask_off += rope_cursor;
        if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
        plan.domain_rope_layouts[d] = rl;
        rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
    }
    plan.total_rope_bytes = rope_cursor;
    plan.rope_layout = plan.domain_rope_layouts[0];

    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                      uint32_t& bits, uint16_t& sym_zp, uint32_t& gs) {
        if (t->type == GGML_TYPE_BF16) {
            ow = wbuf->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        BufferContext* tb = nullptr;
        RepackedTensorInfo mi;
        if (!resolve_weight_meta(t, tb, mi)) {
            throw std::runtime_error("cv84x6-tp-md: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        gs = mi.group_size;
    };

    auto make_layer_cfg = [&](size_t i) -> TransformerLayerConfig {
        const auto& l = sg.layers[i];
        const uint32_t d = md.layer_domain[i];
        const auto& dom = md.domains[d];

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf->offset_of(l.ffn_norm_w);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf->offset_of(l.out_scale);

        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, qs.group_size);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp, qs.group_size);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf->offset_of(l.attn_gate_b);
        }
        if (!l.kv_shared) {
            bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, qs.group_size);
            if (!l.k_eq_v) {
                bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, qs.group_size);
            }
        }
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, qs.group_size);
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, qs.group_size);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, qs.group_size);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, qs.group_size);

        if (l.q_norm_w) woff.q_norm_w = wbuf->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf->offset_of(l.wo_b);

        TransformerLayerConfig tcfg;
        tcfg.M = mreq.cur_M;
        tcfg.kv_bucket = mreq.dom_kv_buckets[d];
        tcfg.max_seq = dom.max_seq;
        tcfg.hidden_size = sg.hidden_size;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = l.n_heads;
        tcfg.n_kv_heads = l.n_kv_heads;
        tcfg.head_dim = l.head_dim;
        tcfg.rotary_dim = dom.rotary_dim;
        tcfg.has_rope = l.has_rope;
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
        tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
        tcfg.has_out_scale = (l.out_scale != nullptr);
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);

        tcfg.fa_n_streams = mreq.fa_n_streams;
        tcfg.fa_per_token_kv_write = mreq.per_token_write && !l.kv_shared;
        tcfg.fa_per_stream_kv_read = mreq.per_stream_read;
        tcfg.fa_kv_read_stream_stride = (mreq.use_stride_read && dom.n_kv_streams > 1u) ? dom.kv_stream_bytes : 0ULL;
        tcfg.fa_tag_kv_k_read = MultiDomainRequest::kDomReadTags[d];
        tcfg.fa_tag_kv_v_read = MultiDomainRequest::kDomReadTags[d];
        tcfg.fa_tag_kv_k_write = MultiDomainRequest::kDomSingleWriteTags[d];
        tcfg.fa_tag_kv_v_write = MultiDomainRequest::kDomSingleWriteTags[d];
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tcfg.fa_kv_read_tags[s] = (mreq.per_stream_read && s < 4u)
                                          ? MultiDomainRequest::kDomMsReadTags[d][s]
                                          : MultiDomainRequest::kDomReadTags[d];
            tcfg.fa_kv_write_tags[s] = mreq.per_stream_read
                                           ? ((s < 4u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                       : MultiDomainRequest::kDomSingleWriteTags[d])
                                           : MultiDomainRequest::kDomUnifiedWriteTags[d][s];
        }
        if (!l.kv_shared && d < mreq.dom_write_runs.size()) {
            tcfg.fa_kv_write_runs = mreq.dom_write_runs[d];
        }

        tcfg.use_multi_proj = sc.opt_multi_proj;
        tcfg.use_fused_swiglu = fused_glu;
        tcfg.use_fused_res_norm = sc.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = sc.opt_k_outer;
        tcfg.quant = qs;
        tcfg.neuron = plan.neuron_layout;
        tcfg.rope_mask = plan.domain_rope_layouts[d];
        tcfg.weights = woff;
        tcfg.kv_k_layer_offset = dom.kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = dom.kv_buf->offset_of(l.v_cache);
        return tcfg;
    };

    auto make_head_cfg = [&](bool apply_prev_ffn_post_norm) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(sg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp-md: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = mreq.cur_M;
        hc.hidden_size = sg.hidden_size;
        hc.vocab_size = sg.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits;
        hc.group_size = hmeta.group_size;
        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
        hc.rms_eps = sg.output_norm_eps;
        hc.has_output_bias = (sg.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = plan.neuron_layout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = plan.neuron_layout.norm;
        hc.skip_start_barrier = false;
        hc.fuse_input_res_norm = true;
        hc.offset_res_b = plan.neuron_layout.proj_tmp;
        if (apply_prev_ffn_post_norm && !sg.layers.empty() && sg.layers.back().ffn_post_norm_w != nullptr) {
            hc.has_prev_ffn_post_norm = true;
            hc.prev_ffn_post_norm_eps = (sg.layers.back().ffn_post_norm_eps > 0.0f)
                                            ? sg.layers.back().ffn_post_norm_eps
                                            : sg.layers.back().attn_norm_eps;
            hc.offset_prev_ffn_post_norm_w = wbuf->offset_of(sg.layers.back().ffn_post_norm_w);
        }
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf->offset_of(sg.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset;
        hc.offset_lm_head_q = hmeta.q_offset;
        if (sg.lm_head_b) hc.offset_output_b = wbuf->offset_of(sg.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_scale = sg.logit_scale;
        hc.logit_softcap = sg.logit_softcap;
        return hc;
    };

    const size_t n_layers = sg.layers.size();
    const bool do_embd_norm = mreq.include_embd_norm && sg.has_embd_norm;

    if (use_c2c) {
        const int env_chunk_layers = env_int("CV84X6_C2C_PREFILL_CHUNK_LAYERS", 0);
        C2cPrefillChunkPolicy chunk_policy =
            resolve_c2c_prefill_chunk_policy(mreq.cur_M, n_layers, env_chunk_layers);
        const uint32_t ar_elems = mreq.cur_M * sg.hidden_size;
        if (c2c_topo == C2cTopologyKind::QuadCascade && (rank == 0u || rank == 3u) &&
            chunk_policy.max_cdma_cmds > 0u) {
            const uint32_t ars_per_layer = ffn_only ? 1u : 2u;
            const uint32_t inner_per_layer =
                ars_per_layer * c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, 1u, ar_elems);
            const uint32_t edge_per_layer =
                ars_per_layer * c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, 0u, ar_elems);
            if (inner_per_layer > 0u && edge_per_layer > 0u) {
                const uint32_t flush_layers = div_up(chunk_policy.max_cdma_cmds, inner_per_layer);
                chunk_policy.max_cdma_cmds = flush_layers * edge_per_layer;
            }
        }

        MultiCoreCmdBuffer cmd(rt.topology());
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        uint32_t seg_layers = 0;
        auto adv_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        TpProgramSlabBuilder slab_builder(rt, sc.opt_mmap_ion, plan.cmd_slabs);
        auto flush_seg = [&]() {
            cmd.finalize();
            slab_builder.push_back(std::move(cmd), plan.c2c_fused_segs);
            cmd = MultiCoreCmdBuffer(rt.topology());
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };
        if (do_embd_norm) {
            RmsNormConfig en;
            en.M = mreq.cur_M;
            en.hidden = sg.hidden_size;
            en.eps = sg.embd_norm_eps;
            en.has_weight = false;
            en.tag_input = kTagActNeuron;
            en.tag_output = kTagActNeuron;
            en.offset_input = plan.neuron_layout.hidden;
            en.offset_output = plan.neuron_layout.hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = adv_msg();
            emit_rmsnorm_4core(cmd, en);
        }
        auto emit_post_ar_ffn_norm = [&](const TransformerLayerConfig& tc) {
            if (!tc.has_ffn_post_norm) return;
            RmsNormConfig rn;
            rn.M = tc.M;
            rn.hidden = tc.hidden_size;
            rn.eps = (tc.ffn_post_norm_eps > 0.0f) ? tc.ffn_post_norm_eps : tc.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = tc.neuron.proj_tmp;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = tc.weights.ffn_post_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = tc.neuron.proj_tmp;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = adv_msg();
            emit_rmsnorm_4core(cmd, rn);
        };
        for (size_t i = 0; i < n_layers; ++i) {
            TransformerLayerConfig tcfg = make_layer_cfg(i);
            const bool is_first_in_seg = (seg_layers == 0u);
            const bool ffn_rep = (i < ffn_replicated.size() && ffn_replicated[i]);
            tcfg.skip_start_barrier = (!is_first_in_seg) || (i == 0u && do_embd_norm);
            tcfg.fuse_input_res_norm = (i > 0u);
            if (ffn_only) {
                tcfg.skip_post_attn_res_norm = false;
                tcfg.ffn_starts_with_res_norm = false;
                tcfg.skip_end_residual = true;
                tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                if (!ffn_rep) {
                    emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                                  plan.neuron_layout.proj_tmp,
                                                  plan.neuron_layout.proj_tmp,
                                                  ar_elems, msg, c2c_seq);
                }
                emit_post_ar_ffn_norm(tcfg);
            } else {
                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
                emit_transformer_ffn_4core(cmd, fcfg, msg);
                if (!ffn_rep) {
                    emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                                  plan.neuron_layout.proj_tmp,
                                                  plan.neuron_layout.proj_tmp,
                                                  ar_elems, msg, c2c_seq);
                }
                emit_post_ar_ffn_norm(fcfg);
            }
            ++seg_layers;
            if (i + 1u < n_layers && should_flush_c2c_prefill_segment(cmd, seg_layers, chunk_policy)) {
                flush_seg();
            }
        }
        if (plan.includes_head) {
            OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/false);
            hc.skip_start_barrier = (seg_layers > 0u);
            emit_output_head_4core(cmd, hc, msg);
        }
        if (seg_layers > 0u || plan.includes_head || plan.c2c_fused_segs.empty()) {
            cmd.finalize();
            slab_builder.push_back(std::move(cmd), plan.c2c_fused_segs);
        }
        slab_builder.finish();
        return plan;
    }

    plan.attn_cmds.resize(n_layers);
    if (!ffn_only) plan.ffn_cmds.resize(n_layers);
    TpProgramSlabBuilder slab_builder(rt, sc.opt_mmap_ion, plan.cmd_slabs);

    for (size_t i = 0; i < n_layers; ++i) {
        TransformerLayerConfig tcfg = make_layer_cfg(i);
        const bool prev_has_fpn = (i > 0u && sg.layers[i - 1u].ffn_post_norm_w != nullptr);
        if (prev_has_fpn) {
            tcfg.has_prev_ffn_post_norm = true;
            tcfg.prev_ffn_post_norm_eps = (sg.layers[i - 1u].ffn_post_norm_eps > 0.0f)
                                              ? sg.layers[i - 1u].ffn_post_norm_eps
                                              : sg.layers[i - 1u].attn_norm_eps;
            tcfg.weights.prev_ffn_post_norm_w = wbuf->offset_of(sg.layers[i - 1u].ffn_post_norm_w);
        }

        auto maybe_emit_embd_norm = [&](MultiCoreCmdBuffer& c, uint16_t& m) {
            if (i != 0u || !do_embd_norm) return false;
            RmsNormConfig en;
            en.M = mreq.cur_M;
            en.hidden = sg.hidden_size;
            en.eps = sg.embd_norm_eps;
            en.has_weight = false;
            en.tag_input = kTagActNeuron;
            en.tag_output = kTagActNeuron;
            en.offset_input = plan.neuron_layout.hidden;
            en.offset_output = plan.neuron_layout.hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = m;
            m = static_cast<uint16_t>(0x18 + ((m - 0x18 + 1) & 0x3F));
            emit_rmsnorm_4core(c, en);
            return true;
        };

        if (ffn_only) {
            MultiCoreCmdBuffer cmd(rt.topology());
            uint16_t msg = 0x18;
            const bool did_en = maybe_emit_embd_norm(cmd, msg);
            tcfg.skip_start_barrier = did_en;
            tcfg.fuse_input_res_norm = (i > 0u);
            tcfg.skip_post_attn_res_norm = false;
            tcfg.ffn_starts_with_res_norm = false;
            tcfg.skip_end_residual = true;
            tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_transformer_ffn_4core(cmd, tcfg, msg);
            cmd.finalize();
            slab_builder.add(std::move(cmd), plan.attn_cmds, i);
        } else {
            MultiCoreCmdBuffer acmd(rt.topology());
            uint16_t msg = 0x18;
            const bool did_en = maybe_emit_embd_norm(acmd, msg);
            TransformerLayerConfig acfg = tcfg;
            acfg.skip_start_barrier = did_en;
            acfg.fuse_input_res_norm = (i > 0u);
            acfg.skip_post_attn_res_norm = true;
            emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
            acmd.finalize();
            slab_builder.add(std::move(acmd), plan.attn_cmds, i);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = false;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer fcmd(rt.topology());
            msg = 0x18;
            emit_transformer_ffn_4core(fcmd, fcfg, msg);
            fcmd.finalize();
            slab_builder.add(std::move(fcmd), plan.ffn_cmds, i);
        }
    }

    if (plan.includes_head) {
        OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/true);
        MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        slab_builder.add(std::move(hcmd), plan.head_cmd);
    }
    slab_builder.finish();
    return plan;
}

struct TpMdExecContext {
    BackendContext& ctx;
    MultiDeviceGroup& group;
    const MatchedLlmGraph& g;
    const std::vector<MatchedLlmGraph>& rank_g;
    bool ffn_only = false;
    size_t n_ranks = 0;
    size_t n_layers = 0;
    MultiTpCache& cache;
    bool prof = false;
    bool include_embd_norm = false;
    bool decode_streams_identity = false;
    std::chrono::steady_clock::time_point tp_prep0{};
    std::vector<std::unique_ptr<MultiDomainRequest>> rs;
};

void write_md_hidden_to_rank(TpMdExecContext& exec,
                             size_t r,
                             IonBuffer& neu_ion,
                             uint64_t hidden_off,
                             const std::vector<uint32_t>& tok_list) {
    auto& sc0 = *exec.ctx.multi_sub_ctxs[0];
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    const auto& g = exec.g;
    const auto& md0 = *exec.rs[0];
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    std::vector<int32_t> gids;
    if (md0.input.use_fused_get_rows) {
        gids.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) gids[i] = md0.input.tok_ids_ptr[tok_list[i]];
    }
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(neu_ion.map()) : nullptr;
    if (mapped) {
        auto* dst = reinterpret_cast<uint16_t*>(mapped + hidden_off);
        if (md0.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, md0.input.embd_gt, gids.data(),
                                      cur_M, g.hidden_size, g.tok_embd_scale, dst);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        neu_ion.flush(hidden_off, bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
        if (md0.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, md0.input.embd_gt, gids.data(),
                                      cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        neu_ion.upload(tmp.data(), bytes, hidden_off);
    }
}

void fill_md_rank_rope_mask(TpMdExecContext& exec,
                            size_t r,
                            const TpDenseRankPlan& pl,
                            const int32_t* pos_ptr,
                            const std::vector<uint32_t>& tok_list,
                            uint32_t cur_M,
                            const std::vector<uint32_t>& dom_buckets) {
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    const auto& g = exec.g;
    const auto& md = *exec.rs[r];
    auto fill_into = [&](uint8_t* base_buf) {
        for (size_t d = 0; d < md.domains.size(); ++d) {
            const auto& dom = md.domains[d];
            const auto& rl = pl.domain_rope_layouts[d];
            auto* cos_p = reinterpret_cast<float*>(base_buf + rl.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + rl.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_buf + rl.mask_off);
            if (dom.has_rope) {
                compute_ggml_rope_cos_sin_fast(dom.rope_table, pos_ptr, cur_M, cos_p, sin_p);
            }
            const int64_t* ki_ptr = dom.k_idxs.empty() ? nullptr : dom.k_idxs.data();
            const uint16_t* mf16 = dom.has_full_mask ? dom.full_mask_f16.data() : nullptr;
            const int32_t* kvr = dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr;
            const detail::AttentionMask mv(ki_ptr, mf16, kvr, dom.max_seq, dom.full_mask_cols,
                                           g.M, dom.full_kv_rows_slices);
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
    uint8_t* m_rope = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
    if (m_rope) {
        fill_into(m_rope);
        sc.rope_mask_ion.flush(0, pl.total_rope_bytes);
    } else {
        sc.host_rope_buf.resize(pl.total_rope_bytes);
        fill_into(sc.host_rope_buf.data());
        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.total_rope_bytes, 0);
    }
    sc.last_mask_kv_bucket = 0;
}

// ============================================================================
// Path 1: Multi-Domain Dense TP=N Decode (M = 1..8)
// ============================================================================

ggml_status execute_tp_multidomain_decode(TpMdExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& md0 = *rs[0];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    const auto dom_bkts = md0.compute_dom_buckets(all_toks, false, /*use_256_align=*/false);
    const bool use_stride_read = !md0.all_unified_kv && exec.decode_streams_identity;
    const bool per_stream_read = !md0.all_unified_kv && !use_stride_read;
    const bool per_token_write = (g.M > 1u);
    const bool use_c2c = group.c2c_allreduce_ready();

    uint64_t plan_key = g.structural_hash ^ 0x54504D44ULL;
    plan_key ^= (static_cast<uint64_t>(g.M) << 32);
    plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
    plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
    plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
    plan_key ^= (static_cast<uint64_t>(exec.include_embd_norm ? 1u : 0u) << 51);
    plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 52);
    plan_key ^= (static_cast<uint64_t>(use_c2c ? 1u : 0u) << 53);
    for (size_t d = 0; d < md0.domains.size(); ++d) {
        plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
    }

    std::vector<bool> ffn_replicated(n_layers, false);
    for (size_t i = 0; i < n_layers; ++i) {
        ffn_replicated[i] =
            (g.layers[i].w_down && md0.g.layers[i].w_down &&
             md0.g.layers[i].w_down->ne[0] == g.layers[i].w_down->ne[0]);
    }
    auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            MultiDomainPlanReq mreq;
            mreq.layer_begin = 0;
            mreq.layer_end = n_layers;
            mreq.cur_M = g.M;
            mreq.fa_n_streams = g.M;
            mreq.per_token_write = per_token_write;
            mreq.per_stream_read = per_stream_read;
            mreq.use_stride_read = use_stride_read;
            mreq.include_embd_norm = exec.include_embd_norm;
            mreq.include_ple_prologue = false;
            mreq.include_head = true;
            mreq.dom_kv_buckets = dom_bkts;
            built[r] = build_tp_multidomain_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r]->rt, *rs[r],
                                                      mreq, ffn_only, use_c2c, n_ranks,
                                                      static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind,
                                                      ffn_replicated);
        });
    });

    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& pl = (*plans)[r];
        sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        sc.ensure_ion(sc.rope_mask_ion, pl.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
        if (pl.includes_head) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t),
                          BackendContext::ScratchPolicy::AttentionOnly);
        }
        write_md_hidden_to_rank(exec, r, sc.neuron_ion, pl.neuron_layout.hidden, all_toks);
        fill_md_rank_rope_mask(exec, r, pl, sc.host_pos_buf.data(), all_toks, g.M, dom_bkts);
    });

    auto make_md_decode_req = [&](size_t r, bool with_logits) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& md = *rs[r];
        MultiFullnetRequest req;
        req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (size_t d = 0; d < md.domains.size(); ++d) {
            const auto& dom = md.domains[d];
            if (per_stream_read) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    const uint32_t strm = (dom.n_kv_streams > 1u)
                                              ? (dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s)
                                              : 0u;
                    const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                    req.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                    if (dom.has_owner) {
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                        const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        const uint8_t wtag = per_token_write ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                             : MultiDomainRequest::kDomSingleWriteTags[d];
                        req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                    }
                }
            } else {
                req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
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
                            req.inputs.push_back({wb, make_tagged_addr(MultiDomainRequest::kDomUnifiedWriteTags[d][s], 0), 0});
                        }
                    } else {
                        const uint32_t strm = (dom.n_kv_streams > 1u)
                                                  ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                                  : 0u;
                        const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
                        const uint64_t wb = dom.kv_buf->base_addr +
                                            static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                            static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                        req.inputs.push_back({wb, make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                    }
                }
            }
        }
        req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (with_logits) {
            req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        return req;
    };

    if (prof) cache.prof.dec_prep_us += us_since(exec.tp_prep0);

    if ((*plans)[0].c2c_fused) {
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            MultiFullnetRequest req = make_md_decode_req(r, (*plans)[r].includes_head);
            req.sccl = group.sccl_info(r);
            (*plans)[r].c2c_fused_segs[0].fill_request(req);
            rs[r]->rt->launch_async(req);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r]->rt->sync();
        }
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }
        if ((*plans)[0].includes_head) {
            publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/false);
            if (prof) cache.prof.dec_logits_us += us_since(t0);
        }
        if (prof) {
            cache.prof.dec_calls++;
            cache.prof.dec_tokens += g.M;
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // C2C=0 path: per-layer Attn + AR + FFN + AR + Head
    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
    const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
    const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

    for (size_t i = 0; i < n_layers; ++i) {
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            MultiFullnetRequest req = make_md_decode_req(r, false);
            (*plans)[r].attn_cmds[i].fill_request(req);
            rs[r]->rt->launch_async(req);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        group.sync_all();
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }

        const bool ffn_rep = ffn_replicated[i];
        if (!ffn_only || !ffn_rep) {
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
        }
        if (prof) {
            if (ffn_only) cache.prof.dec_ar_ffn_us += us_since(t0);
            else {
                cache.prof.dec_ar_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }
        }
        if (!ffn_only) {
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                (*plans)[r].ffn_cmds[i].fill_request(req);
                rs[r]->rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            group.sync_all();
            if (prof) {
                cache.prof.dec_npu_ffn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }
            if (!ffn_rep) {
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            }
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        }
    }

    auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if ((*plans)[0].includes_head) {
        for (size_t r = 0; r < n_ranks; ++r) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.outputs.push_back({ctx.multi_sub_ctxs[r]->logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            (*plans)[r].head_cmd.fill_request(req);
            rs[r]->rt->launch_async(req);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        group.sync_all();
        if (prof) {
            cache.prof.dec_npu_head_us += us_since(th0);
            th0 = std::chrono::steady_clock::now();
        }
        publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/false);
        if (prof) cache.prof.dec_logits_us += us_since(th0);
    }
    if (prof) {
        cache.prof.dec_calls++;
        cache.prof.dec_tokens += g.M;
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Path 2: Multi-Domain Dense TP=N Prefill (M > 8)
// ============================================================================

ggml_status execute_tp_multidomain_prefill(TpMdExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    auto& md0 = *rs[0];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    const bool unified = md0.all_unified_kv;
    bool prefill_use_stride_read = false;
    if (!unified) {
        if ((g.M % md0.graph_fa_streams) != 0) return GGML_STATUS_FAILED;
        const uint32_t tps_chk = g.M / md0.graph_fa_streams;
        bool streams_id = (md0.graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
        if (streams_id) {
            for (const auto& dom : md0.domains) {
                if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                for (uint32_t s = 0; s < md0.graph_fa_streams; ++s) {
                    if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                        streams_id = false;
                        break;
                    }
                }
                if (!streams_id) break;
            }
        }
        prefill_use_stride_read = streams_id;
        if (!prefill_use_stride_read && md0.graph_fa_streams > 4u) return GGML_STATUS_FAILED;
    }

    const bool use_c2c_pp = group.c2c_allreduce_ready();
    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    // If C2C=0 and final layer has ffn_post_norm, read its F32 weight once for CPU post-AR norm before final add.
    std::vector<float> last_fpn_w;
    float last_fpn_eps = 1e-6f;
    if (!use_c2c_pp && !rank_g[0].layers.empty() && rank_g[0].layers.back().ffn_post_norm_w != nullptr) {
        const auto& last_l = rank_g[0].layers.back();
        last_fpn_w.resize(g.hidden_size);
        md0.wbuf0->read_raw(md0.wbuf0->offset_of(last_l.ffn_post_norm_w), last_fpn_w.data(),
                            g.hidden_size * sizeof(float));
        last_fpn_eps = (last_l.ffn_post_norm_eps > 0.0f) ? last_l.ffn_post_norm_eps : last_l.attn_norm_eps;
    }

    const uint32_t chunk_cap = unified ? 256u : std::max<uint32_t>(1u, 256u / md0.graph_fa_streams);
    const uint32_t total_steps = unified ? g.M : (g.M / md0.graph_fa_streams);
    const uint32_t streams = unified ? 1u : md0.graph_fa_streams;

    // Shared domain buckets across all tokens when unified (maximizes plan cache hits!)
    std::vector<uint32_t> shared_dom_bkts;
    if (unified) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t i = 0; i < g.M; ++i) all_toks[i] = i;
        shared_dom_bkts = md0.compute_dom_buckets(all_toks, false, /*use_256_align=*/true);
    }

    if (prof) cache.prof.pp_prep_us += us_since(exec.tp_prep0);
    auto tp_comp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
        const uint32_t cur_tps = std::min(chunk_cap, total_steps - c0);
        const uint32_t cur_M = unified ? cur_tps : (streams * cur_tps);
        std::vector<uint32_t> tok_list;
        tok_list.reserve(cur_M);
        if (unified) {
            for (uint32_t i = 0; i < cur_M; ++i) tok_list.push_back(c0 + i);
        } else {
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) tok_list.push_back(s * total_steps + c0 + i);
            }
        }

        const auto dom_bkts = unified ? shared_dom_bkts
                                      : md0.compute_dom_buckets(tok_list, false, /*use_256_align=*/false);
        std::vector<std::vector<KvWriteRun>> dom_runs(md0.domains.size());
        bool all_single_contig = unified;
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            if (!md0.domains[d].has_owner) continue;
            if (unified) {
                auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
                const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * md0.domains[d].head_dim * 2ULL);
                if (!(runs.size() == 1u && (ws0 & 255ULL) == 0ULL)) {
                    all_single_contig = false;
                    dom_runs[d] = std::move(runs);
                }
            }
        }
        if (unified && !all_single_contig) {
            for (size_t d = 0; d < md0.domains.size(); ++d) {
                if (!md0.domains[d].has_owner || !dom_runs[d].empty()) continue;
                dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
            }
        }

        uint64_t plan_key = g.structural_hash ^ 0x54504D50ULL;
        plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(unified ? 0u : streams) << 44);
        plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 52);
        plan_key ^= (static_cast<uint64_t>(exec.include_embd_norm ? 1u : 0u) << 53);
        plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 54);
        plan_key ^= (static_cast<uint64_t>(use_c2c_pp ? 1u : 0u) << 55);
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            for (const auto& r : dom_runs[d]) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        std::vector<TpDenseRankPlan> temp_plans;
        std::vector<TpDenseRankPlan>* plans = nullptr;
        const bool use_cache = (all_single_contig && cur_tps == chunk_cap);
        std::vector<bool> ffn_replicated(n_layers, false);
        for (size_t i = 0; i < n_layers; ++i) {
            ffn_replicated[i] =
                (g.layers[i].w_down && md0.g.layers[i].w_down &&
                 md0.g.layers[i].w_down->ne[0] == g.layers[i].w_down->ne[0]);
        }
        auto build_chunk_plan = [&](size_t r) {
            MultiDomainPlanReq mreq;
            mreq.layer_begin = 0;
            mreq.layer_end = n_layers;
            mreq.cur_M = cur_M;
            mreq.fa_n_streams = unified ? 1u : streams;
            mreq.per_token_write = (!unified && streams > 1u);
            mreq.per_stream_read = (!unified && !prefill_use_stride_read);
            mreq.use_stride_read = (!unified && prefill_use_stride_read);
            mreq.include_embd_norm = exec.include_embd_norm;
            mreq.include_ple_prologue = false;
            mreq.include_head = false;
            mreq.dom_kv_buckets = dom_bkts;
            mreq.dom_write_runs = dom_runs;
            return build_tp_multidomain_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r]->rt, *rs[r],
                                                  mreq, ffn_only, use_c2c_pp, n_ranks,
                                                  static_cast<uint32_t>(r),
                                                  group.c2c_status().topology_kind,
                                                  ffn_replicated);
        };
        if (use_cache) {
            plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
                group.parallel_run([&](size_t r) {
                    built[r] = build_chunk_plan(r);
                });
            });
        } else {
            ctx.stats.plan_cache_misses++;
            temp_plans.resize(n_ranks);
            group.parallel_run([&](size_t r) {
                temp_plans[r] = build_chunk_plan(r);
            });
            plans = &temp_plans;
        }

        std::vector<int32_t> chunk_pos(md0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = tok_list[idx];
            if (!md0.mrope_used) chunk_pos[idx] = sc0.host_pos_buf[m];
            else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = sc0.host_pos_buf[ax * g.M + m];
            }
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, pl.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            write_md_hidden_to_rank(exec, r, sc.neuron_ion, pl.neuron_layout.hidden, tok_list);
            fill_md_rank_rope_mask(exec, r, pl, chunk_pos.data(), tok_list, cur_M, dom_bkts);
        });

        auto make_md_pp_req = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                if (!unified && prefill_use_stride_read) {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        for (uint32_t s = 0; s < streams; ++s) {
                            const uint32_t t0 = s * total_steps + c0;
                            const uint32_t strm = (dom.n_kv_streams > 1u)
                                                      ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                                      : 0u;
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = dom.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomUnifiedWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else if (!unified) {
                    for (uint32_t s = 0; s < streams; ++s) {
                        const uint32_t t0 = s * total_steps + c0;
                        const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s;
                        const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                        req.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                        if (dom.has_owner) {
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        const uint64_t w_shift = all_single_contig
                                                     ? (static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq) * dom.head_dim * 2ULL)
                                                     : 0ULL;
                        req.inputs.push_back({dom.kv_buf->base_addr + w_shift,
                                              make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                    }
                }
            }
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            return req;
        };

        if (use_c2c_pp) {
            const size_t n_segs = (*plans)[0].c2c_fused_segs.size();
            for (size_t r = 1; r < n_ranks; ++r) {
                if ((*plans)[r].c2c_fused_segs.size() != n_segs) {
                    return GGML_STATUS_FAILED;
                }
            }
            std::vector<MultiFullnetRequest> base_reqs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                base_reqs[r] = make_md_pp_req(r);
                base_reqs[r].sccl = group.sccl_info(r);
            }
            for (size_t seg = 0; seg < n_segs; ++seg) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = base_reqs[r];
                    (*plans)[r].c2c_fused_segs[seg].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                group.sync_all();
            }
        } else {
            std::vector<IonBuffer*> ar_bufs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
            const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
            const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;
            for (size_t i = 0; i < n_layers; ++i) {
                const bool ffn_rep = ffn_replicated[i];
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = make_md_pp_req(r);
                    (*plans)[r].attn_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                group.sync_all();
                if (!ffn_only || !ffn_rep) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                }
                if (!ffn_only) {
                    for (size_t r = 0; r < n_ranks; ++r) {
                        MultiFullnetRequest req;
                        req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        (*plans)[r].ffn_cmds[i].fill_request(req);
                        rs[r]->rt->launch_async(req);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                    group.sync_all();
                    if (!ffn_rep) {
                        allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                    }
                }
            }
        }

        // Collect final rows (hidden + [optional CPU ffn_post_norm on C2C=0] proj_tmp) from rank 0
        const auto& nl0 = (*plans)[0].neuron_layout;
        const size_t row_elems = g.hidden_size;
        const size_t row_bytes = row_elems * sizeof(uint16_t);
        const uint8_t* mapped = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(sc0.neuron_ion.map()) : nullptr;
        std::vector<uint16_t> p_tmp(row_elems);
        auto copy_add_row = [&](uint32_t local_idx, uint32_t dst_row) {
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(dst_row) * row_elems;
            const size_t hoff = static_cast<size_t>(nl0.hidden) + static_cast<size_t>(local_idx) * row_bytes;
            const size_t poff = static_cast<size_t>(nl0.proj_tmp) + static_cast<size_t>(local_idx) * row_bytes;
            if (mapped) {
                sc0.neuron_ion.invalidate(hoff, row_bytes);
                sc0.neuron_ion.invalidate(poff, row_bytes);
                std::memcpy(dst, mapped + hoff, row_bytes);
                std::memcpy(p_tmp.data(), mapped + poff, row_bytes);
            } else {
                sc0.neuron_ion.download(dst, row_bytes, hoff);
                sc0.neuron_ion.download(p_tmp.data(), row_bytes, poff);
            }
            if (!last_fpn_w.empty()) {
                apply_bf16_rmsnorm_inplace(p_tmp.data(), last_fpn_w.data(), row_elems, last_fpn_eps);
            }
            bf16_add_inplace(dst, p_tmp.data(), row_elems);
        };
        if (want_all) {
            for (uint32_t i = 0; i < cur_M; ++i) copy_add_row(i, tok_list[i]);
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs && oi < sc0.host_outids_buf.size(); ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == target) {
                        copy_add_row(i, oi);
                        break;
                    }
                }
            }
        }
    }

    if (prof) cache.prof.pp_compute_us += us_since(tp_comp0);
    auto tp_h0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r]->wbuf0;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
            gathered.resize(static_cast<size_t>(head_rows) * g.hidden_size);
            for (uint32_t oi = 0; oi < head_rows; ++oi) {
                const uint32_t tok = static_cast<uint32_t>(sc0.host_outids_buf[oi]);
                std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
            head_in = gathered.data();
        }
        run_tp_sharded_prefill_head(ctx, group, g, rank_g, rwbufs, head_in, head_rows, /*is_moe_head=*/false);
    }

    if (prof) {
        cache.prof.pp_head_us += us_since(tp_h0);
        cache.prof.pp_calls++;
        cache.prof.pp_tokens += g.M;
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

ggml_status execute_tp_multidomain(BackendContext& ctx,
                                   MultiDeviceGroup& group,
                                   const MatchedLlmGraph& g,
                                   const std::vector<MatchedLlmGraph>& rank_g,
                                   bool ffn_only) {
    if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) {
        return GGML_STATUS_FAILED;
    }
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;

    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    TpMdExecContext exec{ctx, group, g, rank_g, ffn_only, n_ranks, g.layers.size(),
                         cache, prof, false, false, tp_prep0, {}};
    exec.rs.resize(n_ranks);

    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        if (!rt) return GGML_STATUS_FAILED;
        BufferContext* wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
        if (!wbuf) return GGML_STATUS_FAILED;
        auto req = std::make_unique<MultiDomainRequest>(MultiDomainRequest{sc, rg, rt, wbuf});
        const bool saved_stage_in = sc.use_stage_in_ion;
        if (r > 0u) sc.use_stage_in_ion = true;
        const bool ok = req->discover() && req->prepare_masks() && req->stage_inputs();
        sc.use_stage_in_ion = saved_stage_in;
        if (!ok) return GGML_STATUS_FAILED;
        exec.rs[r] = std::move(req);
    }
    ctx.begin_logits_generation();

    auto& md0 = *exec.rs[0];
    bool all_write_shifts_aligned = true;
    for (const auto& dom : md0.domains) {
        if (!dom.has_owner) continue;
        for (uint32_t m = 0; m < g.M; ++m) {
            const uint32_t strm = static_cast<uint32_t>(dom.k_idxs[m] / dom.max_seq);
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[m] % dom.max_seq);
            const uint64_t ws = static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            if ((ws & 255ULL) != 0ULL) all_write_shifts_aligned = false;
        }
    }
    exec.decode_streams_identity = !md0.all_unified_kv && (md0.graph_fa_streams == g.M) &&
                                   (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams);
    if (exec.decode_streams_identity) {
        for (const auto& dom : md0.domains) {
            if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
            for (uint32_t s = 0; s < g.M; ++s) {
                if (static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) != s) {
                    exec.decode_streams_identity = false;
                    break;
                }
            }
            if (!exec.decode_streams_identity) break;
        }
    }

    const bool eligible_md_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (md0.all_unified_kv || (md0.graph_fa_streams == g.M && (exec.decode_streams_identity || g.M <= 4u))) &&
        all_write_shifts_aligned &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && md0.outids_identity;

    exec.include_embd_norm = g.has_embd_norm && md0.input.use_fused_get_rows;

    if (eligible_md_decode) {
        return execute_tp_multidomain_decode(exec);
    }
    return execute_tp_multidomain_prefill(exec);
}

#endif

} // namespace cv84x6::backend
