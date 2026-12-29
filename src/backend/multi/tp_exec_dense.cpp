// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "backend/conversion.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

struct TpDenseRankState {
    BareRuntime* rt = nullptr;
    BufferContext* wbuf = nullptr;
    LlmBatch batch{};
    RecurrentBatch state{};
    uint64_t gdn_conv_w_base = 0;
    std::vector<uint64_t> gdn_conv_w_offs;
    bool ok = false;
};

struct TpDenseExecContext {
    BackendContext& ctx;
    MultiDeviceGroup& group;
    const MatchedLlmGraph& g;
    const std::vector<MatchedLlmGraph>& rank_g;
    bool ffn_only = false;
    size_t n_ranks = 0;
    size_t n_layers = 0;
    MultiTpCache& cache;
    bool prof = false;
    std::chrono::steady_clock::time_point tp_prep0{};
    std::vector<TpDenseRankState> rs;
};

// ============================================================================
// Dense TP=N Plan Builder (Decode & Prefill)
// ============================================================================

TpDenseRankPlan build_tp_dense_rank_plan(BackendContext& sc,
                                         BareRuntime& rt,
                                         const MatchedLlmGraph& sg,
                                         BufferContext* wbuf,
                                         BufferContext* kv_buf,
                                         BufferContext* rec_buf,
                                         const LlmPlanExecConfig& pcfg,
                                         const std::vector<uint64_t>& gdn_conv4_offs,
                                         const std::vector<uint64_t>& gdn_conv_w_offs,
                                         bool ffn_only,
                                         bool include_head,
                                         bool use_c2c,
                                         size_t n_ranks,
                                         uint32_t rank,
                                         C2cTopologyKind c2c_topo) {
    TpDenseRankPlan plan;
    plan.M = pcfg.M;
    plan.kv_bucket = pcfg.kv_bucket;
    plan.ffn_only = ffn_only;
    plan.includes_head = include_head && sg.has_output_norm && sg.has_lm_head;
    plan.vocab_rank = sg.vocab_size;
    plan.c2c_fused = use_c2c;

    uint32_t max_ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false, any_sep_attn_gate = false;
    for (const auto& l : sg.layers) {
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
        }
    }
    const bool fused_swiglu = sc.opt_fused_swiglu &&
                              std::all_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
                                  return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                                         ggml_is_quantized(l.w_up->type);
                              });
    plan.neuron_layout = plan_neuron_layout(pcfg.M, sg.hidden_size, max_ffn,
                                            n_heads ? n_heads : 16u,
                                            n_kv_heads ? n_kv_heads : 4u,
                                            head_dim ? head_dim : 128u,
                                            any_attn_gate,
                                            gdn_nk, gdn_nv, gdn_hd,
                                            /*alloc_gate_up=*/!fused_swiglu,
                                            any_sep_attn_gate);
    uint32_t rotary_dim = head_dim ? head_dim : 128u;
    for (const auto& l : sg.layers) {
        if (!l.is_gdn && l.rope.n_dims > 0) {
            rotary_dim = static_cast<uint32_t>(l.rope.n_dims);
            break;
        }
    }
    plan.rope_layout = plan_rope_mask_layout(pcfg.M, rotary_dim, pcfg.kv_bucket, pcfg.fa_causal_suffix,
                                             pcfg.index_streams);

    const size_t n_layers = sg.layers.size();
    std::vector<uint64_t> layer_gdn_conv4(n_layers, 0);
    std::vector<uint64_t> layer_gdn_convw(n_layers, 0);
    for (size_t i = 0, gi = 0; i < n_layers; ++i) {
        if (sg.layers[i].is_gdn) {
            layer_gdn_conv4[i] = gdn_conv4_offs[gi];
            layer_gdn_convw[i] = gdn_conv_w_offs[gi];
            ++gi;
        }
    }

    auto make_head_cfg = [&](bool apply_prev_ffn_post_norm) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(sg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = pcfg.M;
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
        // Fuse final layer's AllReduced proj_tmp + hidden + output_norm directly in OutputHead!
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

    if (use_c2c) {
        // Decode (M <= 8): single-launch fused all-layers + OutputHead with in-graph C2C AllReduce.
        // Prefill (M > 8): layer-chunked C2C segments bounded by layer count & 20-bit cmd_id watermark.
        const int env_chunk_layers = env_int("CV84X6_C2C_PREFILL_CHUNK_LAYERS", 0);
        C2cPrefillChunkPolicy chunk_policy =
            resolve_c2c_prefill_chunk_policy(pcfg.M, n_layers, env_chunk_layers);
        const uint32_t ar_elems = pcfg.M * sg.hidden_size;
        if (c2c_topo == C2cTopologyKind::QuadCascade && (rank == 0u || rank == 3u) &&
            chunk_policy.max_cdma_cmds > 0u) {
            // Compute exact Cascade edge flush threshold so edge (0,3) and inner (1,2) ranks
            // always flush on identical layers regardless of block-pipelining chunk count.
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
        plan.c2c_bcast_inputs = (n_ranks == 4u) && (pcfg.M <= kC2cPrefillDecodeThresholdM) &&
                                !env_flag("CV84X6_NO_C2C_BCAST") &&
                                plan.rope_layout.total_bytes <= 512u * 1024u &&
                                (plan.rope_layout.total_bytes & 1u) == 0u;
        if (plan.c2c_bcast_inputs) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                     plan.neuron_layout.hidden,
                                     pcfg.M * sg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
            emit_c2c_broadcast_nchip(cmd, n_ranks, rank, c2c_topo, kTagRopeMask,
                                     0ULL, static_cast<uint32_t>(plan.rope_layout.total_bytes),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
        }
        auto flush_seg = [&]() {
            cmd.finalize();
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt.topology());
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };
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
            rn.barrier_msg_id = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            emit_rmsnorm_4core(cmd, rn);
        };
        for (size_t i = 0; i < n_layers; ++i) {
            TransformerLayerConfig tcfg;
            uint64_t conv_w_off = 0;
            fill_tp_dense_layer_cfg(sc, sg, i, pcfg.M, pcfg.kv_bucket, pcfg.max_seq,
                                    n_heads, n_kv_heads, head_dim, rotary_dim,
                                    plan.neuron_layout, plan.rope_layout,
                                    wbuf, kv_buf, rec_buf,
                                    layer_gdn_conv4[i], layer_gdn_convw[i],
                                    pcfg, fused_swiglu, tcfg, conv_w_off);

            const bool is_first_in_seg = (seg_layers == 0u);
            tcfg.skip_start_barrier = !is_first_in_seg || (i == 0u && plan.c2c_bcast_inputs);
            tcfg.fuse_input_res_norm = (i > 0u);
            if (ffn_only) {
                tcfg.skip_post_attn_res_norm = false;
                tcfg.ffn_starts_with_res_norm = false;
                tcfg.skip_end_residual = true;
                tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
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
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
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
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
        }
        return plan;
    }

    plan.attn_cmds.resize(n_layers);
    if (!ffn_only) plan.ffn_cmds.resize(n_layers);

    for (size_t i = 0; i < n_layers; ++i) {
        TransformerLayerConfig tcfg;
        uint64_t conv_w_off = 0;
        fill_tp_dense_layer_cfg(sc, sg, i, pcfg.M, pcfg.kv_bucket, pcfg.max_seq,
                                n_heads, n_kv_heads, head_dim, rotary_dim,
                                plan.neuron_layout, plan.rope_layout,
                                wbuf, kv_buf, rec_buf,
                                layer_gdn_conv4[i], layer_gdn_convw[i],
                                pcfg, fused_swiglu, tcfg, conv_w_off);

        const bool prev_has_fpn = (i > 0u && sg.layers[i - 1u].ffn_post_norm_w != nullptr);
        if (prev_has_fpn) {
            tcfg.has_prev_ffn_post_norm = true;
            tcfg.prev_ffn_post_norm_eps = (sg.layers[i - 1u].ffn_post_norm_eps > 0.0f)
                                              ? sg.layers[i - 1u].ffn_post_norm_eps
                                              : sg.layers[i - 1u].attn_norm_eps;
            tcfg.weights.prev_ffn_post_norm_w = wbuf->offset_of(sg.layers[i - 1u].ffn_post_norm_w);
        }

        if (ffn_only) {
            // Single launch per layer: full Attn/GDN + Post-Attn ResNorm + Sharded FFN -> proj_tmp!
            tcfg.skip_start_barrier = false;
            tcfg.fuse_input_res_norm = (i > 0u);
            tcfg.skip_post_attn_res_norm = false;
            tcfg.ffn_starts_with_res_norm = false;
            tcfg.skip_end_residual = true;
            tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer cmd(rt.topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_transformer_ffn_4core(cmd, tcfg, msg);
            cmd.finalize();
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion);
        } else {
            // Full-TP: Part A = Sharded Attn/GDN -> proj_tmp; Part B = ResNorm + Sharded FFN -> proj_tmp!
            TransformerLayerConfig acfg = tcfg;
            acfg.skip_start_barrier = false;
            acfg.fuse_input_res_norm = (i > 0u);
            acfg.skip_post_attn_res_norm = true;
            MultiCoreCmdBuffer acmd(rt.topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
            acmd.finalize();
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, acmd, sc.opt_mmap_ion);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = false;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer fcmd(rt.topology());
            msg = 0x18;
            emit_transformer_ffn_4core(fcmd, fcfg, msg);
            fcmd.finalize();
            plan.ffn_cmds[i] = detail::StaticProgram::upload(rt, fcmd, sc.opt_mmap_ion);
        }
    }

    if (plan.includes_head) {
        OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/true);
        MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        plan.head_cmd = detail::StaticProgram::upload(rt, hcmd, sc.opt_mmap_ion);
    }
    return plan;
}

void write_dense_hidden_to_rank(TpDenseExecContext& exec,
                                size_t r,
                                IonBuffer& neu_ion,
                                uint64_t hidden_off,
                                const std::vector<uint32_t>& tok_list,
                                bool contiguous,
                                uint32_t c0) {
    auto& sc0 = *exec.ctx.multi_sub_ctxs[0];
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    const auto& g = exec.g;
    const auto& b0 = exec.rs[0].batch;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(neu_ion.map()) : nullptr;
    if (mapped) {
        auto* dst = reinterpret_cast<uint16_t*>(mapped + hidden_off);
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            }
        } else if (contiguous) {
            std::memcpy(dst, sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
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
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            }
        } else if (contiguous) {
            std::memcpy(tmp.data(), sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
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

void write_dense_rope_mask_to_rank(TpDenseExecContext& exec,
                                   size_t r,
                                   IonBuffer& rm_ion,
                                   const RopeMaskLayout& rl,
                                   const int32_t* pos_ptr,
                                   const std::vector<uint32_t>& tok_list,
                                   uint32_t kv_bucket,
                                   const detail::PrefillRows* packed) {
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    auto& rs = exec.rs;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    auto fill_into = [&](uint8_t* base) {
        auto* cos_p = reinterpret_cast<float*>(base + rl.cos_off);
        auto* sin_p = reinterpret_cast<float*>(base + rl.sin_off);
        auto* mask_p = reinterpret_cast<float*>(base + rl.mask_off);
        if (sc.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, pos_ptr, cur_M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(rs[r].batch.first_fa->rope, pos_ptr, rs[r].batch.freq_factors_ptr,
                                      cur_M, rs[r].batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (packed && packed->view.rows) {
            packed->fill(tok_list, sc.host_mask_f16.data(), mask_p, kv_bucket,
                         reinterpret_cast<uint32_t*>(base + rl.kv_rows_off));
        } else if (rl.diagonal_mask) {
            detail::fill_diagonal_mask(mask_p);
        } else {
            rs[r].batch.fill_mask(tok_list, kv_bucket, mask_p);
        }
    };
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(rm_ion.map()) : nullptr;
    if (mapped) {
        fill_into(mapped);
        rm_ion.flush(0, rl.total_bytes);
    } else {
        sc.host_rope_buf.assign(rl.total_bytes, 0);
        fill_into(sc.host_rope_buf.data());
        rm_ion.upload(sc.host_rope_buf.data(), rl.total_bytes, 0);
    }
}

// ============================================================================
// Path 1: Dense TP=N Decode (M = 1..8) with PreparedLaunch + Profile
// ============================================================================

ggml_status execute_tp_dense_decode(TpDenseExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    auto compact = compact_decode_rows(sc0, g.M, b0.n_kv_streams, b0.max_seq, b0.mask_cols,
                                       b0.has_kv_rows, b0.kv_rows_slices, b0.shifted);
    if (b0.shifted) b0.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : b0.last_active_kv(all_toks) + 1u;
    const uint32_t kv_bucket = choose_kv_bucket(need, b0.max_seq);

    const bool per_stream_read = (b0.n_kv_streams > 1u);
    const bool per_token_write = (g.M > 1u);
    const bool use_c2c = group.c2c_allreduce_ready();
    const bool want_c2c_bcast = use_c2c && (n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");

    uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
    uint64_t kv_sub256_sig = 0;
    if (b0.kv_buf != nullptr && b0.first_fa != nullptr) {
        const uint32_t n_w_slots = per_token_write ? g.M : 1u;
        for (uint32_t s = 0; s < n_w_slots && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            const uint32_t strm = static_cast<uint32_t>(sc0.host_kidxs_buf[s] / b0.max_seq);
            const uint32_t lc = static_cast<uint32_t>(sc0.host_kidxs_buf[s] % b0.max_seq);
            const uint64_t w_shift = static_cast<uint64_t>(strm) * b0.kv_stream_bytes +
                                     static_cast<uint64_t>(lc) * b0.first_fa->head_dim * 2ULL;
            kv_w_sub256[s] = static_cast<uint32_t>(w_shift & 255ULL);
            kv_sub256_sig |= (static_cast<uint64_t>(kv_w_sub256[s] >> 4) << (s * 4u));
        }
    }

    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(g.M) << 32) ^
                        (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                        (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49) ^
                        (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                        (static_cast<uint64_t>(use_c2c ? 1u : 0u) << 51) ^
                        (static_cast<uint64_t>(want_c2c_bcast ? 1u : 0u) << 52) ^
                        0x54504445ULL ^
                        detail::recurrent_plan_key(st0.gdn_n_seqs, compact.rows, st0.gdn_replay_n_pend,
                                                   st0.gdn_replay_keep, st0.gdn_replay_n_rep);
    if (kv_sub256_sig != 0) {
        plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
    }

    auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            LlmPlanExecConfig pcfg;
            pcfg.M = g.M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = rs[r].batch.max_seq;
            pcfg.fuse_head = true;
            pcfg.index_streams = compact.rows;
            pcfg.fa_n_streams = g.M;
            pcfg.fa_per_token_kv_write = per_token_write;
            pcfg.fa_per_stream_kv_read = per_stream_read;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
            }
            pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? rs[r].state.gdn_n_seqs : 1u;
            pcfg.gdn_conv_slot_stride = rs[r].state.gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = rs[r].state.gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = rs[r].state.gdn_is_replay;
            pcfg.gdn_replay_keep = rs[r].state.gdn_replay_keep;
            pcfg.gdn_replay_n_pend = rs[r].state.gdn_replay_n_pend;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.gdn_replay_n_rep[s] = rs[r].state.gdn_replay_n_rep[s];
            }
            pcfg.gdn_spk_slot_stride = rs[r].state.gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = rs[r].state.gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = rs[r].state.gdn_spgb_slot_bytes;
            built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/true,
                                                use_c2c, n_ranks, static_cast<uint32_t>(r),
                                                group.c2c_status().topology_kind);
        });
    });

    // Size IONs, upload hidden + RoPE/mask, and build/patch PreparedLaunches in parallel across ranks
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& pl = (*plans)[r];
        auto& st = rs[r];
        sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes);
        sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
        if (pl.includes_head) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t));
        }
        const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
        if (!skip_host_inputs) {
            write_dense_hidden_to_rank(exec, r, sc.neuron_ion, pl.neuron_layout.hidden, all_toks, true, 0);

            // Fast RoPE + causal mask update (incremental when M=1 simple causal)
            const uint64_t kv_epoch = st.batch.kv_buf->clear_epoch.load(std::memory_order_relaxed);
            const uint32_t k0 = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
            const bool simple_m1 = g.M == 1u && !compact.rows && st.batch.n_kv_streams == 1u &&
                                   st.batch.mask().simple_decode(k0, sc.host_pos_buf[0]);
            uint8_t* mapped_rm = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
            if (mapped_rm && simple_m1) {
                auto* cos_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < kv_bucket;
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    flush_incr_rope_mask(sc.rope_mask_ion, pl.rope_layout, st.batch.half_R, k0);
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = kv_bucket;
                sc.last_mask_pos = k0;
            } else if (!mapped_rm && simple_m1) {
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < kv_bucket &&
                                      sc.host_rope_buf.size() >= pl.rope_layout.total_bytes;
                if (!can_incr) sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                auto* cos_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    if (pl.rope_layout.total_bytes <= 65536u) {
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                    } else {
                        const size_t cs_lo = std::min<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off);
                        const size_t cs_hi = std::max<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off) +
                                             static_cast<size_t>(st.batch.half_R) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + cs_lo, cs_hi - cs_lo, cs_lo);
                        const size_t m_off = static_cast<size_t>(pl.rope_layout.mask_off) +
                                             static_cast<size_t>(k0) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + m_off, sizeof(float), m_off);
                    }
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = kv_bucket;
                sc.last_mask_pos = k0;
            } else {
                sc.last_mask_kv_bucket = 0;
                if (compact.rows) {
                    if (mapped_rm) {
                        auto* cos_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.cos_off);
                        auto* sin_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.sin_off);
                        auto* mask_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.mask_off);
                        compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                        compact.fill(mask_p, kv_bucket,
                                     reinterpret_cast<uint32_t*>(mapped_rm + pl.rope_layout.kv_rows_off));
                        sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                    } else {
                        sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                        auto* cos_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.cos_off);
                        auto* sin_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.sin_off);
                        auto* mask_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.mask_off);
                        compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                        compact.fill(mask_p, kv_bucket,
                                     reinterpret_cast<uint32_t*>(sc.host_rope_buf.data() + pl.rope_layout.kv_rows_off));
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                    }
                } else {
                    write_dense_rope_mask_to_rank(exec, r, sc.rope_mask_ion, pl.rope_layout, sc.host_pos_buf.data(),
                                                  all_toks, kv_bucket, nullptr);
                }
            }
        } // !skip_host_inputs

        // Build or patch PreparedLaunches for O(1) zero-alloc dispatch
        const uint64_t gdn_c4_base =
            st.state.gdn_conv4_base + static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
        const uint64_t gdn_rec_base =
            (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
            static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
        uint64_t ahash = sc.neuron_ion.device_addr() ^
                         (sc.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
                         (st.wbuf->base_addr * 0xbf58476d1ce4e5b9ULL) ^
                         (st.batch.kv_buf ? st.batch.kv_buf->base_addr : 0ULL) ^
                         (gdn_c4_base * 0x94d049bb133111ebULL) ^
                         (gdn_rec_base ^ st.gdn_conv_w_base) ^
                         (pl.includes_head ? sc.logits_ion.device_addr() : 0ULL);

        // Compute current KV read/write addresses
        uint64_t kv_r_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        uint64_t kv_w_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        const uint32_t n_kv_r = per_stream_read ? g.M : 2u;
        const uint32_t n_kv_w = per_token_write ? g.M : 2u;
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                kv_r_addrs[s] = st.batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
            }
        } else {
            kv_r_addrs[0] = st.batch.kv_buf->base_addr;
            kv_r_addrs[1] = st.batch.kv_buf->base_addr;
        }
        if (per_token_write) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                const uint64_t w_shift = (static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                          static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                kv_w_addrs[s] = st.batch.kv_buf->base_addr + w_shift;
            }
        } else {
            const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[0] / st.batch.max_seq);
            const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
            const uint64_t w_shift = (static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                      static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
            const uint64_t wa = st.batch.kv_buf->base_addr + w_shift;
            kv_w_addrs[0] = wa;
            kv_w_addrs[1] = wa;
        }

        if (pl.c2c_fused) {
            if (pl.prep_addrs_hash != ahash || pl.fused_prep.empty()) {
                pl.prep_addrs_hash = ahash;
                pl.fused_kv_r_idx = -1;
                pl.fused_kv_w_idx = -1;
                pl.n_kv_r_slots = n_kv_r;
                pl.n_kv_w_slots = n_kv_w;

                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (st.batch.n_gdn_layers > 0) {
                    req.inputs.push_back({gdn_c4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                    if (st.state.gdn_is_replay) {
                        const uint64_t spk = st.batch.rec_buf->base_addr +
                                             static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spk_slot_bytes;
                        const uint64_t spv = st.batch.rec_buf->base_addr +
                                             static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spv_slot_bytes;
                        const uint64_t spgb = st.batch.rec_buf->base_addr +
                                              static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spgb_slot_bytes;
                        req.inputs.push_back({spk, make_tagged_addr(kTagGdnSpk, 0), 0});
                        req.inputs.push_back({spv, make_tagged_addr(kTagGdnSpv, 0), 0});
                        req.inputs.push_back({spgb, make_tagged_addr(kTagGdnSpgb, 0), 0});
                    }
                }
                if (st.batch.kv_buf != nullptr) {
                    pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
                    if (per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                    if (per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                if (pl.includes_head) {
                    req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                }
                req.sccl = group.sccl_info(r);
                pl.c2c_fused_segs[0].fill_request(req);
                pl.fused_prep = make_tp_prepared_launch(req);
            } else {
                if (pl.fused_kv_r_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_r_idx + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.fused_kv_w_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_w_idx + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        } else if (pl.prep_addrs_hash != ahash || pl.attn_prep.size() != n_layers) {
            pl.prep_addrs_hash = ahash;
            pl.attn_prep.resize(n_layers);
            pl.attn_kv_r_idx.assign(n_layers, -1);
            pl.attn_kv_w_idx.assign(n_layers, -1);
            pl.n_kv_r_slots = n_kv_r;
            pl.n_kv_w_slots = n_kv_w;
            if (!ffn_only) pl.ffn_prep.resize(n_layers);

            for (size_t i = 0; i < n_layers; ++i) {
                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (rank_g[r].layers[i].is_gdn) {
                    req.inputs.push_back({gdn_c4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                    if (st.state.gdn_is_replay) {
                        const uint64_t spk = st.batch.rec_buf->base_addr +
                                             static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spk_slot_bytes;
                        const uint64_t spv = st.batch.rec_buf->base_addr +
                                             static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spv_slot_bytes;
                        const uint64_t spgb = st.batch.rec_buf->base_addr +
                                              static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spgb_slot_bytes;
                        req.inputs.push_back({spk, make_tagged_addr(kTagGdnSpk, 0), 0});
                        req.inputs.push_back({spv, make_tagged_addr(kTagGdnSpv, 0), 0});
                        req.inputs.push_back({spgb, make_tagged_addr(kTagGdnSpgb, 0), 0});
                    }
                } else {
                    pl.attn_kv_r_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.attn_kv_w_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                pl.attn_cmds[i].fill_request(req);
                pl.attn_prep[i] = make_tp_prepared_launch(req);

                if (!ffn_only) {
                    MultiFullnetRequest freq;
                    freq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    freq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    pl.ffn_cmds[i].fill_request(freq);
                    pl.ffn_prep[i] = make_tp_prepared_launch(freq);
                }
            }
            if (pl.includes_head) {
                MultiFullnetRequest hreq;
                hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                hreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                pl.head_cmd.fill_request(hreq);
                pl.head_prep = make_tp_prepared_launch(hreq);
            }
        } else {
            // O(1) in-place patch of KV read/write addresses only!
            for (size_t i = 0; i < n_layers; ++i) {
                if (pl.attn_kv_r_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_r_idx[i] + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.attn_kv_w_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_w_idx[i] + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        }
    });
    if (prof) cache.prof.dec_prep_us += us_since(exec.tp_prep0);

    if ((*plans)[0].c2c_fused) {
        // Single-launch fused TP=2 Decode with in-graph hardware C2C AllReduce!
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].fused_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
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

    // Prepare AllReduce buffer list pointing to each rank's neuron_ion[proj_tmp]
    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
    const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
    const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

    // Per-layer synchronized TP execution (direct async+sync across N chips: zero thread-pool futex overhead!)
    for (size_t i = 0; i < n_layers; ++i) {
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].attn_prep[i]);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }

        if (ffn_only) {
            // Single AllReduce per layer (FFN output in proj_tmp)
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        } else {
            // Sync 1: AllReduce Attention/GDN partial projection in proj_tmp
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) {
                cache.prof.dec_ar_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            // Part B: Fused Post-Attn ResNorm + Sharded FFN -> proj_tmp
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].ffn_prep[i]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_ffn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            // Sync 2: AllReduce FFN partial projection in proj_tmp
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        }
    }

    // Parallel Sharded OutputHead (V/N per rank, fusing final hidden += proj_tmp + output_norm!)
    auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if ((*plans)[0].includes_head) {
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].head_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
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
// Path 2: Dense TP=N Prefill (M > 8) with A/B Micro-Batch Async AllReduce Overlap!
// ============================================================================

ggml_status execute_tp_dense_prefill(TpDenseExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    for (size_t r = 0; r < n_ranks; ++r) ctx.multi_sub_ctxs[r]->last_mask_kv_bucket = 0;

    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    const bool use_c2c_pp = group.c2c_allreduce_ready();
    const bool disable_ab = env_flag("CV84X6_TP_NO_OVERLAP") || use_c2c_pp;
    const int env_ab = env_int("CV84X6_TP_PREFILL_AB", 0);
    const bool is_equal_ms_pp = b0.equal_streams(sc0) &&
                                (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams);
    const uint32_t pp_streams = is_equal_ms_pp ? std::max<uint32_t>(1u, b0.graph_fa_streams) : 1u;
    const uint32_t ab_half_cap = use_c2c_pp
                                     ? choose_c2c_prefill_token_cap(g.M, pp_streams, n_layers, env_ab)
                                     : ((env_ab >= 32)
                                            ? static_cast<uint32_t>(std::clamp(env_ab, 32, 256))
                                            : ((g.M >= 512u) ? 256u : 128u));

    // Helper: collect output hidden rows (applying final hidden += proj_tmp in BF16!) from rank 0's slot.
    auto collect_final_rows = [&](IonBuffer& neu_ion, const NeuronLayout& nl,
                                  const std::vector<uint32_t>& tok_list, bool contiguous, uint32_t c0) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t row_elems = g.hidden_size;
        const size_t row_bytes = row_elems * sizeof(uint16_t);
        const uint8_t* mapped = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(neu_ion.map()) : nullptr;
        std::vector<uint16_t> h_tmp, p_tmp;

        auto copy_add_row = [&](uint32_t local_idx, uint32_t dst_row) {
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(dst_row) * row_elems;
            const size_t hoff = static_cast<size_t>(nl.hidden) + static_cast<size_t>(local_idx) * row_bytes;
            const size_t poff = static_cast<size_t>(nl.proj_tmp) + static_cast<size_t>(local_idx) * row_bytes;
            if (mapped) {
                neu_ion.invalidate(hoff, row_bytes);
                neu_ion.invalidate(poff, row_bytes);
                std::memcpy(dst, mapped + hoff, row_bytes);
                bf16_add_inplace(dst, reinterpret_cast<const uint16_t*>(mapped + poff), row_elems);
            } else {
                p_tmp.resize(row_elems);
                neu_ion.download(dst, row_bytes, hoff);
                neu_ion.download(p_tmp.data(), row_bytes, poff);
                bf16_add_inplace(dst, p_tmp.data(), row_elems);
            }
        };

        if (want_all && contiguous) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * row_elems;
            if (mapped) {
                neu_ion.invalidate(nl.hidden, nbytes);
                neu_ion.invalidate(nl.proj_tmp, nbytes);
                std::memcpy(dst, mapped + nl.hidden, nbytes);
                bf16_add_inplace(dst, reinterpret_cast<const uint16_t*>(mapped + nl.proj_tmp),
                                 static_cast<size_t>(cur_M) * row_elems);
            } else {
                p_tmp.resize(static_cast<size_t>(cur_M) * row_elems);
                neu_ion.download(dst, nbytes, nl.hidden);
                neu_ion.download(p_tmp.data(), nbytes, nl.proj_tmp);
                bf16_add_inplace(dst, p_tmp.data(), static_cast<size_t>(cur_M) * row_elems);
            }
        } else if (want_all) {
            for (uint32_t i = 0; i < cur_M; ++i) copy_add_row(i, tok_list[i]);
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == target) {
                        copy_add_row(i, oi);
                        break;
                    }
                }
            }
        }
    };

    // Core runner for a pair of equal-size micro-batches (A, B) with 100% overlapped AllReduce,
    // or a single micro-batch (A only when B == nullptr).
    struct SubChunk {
        std::vector<uint32_t> tok_list;
        bool contiguous = false;
        uint32_t c0 = 0;
        bool equal_ms = false;
        uint32_t streams = 1;
        uint32_t tps = 0;
        bool is_first = false;
        bool is_last = false;
    };

    auto chunk_kv_sub256 = [&](const SubChunk& ck, uint32_t out_sub[GqaAttentionConfig::kMaxTagStreams]) -> uint64_t {
        uint64_t sig = 0;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) out_sub[s] = 0;
        if (b0.kv_buf == nullptr || b0.first_fa == nullptr) return 0;
        if (ck.equal_ms) {
            for (uint32_t s = 0; s < ck.streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                const uint32_t tok0 = ck.tok_list[s * ck.tps];
                const uint32_t strm = static_cast<uint32_t>(sc0.host_kidxs_buf[tok0] / b0.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc0.host_kidxs_buf[tok0] % b0.max_seq);
                const uint64_t w_shift = static_cast<uint64_t>(strm) * b0.kv_stream_bytes +
                                         static_cast<uint64_t>(lc) * b0.first_fa->head_dim * 2ULL;
                out_sub[s] = static_cast<uint32_t>(w_shift & 255ULL);
                sig |= (static_cast<uint64_t>(out_sub[s] >> 4) << (s * 4u));
            }
        } else {
            const uint64_t w_shift = static_cast<uint64_t>(sc0.host_kidxs_buf[ck.tok_list[0]]) *
                                     b0.first_fa->head_dim * 2ULL;
            out_sub[0] = static_cast<uint32_t>(w_shift & 255ULL);
            sig = out_sub[0];
        }
        return sig;
    };

    auto run_ab_pair = [&](const SubChunk& A, const SubChunk* B) -> ggml_status {
        const uint32_t cur_M = static_cast<uint32_t>(A.tok_list.size());
        const bool has_B = (B != nullptr && B->tok_list.size() == cur_M && !disable_ab);
        const bool equal_ms = A.equal_ms;

        uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
        const uint64_t kv_sub256_sig = chunk_kv_sub256(A, kv_w_sub256);

        // Compute shared kv_bucket covering both A and B so they share ONE compiled plan!
        uint32_t max_col = b0.last_active_kv(A.tok_list);
        if (has_B) max_col = std::max(max_col, b0.last_active_kv(B->tok_list));
        const bool single_contig_A = (!equal_ms) && (detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return sc0.host_kidxs_buf[A.tok_list[i]];
        }).size() == 1u);
        const bool single_contig_B = !has_B || ((!equal_ms) && (detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return sc0.host_kidxs_buf[B->tok_list[i]];
        }).size() == 1u));
        const bool use_256_bucket = single_contig_A && single_contig_B && !b0.has_kv_rows && st0.gdn_n_seqs == 1u;
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, b0.max_seq, use_256_bucket);

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(equal_ms ? A.streams : 1u) << 44) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                            (static_cast<uint64_t>(equal_ms ? 1u : 0u) << 51) ^
                            (static_cast<uint64_t>(use_c2c_pp ? 1u : 0u) << 52) ^
                            0x54505050ULL;
        if (kv_sub256_sig != 0) {
            plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
        }

        auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
            group.parallel_run([&](size_t r) {
                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = rs[r].batch.max_seq;
                pcfg.fuse_head = false;
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
                }
                if (equal_ms) {
                    pcfg.fa_n_streams = A.streams;
                    pcfg.fa_per_token_kv_write = (A.streams > 1u);
                    pcfg.fa_per_stream_kv_read = true;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? A.streams : 1u;
                } else {
                    pcfg.fa_n_streams = 1u;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0 && !A.contiguous) ? rs[r].state.gdn_n_seqs : 1u;
                }
                pcfg.gdn_conv_slot_stride = rs[r].state.gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = rs[r].state.gdn_rec_slot_bytes;
                built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                    rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                    pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                    rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/false,
                                                    use_c2c_pp, n_ranks, static_cast<uint32_t>(r),
                                                    group.c2c_status().topology_kind);
            });
        });

        // Stage inputs & RoPE/mask for slot A (and slot B when overlapping) in parallel across ranks!
        auto tp_p0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto gather_pos = [&](const SubChunk& sc_k, std::vector<int32_t>& out_pos) {
            out_pos.resize(b0.mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) {
                const uint32_t m = sc_k.tok_list[i];
                if (!b0.mrope_used) {
                    out_pos[i] = sc0.host_pos_buf[m];
                } else {
                    for (uint32_t ax = 0; ax < 4u; ++ax) {
                        out_pos[ax * cur_M + i] = sc0.host_pos_buf[ax * g.M + m];
                    }
                }
            }
        };
        std::vector<int32_t> pos_A, pos_B;
        gather_pos(A, pos_A);
        if (has_B) gather_pos(*B, pos_B);

        const bool reuse_r0_embd = (n_ranks >= 2u) && sc0.opt_mmap_ion;
        const bool reuse_host_embd = !reuse_r0_embd && (n_ranks >= 2u) && b0.input.use_fused_get_rows;
        std::vector<uint16_t> shared_embd_A;
        std::vector<uint16_t> shared_embd_B;
        auto dequant_chunk_to_host = [&](const SubChunk& ck, std::vector<uint16_t>& dst) {
            const uint32_t cm = static_cast<uint32_t>(ck.tok_list.size());
            dst.resize(static_cast<size_t>(cm) * g.hidden_size);
            if (ck.contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + ck.c0,
                                          cm, g.hidden_size, g.tok_embd_scale, dst.data());
            } else {
                std::vector<int32_t> gids(cm);
                for (uint32_t i = 0; i < cm; ++i) gids[i] = b0.input.tok_ids_ptr[ck.tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cm, g.hidden_size, g.tok_embd_scale, dst.data());
            }
        };
        if (reuse_r0_embd) {
            const auto& pl0 = (*plans)[0];
            sc0.ensure_ion(sc0.neuron_ion, pl0.neuron_layout.total_bytes);
            write_dense_hidden_to_rank(exec, 0u, sc0.neuron_ion, pl0.neuron_layout.hidden, A.tok_list, A.contiguous, A.c0);
            if (has_B) {
                sc0.ensure_ion(sc0.neuron_ion_b, pl0.neuron_layout.total_bytes);
                write_dense_hidden_to_rank(exec, 0u, sc0.neuron_ion_b, pl0.neuron_layout.hidden, B->tok_list, B->contiguous, B->c0);
            }
        } else if (reuse_host_embd) {
            dequant_chunk_to_host(A, shared_embd_A);
            if (has_B) dequant_chunk_to_host(*B, shared_embd_B);
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
            rs[r].batch.upload_wy(sc, pl.neuron_layout);
            if (reuse_r0_embd) {
                if (r > 0u) {
                    const size_t bytes = A.tok_list.size() * g.hidden_size * sizeof(uint16_t);
                    const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + (*plans)[0].neuron_layout.hidden;
                    sc.neuron_ion.upload(src0, bytes, pl.neuron_layout.hidden);
                }
            } else if (reuse_host_embd) {
                sc.neuron_ion.upload(shared_embd_A.data(), shared_embd_A.size() * sizeof(uint16_t),
                                     pl.neuron_layout.hidden);
            } else {
                write_dense_hidden_to_rank(exec, r, sc.neuron_ion, pl.neuron_layout.hidden, A.tok_list, A.contiguous, A.c0);
            }
            write_dense_rope_mask_to_rank(exec, r, sc.rope_mask_ion, pl.rope_layout, pos_A.data(), A.tok_list, kv_bucket, nullptr);
            if (has_B) {
                sc.ensure_ion(sc.neuron_ion_b, pl.neuron_layout.total_bytes);
                sc.ensure_ion(sc.rope_mask_ion_b, pl.rope_layout.total_bytes);
                // Upload GDN WY constants into slot B as well (only if GDN present)
                if (rs[r].batch.n_gdn_layers > 0 && !sc.cached_gdn_wy_bytes.empty()) {
                    sc.neuron_ion_b.upload(sc.cached_gdn_wy_bytes.data(), sc.cached_gdn_wy_bytes.size(),
                                           pl.neuron_layout.gdn_wy_const);
                }
                if (reuse_r0_embd) {
                    if (r > 0u) {
                        const size_t bytes = B->tok_list.size() * g.hidden_size * sizeof(uint16_t);
                        const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion_b.map()) + (*plans)[0].neuron_layout.hidden;
                        sc.neuron_ion_b.upload(src0, bytes, pl.neuron_layout.hidden);
                    }
                } else if (reuse_host_embd) {
                    sc.neuron_ion_b.upload(shared_embd_B.data(), shared_embd_B.size() * sizeof(uint16_t),
                                           pl.neuron_layout.hidden);
                } else {
                    write_dense_hidden_to_rank(exec, r, sc.neuron_ion_b, pl.neuron_layout.hidden, B->tok_list, B->contiguous, B->c0);
                }
                write_dense_rope_mask_to_rank(exec, r, sc.rope_mask_ion_b, pl.rope_layout, pos_B.data(), B->tok_list, kv_bucket, nullptr);
            }
        });
        if (prof) cache.prof.pp_prep_us += us_since(tp_p0);

        // Helper to build a layer request for slot 0 (A) or slot 1 (B) on rank r
        auto build_attn_req = [&](size_t r, size_t li, int slot, const SubChunk& ck) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& pl = (*plans)[r];
            IonBuffer& neu = (slot == 0) ? sc.neuron_ion : sc.neuron_ion_b;
            IonBuffer& rm = (slot == 0) ? sc.rope_mask_ion : sc.rope_mask_ion_b;
            MultiFullnetRequest req;
            req.inputs.push_back({neu.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({rm.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (rank_g[r].layers[li].is_gdn) {
                const uint64_t c4 = st.state.gdn_conv4_base +
                                    static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
                const uint64_t rec = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                                     static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
                req.inputs.push_back({c4, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({rec, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
            } else if (equal_ms) {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const uint32_t tok0 = ck.tok_list[s * ck.tps];
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                    const uint64_t rb = st.batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    const uint64_t wb = (rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                    req.inputs.push_back({rb, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                    if (ck.streams > 1u) {
                        req.inputs.push_back({wb, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                    } else {
                        req.inputs.push_back({wb, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({wb, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
            } else {
                const uint64_t kv_w_shift =
                    (static_cast<uint64_t>(sc.host_kidxs_buf[ck.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL) &
                    ~255ULL;
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            pl.attn_cmds[li].fill_request(req);
            return req;
        };

        auto build_ffn_req = [&](size_t r, size_t li, int slot) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            IonBuffer& neu = (slot == 0) ? sc.neuron_ion : sc.neuron_ion_b;
            MultiFullnetRequest req;
            req.inputs.push_back({neu.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            (*plans)[r].ffn_cmds[li].fill_request(req);
            return req;
        };

        std::vector<IonBuffer*> bufs_A(n_ranks), bufs_B(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            bufs_A[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
            bufs_B[r] = &ctx.multi_sub_ctxs[r]->neuron_ion_b;
        }
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;

        auto launch_all_async = [&](const std::function<MultiFullnetRequest(size_t)>& mk) {
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req = mk(r);
                rs[r].rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
        };
        auto sync_all_ranks = [&]() {
            for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
        };

        auto tp_c0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if ((*plans)[0].c2c_fused) {
            // Layer-chunked fused TP=2 Prefill with hardware C2C AllReduce (L2 SRAM tiled).
            const size_t n_segs = (*plans)[0].c2c_fused_segs.size();
            for (size_t r = 1; r < n_ranks; ++r) {
                if ((*plans)[r].c2c_fused_segs.size() != n_segs) {
                    return GGML_STATUS_FAILED;
                }
            }
            auto build_fused_pp_base_req = [&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (st.batch.n_gdn_layers > 0) {
                    const uint64_t c4 = st.state.gdn_conv4_base +
                                        static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
                    const uint64_t rec = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                                         static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
                    req.inputs.push_back({c4, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({rec, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                }
                if (st.batch.kv_buf != nullptr) {
                    if (equal_ms) {
                        for (uint32_t s = 0; s < A.streams; ++s) {
                            const uint32_t tok0 = A.tok_list[s * A.tps];
                            const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                            const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                            const uint64_t rb = st.batch.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                            const uint64_t wb =
                                (rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                            req.inputs.push_back({rb, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                            if (A.streams > 1u) {
                                req.inputs.push_back({wb, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                            } else {
                                req.inputs.push_back({wb, make_tagged_addr(kTagKvKWrite, 0), 0});
                                req.inputs.push_back({wb, make_tagged_addr(kTagKvVWrite, 0), 0});
                            }
                        }
                    } else {
                        const uint64_t kv_w_shift =
                            (static_cast<uint64_t>(sc.host_kidxs_buf[A.tok_list[0]]) * st.batch.first_fa->head_dim *
                             2ULL) &
                            ~255ULL;
                        req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                req.sccl = group.sccl_info(r);
                return req;
            };
            std::vector<MultiFullnetRequest> base_reqs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                base_reqs[r] = build_fused_pp_base_req(r);
            }
            for (size_t seg = 0; seg < n_segs; ++seg) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = base_reqs[r];
                    (*plans)[r].c2c_fused_segs[seg].fill_request(req);
                    rs[r].rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                sync_all_ranks();
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
            return GGML_STATUS_SUCCESS;
        }
        if (!has_B) {
            // Single non-overlapped micro-batch (tail chunk or CV84X6_TP_NO_OVERLAP=1)
            for (size_t i = 0; i < n_layers; ++i) {
                group.parallel_run([&](size_t r) {
                    MultiFullnetRequest req = build_attn_req(r, i, 0, A);
                    rs[r].rt->launch_sync(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                });
                allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                if (!ffn_only) {
                    group.parallel_run([&](size_t r) {
                        MultiFullnetRequest req = build_ffn_req(r, i, 0);
                        rs[r].rt->launch_sync(req);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    });
                    allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                }
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
            return GGML_STATUS_SUCCESS;
        }

        // ====================================================================
        // A/B MICRO-BATCH ASYNC ALLREDUCE OVERLAP (100% causal, disjoint slots!)
        // ====================================================================
        launch_all_async([&](size_t r) { return build_attn_req(r, 0, 0, A); });
        sync_all_ranks();

        for (size_t i = 0; i < n_layers; ++i) {
            // 1. NPU runs Attn_i(B) (or Layer_i(B)) while CPU+DMA AllReduces slot A!
            launch_all_async([&](size_t r) { return build_attn_req(r, i, 1, *B); });
            allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
            sync_all_ranks();

            if (!ffn_only) {
                // 2. NPU runs FFN_i(A) while CPU+DMA AllReduces slot B!
                launch_all_async([&](size_t r) { return build_ffn_req(r, i, 0); });
                allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                sync_all_ranks();

                // 3. NPU runs FFN_i(B) while CPU+DMA AllReduces slot A!
                launch_all_async([&](size_t r) { return build_ffn_req(r, i, 1); });
                allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                sync_all_ranks();
            }

            // 4. NPU runs Attn_{i+1}(A) (or Layer_{i+1}(A)) while CPU+DMA AllReduces slot B!
            if (i + 1u < n_layers) {
                launch_all_async([&](size_t r) { return build_attn_req(r, i + 1u, 0, A); });
                allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                sync_all_ranks();
            }
        }
        if (prof) cache.prof.pp_compute_us += us_since(tp_c0);

        auto tp_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
        if (prof) cache.prof.pp_ar_tail_us += us_since(tp_t0);

        collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
        collect_final_rows(sc0.neuron_ion_b, (*plans)[0].neuron_layout, B->tok_list, B->contiguous, B->c0);
        return GGML_STATUS_SUCCESS;
    };

    // Build micro-batch list (paired A, B of equal size ab_half_cap for full overlap!)
    std::vector<SubChunk> subchunks;
    if (b0.equal_streams(sc0) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams)) {
        const uint32_t streams = b0.graph_fa_streams;
        const uint32_t tps_total = b0.graph_fa_tps;
        const uint32_t tps_step = std::max<uint32_t>(1u, ab_half_cap / std::max<uint32_t>(1u, streams));
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_step) {
            const uint32_t cur_tps = std::min(tps_step, tps_total - t0);
            SubChunk ck;
            ck.equal_ms = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.is_first = (t0 == 0u);
            ck.is_last = (t0 + cur_tps >= tps_total);
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    ck.tok_list.push_back(s * tps_total + t0 + ii);
                }
            }
            subchunks.push_back(std::move(ck));
        }
    } else if (b0.n_kv_streams == 1u) {
        for (uint32_t c0 = 0; c0 < g.M; c0 += ab_half_cap) {
            const uint32_t cur_M = std::min(ab_half_cap, g.M - c0);
            SubChunk ck;
            ck.contiguous = true;
            ck.c0 = c0;
            ck.is_first = (c0 == 0u);
            ck.is_last = (c0 + cur_M >= g.M);
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            subchunks.push_back(std::move(ck));
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    for (size_t idx = 0; idx < subchunks.size(); ) {
        uint32_t sub_a[GqaAttentionConfig::kMaxTagStreams] = {};
        uint32_t sub_b[GqaAttentionConfig::kMaxTagStreams] = {};
        const bool same_sub256 =
            (idx + 1u < subchunks.size()) &&
            (chunk_kv_sub256(subchunks[idx], sub_a) == chunk_kv_sub256(subchunks[idx + 1u], sub_b));
        if (idx + 1u < subchunks.size() &&
            subchunks[idx].tok_list.size() == subchunks[idx + 1u].tok_list.size() &&
            same_sub256 &&
            !disable_ab) {
            auto st = run_ab_pair(subchunks[idx], &subchunks[idx + 1u]);
            if (st != GGML_STATUS_SUCCESS) return st;
            idx += 2u;
        } else {
            auto st = run_ab_pair(subchunks[idx], nullptr);
            if (st != GGML_STATUS_SUCCESS) return st;
            idx += 1u;
        }
    }

    // Run sharded OutputHead (V/N per rank) on collected output rows!
    auto tp_h0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (g.has_output_norm && g.has_lm_head) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r].wbuf;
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

// ============================================================================
// Dense TP=N Execution (Decode + A/B Micro-Batched Overlapped Prefill)
// ============================================================================

ggml_status execute_tp_dense(BackendContext& ctx,
                             MultiDeviceGroup& group,
                             const MatchedLlmGraph& g,
                             const std::vector<MatchedLlmGraph>& rank_g,
                             bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;

    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    TpDenseExecContext exec{ctx, group, g, rank_g, ffn_only, n_ranks, g.layers.size(),
                            cache, prof, tp_prep0, std::vector<TpDenseRankState>(n_ranks)};
    auto& rs = exec.rs;

    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        st.rt = sc.dev_ctx->ensure_runtime();
        if (!st.rt) continue;
        st.wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
        if (!st.wbuf) continue;
        for (const auto& l : rg.layers) st.batch.observe(l);
        if (!st.batch.prepare_attention(sc, rg)) continue;
        if (!st.state.prepare(sc, st.rt, st.batch.rec_buf, rg, st.batch.first_gdn,
                              st.batch.n_gdn_layers, st.batch.gdn_conv_dim)) {
            continue;
        }
        pack_rank_conv_weights(*st.rt, st.wbuf, rg, st.batch.n_gdn_layers, st.batch.gdn_conv_dim,
                               st.gdn_conv_w_base, st.gdn_conv_w_offs);
        if (r == 0u && !st.batch.input.prepare(sc, rg)) continue;
        if (!st.batch.prepare_outputs(sc, rg)) continue;
        const uint32_t rot = (st.batch.first_fa && st.batch.first_fa->rope.n_dims > 0)
                                 ? static_cast<uint32_t>(st.batch.first_fa->rope.n_dims)
                                 : (st.batch.first_fa ? st.batch.first_fa->head_dim : 128u);
        st.batch.prepare_rope(sc, rot);
        st.ok = true;
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    ctx.begin_logits_generation();

    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (b0.n_kv_streams == 1u) &&
        (b0.n_gdn_layers == 0 || (st0.gdn_n_seqs == 1u && b0.first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        (g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && b0.outids_identity);

    if (eligible_decode) {
        return execute_tp_dense_decode(exec);
    }
    return execute_tp_dense_prefill(exec);
}

#endif

} // namespace cv84x6::backend
