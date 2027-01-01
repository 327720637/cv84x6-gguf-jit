#include "shortconv_request.hpp"
#include "bidir_linear.hpp"
#include "sequence.hpp"
#include "recurrent_move.hpp"

#include <algorithm>

namespace cv84x6::backend {

const CachedShortConvLlmPlan* ShortConvRequest::lookup_plan(uint64_t pkey, const ShortConvPlanParams& params) {
    const bool is_m1_decode = (!params.batched_decode && params.cur_M == 1u);
    std::vector<uint64_t> want_strides(domains.size(), 0ULL);
    if (params.batched_decode) {
        for (size_t d = 0; d < domains.size(); ++d) {
            if (domains[d].n_kv_streams > 1u) want_strides[d] = domains[d].kv_stream_bytes;
        }
    }
    auto runs_equal = [](const std::vector<std::vector<KvWriteRun>>& a,
                         const std::vector<std::vector<KvWriteRun>>& b) {
        if (a.size() != b.size()) return false;
        for (size_t d = 0; d < a.size(); ++d) {
            if (a[d].size() != b[d].size()) return false;
            for (size_t i = 0; i < a[d].size(); ++i) {
                if (a[d][i].tok_start != b[d][i].tok_start ||
                    a[d][i].tok_len != b[d][i].tok_len ||
                    a[d][i].cell_offset != b[d][i].cell_offset) {
                    return false;
                }
            }
        }
        return true;
    };
    auto& cache = ctx.shortconv_plans;
    auto it = cache.find(pkey);
    if (it != cache.end() && it->second.M == params.cur_M &&
        it->second.sc_n_seqs == params.sc_n_seqs &&
        it->second.batched_decode == params.batched_decode &&
        it->second.dom_kv_buckets == params.dom_kv_buckets &&
        it->second.dom_kv_read_strides == want_strides &&
        it->second.dom_sub256_offs == params.dom_sub256_offs &&
        runs_equal(it->second.dom_runs, params.dom_runs) &&
        it->second.num_cores == num_cores && it->second.core_start == core_start &&
        it->second.includes_head == params.fuse_head_here &&
        it->second.apply_embd_norm == apply_embd_norm_on_npu &&
        it->second.head_M == params.head_M &&
        it->second.head_row_start == params.head_row_start) {
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (cache.size() >= 24u && !ctx.shortconv_lru.empty()) {
            cache.erase(ctx.shortconv_lru.front());
            ctx.shortconv_lru.pop_front();
        }

        uint64_t acur = 0;
        auto alloc_a = [&](uint64_t b) { uint64_t a = acur; acur = align_up(acur + b, 4096ULL); return a; };
        const uint64_t off_hidden = alloc_a(static_cast<uint64_t>(params.cur_M) * H * 2ULL);
        const uint64_t off_norm = alloc_a(static_cast<uint64_t>(params.cur_M) * H * 2ULL);
        const uint64_t off_bcx = alloc_a(static_cast<uint64_t>(params.cur_M) * 3u * H * 2ULL);
        const uint64_t off_q = alloc_a(static_cast<uint64_t>(params.cur_M) * max_q_dim * 2ULL);
        const uint64_t off_k = alloc_a(static_cast<uint64_t>(params.cur_M) * max_kv_dim * 2ULL);
        const uint64_t off_v = alloc_a(static_cast<uint64_t>(params.cur_M) * max_kv_dim * 2ULL);
        const uint64_t off_v0 =
            any_value_res ? alloc_a(static_cast<uint64_t>(params.cur_M) * v0_n_kv * v0_head_dim * 2ULL) : 0ULL;
        const uint64_t off_vres_z =
            any_value_res ? alloc_a(static_cast<uint64_t>(params.cur_M) * max_vres_z_padded * 2ULL) : 0ULL;
        const uint64_t off_attn_gate =
            any_attn_gate ? alloc_a(static_cast<uint64_t>(params.cur_M) * max_gate_dim * 2ULL) : 0ULL;
        const uint64_t off_attn_out = alloc_a(static_cast<uint64_t>(params.cur_M) * std::max(max_q_dim, H) * 2ULL);
        const uint64_t off_proj_tmp = alloc_a(static_cast<uint64_t>(params.cur_M) * H * 2ULL);
        const uint64_t off_conv_tmp =
            any_parallel_shortconv ? alloc_a(static_cast<uint64_t>(params.cur_M) * H * 2ULL) : 0ULL;
        const uint64_t off_ffn_act = alloc_a(static_cast<uint64_t>(params.cur_M) * max_ffn * 2ULL);
        const uint64_t act_total = acur;

        uint64_t rmcur = 0;
        auto alloc_rm = [&](uint64_t b) { uint64_t a = rmcur; rmcur = align_up(rmcur + b, 256ULL); return a; };
        std::vector<uint64_t> cos_offs(domains.size(), 0ULL);
        std::vector<uint64_t> sin_offs(domains.size(), 0ULL);
        std::vector<uint64_t> mask_offs(domains.size(), 0ULL);
        for (size_t d = 0; d < domains.size(); ++d) {
            const uint64_t cs_b = static_cast<uint64_t>(params.cur_M) * (domains[d].rotary_dim / 2u) * sizeof(float);
            cos_offs[d] = alloc_rm(cs_b);
            sin_offs[d] = alloc_rm(cs_b);
            mask_offs[d] = alloc_rm(static_cast<uint64_t>(params.cur_M) * params.dom_kv_buckets[d] * sizeof(float));
        }
        const uint64_t rm_total = std::max<uint64_t>(4096ULL, align_up(rmcur, 4096ULL));

        MultiCoreCmdBuffer cmd(rt->topology());
        uint16_t msg = 0x18;
        auto next_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        cmd.emit_all_cores_barrier(next_msg());

        // Optional input embd_norm on NPU (weighted or weightless; skipped if already run in prefix)
        if (apply_embd_norm_on_npu && g.has_embd_norm) {
            RmsNormConfig en;
            en.M = params.cur_M;
            en.hidden = H;
            en.eps = g.embd_norm_eps;
            en.has_weight = (g.embd_norm_w != nullptr);
            en.tag_input = kTagActNeuron;
            if (g.embd_norm_w != nullptr) {
                if (g.embd_norm_w->buffer != wbuf0_hdl) return nullptr;
                en.tag_weight = kTagLayerWeights;
                en.offset_weight = wbuf0->offset_of(g.embd_norm_w);
            }
            en.tag_output = kTagActNeuron;
            en.offset_input = off_hidden;
            en.offset_output = off_hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, en);
        }

        for (size_t li = 0; li < g.layers.size(); ++li) {
            const auto& l = g.layers[li];

            // Pre-Attention / Pre-Operator RMSNorm
            {
                RmsNormConfig rn;
                rn.M = params.cur_M;
                rn.hidden = H;
                rn.eps = l.attn_norm_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.tag_weight = kTagLayerWeights;
                rn.tag_output = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.offset_weight = wbuf0->offset_of(l.attn_norm_w);
                rn.offset_output = off_norm;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            }

            if (l.is_shortconv) {
                // 1. in_proj: [cur_M, H] -> [cur_M, 3*H]
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_in_proj, nullptr, params.cur_M,
                                       kTagActNeuron, off_norm, kTagActNeuron, off_bcx,
                                       kTagLayerWeights, msg, true)) {
                    return nullptr;
                }
                // 2. Gated Causal Short Convolution core (single-stream or batched B=2..8 via contiguous slots!)
                GatedShortConvConfig sc;
                sc.hidden = H;
                sc.conv_kernel = l.shortconv_kernel;
                sc.n_seqs = params.sc_n_seqs;
                sc.n_seq_tokens = params.cur_M / std::max<uint32_t>(1u, params.sc_n_seqs);
                sc.has_state = (l.shortconv_states_all != nullptr);
                sc.tag_act = kTagActNeuron;
                sc.offset_bcx = off_bcx;
                sc.offset_out = off_attn_out;
                sc.tag_weights = 16u;
                sc.offset_conv_w = sc_w_layer_offs[li];
                sc.conv_w_role = PatchRole::None;
                sc.tag_conv_state = kTagGdnConvState;
                if (l.shortconv_states_all && rec_buf) {
                    const uint64_t slot_stride = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                    sc.offset_conv_state = rec_buf->offset_of(l.shortconv_states_all);
                    sc.conv_state_slot_stride = slot_stride;
                }
                sc.conv_state_role = PatchRole::None;
                sc.emit_end_barrier = true;
                sc.barrier_msg_id = next_msg();
                emit_gated_shortconv_4core(cmd, sc);

                // 3. out_proj: [cur_M, H] -> [cur_M, H]
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_out_proj, nullptr, params.cur_M,
                                       kTagActNeuron, off_attn_out, kTagActNeuron, off_proj_tmp,
                                       kTagLayerWeights, msg, true)) {
                    return nullptr;
                }
            } else {
                // Standard GQA Full / Sliding-Window Attention layer (with optional per-head/full attn_gate!)
                const size_t di = static_cast<size_t>(layer_dom[li]);
                const auto& dm = domains[di];
                const uint8_t kv_r_tag = kDomKvReadTag[di];
                const uint8_t kv_w_tag = is_m1_decode ? kDomKvWriteTag[di] : kDomKvReadTag[di];
                const bool has_sep_gate = (l.attn_output_gate && l.attn_gate_w != nullptr);
                const uint32_t gate_dim = l.attn_output_gate_per_head ? l.n_heads : (l.n_heads * l.head_dim);

                // Q, K, V (+ optional separate attn_gate) projections.
                // Value-residual anchor layer writes V directly to off_v0 (zero copy!).
                const uint64_t v_buf_off = l.is_value_residual_anchor ? off_v0 : off_v;
                RepackedTensorInfo qm{}, km{}, vm{}, gm_attn{};
                BufferContext *qb = nullptr, *kb = nullptr, *vb = nullptr, *gb_attn = nullptr;
                const bool can_multi =
                    ctx.opt_multi_proj && !l.wqkv &&
                    resolve_weight_meta(l.wq, qb, qm) && qb == wbuf0 &&
                    resolve_weight_meta(l.wk, kb, km) && kb == wbuf0 &&
                    resolve_weight_meta(l.wv, vb, vm) && vb == wbuf0 &&
                    (!has_sep_gate || (resolve_weight_meta(l.attn_gate_w, gb_attn, gm_attn) && gb_attn == wbuf0));
                if (can_multi) {
                    Dq2MultiMatMulConfig mm;
                    mm.M = params.cur_M;
                    mm.K = H;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = off_norm;
                    mm.allow_k_outer_resident_y = ctx.opt_k_outer;
                    mm.emit_barriers = false;
                    auto make_spec = [&](uint32_t N, const RepackedTensorInfo& ri, uint64_t out_off,
                                         const ggml_tensor* bias_t) {
                        Dq2MultiProjSpec sp;
                        sp.N = N;
                        sp.group_size = ri.group_size;
                        sp.weight_bits = ri.weight_bits;
                        sp.sym_zp_bf16 = ri.sym_zp_bf16;
                        sp.tag_output = kTagActNeuron;
                        sp.offset_output = out_off;
                        sp.tag_weight = kTagLayerWeights;
                        sp.tag_scale_zp = kTagLayerWeights;
                        sp.offset_weight = ri.w_offset;
                        sp.offset_scale_zp = ri.q_offset;
                        if (bias_t != nullptr) {
                            sp.has_bias = true;
                            sp.tag_bias = kTagLayerWeights;
                            sp.offset_bias = wbuf0->offset_of(bias_t);
                        }
                        return sp;
                    };
                    mm.projs.push_back(make_spec(l.n_heads * l.head_dim, qm, off_q, l.wq_b));
                    mm.projs.push_back(make_spec(l.n_kv_heads * l.head_dim, km, off_k, l.wk_b));
                    mm.projs.push_back(make_spec(l.n_kv_heads * l.head_dim, vm, v_buf_off, l.wv_b));
                    if (has_sep_gate) {
                        mm.projs.push_back(make_spec(gate_dim, gm_attn, off_attn_gate, l.attn_gate_b));
                    }
                    emit_dq2_multi_matmul_4core(cmd, mm);
                    cmd.emit_all_cores_barrier(next_msg());
                } else {
                    if (l.wqkv != nullptr) return nullptr;
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wq, l.wq_b, params.cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, off_q, kTagLayerWeights, msg, false) ||
                        !emit_bidir_linear(cmd, wbuf0, *rt, l.wk, l.wk_b, params.cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, off_k, kTagLayerWeights, msg, false) ||
                        !emit_bidir_linear(cmd, wbuf0, *rt, l.wv, l.wv_b, params.cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, v_buf_off, kTagLayerWeights, msg,
                                           !has_sep_gate)) {
                        return nullptr;
                    }
                    if (has_sep_gate &&
                        !emit_bidir_linear(cmd, wbuf0, *rt, l.attn_gate_w, l.attn_gate_b, params.cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, off_attn_gate,
                                           kTagLayerWeights, msg, true)) {
                        return nullptr;
                    }
                }

                // Optional cross-layer gated Value Residual: v' = gate * v + mix @ v0
                if (l.has_value_residual) {
                    Bf16MatMulConfig zm;
                    zm.M = params.cur_M;
                    zm.K = H;
                    zm.N = vres_z_padded_dims[li];
                    zm.tag_input = kTagActNeuron;
                    zm.tag_output = kTagActNeuron;
                    zm.tag_weight = 16u;
                    zm.offset_input = off_norm;
                    zm.offset_output = off_vres_z;
                    zm.offset_weight = vres_z_layer_offs[li];
                    zm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, zm);
                    cmd.emit_all_cores_barrier(next_msg());

                    ValueResidualConfig vr;
                    vr.M = params.cur_M;
                    vr.n_kv = l.n_kv_heads;
                    vr.n_kv_0 = v0_n_kv;
                    vr.head_dim = l.head_dim;
                    vr.z_stride = vres_z_padded_dims[li];
                    vr.z_scale = l.value_res_z_scale;
                    vr.gate_scale = l.value_res_gate_scale;
                    vr.tag_act = kTagActNeuron;
                    vr.offset_v_in = v_buf_off;
                    vr.offset_v0 = off_v0;
                    vr.offset_z = off_vres_z;
                    vr.offset_v_out = v_buf_off;
                    vr.tag_lambda = kTagLayerWeights;
                    vr.offset_lambda = wbuf0->offset_of(l.value_res_lambda_w);
                    vr.emit_end_barrier = true;
                    vr.barrier_msg_id = next_msg();
                    emit_value_residual_4core(cmd, vr);
                }

                // GQA FlashAttention (supports per-domain kv_bucket, per-head attn_sinks, attn_gate, and B=1..8 CB decode!)
                GqaAttentionConfig ga;
                ga.M = params.cur_M;
                ga.kv_bucket = params.dom_kv_buckets[di];
                ga.max_seq = dm.max_seq;
                ga.n_heads = l.n_heads;
                ga.n_kv_heads = l.n_kv_heads;
                ga.head_dim = l.head_dim;
                ga.rotary_dim = dm.rotary_dim;
                ga.rope_interleaved = ((l.rope.mode & GGML_ROPE_TYPE_NEOX) == 0);
                ga.attn_scale = l.attn_scale;
                ga.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
                ga.qk_norm_post_rope = l.qk_norm_post_rope;
                ga.has_v_norm = l.has_v_norm;
                ga.v_norm_eps = l.v_norm_eps;
                ga.rms_eps = l.qk_norm_eps;
                ga.has_attn_sinks = (l.attn_sinks != nullptr);
                ga.tag_attn_sinks = kTagLayerWeights;
                if (ga.has_attn_sinks) {
                    if (l.attn_sinks->buffer != wbuf0_hdl) return nullptr;
                    ga.offset_attn_sinks = wbuf0->offset_of(l.attn_sinks);
                }
                ga.attn_output_gate = l.attn_output_gate;
                ga.attn_output_gate_separate = has_sep_gate;
                ga.attn_output_gate_per_head = (l.attn_output_gate && l.attn_output_gate_per_head);
                ga.n_streams = params.batched_decode ? params.cur_M : 1u;
                ga.per_token_kv_write = params.batched_decode;
                ga.per_stream_kv_read = false;
                ga.kv_read_stream_stride =
                    (params.batched_decode && dm.n_kv_streams > 1u) ? dm.kv_stream_bytes : 0ULL;
                ga.kv_write_runs = params.dom_runs[di];
                ga.tag_q = kTagActNeuron;
                ga.tag_k = kTagActNeuron;
                ga.tag_v = kTagActNeuron;
                ga.tag_out = kTagActNeuron;
                ga.offset_q = off_q;
                ga.offset_k = off_k;
                ga.offset_v = v_buf_off;
                ga.offset_attn_gate = off_attn_gate;
                ga.offset_out = off_attn_out;
                ga.tag_qk_norm_w = kTagLayerWeights;
                if (ga.has_qk_norm) {
                    ga.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                    ga.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                }
                ga.tag_kv_k_read = kv_r_tag;
                ga.tag_kv_v_read = kv_r_tag;
                ga.tag_kv_k_write = kv_w_tag;
                ga.tag_kv_v_write = kv_w_tag;
                const uint64_t k_base_off = dm.kv_buf->offset_of(l.k_cache);
                const uint64_t v_base_off = dm.kv_buf->offset_of(l.v_cache);
                ga.offset_kv_k_read = k_base_off;
                ga.offset_kv_v_read = v_base_off;
                if (params.batched_decode) {
                    ga.offset_kv_k_write = k_base_off;
                    ga.offset_kv_v_write = v_base_off;
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        ga.kv_write_tags[s] = kDomUnifiedWriteTags[di][s];
                        ga.kv_write_sub256_offs[s] = params.dom_sub256_offs[di][s];
                    }
                } else {
                    ga.offset_kv_k_write = k_base_off + params.dom_sub256_offs[di][0];
                    ga.offset_kv_v_write = v_base_off + params.dom_sub256_offs[di][0];
                }
                ga.tag_rope_mask = kTagRopeMask;
                ga.offset_rope_cos = cos_offs[di];
                ga.offset_rope_sin = sin_offs[di];
                ga.offset_attn_mask = mask_offs[di];
                ga.emit_end_barrier = true;
                ga.kv_ready_msg_id = next_msg();
                ga.barrier_msg_id = next_msg();
                emit_gqa_attention_4core(cmd, ga);

                // O projection -> off_proj_tmp
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wo, l.wo_b, params.cur_M,
                                       kTagActNeuron, off_attn_out, kTagActNeuron, off_proj_tmp,
                                       kTagLayerWeights, msg, true)) {
                    return nullptr;
                }

                // Optional parallel Gated ShortConv branch + channel-wise lerp(y_conv, y_attn, local_mix_w)
                if (l.has_parallel_shortconv) {
                    if (!l.local_mix_w || l.local_mix_w->buffer != wbuf0_hdl) return nullptr;
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_in_proj, nullptr, params.cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, off_bcx,
                                           kTagLayerWeights, msg, true)) {
                        return nullptr;
                    }
                    GatedShortConvConfig sc;
                    sc.hidden = H;
                    sc.conv_kernel = l.shortconv_kernel;
                    sc.n_seqs = params.sc_n_seqs;
                    sc.n_seq_tokens = params.cur_M / std::max<uint32_t>(1u, params.sc_n_seqs);
                    sc.has_state = (l.shortconv_states_all != nullptr);
                    sc.tag_act = kTagActNeuron;
                    sc.offset_bcx = off_bcx;
                    sc.offset_out = off_attn_out;
                    sc.tag_weights = 16u;
                    sc.offset_conv_w = sc_w_layer_offs[li];
                    sc.conv_w_role = PatchRole::None;
                    sc.tag_conv_state = kTagGdnConvState;
                    if (l.shortconv_states_all && rec_buf) {
                        const uint64_t slot_stride = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                        sc.offset_conv_state = rec_buf->offset_of(l.shortconv_states_all);
                        sc.conv_state_slot_stride = slot_stride;
                    }
                    sc.conv_state_role = PatchRole::None;
                    sc.emit_end_barrier = true;
                    sc.barrier_msg_id = next_msg();
                    emit_gated_shortconv_4core(cmd, sc);

                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_out_proj, nullptr, params.cur_M,
                                           kTagActNeuron, off_attn_out, kTagActNeuron, off_conv_tmp,
                                           kTagLayerWeights, msg, true)) {
                        return nullptr;
                    }

                    LocalMixLerpConfig lm_cfg;
                    lm_cfg.M = params.cur_M;
                    lm_cfg.hidden = H;
                    lm_cfg.tag_act = kTagActNeuron;
                    lm_cfg.offset_y_attn = off_proj_tmp;
                    lm_cfg.offset_y_conv = off_conv_tmp;
                    lm_cfg.offset_out = off_proj_tmp;
                    lm_cfg.tag_weights = kTagLayerWeights;
                    lm_cfg.offset_mix_w = wbuf0->offset_of(l.local_mix_w);
                    lm_cfg.emit_end_barrier = true;
                    lm_cfg.barrier_msg_id = next_msg();
                    emit_local_mix_lerp_4core(cmd, lm_cfg);
                }
            }

            // Optional post-attention RMSNorm (sandwich)
            if (l.attn_post_norm_w) {
                RmsNormConfig pn;
                pn.M = params.cur_M; pn.hidden = H; pn.eps = l.attn_post_norm_eps;
                pn.tag_input = kTagActNeuron; pn.tag_weight = kTagLayerWeights; pn.tag_output = kTagActNeuron;
                pn.offset_input = off_proj_tmp; pn.offset_weight = wbuf0->offset_of(l.attn_post_norm_w);
                pn.offset_output = off_proj_tmp; pn.emit_end_barrier = true; pn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, pn);
            }

            // Fused ResidualAdd 1 + Pre-FFN RMSNorm
            {
                ResidualRmsNormConfig rr;
                rr.M = params.cur_M;
                rr.hidden = H;
                rr.eps = l.ffn_norm_eps;
                rr.scale_a = l.attn_res_scale;
                rr.scale_b = l.attn_branch_scale;
                rr.tag_a = kTagActNeuron;
                rr.tag_b = kTagActNeuron;
                rr.tag_weight = kTagLayerWeights;
                rr.tag_hidden_out = kTagActNeuron;
                rr.tag_norm_out = kTagActNeuron;
                rr.offset_a = off_hidden;
                rr.offset_b = off_proj_tmp;
                rr.offset_weight = wbuf0->offset_of(l.ffn_norm_w);
                rr.offset_hidden_out = off_hidden;
                rr.offset_norm_out = off_norm;
                rr.emit_end_barrier = true;
                rr.barrier_msg_id = next_msg();
                emit_residual_rmsnorm_4core(cmd, rr);
            }

            // Dense GLU FFN (fused in-LMEM gate+up+act -> down)
            {
                RepackedTensorInfo gm{}, um{};
                BufferContext *gb = nullptr, *ub = nullptr;
                if (!resolve_weight_meta(l.w_gate, gb, gm) || gb != wbuf0 ||
                    !resolve_weight_meta(l.w_up, ub, um) || ub != wbuf0) {
                    return nullptr;
                }
                Dq2FusedSwiGluConfig fg;
                fg.M = params.cur_M; fg.K = H; fg.N = l.ffn_size;
                fg.group_size = gm.group_size;
                fg.gate_bits = gm.weight_bits; fg.up_bits = um.weight_bits;
                fg.act = l.ffn_glu_act;
                fg.gate_sym_zp_bf16 = gm.sym_zp_bf16; fg.up_sym_zp_bf16 = um.sym_zp_bf16;
                fg.tag_input = kTagActNeuron; fg.tag_output = kTagActNeuron;
                fg.tag_weight = kTagLayerWeights; fg.tag_scale_zp = kTagLayerWeights;
                fg.offset_input = off_norm; fg.offset_output = off_ffn_act;
                fg.offset_gate_w = gm.w_offset; fg.offset_gate_q = gm.q_offset;
                fg.offset_up_w = um.w_offset; fg.offset_up_q = um.q_offset;
                fg.emit_barriers = false;
                emit_dq2_fused_swiglu_4core(cmd, fg);
                cmd.emit_all_cores_barrier(next_msg());
            }
            if (!emit_bidir_linear(cmd, wbuf0, *rt, l.w_down, nullptr, params.cur_M,
                                   kTagActNeuron, off_ffn_act, kTagActNeuron, off_proj_tmp,
                                   kTagLayerWeights, msg, true)) {
                return nullptr;
            }

            if (l.ffn_post_norm_w) {
                RmsNormConfig pn;
                pn.M = params.cur_M; pn.hidden = H; pn.eps = l.ffn_post_norm_eps;
                pn.tag_input = kTagActNeuron; pn.tag_weight = kTagLayerWeights; pn.tag_output = kTagActNeuron;
                pn.offset_input = off_proj_tmp; pn.offset_weight = wbuf0->offset_of(l.ffn_post_norm_w);
                pn.offset_output = off_proj_tmp; pn.emit_end_barrier = true; pn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, pn);
            }

            // Residual Add 2
            {
                ResidualAddConfig ra;
                ra.M = params.cur_M; ra.hidden = H;
                ra.scale_a = l.ffn_res_scale; ra.scale_b = l.ffn_branch_scale;
                ra.tag_a = kTagActNeuron; ra.tag_b = kTagActNeuron; ra.tag_output = kTagActNeuron;
                ra.offset_a = off_hidden; ra.offset_b = off_proj_tmp; ra.offset_output = off_hidden;
                ra.emit_end_barrier = true; ra.barrier_msg_id = next_msg();
                emit_residual_add_4core(cmd, ra);
            }
        }

        // Optional Output Head fused into the SAME single launch!
        uint64_t logits_b = 0;
        if (params.fuse_head_here && g.has_output_norm && g.has_lm_head && params.head_M > 0) {
            const uint64_t head_in_off = off_hidden + static_cast<uint64_t>(params.head_row_start) * H * 2ULL;
            RmsNormConfig on;
            on.M = params.head_M; on.hidden = H; on.eps = g.output_norm_eps;
            on.has_weight = true;
            on.weight_scale = g.logit_scale; // Fold linear logit_scale into output_norm cleanly!
            on.tag_input = kTagActNeuron;
            on.tag_weight = (g.output_norm_w->buffer == wbuf0_hdl) ? kTagLayerWeights : kTagHeadWeights;
            on.tag_output = kTagActNeuron;
            on.offset_input = head_in_off;
            on.offset_weight = (g.output_norm_w->buffer == wbuf0_hdl)
                                   ? wbuf0->offset_of(g.output_norm_w)
                                   : head_buf->offset_of(g.output_norm_w);
            on.offset_output = off_norm;
            on.emit_end_barrier = true;
            on.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, on);

            if (lm_head_bf16) {
                Bf16MatMulConfig lm;
                lm.M = params.head_M; lm.K = H; lm.N = g.vocab_size;
                lm.tag_input = kTagActNeuron;
                lm.tag_output = kTagLogitsOut;
                lm.tag_weight = kTagHeadWeights;
                lm.offset_input = off_norm;
                lm.offset_output = 0ULL;
                lm.offset_weight = lm_meta.w_offset;
                lm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, lm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = params.head_M; lm.K = H; lm.N = g.vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron;
                lm.tag_output = kTagLogitsOut;
                lm.tag_weight = kTagHeadWeights;
                lm.tag_scale_zp = kTagHeadWeights;
                lm.offset_input = off_norm;
                lm.offset_output = 0ULL;
                lm.offset_weight = lm_meta.w_offset;
                lm.offset_scale_zp = lm_meta.q_offset;
                lm.allow_k_outer_resident_y = ctx.opt_k_outer;
                lm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, lm);
            }
            if (g.logit_softcap > 0.0f) {
                cmd.emit_all_cores_barrier(next_msg());
                LogitSoftcapConfig sc;
                sc.M = params.head_M; sc.N = g.vocab_size; sc.cap = g.logit_softcap;
                sc.tag_input = kTagLogitsOut; sc.tag_output = kTagLogitsOut;
                sc.emit_end_barrier = true; sc.barrier_msg_id = next_msg();
                emit_logit_softcap_4core(cmd, sc);
            } else {
                cmd.emit_all_cores_barrier(next_msg());
            }
            logits_b = align_up(static_cast<uint64_t>(params.head_M) * g.vocab_size * 2ULL, 4096ULL);
        }

        cmd.finalize();
        CachedShortConvLlmPlan plan;
        plan.key = pkey;
        plan.M = params.cur_M;
        plan.sc_n_seqs = params.sc_n_seqs;
        plan.batched_decode = params.batched_decode;
        plan.dom_kv_buckets = params.dom_kv_buckets;
        plan.dom_kv_read_strides = want_strides;
        plan.dom_runs = params.dom_runs;
        plan.dom_sub256_offs = params.dom_sub256_offs;
        plan.num_cores = num_cores;
        plan.core_start = core_start;
        plan.includes_head = params.fuse_head_here;
        plan.apply_embd_norm = apply_embd_norm_on_npu;
        plan.head_M = params.head_M;
        plan.head_row_start = params.head_row_start;
        plan.act_total_bytes = act_total;
        plan.off_hidden = off_hidden;
        plan.off_norm = off_norm;
        plan.rm_total_bytes = rm_total;
        plan.dom_cos_offs = std::move(cos_offs);
        plan.dom_sin_offs = std::move(sin_offs);
        plan.dom_mask_offs = std::move(mask_offs);
        plan.logits_bytes = logits_b;
        plan.cmd = rt->upload_cmd_buffer(cmd);
        it = cache.emplace(pkey, std::move(plan)).first;
        ctx.shortconv_lru.push_back(pkey);
    }
    return &it->second;
}

} // namespace cv84x6::backend
