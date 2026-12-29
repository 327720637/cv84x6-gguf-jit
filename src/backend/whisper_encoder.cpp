#include "whisper_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "half_pair.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/jit_tdnn.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

// ============================================================================
// Executor 1: Conv1D Stem (2x Conv1D + Bias + GELU on 1/2/4-core NPU)
// ============================================================================

ggml_status execute_matched_conv1d_stem(BackendContext& ctx, const MatchedConv1dStemGraph& g) {
    if (g.stages.empty() || !g.input_tensor || !g.output_tensor) return GGML_STATUS_FAILED;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.stages[0].weight->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& s : g.stages) {
        if (s.weight->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (s.bias && s.bias->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }

    auto& ws = get_whisper_state(ctx);

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = ws.conv_plans.find(pkey);
    if (it == ws.conv_plans.end()) {
        WhisperConvPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.stage0_padding = g.stages[0].padding;
        plan.stage0_c_in = g.stages[0].in_channels;
        plan.stage0_c_in_pad = align_up(g.stages[0].in_channels, 16u);
        plan.stage0_l_in = g.stages[0].in_len;
        plan.out_len = g.stages.back().out_len;
        plan.out_c = g.stages.back().out_channels;
        plan.out_c_pad = align_up(plan.out_c, 16u);

        // Pack all stage weights [K_w, C_out_pad, C_in_pad] BF16 into one ION slab
        std::vector<std::vector<uint16_t>> packed_w(g.stages.size());
        uint64_t w_total = 0;
        plan.stages.resize(g.stages.size());
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            const uint32_t cin_p = align_up(s.in_channels, 16u);
            const uint32_t cout_p = align_up(s.out_channels, 16u);
            plan.stages[i].C_in_pad = cin_p;
            plan.stages[i].C_out_pad = cout_p;
            const size_t raw_bytes = ggml_nbytes(s.weight);
            std::vector<uint8_t> raw(raw_bytes);
            wbuf->read_raw(wbuf->offset_of(s.weight), raw.data(), raw_bytes);
            if (s.weight->type == GGML_TYPE_F16) {
                packed_w[i] = pack_conv1d_weight_f16_to_bf16(
                    reinterpret_cast<const uint16_t*>(raw.data()),
                    s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            } else if (s.weight->type == GGML_TYPE_F32) {
                packed_w[i] = pack_conv1d_weight_f32_to_bf16(
                    reinterpret_cast<const float*>(raw.data()),
                    s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            } else {
                // BF16 source: unpack via bf16_to_f32 -> pack
                const auto* src_bf = reinterpret_cast<const uint16_t*>(raw.data());
                std::vector<float> tmp_f32(raw_bytes / 2u);
                bf16_to_f32_vec(src_bf, tmp_f32.data(), tmp_f32.size());
                packed_w[i] = pack_conv1d_weight_f32_to_bf16(
                    tmp_f32.data(), s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            }
            w_total = align_up_sz(static_cast<size_t>(w_total), 256u);
            plan.stages[i].w_offset = w_total;
            w_total += packed_w[i].size() * sizeof(uint16_t);
        }
        w_total = align_up_sz(static_cast<size_t>(std::max<uint64_t>(w_total, 4096ULL)), 4096u);
        plan.weights_ion = rt->alloc_ion(static_cast<size_t>(w_total));
        for (size_t i = 0; i < g.stages.size(); ++i) {
            plan.weights_ion.upload(packed_w[i].data(), packed_w[i].size() * sizeof(uint16_t),
                                    plan.stages[i].w_offset);
        }

        // Plan activation buffers in act_ion: one padded buffer per stage + final CL transpose buffer
        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        std::vector<uint64_t> buf_offs(g.stages.size() + 1u, 0ULL);
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            uint32_t l_out = 0, pad_r = 0, l_pad = 0;
            plan_conv1d_input_padding(s.in_len, s.kernel_size, s.stride, s.padding, s.dilation,
                                      l_out, pad_r, l_pad);
            buf_offs[i] = alloc_bf16(static_cast<uint64_t>(l_pad) * plan.stages[i].C_in_pad);
        }
        buf_offs[g.stages.size()] = alloc_bf16(static_cast<uint64_t>(plan.out_len) * plan.out_c_pad);
        plan.off_x0_pad = buf_offs[0];
        plan.off_out_lc = buf_offs[g.stages.size()];
        plan.off_out_cl = alloc_bf16(static_cast<uint64_t>(plan.out_c_pad) * plan.out_len);
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(act_cur, 4096ULL)));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            Conv1dConfig cc;
            cc.L_in = s.in_len;
            cc.C_in = plan.stages[i].C_in_pad;
            cc.C_out = plan.stages[i].C_out_pad;
            cc.kernel_size = s.kernel_size;
            cc.stride = s.stride;
            cc.padding = s.padding;
            cc.dilation = s.dilation;
            cc.tag_input = kTagActNeuron;
            cc.offset_input = buf_offs[i];
            cc.tag_output = kTagActNeuron;
            cc.offset_output = buf_offs[i + 1u];
            cc.out_row_offset = (i + 1u < g.stages.size()) ? g.stages[i + 1u].padding : 0u;
            cc.tag_weight = kTagWhisperPackW;
            cc.offset_weight = plan.stages[i].w_offset;
            cc.has_bias = (s.bias != nullptr);
            cc.tag_bias = kTagLayerWeights;
            cc.offset_bias = s.bias ? wbuf->offset_of(s.bias) : 0ULL;
            cc.post_act = s.has_gelu
                              ? (s.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh)
                              : MatMulPostAct::None;
            cc.auto_zero_pad_rows = true;
            cc.emit_barriers = false;
            emit_conv1d_4core(cmd, cc);
            cmd.emit_all_cores_barrier(0x18);
        }

        // Also transpose final [L_out, C_out_pad] -> [C_out_pad, L_out] on NPU for GGML embd_conv output!
        Transpose2dBf16Config tc;
        tc.rows = plan.out_len;
        tc.cols = plan.out_c_pad;
        tc.tag_input = kTagActNeuron;
        tc.offset_input = plan.off_out_lc;
        tc.tag_output = kTagActNeuron;
        tc.offset_output = plan.off_out_cl;
        tc.emit_end_barrier = true;
        tc.barrier_msg_id = 0x18;
        emit_transpose_2d_4core(cmd, tc);

        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = ws.conv_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Read mel input [C_in, L_in] F32 (ne[0]=L_in, ne[1]=C_in) -> transpose to [L_in, C_in_pad] BF16
    std::vector<float> mel_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
    const uint32_t L_in = plan.stage0_l_in;
    const uint32_t C_in = plan.stage0_c_in;
    const uint32_t C_in_pad = plan.stage0_c_in_pad;
    std::vector<uint16_t> x0_bf16(static_cast<size_t>(L_in) * C_in_pad, 0u);
    for (uint32_t c = 0; c < C_in; ++c) {
        const float* src_row = mel_f32.data() + static_cast<size_t>(c) * L_in;
        for (uint32_t t = 0; t < L_in; ++t) {
            x0_bf16[static_cast<size_t>(t) * C_in_pad + c] = f32_to_bf16(src_row[t]);
        }
    }
    const uint64_t x0_data_off = plan.off_x0_pad +
                                 static_cast<uint64_t>(plan.stage0_padding) * C_in_pad * sizeof(uint16_t);
    plan.act_ion.upload(x0_bf16.data(), x0_bf16.size() * sizeof(uint16_t), x0_data_off);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan.weights_ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    // Write channel-major F32 output [C_out, L_out] into GGML output tensor
    const size_t cl_elems = static_cast<size_t>(plan.out_c) * plan.out_len;
    std::vector<uint16_t> out_bf16(cl_elems);
    plan.act_ion.download(out_bf16.data(), cl_elems * sizeof(uint16_t), plan.off_out_cl);
    std::vector<float> out_f32(cl_elems);
    bf16_to_f32_vec(out_bf16.data(), out_f32.data(), cl_elems);
    store_f32_to_tensor(g.output_tensor, out_f32);

    // Record zero-copy handoff signature for the immediately following encoder graph
    ws.last_conv_out_ptr = g.output_tensor->data;
    ws.last_conv_out_sig = whisper_vec_signature(out_f32.data(), cl_elems);
    ws.last_conv_plan_key = pkey;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Executor 2: Bidirectional Audio Transformer Encoder (1-Launch 1/2/4-core)
// ============================================================================

ggml_status execute_matched_audio_encoder(BackendContext& ctx, const MatchedAudioEncoderGraph& g) {
    if (g.layers.empty() || !g.input_tensor || !g.output_tensor) return GGML_STATUS_FAILED;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].ln1_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& ly : g.layers) {
        if (ly.ln1_w->buffer != w_ggml_buf || ly.q_w->buffer != w_ggml_buf ||
            ly.k_w->buffer != w_ggml_buf || ly.v_w->buffer != w_ggml_buf ||
            ly.o_w->buffer != w_ggml_buf || ly.ln2_w->buffer != w_ggml_buf ||
            ly.fc1_w->buffer != w_ggml_buf || ly.fc2_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
    }
    if (g.pos_embd && g.pos_embd->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    if (g.final_ln_w && g.final_ln_w->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    for (const auto& st : g.conv1d_stem) {
        if (!st.weight || st.weight->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (st.bias && st.bias->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }
    if (g.conv2d_stem.valid) {
        if (!g.conv2d_stem.proj_w || g.conv2d_stem.proj_w->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (g.conv2d_stem.proj_b && g.conv2d_stem.proj_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        for (const auto& st : g.conv2d_stem.stages) {
            if (!st.weight || st.weight->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
            if (st.bias && st.bias->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        }
    }
    if (g.mlp_head.valid) {
        if (!g.mlp_head.fc1_w || g.mlp_head.fc1_w->buffer != w_ggml_buf ||
            !g.mlp_head.fc2_w || g.mlp_head.fc2_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
        if (g.mlp_head.fc1_b && g.mlp_head.fc1_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (g.mlp_head.fc2_b && g.mlp_head.fc2_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }

    auto& ws = get_whisper_state(ctx);

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = ws.enc_plans.find(pkey);
    if (it == ws.enc_plans.end()) {
        WhisperEncPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.has_conv1d_stem = !g.conv1d_stem.empty();
        plan.has_conv2d_stem = g.conv2d_stem.valid;
        plan.has_mlp_head = g.mlp_head.valid;
        plan.S = g.S;
        plan.H = g.hidden_size;
        plan.out_dim = g.mlp_head.valid ? g.mlp_head.out_size : g.hidden_size;
        if (g.avg_pool.valid) {
            plan.avg_pool_k = g.avg_pool.kernel;
            plan.avg_pool_s = g.avg_pool.stride;
            plan.avg_pool_out = g.avg_pool.out_tokens;
        }

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 6u + 3u);
        if (g.conv2d_stem.valid) {
            wreqs.push_back({g.conv2d_stem.proj_w, 0});
        }
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.q_w, 0});
            wreqs.push_back({ly.k_w, 0});
            wreqs.push_back({ly.v_w, 0});
            wreqs.push_back({ly.o_w, 0});
            wreqs.push_back({ly.fc1_w, 0});
            wreqs.push_back({ly.fc2_w, 0});
        }
        if (g.mlp_head.valid) {
            wreqs.push_back({g.mlp_head.fc1_w, 0});
            wreqs.push_back({g.mlp_head.fc2_w, 0});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        // Pack optional inline Conv1D stem weights into conv1d_w_ion
        struct PackedConv1dStemStage {
            uint64_t w_offset = 0;
            uint32_t C_in_pad = 0;
            uint32_t C_out_pad = 0;
        };
        std::vector<PackedConv1dStemStage> conv1d_stages;
        if (!g.conv1d_stem.empty()) {
            plan.conv1d_pad0 = g.conv1d_stem[0].padding;
            plan.conv1d_c_in = g.conv1d_stem[0].in_channels;
            plan.conv1d_c_in_pad = align_up(g.conv1d_stem[0].in_channels, 16u);
            plan.conv1d_l_in = g.conv1d_stem[0].in_len;
            conv1d_stages.resize(g.conv1d_stem.size());
            std::vector<std::vector<uint16_t>> packed_c1w(g.conv1d_stem.size());
            uint64_t c1w_total = 0;
            for (size_t i = 0; i < g.conv1d_stem.size(); ++i) {
                const auto& s = g.conv1d_stem[i];
                const uint32_t cin_p = align_up(s.in_channels, 16u);
                const uint32_t cout_p = align_up(s.out_channels, 16u);
                conv1d_stages[i].C_in_pad = cin_p;
                conv1d_stages[i].C_out_pad = cout_p;
                const size_t raw_bytes = ggml_nbytes(s.weight);
                std::vector<uint8_t> raw(raw_bytes);
                wbuf->read_raw(wbuf->offset_of(s.weight), raw.data(), raw_bytes);
                if (s.weight->type == GGML_TYPE_F16) {
                    packed_c1w[i] = pack_conv1d_weight_f16_to_bf16(
                        reinterpret_cast<const uint16_t*>(raw.data()),
                        s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
                } else if (s.weight->type == GGML_TYPE_F32) {
                    packed_c1w[i] = pack_conv1d_weight_f32_to_bf16(
                        reinterpret_cast<const float*>(raw.data()),
                        s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
                } else {
                    std::vector<float> tmp_f32(raw_bytes / 2u);
                    bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), tmp_f32.data(), tmp_f32.size());
                    packed_c1w[i] = pack_conv1d_weight_f32_to_bf16(
                        tmp_f32.data(), s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
                }
                c1w_total = align_up_sz(static_cast<size_t>(c1w_total), 256u);
                conv1d_stages[i].w_offset = c1w_total;
                c1w_total += packed_c1w[i].size() * sizeof(uint16_t);
            }
            c1w_total = align_up_sz(static_cast<size_t>(std::max<uint64_t>(c1w_total, 4096ULL)), 4096u);
            plan.conv1d_w_ion = rt->alloc_ion(static_cast<size_t>(c1w_total));
            for (size_t i = 0; i < g.conv1d_stem.size(); ++i) {
                plan.conv1d_w_ion.upload(packed_c1w[i].data(), packed_c1w[i].size() * sizeof(uint16_t),
                                         conv1d_stages[i].w_offset);
            }
        }

        // Pack optional chunked Conv2D stem weights + biases into conv2d_w_ion
        struct PackedStemStage {
            Conv2dConfig cfg;
            Conv2dScratchPlan sp;
            uint64_t w_off = 0;
            uint64_t b_off = 0;
        };
        std::vector<PackedStemStage> stem_stages;
        if (g.conv2d_stem.valid) {
            plan.stem_n_chunks = g.conv2d_stem.n_chunks;
            plan.stem_chunk_size = g.conv2d_stem.chunk_size;
            plan.stem_n_mel = g.conv2d_stem.n_mel;
            stem_stages.resize(g.conv2d_stem.stages.size());

            std::vector<std::vector<uint16_t>> packed_ws(stem_stages.size());
            std::vector<std::vector<float>> packed_bs(stem_stages.size());
            uint64_t cw_total = 0;
            for (size_t i = 0; i < stem_stages.size(); ++i) {
                const auto& st = g.conv2d_stem.stages[i];
                auto& ps = stem_stages[i];
                ps.cfg.N = g.conv2d_stem.n_chunks;
                ps.cfg.IH = st.in_h;
                ps.cfg.IW = st.in_w;
                ps.cfg.IC = st.in_channels;
                ps.cfg.OC = st.out_channels;
                ps.cfg.KH = st.kh;
                ps.cfg.KW = st.kw;
                ps.cfg.stride_h = st.stride_h;
                ps.cfg.stride_w = st.stride_w;
                ps.cfg.pad_top = st.pad_h;
                ps.cfg.pad_bottom = st.pad_h;
                ps.cfg.pad_left = st.pad_w;
                ps.cfg.pad_right = st.pad_w;
                ps.cfg.dil_h = st.dil_h;
                ps.cfg.dil_w = st.dil_w;
                ps.cfg.input_is_nchw = false; // Stage 0 has C=1 (NCHW==NHWC); later stages consume NHWC directly
                ps.cfg.output_is_nchw = (i + 1u == stem_stages.size());
                ps.cfg.has_bias = (st.bias != nullptr);
                ps.cfg.post_act = st.has_gelu
                                      ? (st.gelu_erf ? DiffusionActKind::GeluErf : DiffusionActKind::GeluTanh)
                                      : DiffusionActKind::None;
                ps.sp = plan_conv2d_scratch(ps.cfg);

                const size_t raw_bytes = ggml_nbytes(st.weight);
                const size_t n_w = static_cast<size_t>(ggml_nelements(st.weight));
                std::vector<uint8_t> raw(raw_bytes);
                wbuf->read_raw(wbuf->offset_of(st.weight), raw.data(), raw_bytes);
                std::vector<float> w_f32(n_w);
                if (st.weight->type == GGML_TYPE_F32) {
                    std::memcpy(w_f32.data(), raw.data(), raw_bytes);
                } else if (st.weight->type == GGML_TYPE_F16) {
                    const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t k = 0; k < n_w; ++k) w_f32[k] = ggml_fp16_to_fp32(p16[k]);
                } else {
                    bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), w_f32.data(), n_w);
                }
                repack_conv2d_weight_f32_to_bf16(w_f32.data(), st.kw, st.kh, st.in_channels,
                                                 st.out_channels, ps.sp.k_pad, ps.sp.oc_pad,
                                                 packed_ws[i]);
                cw_total = align_up_sz(static_cast<size_t>(cw_total), 256u);
                ps.w_off = cw_total;
                cw_total += packed_ws[i].size() * sizeof(uint16_t);

                if (st.bias) {
                    packed_bs[i].assign(ps.sp.oc_pad, 0.0f);
                    wbuf->read_raw(wbuf->offset_of(st.bias), packed_bs[i].data(),
                                   static_cast<size_t>(st.out_channels) * sizeof(float));
                    cw_total = align_up_sz(static_cast<size_t>(cw_total), 256u);
                    ps.b_off = cw_total;
                    cw_total += packed_bs[i].size() * sizeof(float);
                }
            }
            cw_total = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cw_total, 4096ULL)), 4096u);
            plan.conv2d_w_ion = rt->alloc_ion(static_cast<size_t>(cw_total));
            for (size_t i = 0; i < stem_stages.size(); ++i) {
                plan.conv2d_w_ion.upload(packed_ws[i].data(), packed_ws[i].size() * sizeof(uint16_t),
                                         stem_stages[i].w_off);
                if (!packed_bs[i].empty()) {
                    plan.conv2d_w_ion.upload(packed_bs[i].data(), packed_bs[i].size() * sizeof(float),
                                             stem_stages[i].b_off);
                }
            }
        }

        uint32_t S_pad = 0, B_kv = 0;
        plan_audio_attn_scratch(g.S, g.head_dim, S_pad, B_kv);

        uint32_t max_ffn = 0;
        for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);
        if (g.mlp_head.valid) {
            max_ffn = std::max(max_ffn, align_up(g.mlp_head.mid_size, 16u));
        }

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k_hm = alloc_bf16(static_cast<uint64_t>(g.n_heads) * S_pad * g.head_dim);
        const uint64_t off_v_hm = alloc_bf16(static_cast<uint64_t>(g.n_heads) * S_pad * g.head_dim);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_ffn_mid = alloc_bf16(static_cast<uint64_t>(g.S) * max_ffn);
        const uint64_t off_post_ln = g.final_ln_w
                                         ? alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size)
                                         : off_hidden;
        const uint64_t off_enc_out = g.mlp_head.valid
                                         ? alloc_bf16(static_cast<uint64_t>(g.S) * align_up(g.mlp_head.out_size, 16u))
                                         : off_post_ln;

        std::vector<uint64_t> conv1d_buf_offs;
        if (!g.conv1d_stem.empty()) {
            conv1d_buf_offs.resize(g.conv1d_stem.size() + 1u, 0ULL);
            for (size_t i = 0; i < g.conv1d_stem.size(); ++i) {
                const auto& s = g.conv1d_stem[i];
                uint32_t l_out = 0, pad_r = 0, l_pad = 0;
                plan_conv1d_input_padding(s.in_len, s.kernel_size, s.stride, s.padding, s.dilation,
                                          l_out, pad_r, l_pad);
                conv1d_buf_offs[i] = alloc_bf16(static_cast<uint64_t>(l_pad) * conv1d_stages[i].C_in_pad);
            }
            conv1d_buf_offs[g.conv1d_stem.size()] = off_hidden;
            plan.off_conv1d_in = conv1d_buf_offs[0];
        }

        uint64_t off_stem_ping = 0, off_stem_pong = 0, off_stem_im2col = 0, off_stem_nhwc_out = 0, off_stem_perm = 0;
        if (g.conv2d_stem.valid) {
            uint64_t max_stage_elems = static_cast<uint64_t>(g.conv2d_stem.n_chunks) *
                                       g.conv2d_stem.n_mel * g.conv2d_stem.chunk_size;
            uint64_t max_im2col_bytes = 0;
            uint64_t max_nhwc_out_bytes = 0;
            for (const auto& ps : stem_stages) {
                const uint64_t out_elems = static_cast<uint64_t>(ps.cfg.N) * ps.sp.OH * ps.sp.OW * ps.cfg.OC;
                max_stage_elems = std::max(max_stage_elems, out_elems);
                max_im2col_bytes = std::max(max_im2col_bytes, ps.sp.im2col_bytes);
                max_nhwc_out_bytes = std::max(max_nhwc_out_bytes, ps.sp.nhwc_out_bytes);
            }
            const auto& last_st = g.conv2d_stem.stages.back();
            const uint64_t perm_elems = static_cast<uint64_t>(g.conv2d_stem.n_chunks) *
                                        last_st.out_w * last_st.out_channels * last_st.out_h;
            off_stem_ping = alloc_bf16(max_stage_elems);
            off_stem_pong = alloc_bf16(max_stage_elems);
            off_stem_im2col = alloc_bytes(max_im2col_bytes);
            if (max_nhwc_out_bytes > 0) off_stem_nhwc_out = alloc_bytes(max_nhwc_out_bytes);
            off_stem_perm = alloc_bf16(perm_elems);
            plan.off_conv2d_in = off_stem_ping;
        }
        plan.off_in_lc = off_hidden;
        plan.off_enc_out = off_enc_out;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // Dynamic/static side buffer: tail mask [1, B_kv] F32 + optional pos_embd [S, H] BF16
        uint64_t dyn_cur = 0;
        plan.off_tail_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(B_kv) * sizeof(float), 4096u);
        if (g.pos_embd) {
            plan.off_pe_bf16 = dyn_cur;
            dyn_cur += align_up_sz(static_cast<size_t>(g.S) * g.hidden_size * sizeof(uint16_t), 4096u);
        }
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));

        // Upload tail mask once
        std::vector<float> tmask(B_kv, 0.0f);
        if (S_pad > g.S) {
            const uint32_t valid_tail = g.S - (S_pad - B_kv);
            for (uint32_t j = valid_tail; j < B_kv; ++j) tmask[j] = -1e9f;
        }
        plan.dyn_ion.upload(tmask.data(), tmask.size() * sizeof(float), plan.off_tail_mask);

        // Upload pos_embd BF16 once (supporting both sequential and per-chunk repeated layouts)
        if (g.pos_embd) {
            const size_t pe_elems = static_cast<size_t>(g.S) * g.hidden_size;
            std::vector<uint16_t> pe_bf16(pe_elems);
            if (g.conv2d_stem.valid && g.conv2d_stem.pos_repeated_per_chunk) {
                const uint32_t period = g.conv2d_stem.tokens_per_chunk;
                std::vector<float> period_f32(static_cast<size_t>(period) * g.hidden_size);
                wbuf->read_raw(wbuf->offset_of(g.pos_embd) + g.pos_embd_byte_offset,
                               period_f32.data(), period_f32.size() * sizeof(float));
                std::vector<uint16_t> period_bf16(period_f32.size());
                f32_to_bf16_vec(period_f32.data(), period_bf16.data(), period_f32.size());
                for (uint32_t t = 0; t < g.S; ++t) {
                    const uint32_t src_row = t % period;
                    std::memcpy(pe_bf16.data() + static_cast<size_t>(t) * g.hidden_size,
                                period_bf16.data() + static_cast<size_t>(src_row) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            } else {
                std::vector<float> pe_f32(pe_elems);
                wbuf->read_raw(wbuf->offset_of(g.pos_embd) + g.pos_embd_byte_offset,
                               pe_f32.data(), pe_elems * sizeof(float));
                f32_to_bf16_vec(pe_f32.data(), pe_bf16.data(), pe_elems);
            }
            plan.dyn_ion.upload(pe_bf16.data(), pe_elems * sizeof(uint16_t), plan.off_pe_bf16);
        }

        // Build Bidirectional Encoder StaticProgram(s).
        // Hardware cmd_id_dep is 20-bit (max 1,048,575). Auto-flush to a new launch chunk
        // whenever any core exceeds 400k BDC or GDMA descriptors (stays 1-launch for tiny/base/4-core turbo,
        // and safely chunks 1-core deep 32-layer encoders without 20-bit counter wrap or mbox timeout!).
        constexpr uint32_t kMaxEncChunkCmds = 400000u;
        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        auto flush_enc_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            cmd.emit_all_cores_barrier(0x18);
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxEncChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxEncChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        // Optional inline Conv1D stem -> directly produces [S, H] BF16 in off_hidden
        if (!g.conv1d_stem.empty()) {
            for (size_t i = 0; i < g.conv1d_stem.size(); ++i) {
                const auto& s = g.conv1d_stem[i];
                Conv1dConfig cc;
                cc.L_in = s.in_len;
                cc.C_in = conv1d_stages[i].C_in_pad;
                cc.C_out = conv1d_stages[i].C_out_pad;
                cc.kernel_size = s.kernel_size;
                cc.stride = s.stride;
                cc.padding = s.padding;
                cc.dilation = s.dilation;
                cc.tag_input = kTagActNeuron;
                cc.offset_input = conv1d_buf_offs[i];
                cc.tag_output = kTagActNeuron;
                cc.offset_output = conv1d_buf_offs[i + 1u];
                cc.out_row_offset = (i + 1u < g.conv1d_stem.size()) ? g.conv1d_stem[i + 1u].padding : 0u;
                cc.tag_weight = kTagAudioConvW;
                cc.offset_weight = conv1d_stages[i].w_offset;
                cc.has_bias = (s.bias != nullptr);
                cc.tag_bias = kTagLayerWeights;
                cc.offset_bias = s.bias ? wbuf->offset_of(s.bias) : 0ULL;
                cc.post_act = s.has_gelu
                                  ? (s.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh)
                                  : MatMulPostAct::None;
                cc.auto_zero_pad_rows = true;
                cc.emit_barriers = false;
                emit_conv1d_4core(cmd, cc);
                cmd.emit_all_cores_barrier(0x18);
                if (chunk_exceeds_limit()) flush_enc_chunk();
            }
        }

        // Optional chunked Conv2D stem -> Permute(NCHW->NWCH) -> Linear projection into off_hidden
        if (g.conv2d_stem.valid) {
            uint64_t cur_in = off_stem_ping;
            uint64_t cur_out = off_stem_pong;
            for (size_t i = 0; i < stem_stages.size(); ++i) {
                Conv2dConfig cc = stem_stages[i].cfg;
                cc.tag_in = kTagActNeuron;
                cc.tag_out = kTagActNeuron;
                cc.tag_scratch = kTagActNeuron;
                cc.tag_weight = kTagAudioConvW;
                cc.tag_bias = kTagAudioConvW;
                cc.offset_in = cur_in;
                cc.offset_out = cur_out;
                cc.offset_im2col = off_stem_im2col;
                cc.offset_nhwc_out = off_stem_nhwc_out;
                cc.offset_weight = stem_stages[i].w_off;
                cc.offset_bias = stem_stages[i].b_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = 0x18;
                emit_conv2d_4core(cmd, cc);
                std::swap(cur_in, cur_out);
                if (chunk_exceeds_limit()) flush_enc_chunk();
            }

            const auto& last_st = g.conv2d_stem.stages.back();
            PermuteNchwToNwchConfig pc;
            pc.N = g.conv2d_stem.n_chunks;
            pc.C = last_st.out_channels;
            pc.H = last_st.out_h;
            pc.W = last_st.out_w;
            pc.tag_in = kTagActNeuron;
            pc.offset_in = cur_in;
            pc.tag_out = kTagActNeuron;
            pc.offset_out = off_stem_perm;
            pc.emit_end_barrier = true;
            pc.barrier_msg_id = 0x18;
            emit_permute_nchw_to_nwch_4core(cmd, pc);

            // Project first g.S valid tokens [g.S, OH*OC] -> [g.S, H] directly into off_hidden
            emit_whisper_linear(cmd, g.S, off_stem_perm, kTagActNeuron, off_hidden,
                                find_whisper_mat(plan.wslab, wbuf, g.conv2d_stem.proj_w),
                                wbuf, g.conv2d_stem.proj_b);
            if (chunk_exceeds_limit()) flush_enc_chunk();
        }

        if (g.pos_embd) {
            ResidualAddConfig ra;
            ra.M = g.S;
            ra.hidden = g.hidden_size;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = off_hidden;
            ra.tag_b = 10u;
            ra.offset_b = plan.off_pe_bf16;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = 0x18;
            emit_residual_add_4core(cmd, ra);
        }

        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];

            if (il == 0) {
                LayerNormConfig ln;
                ln.M = g.S;
                ln.hidden = g.hidden_size;
                ln.eps = ly.ln1_eps;
                ln.has_bias = (ly.ln1_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(ly.ln1_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = ly.ln1_b ? wbuf->offset_of(ly.ln1_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = 0x18;
                emit_layernorm_4core(cmd, ln);
            } else {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.hidden_size;
                rln.eps = ly.ln1_eps;
                rln.has_bias = (ly.ln1_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagLayerWeights;
                rln.offset_weight = wbuf->offset_of(ly.ln1_w);
                rln.tag_bias = kTagLayerWeights;
                rln.offset_bias = ly.ln1_b ? wbuf->offset_of(ly.ln1_b) : 0ULL;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = 0x18;
                emit_residual_layernorm_4core(cmd, rln);
            }

            emit_whisper_qkv(cmd, g.S, off_norm, off_q, off_k, off_v,
                             find_whisper_mat(plan.wslab, wbuf, ly.q_w), ly.q_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.k_w), ly.k_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.v_w), ly.v_b, wbuf);

            AudioAttentionConfig ac;
            ac.S_q = g.S;
            ac.S_kv = g.S;
            ac.n_heads = g.n_heads;
            ac.head_dim = g.head_dim;
            ac.attn_scale = ly.attn_scale;
            ac.q_scale = ly.q_scale;
            ac.k_scale = ly.k_scale;
            ac.kv_already_head_major = false;
            ac.write_kv_to_cache = false;
            ac.has_attn_mask = false;
            ac.tag_act = kTagActNeuron;
            ac.offset_q = off_q;
            ac.offset_k_in = off_k;
            ac.offset_v_in = off_v;
            ac.offset_out = off_attn_out;
            ac.tag_kv_k = kTagActNeuron;
            ac.tag_kv_v = kTagActNeuron;
            ac.offset_kv_k = off_k_hm;
            ac.offset_kv_v = off_v_hm;
            ac.tag_mask = 10u;
            ac.offset_mask = plan.off_tail_mask;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = 0x18;
            emit_audio_attn_4core(cmd, ac);

            emit_whisper_linear(cmd, g.S, off_attn_out, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.o_w), wbuf, ly.o_b);

            ResidualLayerNormConfig rln2;
            rln2.M = g.S;
            rln2.hidden = g.hidden_size;
            rln2.eps = ly.ln2_eps;
            rln2.has_bias = (ly.ln2_b != nullptr);
            rln2.tag_a = kTagActNeuron;
            rln2.offset_a = off_hidden;
            rln2.tag_b = kTagActNeuron;
            rln2.offset_b = off_proj_tmp;
            rln2.tag_weight = kTagLayerWeights;
            rln2.offset_weight = wbuf->offset_of(ly.ln2_w);
            rln2.tag_bias = kTagLayerWeights;
            rln2.offset_bias = ly.ln2_b ? wbuf->offset_of(ly.ln2_b) : 0ULL;
            rln2.tag_hidden_out = kTagActNeuron;
            rln2.offset_hidden_out = off_hidden;
            rln2.tag_norm_out = kTagActNeuron;
            rln2.offset_norm_out = off_norm;
            rln2.emit_end_barrier = true;
            rln2.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln2);

            emit_whisper_linear(cmd, g.S, off_norm, kTagActNeuron, off_ffn_mid,
                                find_whisper_mat(plan.wslab, wbuf, ly.fc1_w), wbuf, ly.fc1_b,
                                ly.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh);
            emit_whisper_linear(cmd, g.S, off_ffn_mid, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.fc2_w), wbuf, ly.fc2_b);

            if (il + 1 < g.layers.size() && chunk_exceeds_limit()) {
                flush_enc_chunk();
            }
        }

        if (g.final_ln_w) {
            ResidualLayerNormConfig rln_f;
            rln_f.M = g.S;
            rln_f.hidden = g.hidden_size;
            rln_f.eps = g.final_ln_eps;
            rln_f.has_bias = (g.final_ln_b != nullptr);
            rln_f.tag_a = kTagActNeuron;
            rln_f.offset_a = off_hidden;
            rln_f.tag_b = kTagActNeuron;
            rln_f.offset_b = off_proj_tmp;
            rln_f.tag_weight = kTagLayerWeights;
            rln_f.offset_weight = wbuf->offset_of(g.final_ln_w);
            rln_f.tag_bias = kTagLayerWeights;
            rln_f.offset_bias = g.final_ln_b ? wbuf->offset_of(g.final_ln_b) : 0ULL;
            rln_f.tag_hidden_out = kTagActNeuron;
            rln_f.offset_hidden_out = off_hidden;
            rln_f.tag_norm_out = kTagActNeuron;
            rln_f.offset_norm_out = off_post_ln;
            rln_f.emit_end_barrier = true;
            rln_f.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln_f);
        } else {
            ResidualAddConfig ra_f;
            ra_f.M = g.S;
            ra_f.hidden = g.hidden_size;
            ra_f.tag_a = kTagActNeuron;
            ra_f.offset_a = off_hidden;
            ra_f.tag_b = kTagActNeuron;
            ra_f.offset_b = off_proj_tmp;
            ra_f.tag_output = kTagActNeuron;
            ra_f.offset_output = off_hidden;
            ra_f.emit_end_barrier = true;
            ra_f.barrier_msg_id = 0x18;
            emit_residual_add_4core(cmd, ra_f);
        }

        if (g.mlp_head.valid) {
            if (chunk_exceeds_limit()) flush_enc_chunk();
            MatMulPostAct mlp_act = MatMulPostAct::GeluTanh;
            if (g.mlp_head.act == EncoderMlpAct::Relu) mlp_act = MatMulPostAct::Relu;
            else if (g.mlp_head.act == EncoderMlpAct::GeluErf || g.mlp_head.gelu_erf) mlp_act = MatMulPostAct::GeluErf;
            emit_whisper_linear(cmd, g.S, off_post_ln, kTagActNeuron, off_ffn_mid,
                                find_whisper_mat(plan.wslab, wbuf, g.mlp_head.fc1_w),
                                wbuf, g.mlp_head.fc1_b, mlp_act);
            emit_whisper_linear(cmd, g.S, off_ffn_mid, kTagActNeuron, off_enc_out,
                                find_whisper_mat(plan.wslab, wbuf, g.mlp_head.fc2_w),
                                wbuf, g.mlp_head.fc2_b);
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = ws.enc_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Upload input: inline Conv1D mel, chunked 2D mel spectrogram, or 2D sequence embeddings
    if (plan.has_conv1d_stem) {
        std::vector<float> mel_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        const uint32_t L_in = plan.conv1d_l_in;
        const uint32_t C_in = plan.conv1d_c_in;
        const uint32_t C_in_pad = plan.conv1d_c_in_pad;
        std::vector<uint16_t> x0_bf16(static_cast<size_t>(L_in) * C_in_pad, 0u);
        for (uint32_t c = 0; c < C_in; ++c) {
            const float* src_row = mel_f32.data() + static_cast<size_t>(c) * L_in;
            for (uint32_t t = 0; t < L_in; ++t) {
                x0_bf16[static_cast<size_t>(t) * C_in_pad + c] = f32_to_bf16(src_row[t]);
            }
        }
        const uint64_t x0_data_off = plan.off_conv1d_in +
                                     static_cast<uint64_t>(plan.conv1d_pad0) * C_in_pad * sizeof(uint16_t);
        plan.act_ion.upload(x0_bf16.data(), x0_bf16.size() * sizeof(uint16_t), x0_data_off);
    } else if (plan.has_conv2d_stem) {
        std::vector<float> inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        const uint32_t raw_frames = g.conv2d_stem.raw_frames;
        const uint32_t n_mel = plan.stem_n_mel;
        const uint32_t chunk_sz = plan.stem_chunk_size;
        const uint32_t n_chunks = plan.stem_n_chunks;
        std::vector<uint16_t> chunked_bf16(static_cast<size_t>(n_chunks) * n_mel * chunk_sz, 0u);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t t_base = c * chunk_sz;
            for (uint32_t m = 0; m < n_mel; ++m) {
                const float* src_row = inp_f32.data() + static_cast<size_t>(m) * raw_frames;
                uint16_t* dst_row = chunked_bf16.data() +
                                    (static_cast<size_t>(c) * n_mel + m) * chunk_sz;
                const uint32_t valid_w = (t_base < raw_frames) ? std::min(chunk_sz, raw_frames - t_base) : 0u;
                if (valid_w > 0) {
                    f32_to_bf16_vec(src_row + t_base, dst_row, valid_w);
                }
            }
        }
        plan.act_ion.upload(chunked_bf16.data(), chunked_bf16.size() * sizeof(uint16_t), plan.off_conv2d_in);
    } else {
        bool reused_conv = false;
        if (g.input_transposed && ws.last_conv_out_ptr == g.input_tensor->data) {
            BufferContext* ibuf = find_buffer(g.input_tensor->buffer);
            if (ibuf && whisper_buf_signature(ibuf, g.input_tensor) == ws.last_conv_out_sig) {
                auto cit = ws.conv_plans.find(ws.last_conv_plan_key);
                if (cit != ws.conv_plans.end() &&
                    cit->second.out_len == g.S && cit->second.out_c_pad == g.hidden_size) {
                    const size_t bytes = static_cast<size_t>(g.S) * g.hidden_size * sizeof(uint16_t);
                    std::vector<uint16_t> tmp_bf(bytes / 2u);
                    cit->second.act_ion.download(tmp_bf.data(), bytes, cit->second.off_out_lc);
                    plan.act_ion.upload(tmp_bf.data(), bytes, plan.off_in_lc);
                    reused_conv = true;
                }
            }
        }
        if (!reused_conv) {
            std::vector<float> inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
            std::vector<uint16_t> in_bf16(static_cast<size_t>(g.S) * g.hidden_size);
            if (g.input_transposed) {
                // Input is [H, S] (ne[0]=S, ne[1]=H) -> transpose to [S, H]
                for (uint32_t c = 0; c < g.hidden_size; ++c) {
                    const float* row = inp_f32.data() + static_cast<size_t>(c) * g.S;
                    for (uint32_t t = 0; t < g.S; ++t) {
                        in_bf16[static_cast<size_t>(t) * g.hidden_size + c] = f32_to_bf16(row[t]);
                    }
                }
            } else {
                f32_to_bf16_vec(inp_f32.data(), in_bf16.data(), in_bf16.size());
            }
            plan.act_ion.upload(in_bf16.data(), in_bf16.size() * sizeof(uint16_t), plan.off_in_lc);
        }
    }

    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            if (plan.has_conv1d_stem) {
                req.inputs.push_back({plan.conv1d_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
            } else if (plan.has_conv2d_stem) {
                req.inputs.push_back({plan.conv2d_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
            }
            req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            plan.progs[pi].fill_request(req);
            if (pi + 1u < plan.progs.size()) {
                rt->launch_async(req);
            } else {
                rt->launch_sync(req);
            }
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_if_inflight();
        async_guard.dismiss();
    }

    const uint32_t out_cols = plan.out_dim;
    const uint32_t out_cols_pad = plan.has_mlp_head ? align_up(out_cols, 16u) : out_cols;
    const size_t enc_elems = static_cast<size_t>(g.S) * out_cols;
    std::vector<float> out_f32(enc_elems);
    if (out_cols_pad == out_cols) {
        std::vector<uint16_t> out_bf16(enc_elems);
        plan.act_ion.download(out_bf16.data(), enc_elems * sizeof(uint16_t), plan.off_enc_out);
        bf16_to_f32_vec(out_bf16.data(), out_f32.data(), enc_elems);
    } else {
        std::vector<uint16_t> out_bf16(static_cast<size_t>(g.S) * out_cols_pad);
        plan.act_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_enc_out);
        for (uint32_t t = 0; t < g.S; ++t) {
            bf16_to_f32_vec(out_bf16.data() + static_cast<size_t>(t) * out_cols_pad,
                            out_f32.data() + static_cast<size_t>(t) * out_cols, out_cols);
        }
    }
    if (plan.avg_pool_k > 0u) {
        const uint32_t pk = plan.avg_pool_k;
        const uint32_t ps = plan.avg_pool_s;
        const uint32_t out_t = plan.avg_pool_out;
        const float inv_k = 1.0f / static_cast<float>(pk);
        std::vector<float> pooled_f32(static_cast<size_t>(out_t) * out_cols, 0.0f);
        for (uint32_t t = 0; t < out_t; ++t) {
            float* dst_row = pooled_f32.data() + static_cast<size_t>(t) * out_cols;
            for (uint32_t j = 0; j < pk; ++j) {
                const float* src_row = out_f32.data() + static_cast<size_t>(t * ps + j) * out_cols;
                for (uint32_t c = 0; c < out_cols; ++c) {
                    dst_row[c] += src_row[c];
                }
            }
            for (uint32_t c = 0; c < out_cols; ++c) {
                dst_row[c] *= inv_k;
            }
        }
        store_f32_to_tensor(g.output_tensor, pooled_f32);
        ws.last_enc_out_ptr = g.output_tensor->data;
        ws.last_enc_out_sig = whisper_vec_signature(pooled_f32.data(), pooled_f32.size());
    } else {
        store_f32_to_tensor(g.output_tensor, out_f32);
        ws.last_enc_out_ptr = g.output_tensor->data;
        ws.last_enc_out_sig = whisper_vec_signature(out_f32.data(), enc_elems);
    }
    ws.last_enc_plan_key = pkey;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
