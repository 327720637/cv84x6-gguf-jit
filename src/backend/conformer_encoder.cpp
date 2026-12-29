#include "conformer_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

namespace cv84x6::backend {

namespace {

std::vector<float> read_tensor_f32_from_buf(const BufferContext* wbuf, const ggml_tensor* t) {
    const size_t raw_bytes = ggml_nbytes(t);
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<uint8_t> raw(raw_bytes);
    wbuf->read_raw(wbuf->offset_of(t), raw.data(), raw_bytes);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), raw_bytes);
    } else if (t->type == GGML_TYPE_F16) {
        const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(p16[i]);
    } else if (t->type == GGML_TYPE_BF16) {
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), out.data(), n);
    } else {
        std::fill(out.begin(), out.end(), 0.0f);
    }
    return out;
}

void emit_conformer_swiglu_ffn(MultiCoreCmdBuffer& cmd, uint32_t S, uint32_t H,
                               uint64_t off_hidden, uint64_t off_norm,
                               uint64_t off_gate, uint64_t off_up, uint64_t off_proj_tmp,
                               const MatchedConformerFfn& ffn,
                               const WhisperPackedSlab& wslab, const BufferContext* wbuf,
                               const std::function<uint16_t()>& take_msg) {
    RmsNormConfig rn;
    rn.M = S;
    rn.hidden = H;
    rn.eps = ffn.norm_eps;
    rn.has_weight = true;
    rn.tag_input = kTagActNeuron;
    rn.offset_input = off_hidden;
    rn.tag_weight = kTagLayerWeights;
    rn.offset_weight = wbuf->offset_of(ffn.norm_w);
    rn.tag_output = kTagActNeuron;
    rn.offset_output = off_norm;
    rn.emit_end_barrier = true;
    rn.barrier_msg_id = take_msg();
    emit_rmsnorm_4core(cmd, rn);

    const auto& gm = find_whisper_mat(wslab, wbuf, ffn.gate_w);
    const auto& um = find_whisper_mat(wslab, wbuf, ffn.up_w);
    const auto& dm = find_whisper_mat(wslab, wbuf, ffn.down_w);

    if (gm.is_dq2 && um.is_dq2) {
        Dq2MultiMatMulConfig mm;
        mm.M = S;
        mm.K = gm.K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = off_norm;
        mm.emit_barriers = false;
        auto add_p = [&](const WhisperPackedMat& m, const ggml_tensor* b, uint64_t dst_off) {
            Dq2MultiProjSpec pr;
            pr.N = m.N_pad;
            pr.group_size = m.group_size;
            pr.weight_bits = m.weight_bits;
            pr.weight_signed = false;
            pr.sym_zp_bf16 = m.sym_zp_bf16;
            pr.tag_output = kTagActNeuron;
            pr.offset_output = dst_off;
            pr.tag_weight = m.weight_tag;
            pr.offset_weight = m.w_offset;
            pr.offset_weight_hi = m.w_hi_offset;
            pr.tag_scale_zp = m.weight_tag;
            pr.offset_scale_zp = m.q_offset;
            pr.has_bias = (b != nullptr);
            pr.tag_bias = kTagLayerWeights;
            pr.offset_bias = b ? wbuf->offset_of(b) : 0ULL;
            mm.projs.push_back(pr);
        };
        add_p(gm, ffn.gate_b, off_gate);
        add_p(um, ffn.up_b, off_up);
        emit_dq2_multi_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(take_msg());
    } else {
        emit_whisper_linear(cmd, S, off_norm, kTagActNeuron, off_gate, gm, wbuf, ffn.gate_b);
        emit_whisper_linear(cmd, S, off_norm, kTagActNeuron, off_up, um, wbuf, ffn.up_b);
    }

    SwiGluConfig sg;
    sg.M = S;
    sg.ffn_size = ffn.ffn_size;
    sg.act = GluAct::Silu;
    sg.tag_gate = kTagActNeuron;
    sg.offset_gate = off_gate;
    sg.tag_up = kTagActNeuron;
    sg.offset_up = off_up;
    sg.tag_output = kTagActNeuron;
    sg.offset_output = off_gate;
    sg.emit_end_barrier = true;
    sg.barrier_msg_id = take_msg();
    emit_swiglu_4core(cmd, sg);

    emit_whisper_linear(cmd, S, off_gate, kTagActNeuron, off_proj_tmp, dm, wbuf, ffn.down_b);

    ScaledResidualAddConfig ra;
    ra.M = S;
    ra.N = H;
    ra.scale_a = 1.0f;
    ra.scale_b = ffn.res_scale;
    ra.tag_a = kTagActNeuron;
    ra.offset_a = off_hidden;
    ra.tag_b = kTagActNeuron;
    ra.offset_b = off_proj_tmp;
    ra.tag_out = kTagActNeuron;
    ra.offset_out = off_hidden;
    ra.emit_end_barrier = true;
    ra.barrier_msg_id = take_msg();
    emit_scaled_residual_add_4core(cmd, ra);
}

} // namespace

ggml_status execute_matched_conformer_encoder(BackendContext& ctx, const MatchedConformerEncoderGraph& g) {
    if (g.layers.empty() || g.stem_stages.empty() || !g.input_tensor || !g.output_tensor ||
        !g.pre_enc_out_w) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    ggml_backend_buffer_t w_ggml_buf = g.layers[0].attn_norm_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;

    // Validate all weights reside in the same device weight buffer
    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.pre_enc_out_w) || !check_w(g.pre_enc_out_b) ||
        !check_w(g.post_norm_w) || !check_w(g.out_proj_w) || !check_w(g.out_proj_b)) {
        return GGML_STATUS_FAILED;
    }
    for (const auto& s : g.stem_stages) {
        if (!check_w(s.weight) || !check_w(s.bias)) return GGML_STATUS_FAILED;
        if (s.is_depthwise && (s.in_channels % 16u) != 0) return GGML_STATUS_FAILED;
    }
    for (const auto& ly : g.layers) {
        if (!check_w(ly.ffn1.norm_w) || !check_w(ly.ffn1.gate_w) || !check_w(ly.ffn1.gate_b) ||
            !check_w(ly.ffn1.up_w) || !check_w(ly.ffn1.up_b) || !check_w(ly.ffn1.down_w) || !check_w(ly.ffn1.down_b) ||
            !check_w(ly.attn_norm_w) || !check_w(ly.q_w) || !check_w(ly.q_b) ||
            !check_w(ly.k_w) || !check_w(ly.k_b) || !check_w(ly.v_w) || !check_w(ly.v_b) ||
            !check_w(ly.o_w) || !check_w(ly.o_b) || !check_w(ly.q_norm_w) || !check_w(ly.k_norm_w) ||
            !check_w(ly.conv_norm_pre_w) || !check_w(ly.conv_pw1_w) || !check_w(ly.conv_pw1_b) ||
            !check_w(ly.conv_dw_w) || !check_w(ly.conv_dw_b) || !check_w(ly.conv_bn_w) || !check_w(ly.conv_bn_b) ||
            !check_w(ly.conv_pw2_w) || !check_w(ly.conv_pw2_b) ||
            !check_w(ly.ffn2.norm_w) || !check_w(ly.ffn2.gate_w) || !check_w(ly.ffn2.gate_b) ||
            !check_w(ly.ffn2.up_w) || !check_w(ly.ffn2.up_b) || !check_w(ly.ffn2.down_w) || !check_w(ly.ffn2.down_b)) {
            return GGML_STATUS_FAILED;
        }
    }

    auto& cs = get_conformer_state(ctx);
    const uint64_t pkey = g.structural_hash ^
                          wbuf->base_addr ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = cs.enc_plans.find(pkey);
    if (it == cs.enc_plans.end()) {
        if (cs.enc_plans.size() >= ConformerBackendState::kMaxEncPlans && !cs.enc_plan_lru.empty()) {
            cs.enc_plans.erase(cs.enc_plan_lru.front());
            cs.enc_plan_lru.pop_front();
        }

        ConformerEncPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.raw_frames = g.raw_frames;
        plan.n_mel = g.n_mel;
        plan.S = g.S;
        plan.H = g.hidden_size;
        plan.out_dim = g.out_dim;
        plan.out_dim_pad = align_up(g.out_dim, 16u);
        plan.head_dim = g.head_dim;
        plan.has_rope = g.layers[0].has_rope;
        plan.rope_spec = g.layers[0].rope;
        if (plan.has_rope) {
            build_rope_freq_table(plan.rope_spec, nullptr, g.head_dim, plan.rope_table);
        }

        // 1. Build 2D linear weight slab (zero-copy reuses wbuf->repacked_map for Q8_0/Q4_K/etc.!)
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 12u + 2u);
        wreqs.push_back({g.pre_enc_out_w, 0u});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.ffn1.gate_w, 0u});
            wreqs.push_back({ly.ffn1.up_w, 0u});
            wreqs.push_back({ly.ffn1.down_w, 0u});
            wreqs.push_back({ly.q_w, 0u});
            wreqs.push_back({ly.k_w, 0u});
            wreqs.push_back({ly.v_w, 0u});
            wreqs.push_back({ly.o_w, 0u});
            wreqs.push_back({ly.conv_pw1_w, 0u});
            wreqs.push_back({ly.conv_pw2_w, 0u});
            wreqs.push_back({ly.ffn2.gate_w, 0u});
            wreqs.push_back({ly.ffn2.up_w, 0u});
            wreqs.push_back({ly.ffn2.down_w, 0u});
        }
        if (g.out_proj_w) {
            wreqs.push_back({g.out_proj_w, plan.out_dim_pad});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        // 2. Pack stem Conv2D / Conv2D_DW weights & biases + Conformer DW1D time-major F32 weights into conv_w_ion
        struct PackedStem {
            bool is_dw = false;
            Conv2dConfig c2d_cfg;
            Conv2dScratchPlan c2d_sp;
            Conv2dDwConfig dw_cfg;
            Conv2dDwScratchPlan dw_sp;
            uint64_t w_off = 0;
            uint64_t b_off = 0;
        };
        std::vector<PackedStem> stem_packed(g.stem_stages.size());
        struct Blob {
            uint64_t off = 0;
            std::vector<uint8_t> bytes;
        };
        std::vector<Blob> conv_blobs;
        uint64_t cw_cur = 0;
        auto stage_blob = [&](const void* data, size_t nbytes) -> uint64_t {
            cw_cur = align_up_sz(static_cast<size_t>(cw_cur), 256u);
            const uint64_t off = cw_cur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), data, nbytes);
            conv_blobs.push_back(std::move(b));
            cw_cur += nbytes;
            return off;
        };

        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            const auto& st = g.stem_stages[i];
            auto& ps = stem_packed[i];
            ps.is_dw = st.is_depthwise;
            auto w_f32 = read_tensor_f32_from_buf(wbuf, st.weight);
            if (st.is_depthwise) {
                ps.dw_cfg.IH = st.in_h;
                ps.dw_cfg.IW = st.in_w;
                ps.dw_cfg.C = st.in_channels;
                ps.dw_cfg.KH = st.kh;
                ps.dw_cfg.KW = st.kw;
                ps.dw_cfg.stride_h = st.stride_h;
                ps.dw_cfg.stride_w = st.stride_w;
                ps.dw_cfg.pad_h = st.pad_h;
                ps.dw_cfg.pad_w = st.pad_w;
                ps.dw_cfg.dil_h = st.dil_h;
                ps.dw_cfg.dil_w = st.dil_w;
                ps.dw_cfg.has_bias = (st.bias != nullptr);
                ps.dw_cfg.post_act = st.has_silu ? AudioConvAct::Silu
                                   : (st.has_relu ? AudioConvAct::Relu : AudioConvAct::None);
                ps.dw_sp = plan_conv2d_dw_scratch(ps.dw_cfg);
                auto packed = pack_conv2d_dw_weight_to_f32(w_f32.data(), st.kw, st.kh, st.in_channels);
                ps.w_off = stage_blob(packed.data(), packed.size() * sizeof(float));
                if (st.bias) {
                    auto b_f32 = read_tensor_f32_from_buf(wbuf, st.bias);
                    ps.b_off = stage_blob(b_f32.data(), b_f32.size() * sizeof(float));
                }
            } else {
                ps.c2d_cfg.N = 1u;
                ps.c2d_cfg.IH = st.in_h;
                ps.c2d_cfg.IW = st.in_w;
                ps.c2d_cfg.IC = st.in_channels;
                ps.c2d_cfg.OC = st.out_channels;
                ps.c2d_cfg.KH = st.kh;
                ps.c2d_cfg.KW = st.kw;
                ps.c2d_cfg.stride_h = st.stride_h;
                ps.c2d_cfg.stride_w = st.stride_w;
                ps.c2d_cfg.pad_top = st.pad_h;
                ps.c2d_cfg.pad_bottom = st.pad_h;
                ps.c2d_cfg.pad_left = st.pad_w;
                ps.c2d_cfg.pad_right = st.pad_w;
                ps.c2d_cfg.dil_h = st.dil_h;
                ps.c2d_cfg.dil_w = st.dil_w;
                ps.c2d_cfg.input_is_nchw = false;
                ps.c2d_cfg.output_is_nchw = (i + 1u == g.stem_stages.size());
                ps.c2d_cfg.has_bias = (st.bias != nullptr);
                ps.c2d_cfg.post_act = st.has_silu ? DiffusionActKind::Silu
                                    : (st.has_relu ? DiffusionActKind::Relu : DiffusionActKind::None);
                ps.c2d_sp = plan_conv2d_scratch(ps.c2d_cfg);
                std::vector<uint16_t> packed_w;
                repack_conv2d_weight_f32_to_bf16(w_f32.data(), st.kw, st.kh, st.in_channels,
                                                 st.out_channels, ps.c2d_sp.k_pad, ps.c2d_sp.oc_pad,
                                                 packed_w);
                ps.w_off = stage_blob(packed_w.data(), packed_w.size() * sizeof(uint16_t));
                if (st.bias) {
                    std::vector<float> b_pad(ps.c2d_sp.oc_pad, 0.0f);
                    auto b_f32 = read_tensor_f32_from_buf(wbuf, st.bias);
                    std::memcpy(b_pad.data(), b_f32.data(),
                                std::min(b_pad.size(), b_f32.size()) * sizeof(float));
                    ps.b_off = stage_blob(b_pad.data(), b_pad.size() * sizeof(float));
                }
            }
        }

        std::vector<uint64_t> layer_dw_w_offs(g.layers.size(), 0ULL);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto dw_raw = read_tensor_f32_from_buf(wbuf, ly.conv_dw_w);
            auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel_size, g.hidden_size);
            layer_dw_w_offs[il] = stage_blob(dw_tm.data(), dw_tm.size() * sizeof(float));
        }

        cw_cur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cw_cur, 4096ULL)), 4096u);
        plan.conv_w_ion = rt->alloc_ion(static_cast<size_t>(cw_cur));
        for (const auto& b : conv_blobs) {
            plan.conv_w_ion.upload(b.bytes.data(), b.bytes.size(), b.off);
        }

        // 3. Plan activation ION scratch (ping/pong stem + Conformer working buffers)
        const auto attn_sp = plan_joint_attention_scratch(g.S, g.S, g.n_heads, g.head_dim, false);
        uint32_t max_ffn = 0;
        uint32_t max_dw_k = 1;
        for (const auto& ly : g.layers) {
            max_ffn = std::max({max_ffn, ly.ffn1.ffn_size, ly.ffn2.ffn_size});
            max_dw_k = std::max(max_dw_k, ly.conv_kernel_size);
        }
        uint64_t max_stem_elems = static_cast<uint64_t>(g.raw_frames) * g.n_mel;
        uint64_t max_im2col_bytes = 0;
        uint64_t max_nhwc_out_bytes = 0;
        uint64_t max_dw_scratch_bytes = 0;
        for (const auto& ps : stem_packed) {
            if (ps.is_dw) {
                max_stem_elems = std::max(max_stem_elems,
                                          static_cast<uint64_t>(ps.dw_sp.OH) * ps.dw_sp.OW * ps.dw_cfg.C);
                max_dw_scratch_bytes = std::max(max_dw_scratch_bytes, ps.dw_sp.scratch_bytes);
            } else {
                max_stem_elems = std::max(max_stem_elems,
                                          static_cast<uint64_t>(ps.c2d_sp.OH) * ps.c2d_sp.OW * ps.c2d_cfg.OC);
                max_im2col_bytes = std::max(max_im2col_bytes, ps.c2d_sp.im2col_bytes);
                max_nhwc_out_bytes = std::max(max_nhwc_out_bytes, ps.c2d_sp.nhwc_out_bytes);
            }
        }
        const auto& last_st = g.stem_stages.back();
        const uint64_t stem_flat_elems = static_cast<uint64_t>(last_st.out_h) * last_st.out_channels * last_st.out_w;

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k_hm = alloc_bytes(attn_sp.k_scratch_bytes);
        const uint64_t off_v_hm = alloc_bytes(attn_sp.v_scratch_bytes);
        const uint64_t off_ffn_gate = alloc_bf16(static_cast<uint64_t>(g.S) * std::max(max_ffn, 2u * g.hidden_size));
        const uint64_t off_ffn_up = alloc_bf16(static_cast<uint64_t>(g.S) * max_ffn);
        const uint64_t off_dw_scratch = alloc_bf16(static_cast<uint64_t>(g.S + max_dw_k) * g.hidden_size);
        const uint64_t off_enc_out = g.out_proj_w
                                         ? alloc_bf16(static_cast<uint64_t>(g.S) * plan.out_dim_pad)
                                         : off_norm;

        // Stem buffers (allocated separately for clean non-aliasing during stem stage)
        const uint64_t off_stem_ping = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_pong = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_aux = alloc_bytes(std::max<uint64_t>({max_im2col_bytes, max_dw_scratch_bytes, 4096u}));
        const uint64_t off_stem_nhwc_out = (max_nhwc_out_bytes > 0) ? alloc_bytes(max_nhwc_out_bytes) : 0ULL;
        const uint64_t off_stem_flat = alloc_bf16(stem_flat_elems);

        plan.off_stem_in = off_stem_ping;
        plan.off_enc_out = off_enc_out;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // 4. Dynamic buffer: tail mask + RoPE cos/sin
        uint64_t dyn_cur = 0;
        plan.off_tail_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(attn_sp.b_kv) * sizeof(float), 4096u);
        if (plan.has_rope) {
            const size_t cs_bytes = static_cast<size_t>(g.S) * (g.head_dim / 2u) * sizeof(float);
            plan.off_rope_cos = dyn_cur;
            dyn_cur += align_up_sz(cs_bytes, 4096u);
            plan.off_rope_sin = dyn_cur;
            dyn_cur += align_up_sz(cs_bytes, 4096u);
        }
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));

        std::vector<float> tmask(attn_sp.b_kv, 0.0f);
        if (attn_sp.s_kv_pad > g.S) {
            const uint32_t valid_tail = g.S - (attn_sp.s_kv_pad - attn_sp.b_kv);
            for (uint32_t j = valid_tail; j < attn_sp.b_kv; ++j) tmask[j] = -1e9f;
        }
        plan.dyn_ion.upload(tmask.data(), tmask.size() * sizeof(float), plan.off_tail_mask);

        // 5. Emit Conformer program(s) with 20-bit cmd_id_dep auto-chunking
        constexpr uint32_t kMaxChunkCmds = 350000u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            next_msg = 0x18u;
            cmd.emit_all_cores_barrier(take_msg());
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        // 5a. Emit Conv2D/DW Subsampling Stem
        uint64_t cur_in = off_stem_ping;
        uint64_t cur_out = off_stem_pong;
        for (size_t i = 0; i < stem_packed.size(); ++i) {
            const auto& ps = stem_packed[i];
            if (ps.is_dw) {
                Conv2dDwConfig dc = ps.dw_cfg;
                dc.tag_in = kTagActNeuron;
                dc.tag_out = kTagActNeuron;
                dc.tag_scratch = kTagActNeuron;
                dc.tag_weight = kTagAudioConvW;
                dc.tag_bias = kTagAudioConvW;
                dc.offset_in = cur_in;
                dc.offset_out = cur_out;
                dc.offset_scratch = off_stem_aux;
                dc.offset_weight = ps.w_off;
                dc.offset_bias = ps.b_off;
                dc.emit_end_barrier = true;
                dc.barrier_msg_id = take_msg();
                emit_conv2d_dw_4core(cmd, dc);
            } else {
                Conv2dConfig cc = ps.c2d_cfg;
                cc.tag_in = kTagActNeuron;
                cc.tag_out = kTagActNeuron;
                cc.tag_scratch = kTagActNeuron;
                cc.tag_weight = kTagAudioConvW;
                cc.tag_bias = kTagAudioConvW;
                cc.offset_in = cur_in;
                cc.offset_out = cur_out;
                cc.offset_im2col = off_stem_aux;
                cc.offset_nhwc_out = off_stem_nhwc_out;
                cc.offset_weight = ps.w_off;
                cc.offset_bias = ps.b_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = take_msg();
                emit_conv2d_4core(cmd, cc);
            }
            std::swap(cur_in, cur_out);
            if (chunk_exceeds_limit()) flush_chunk();
        }

        // Flatten [C, T', F'] -> [T', C * F'] and project to hidden_size
        {
            PermuteChwToHcwConfig pc;
            pc.C = last_st.out_channels;
            pc.H = last_st.out_h;
            pc.W = last_st.out_w;
            pc.tag_in = kTagActNeuron;
            pc.offset_in = cur_in;
            pc.tag_out = kTagActNeuron;
            pc.offset_out = off_stem_flat;
            pc.emit_end_barrier = true;
            pc.barrier_msg_id = take_msg();
            emit_permute_chw_to_hcw_4core(cmd, pc);
        }
        emit_whisper_linear(cmd, g.S, off_stem_flat, kTagActNeuron, off_hidden,
                            find_whisper_mat(plan.wslab, wbuf, g.pre_enc_out_w),
                            wbuf, g.pre_enc_out_b);
        if (chunk_exceeds_limit()) flush_chunk();

        // 5b. Emit N Macaron Conformer layers
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];

            // FFN 1 (half-step)
            emit_conformer_swiglu_ffn(cmd, g.S, g.hidden_size,
                                      off_hidden, off_norm, off_ffn_gate, off_ffn_up, off_proj_tmp,
                                      ly.ffn1, plan.wslab, wbuf, take_msg);

            // Self-Attention (RMSNorm -> QKV -> QK-Norm + RoPE + Bidir FA -> O -> Residual)
            {
                RmsNormConfig rn;
                rn.M = g.S;
                rn.hidden = g.hidden_size;
                rn.eps = ly.attn_norm_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = wbuf->offset_of(ly.attn_norm_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
            }
            emit_whisper_qkv(cmd, g.S, off_norm, off_q, off_k, off_v,
                             find_whisper_mat(plan.wslab, wbuf, ly.q_w), ly.q_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.k_w), ly.k_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.v_w), ly.v_b, wbuf);
            {
                JointAttentionConfig jac;
                jac.S_q = g.S;
                jac.S_kv = g.S;
                jac.n_heads = g.n_heads;
                jac.n_kv_heads = g.n_heads;
                jac.head_dim = g.head_dim;
                jac.rot_dim = ly.has_rope ? static_cast<uint32_t>(ly.rope.n_dims) : 0u;
                jac.attn_scale = ly.attn_scale;
                jac.has_qk_norm = (ly.q_norm_w != nullptr && ly.k_norm_w != nullptr);
                jac.has_qk_norm_weight = jac.has_qk_norm;
                jac.qk_norm_eps = ly.qk_norm_eps;
                jac.apply_rope = ly.has_rope;
                jac.rope_interleaved = (ly.rope.mode == GGML_ROPE_TYPE_NORMAL);
                jac.has_attn_mask = false;
                jac.tag_act = kTagActNeuron;
                jac.offset_q = off_q;
                jac.offset_k = off_k;
                jac.offset_v = off_v;
                jac.offset_k_scratch = off_k_hm;
                jac.offset_v_scratch = off_v_hm;
                jac.offset_out = off_attn_out;
                jac.tag_weights = kTagLayerWeights;
                jac.offset_q_norm_w = ly.q_norm_w ? wbuf->offset_of(ly.q_norm_w) : 0ULL;
                jac.offset_k_norm_w = ly.k_norm_w ? wbuf->offset_of(ly.k_norm_w) : 0ULL;
                jac.tag_dynamic = 10u;
                jac.offset_q_cos = plan.off_rope_cos;
                jac.offset_q_sin = plan.off_rope_sin;
                jac.offset_tail_mask = plan.off_tail_mask;
                jac.emit_end_barrier = true;
                jac.barrier_msg_id = take_msg();
                emit_joint_attention_4core(cmd, jac);
            }
            emit_whisper_linear(cmd, g.S, off_attn_out, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.o_w), wbuf, ly.o_b);

            // Fused Residual Add + Conv Module Pre-RMSNorm
            {
                ResidualRmsNormConfig rrn;
                rrn.M = g.S;
                rrn.hidden = g.hidden_size;
                rrn.eps = ly.conv_norm_pre_eps;
                rrn.tag_a = kTagActNeuron;
                rrn.offset_a = off_hidden;
                rrn.tag_b = kTagActNeuron;
                rrn.offset_b = off_proj_tmp;
                rrn.tag_weight = kTagLayerWeights;
                rrn.offset_weight = wbuf->offset_of(ly.conv_norm_pre_w);
                rrn.tag_hidden_out = kTagActNeuron;
                rrn.offset_hidden_out = off_hidden;
                rrn.tag_norm_out = kTagActNeuron;
                rrn.offset_norm_out = off_norm;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn);
            }

            // Conformer Conv Module: PW1 -> Fused(SplitGLU + DWConv1D + Affine + SiLU) -> PW2 -> Residual
            emit_whisper_linear(cmd, g.S, off_norm, kTagActNeuron, off_ffn_gate,
                                find_whisper_mat(plan.wslab, wbuf, ly.conv_pw1_w), wbuf, ly.conv_pw1_b);
            {
                ConformerDwConvConfig cdc;
                cdc.S = g.S;
                cdc.C = g.hidden_size;
                cdc.kernel_size = ly.conv_kernel_size;
                cdc.pad_left = ly.conv_pad_left;
                cdc.pad_right = ly.conv_pad_right;
                cdc.fused_glu_sigmoid = true;
                cdc.has_dw_bias = (ly.conv_dw_b != nullptr);
                cdc.has_affine = (ly.conv_bn_w != nullptr && ly.conv_bn_b != nullptr);
                cdc.post_act = AudioConvAct::Silu;
                cdc.tag_in = kTagActNeuron;
                cdc.offset_in = off_ffn_gate;
                cdc.tag_out = kTagActNeuron;
                cdc.offset_out = off_norm;
                cdc.tag_scratch = kTagActNeuron;
                cdc.offset_scratch = off_dw_scratch;
                cdc.tag_dw_w = kTagAudioConvW;
                cdc.offset_dw_w = layer_dw_w_offs[il];
                cdc.tag_params = kTagLayerWeights;
                cdc.offset_dw_b = ly.conv_dw_b ? wbuf->offset_of(ly.conv_dw_b) : 0ULL;
                cdc.offset_norm_w = ly.conv_bn_w ? wbuf->offset_of(ly.conv_bn_w) : 0ULL;
                cdc.offset_norm_b = ly.conv_bn_b ? wbuf->offset_of(ly.conv_bn_b) : 0ULL;
                cdc.emit_end_barrier = true;
                cdc.barrier_msg_id = take_msg();
                emit_conformer_dw_conv_4core(cmd, cdc);
            }
            emit_whisper_linear(cmd, g.S, off_norm, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.conv_pw2_w), wbuf, ly.conv_pw2_b);
            {
                ResidualAddConfig ra;
                ra.M = g.S;
                ra.hidden = g.hidden_size;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_output = kTagActNeuron;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            }

            // FFN 2 (half-step)
            emit_conformer_swiglu_ffn(cmd, g.S, g.hidden_size,
                                      off_hidden, off_norm, off_ffn_gate, off_ffn_up, off_proj_tmp,
                                      ly.ffn2, plan.wslab, wbuf, take_msg);

            if (il + 1u < g.layers.size() && chunk_exceeds_limit()) {
                flush_chunk();
            }
        }

        // 5c. Post-RMSNorm + Linear Bridge
        if (g.post_norm_w) {
            RmsNormConfig rn;
            rn.M = g.S;
            rn.hidden = g.hidden_size;
            rn.eps = g.post_norm_eps;
            rn.has_weight = true;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = off_hidden;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = wbuf->offset_of(g.post_norm_w);
            rn.tag_output = kTagActNeuron;
            rn.offset_output = off_norm;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        if (g.out_proj_w) {
            const uint64_t proj_in = g.post_norm_w ? off_norm : off_hidden;
            emit_whisper_linear(cmd, g.S, proj_in, kTagActNeuron, off_enc_out,
                                find_whisper_mat(plan.wslab, wbuf, g.out_proj_w, plan.out_dim_pad),
                                wbuf, g.out_proj_b);
        } else if (!g.post_norm_w) {
            plan.off_enc_out = off_hidden;
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = cs.enc_plans.emplace(pkey, std::move(plan)).first;
        cs.enc_plan_lru.push_back(pkey);
    }

    auto& plan = it->second;

    // Upload transposed mel input [T_mel, n_mel] (from GGML [raw_frames, n_mel]) as BF16
    {
        std::vector<float> inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        std::vector<uint16_t> in_bf16(static_cast<size_t>(plan.raw_frames) * plan.n_mel);
        for (uint32_t f = 0; f < plan.n_mel; ++f) {
            const float* src_row = inp_f32.data() + static_cast<size_t>(f) * plan.raw_frames;
            for (uint32_t t = 0; t < plan.raw_frames; ++t) {
                in_bf16[static_cast<size_t>(t) * plan.n_mel + f] = f32_to_bf16(src_row[t]);
            }
        }
        plan.act_ion.upload(in_bf16.data(), in_bf16.size() * sizeof(uint16_t), plan.off_stem_in);
    }

    // Upload per-call RoPE cos/sin
    if (plan.has_rope) {
        std::vector<int32_t> pos(plan.S, 0);
        if (g.pos_tensor) {
            read_tensor_to_host(g.pos_tensor, pos.data(), static_cast<size_t>(plan.S) * sizeof(int32_t));
        } else {
            for (uint32_t i = 0; i < plan.S; ++i) pos[i] = static_cast<int32_t>(i);
        }
        const size_t cs_elems = static_cast<size_t>(plan.S) * (plan.head_dim / 2u);
        std::vector<float> cos_buf(cs_elems), sin_buf(cs_elems);
        compute_ggml_rope_cos_sin_fast(plan.rope_table, pos.data(), plan.S, cos_buf.data(), sin_buf.data());
        plan.dyn_ion.upload(cos_buf.data(), cs_elems * sizeof(float), plan.off_rope_cos);
        plan.dyn_ion.upload(sin_buf.data(), cs_elems * sizeof(float), plan.off_rope_sin);
    }

    // Launch compiled chunk(s)
    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            req.inputs.push_back({plan.conv_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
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

    // Read back [S, out_dim] F32 into g.output_tensor
    const size_t out_elems = static_cast<size_t>(plan.S) * plan.out_dim;
    std::vector<float> out_f32(out_elems);
    if (plan.out_dim_pad == plan.out_dim) {
        std::vector<uint16_t> out_bf16(out_elems);
        plan.act_ion.download(out_bf16.data(), out_elems * sizeof(uint16_t), plan.off_enc_out);
        bf16_to_f32_vec(out_bf16.data(), out_f32.data(), out_elems);
    } else {
        std::vector<uint16_t> out_bf16(static_cast<size_t>(plan.S) * plan.out_dim_pad);
        plan.act_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_enc_out);
        for (uint32_t t = 0; t < plan.S; ++t) {
            bf16_to_f32_vec(out_bf16.data() + static_cast<size_t>(t) * plan.out_dim_pad,
                            out_f32.data() + static_cast<size_t>(t) * plan.out_dim, plan.out_dim);
        }
    }
    store_f32_to_tensor(g.output_tensor, out_f32);

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

namespace {

void emit_stream_conf_linear(MultiCoreCmdBuffer& cmd, uint32_t M, uint64_t in_off,
                             uint8_t out_tag, uint64_t out_off, uint64_t clamp_tmp_off,
                             const WhisperPackedMat& mat, const BufferContext* wbuf,
                             const ggml_tensor* bias_t, const MatchedVitClamp& cl,
                             MatMulPostAct post_act, const std::function<uint16_t()>& take_msg) {
    if (!mat.is_dq2) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = mat.weight_tag;
        mm.offset_weight = mat.w_offset;
        mm.has_bias = (bias_t != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = bias_t ? wbuf->offset_of(bias_t) : 0ULL;
        mm.has_in_clamp = cl.has_in;
        mm.in_clamp_min = cl.in_min;
        mm.in_clamp_max = cl.in_max;
        mm.has_out_clamp = cl.has_out;
        mm.out_clamp_min = cl.out_min;
        mm.out_clamp_max = cl.out_max;
        mm.post_act = post_act;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(take_msg());
        return;
    }

    uint64_t actual_in = in_off;
    if (cl.has_in) {
        ClampConfig cc;
        cc.M = M;
        cc.N = mat.K;
        cc.min_val = cl.in_min;
        cc.max_val = cl.in_max;
        cc.tag_input = kTagActNeuron;
        cc.offset_input = in_off;
        cc.tag_output = kTagActNeuron;
        cc.offset_output = clamp_tmp_off;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = take_msg();
        emit_clamp_4core(cmd, cc);
        actual_in = clamp_tmp_off;
    }
    emit_whisper_linear(cmd, M, actual_in, out_tag, out_off, mat, wbuf, bias_t, MatMulPostAct::None);
    if (cl.has_out) {
        ClampConfig cc;
        cc.M = M;
        cc.N = mat.N_pad;
        cc.min_val = cl.out_min;
        cc.max_val = cl.out_max;
        cc.tag_input = out_tag;
        cc.offset_input = out_off;
        cc.tag_output = out_tag;
        cc.offset_output = out_off;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = take_msg();
        emit_clamp_4core(cmd, cc);
    }
    if (post_act == MatMulPostAct::Silu) {
        UnaryActConfig ua;
        ua.M = M;
        ua.N = mat.N_pad;
        ua.kind = UnaryActKind::Silu;
        ua.tag_input = out_tag;
        ua.tag_output = out_tag;
        ua.offset_input = out_off;
        ua.offset_output = out_off;
        ua.emit_end_barrier = true;
        ua.barrier_msg_id = take_msg();
        emit_unary_act_4core(cmd, ua);
    } else if (post_act == MatMulPostAct::GeluTanh || post_act == MatMulPostAct::GeluErf) {
        GeluConfig gc;
        gc.M = M;
        gc.N = mat.N_pad;
        gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
        gc.tag_input = out_tag;
        gc.tag_output = out_tag;
        gc.offset_input = out_off;
        gc.offset_output = out_off;
        gc.emit_end_barrier = true;
        gc.barrier_msg_id = take_msg();
        emit_gelu_4core(cmd, gc);
    }
}

void emit_stream_conf_silu_ffn(MultiCoreCmdBuffer& cmd, uint32_t S, uint32_t H,
                               uint64_t off_hidden, uint64_t off_norm, uint64_t off_clamp_tmp,
                               uint64_t off_ffn_mid, uint64_t off_proj_tmp,
                               const MatchedStreamConfFfn& ffn,
                               const WhisperPackedSlab& wslab, const BufferContext* wbuf,
                               const std::function<uint16_t()>& take_msg) {
    RmsNormConfig rn;
    rn.M = S;
    rn.hidden = H;
    rn.eps = ffn.norm_eps;
    rn.has_weight = true;
    rn.tag_input = kTagActNeuron;
    rn.offset_input = off_hidden;
    rn.tag_weight = kTagLayerWeights;
    rn.offset_weight = wbuf->offset_of(ffn.norm_w);
    rn.tag_output = kTagActNeuron;
    rn.offset_output = off_norm;
    rn.emit_end_barrier = true;
    rn.barrier_msg_id = take_msg();
    emit_rmsnorm_4core(cmd, rn);

    emit_stream_conf_linear(cmd, S, off_norm, kTagActNeuron, off_ffn_mid, off_clamp_tmp,
                            find_whisper_mat(wslab, wbuf, ffn.up_w), wbuf, ffn.up_b,
                            ffn.up_clamp, MatMulPostAct::Silu, take_msg);
    emit_stream_conf_linear(cmd, S, off_ffn_mid, kTagActNeuron, off_proj_tmp, off_clamp_tmp,
                            find_whisper_mat(wslab, wbuf, ffn.down_w), wbuf, ffn.down_b,
                            ffn.down_clamp, MatMulPostAct::None, take_msg);

    uint64_t add_src = off_proj_tmp;
    if (ffn.post_norm_w) {
        RmsNormConfig pn;
        pn.M = S;
        pn.hidden = H;
        pn.eps = ffn.post_norm_eps;
        pn.has_weight = true;
        pn.tag_input = kTagActNeuron;
        pn.offset_input = off_proj_tmp;
        pn.tag_weight = kTagLayerWeights;
        pn.offset_weight = wbuf->offset_of(ffn.post_norm_w);
        pn.tag_output = kTagActNeuron;
        pn.offset_output = off_norm;
        pn.emit_end_barrier = true;
        pn.barrier_msg_id = take_msg();
        emit_rmsnorm_4core(cmd, pn);
        add_src = off_norm;
    }

    ScaledResidualAddConfig ra;
    ra.M = S;
    ra.N = H;
    ra.scale_a = 1.0f;
    ra.scale_b = ffn.res_scale;
    ra.tag_a = kTagActNeuron;
    ra.offset_a = off_hidden;
    ra.tag_b = kTagActNeuron;
    ra.offset_b = add_src;
    ra.tag_out = kTagActNeuron;
    ra.offset_out = off_hidden;
    ra.emit_end_barrier = true;
    ra.barrier_msg_id = take_msg();
    emit_scaled_residual_add_4core(cmd, ra);
}

} // namespace

ggml_status execute_matched_streaming_conformer(BackendContext& ctx, const MatchedStreamingConformerGraph& g) {
    if (g.layers.empty() || g.stem_stages.size() != 2u || !g.input_tensor || !g.output_tensor ||
        !g.kq_mask) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const ggml_tensor* ref_w = g.layers[0].q_w;
    if (!ref_w) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = ref_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.sscp_inp_proj_w) || !check_w(g.sscp_inp_proj_b) ||
        !check_w(g.audio_out_proj_w) || !check_w(g.audio_out_proj_b) ||
        !check_w(g.final_rms_w) || !check_w(g.mm_input_proj_w) || !check_w(g.mm_input_proj_b)) {
        return GGML_STATUS_FAILED;
    }
    for (const auto& s : g.stem_stages) {
        if (!check_w(s.conv_w) || !check_w(s.conv_b) || !check_w(s.norm_w)) return GGML_STATUS_FAILED;
        if (s.norm_w && (s.out_ch % 16u) != 0) return GGML_STATUS_FAILED;
    }
    for (const auto& ly : g.layers) {
        if (!check_w(ly.ffn1.norm_w) || !check_w(ly.ffn1.up_w) || !check_w(ly.ffn1.down_w) || !check_w(ly.ffn1.post_norm_w) ||
            !check_w(ly.attn_norm_w) || !check_w(ly.q_w) || !check_w(ly.k_w) || !check_w(ly.v_w) || !check_w(ly.o_w) ||
            !check_w(ly.attn_post_norm_w) || !check_w(ly.per_dim_q_scale_w) || !check_w(ly.per_dim_k_scale_w) ||
            !check_w(ly.attn_k_rel_w) ||
            !check_w(ly.conv_norm_pre_w) || !check_w(ly.conv_pw1_w) || !check_w(ly.conv_dw_w) || !check_w(ly.conv_dw_b) ||
            !check_w(ly.conv_norm_w) || !check_w(ly.conv_pw2_w) ||
            !check_w(ly.ffn2.norm_w) || !check_w(ly.ffn2.up_w) || !check_w(ly.ffn2.down_w) || !check_w(ly.ffn2.post_norm_w) ||
            !check_w(ly.ln2_w)) {
            return GGML_STATUS_FAILED;
        }
    }

    auto& cs = get_conformer_state(ctx);
    const uint64_t pkey = g.structural_hash ^
                          wbuf->base_addr ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = cs.stream_enc_plans.find(pkey);
    if (it == cs.stream_enc_plans.end()) {
        if (cs.stream_enc_plans.size() >= ConformerBackendState::kMaxEncPlans && !cs.stream_enc_plan_lru.empty()) {
            cs.stream_enc_plans.erase(cs.stream_enc_plan_lru.front());
            cs.stream_enc_plan_lru.pop_front();
        }

        StreamConfEncPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.raw_frames = g.raw_frames;
        plan.n_mel = g.n_mel;
        plan.S = g.S;
        plan.H = g.hidden_size;
        plan.out_dim = g.out_dim;
        plan.out_dim_pad = align_up(g.out_dim, 16u);
        plan.C = g.chunk_size;
        plan.P = g.max_past;
        plan.stem1_w = g.stem_stages[0].out_w;
        plan.stem1_ch = g.stem_stages[0].out_ch;

        // 1. Build 2D linear weight slab (handles BF16/F16/F32 and Q8_0/quantized zero-copy!)
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 11u + 4u);
        if (g.sscp_inp_proj_w) wreqs.push_back({g.sscp_inp_proj_w, 0u});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.ffn1.up_w, 0u});
            wreqs.push_back({ly.ffn1.down_w, 0u});
            wreqs.push_back({ly.q_w, 0u});
            wreqs.push_back({ly.k_w, 0u});
            wreqs.push_back({ly.v_w, 0u});
            wreqs.push_back({ly.o_w, 0u});
            if (ly.attn_k_rel_w) wreqs.push_back({ly.attn_k_rel_w, 0u});
            wreqs.push_back({ly.conv_pw1_w, 0u});
            wreqs.push_back({ly.conv_pw2_w, 0u});
            wreqs.push_back({ly.ffn2.up_w, 0u});
            wreqs.push_back({ly.ffn2.down_w, 0u});
        }
        if (g.audio_out_proj_w) wreqs.push_back({g.audio_out_proj_w, 0u});
        if (g.mm_input_proj_w) wreqs.push_back({g.mm_input_proj_w, plan.out_dim_pad});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        // 2. Pack Conv2D stem weights + causal DW Conv1D weights into conv_w_ion
        struct PackedConv2d {
            Conv2dConfig cfg;
            Conv2dScratchPlan sp;
            uint64_t w_off = 0;
            uint64_t b_off = 0;
        };
        std::vector<PackedConv2d> stem_packed(g.stem_stages.size());
        struct Blob {
            uint64_t off = 0;
            std::vector<uint8_t> bytes;
        };
        std::vector<Blob> conv_blobs;
        uint64_t cw_cur = 0;
        auto stage_blob = [&](const void* data, size_t nbytes) -> uint64_t {
            cw_cur = align_up_sz(static_cast<size_t>(cw_cur), 256u);
            const uint64_t off = cw_cur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), data, nbytes);
            conv_blobs.push_back(std::move(b));
            cw_cur += nbytes;
            return off;
        };

        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            const auto& st = g.stem_stages[i];
            auto& ps = stem_packed[i];
            ps.cfg.N = 1u;
            ps.cfg.IH = st.in_h + 1u; // +1 for prepended state_in_sscp_i
            ps.cfg.IW = st.in_w;
            ps.cfg.IC = st.in_ch;
            ps.cfg.OC = st.out_ch;
            ps.cfg.KH = st.kh;
            ps.cfg.KW = st.kw;
            ps.cfg.stride_h = st.stride_h;
            ps.cfg.stride_w = st.stride_w;
            ps.cfg.pad_top = st.pad_top;
            ps.cfg.pad_bottom = st.pad_bottom;
            ps.cfg.pad_left = st.pad_left;
            ps.cfg.pad_right = st.pad_right;
            ps.cfg.dil_h = 1u;
            ps.cfg.dil_w = 1u;
            ps.cfg.input_is_nchw = false;
            ps.cfg.output_is_nchw = false; // NHWC directly matches channel-LN & final [T, F*C] flatten!
            ps.cfg.has_bias = (st.conv_b != nullptr);
            ps.cfg.post_act = (!st.norm_w && st.has_relu) ? DiffusionActKind::Relu : DiffusionActKind::None;
            ps.sp = plan_conv2d_scratch(ps.cfg);

            auto w_f32 = read_tensor_f32_from_buf(wbuf, st.conv_w);
            std::vector<uint16_t> packed_w;
            repack_conv2d_weight_f32_to_bf16(w_f32.data(), st.kw, st.kh, st.in_ch, st.out_ch,
                                             ps.sp.k_pad, ps.sp.oc_pad, packed_w);
            ps.w_off = stage_blob(packed_w.data(), packed_w.size() * sizeof(uint16_t));
            if (st.conv_b) {
                std::vector<float> b_pad(ps.sp.oc_pad, 0.0f);
                auto b_f32 = read_tensor_f32_from_buf(wbuf, st.conv_b);
                std::memcpy(b_pad.data(), b_f32.data(),
                            std::min(b_pad.size(), b_f32.size()) * sizeof(float));
                ps.b_off = stage_blob(b_pad.data(), b_pad.size() * sizeof(float));
            }
        }

        std::vector<uint64_t> layer_dw_w_offs(g.layers.size(), 0ULL);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto dw_raw = read_tensor_f32_from_buf(wbuf, ly.conv_dw_w);
            auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel_size, g.hidden_size);
            layer_dw_w_offs[il] = stage_blob(dw_tm.data(), dw_tm.size() * sizeof(float));
        }

        cw_cur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cw_cur, 4096ULL)), 4096u);
        plan.conv_w_ion = rt->alloc_ion(static_cast<size_t>(cw_cur));
        for (const auto& b : conv_blobs) {
            plan.conv_w_ion.upload(b.bytes.data(), b.bytes.size(), b.off);
        }

        // 3. Allocate activation & streaming state ION buffers
        const uint64_t kv_hm_bytes = plan_chunked_local_rpe_attn_kv_bytes(
            g.S, g.n_heads, g.head_dim, g.chunk_size, g.max_past);
        uint32_t max_ffn = 2u * g.hidden_size;
        uint32_t max_dw_k = 5u;
        for (const auto& ly : g.layers) {
            max_ffn = std::max({max_ffn, ly.ffn1.ffn_size, ly.ffn2.ffn_size});
            max_dw_k = std::max(max_dw_k, ly.conv_kernel_size);
        }
        const uint32_t audio_proj_dim = g.audio_out_proj_w
                                            ? static_cast<uint32_t>(g.audio_out_proj_w->ne[1])
                                            : g.hidden_size;
        const uint32_t max_clamp_dim = std::max({max_ffn, audio_proj_dim, g.hidden_size});

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_clamp_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * max_clamp_dim);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_p_rel = alloc_bf16(static_cast<uint64_t>(g.max_past + 1u) * g.hidden_size);
        const uint64_t off_pos_emb = alloc_bf16(static_cast<uint64_t>(g.max_past + 1u) * g.hidden_size);
        const uint64_t off_k_hm = alloc_bytes(kv_hm_bytes);
        const uint64_t off_v_hm = alloc_bytes(kv_hm_bytes);
        const uint64_t off_ffn_mid = alloc_bf16(static_cast<uint64_t>(g.S) * max_ffn);
        const uint64_t off_dw_scratch = alloc_bf16(static_cast<uint64_t>(g.S + max_dw_k) * g.hidden_size);
        const uint64_t off_audio_proj = alloc_bf16(static_cast<uint64_t>(g.S) * std::max(audio_proj_dim, g.hidden_size));
        const uint64_t off_enc_out = alloc_bf16(static_cast<uint64_t>(g.S) * plan.out_dim_pad);

        // Stem buffers
        const auto& st0 = g.stem_stages[0];
        const auto& st1 = g.stem_stages[1];
        const uint64_t off_stem_0 = alloc_bf16(static_cast<uint64_t>(st0.in_h + 1u) * st0.in_w * st0.in_ch);
        const uint64_t off_stem_1 = alloc_bf16(static_cast<uint64_t>(st1.in_h + 1u) * st1.in_w * st1.in_ch);
        const uint64_t off_stem_2 = alloc_bf16(static_cast<uint64_t>(st1.out_h) * st1.out_w * st1.out_ch);
        const uint64_t max_im2col = std::max(stem_packed[0].sp.im2col_bytes, stem_packed[1].sp.im2col_bytes);
        const uint64_t max_nhwc_out = std::max(stem_packed[0].sp.nhwc_out_bytes, stem_packed[1].sp.nhwc_out_bytes);
        const uint64_t off_stem_im2col = alloc_bytes(max_im2col);
        const uint64_t off_stem_nhwc = (max_nhwc_out > 0) ? alloc_bytes(max_nhwc_out) : 0ULL;

        // Per-layer streaming state slots inside act_ion
        plan.off_state_in_k.resize(g.layers.size());
        plan.off_state_in_v.resize(g.layers.size());
        plan.off_state_out_k.resize(g.layers.size());
        plan.off_state_out_v.resize(g.layers.size());
        plan.off_state_in_conv.resize(g.layers.size());
        plan.off_state_out_conv.resize(g.layers.size());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const uint64_t kv_st_elems = static_cast<uint64_t>(g.max_past) * g.hidden_size;
            const uint64_t cv_st_elems = static_cast<uint64_t>(g.layers[il].conv_kernel_size - 1u) * g.hidden_size;
            plan.off_state_in_k[il] = alloc_bf16(kv_st_elems);
            plan.off_state_in_v[il] = alloc_bf16(kv_st_elems);
            plan.off_state_out_k[il] = alloc_bf16(kv_st_elems);
            plan.off_state_out_v[il] = alloc_bf16(kv_st_elems);
            plan.off_state_in_conv[il] = alloc_bf16(cv_st_elems);
            plan.off_state_out_conv[il] = alloc_bf16(cv_st_elems);
        }

        plan.off_stem_in[0] = off_stem_0;
        plan.off_stem_in[1] = off_stem_1;
        plan.off_stem1_last = off_stem_1 + static_cast<uint64_t>(st1.in_h) * st1.in_w * st1.in_ch * 2ULL;
        plan.off_pos_emb = off_pos_emb;
        plan.off_enc_out = off_enc_out;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // 4. Dynamic buffer for kq_mask [B, C, S_ctx] F32
        const uint32_t B_blocks = div_up(g.S, g.chunk_size);
        const uint32_t S_ctx = g.chunk_size + g.max_past;
        const size_t mask_bytes = align_up_sz(
            static_cast<size_t>(B_blocks) * g.chunk_size * S_ctx * sizeof(float), 4096u);
        plan.off_kq_mask = 0;
        plan.dyn_ion = rt->alloc_ion(mask_bytes);

        // 5. Emit entire streaming Conformer program (with 20-bit cmd_id_dep auto-chunking)
        constexpr uint32_t kMaxChunkCmds = 350000u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            next_msg = 0x18u;
            cmd.emit_all_cores_barrier(take_msg());
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        // 5a. 2-Stage Streaming Conv2D Stem -> NHWC [T_2, F_2 * C_1] -> sscp_inp_proj -> off_hidden
        for (size_t i = 0; i < 2u; ++i) {
            const auto& st = g.stem_stages[i];
            const auto& ps = stem_packed[i];
            const uint64_t stage_in_off = (i == 0) ? off_stem_0 : off_stem_1;
            // Stage 0 writes at time row 1 of off_stem_1 (leaving row 0 for state_in_sscp_1!)
            const uint64_t stage_out_off = (i == 0)
                                               ? (off_stem_1 + static_cast<uint64_t>(st.out_w) * st.out_ch * 2ULL)
                                               : off_stem_2;
            Conv2dConfig cc = ps.cfg;
            cc.tag_in = kTagActNeuron;
            cc.tag_out = kTagActNeuron;
            cc.tag_scratch = kTagActNeuron;
            cc.tag_weight = kTagAudioConvW;
            cc.tag_bias = kTagAudioConvW;
            cc.offset_in = stage_in_off;
            cc.offset_out = stage_out_off;
            cc.offset_im2col = off_stem_im2col;
            cc.offset_nhwc_out = off_stem_nhwc;
            cc.offset_weight = ps.w_off;
            cc.offset_bias = ps.b_off;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = take_msg();
            emit_conv2d_4core(cmd, cc);

            if (st.norm_w) {
                LayerNormConfig ln;
                ln.M = st.out_h * st.out_w;
                ln.hidden = st.out_ch;
                ln.eps = st.norm_eps;
                ln.has_bias = false;
                ln.tag_input = kTagActNeuron;
                ln.offset_input = stage_out_off;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(st.norm_w);
                ln.tag_output = kTagActNeuron;
                ln.offset_output = stage_out_off;
                ln.weight_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = take_msg();
                emit_layernorm_4core(cmd, ln);

                if (st.has_relu) {
                    UnaryActConfig ua;
                    ua.M = st.out_h * st.out_w;
                    ua.N = st.out_ch;
                    ua.kind = UnaryActKind::Relu;
                    ua.tag_input = kTagActNeuron;
                    ua.tag_output = kTagActNeuron;
                    ua.offset_input = stage_out_off;
                    ua.offset_output = stage_out_off;
                    ua.emit_end_barrier = true;
                    ua.barrier_msg_id = take_msg();
                    emit_unary_act_4core(cmd, ua);
                }
            }
            if (chunk_exceeds_limit()) flush_chunk();
        }

        if (g.sscp_inp_proj_w) {
            emit_stream_conf_linear(cmd, g.S, off_stem_2, kTagActNeuron, off_hidden, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, g.sscp_inp_proj_w), wbuf,
                                    g.sscp_inp_proj_b, g.sscp_inp_proj_clamp, MatMulPostAct::None, take_msg);
        }

        // 5b. 12 Streaming Macaron Conformer Blocks
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];

            // FFN 1 (half-step, non-gated SiLU)
            emit_stream_conf_silu_ffn(cmd, g.S, g.hidden_size, off_hidden, off_norm, off_clamp_tmp,
                                      off_ffn_mid, off_proj_tmp, ly.ffn1, plan.wslab, wbuf, take_msg);

            // Chunked Local Self-Attention with Blocked RPE + Softcap + Streaming KV State
            uint64_t attn_in = off_hidden;
            if (ly.attn_norm_w) {
                RmsNormConfig rn;
                rn.M = g.S;
                rn.hidden = g.hidden_size;
                rn.eps = ly.attn_norm_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = wbuf->offset_of(ly.attn_norm_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
                attn_in = off_norm;
            }
            emit_stream_conf_linear(cmd, g.S, attn_in, kTagActNeuron, off_q, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.q_w), wbuf, ly.q_b,
                                    ly.q_clamp, MatMulPostAct::None, take_msg);
            emit_stream_conf_linear(cmd, g.S, attn_in, kTagActNeuron, off_k, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.k_w), wbuf, ly.k_b,
                                    ly.k_clamp, MatMulPostAct::None, take_msg);
            emit_stream_conf_linear(cmd, g.S, attn_in, kTagActNeuron, off_v, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.v_w), wbuf, ly.v_b,
                                    ly.v_clamp, MatMulPostAct::None, take_msg);
            if (ly.attn_k_rel_w) {
                MatchedVitClamp no_cl;
                emit_stream_conf_linear(cmd, g.max_past + 1u, off_pos_emb, kTagActNeuron, off_p_rel, off_clamp_tmp,
                                        find_whisper_mat(plan.wslab, wbuf, ly.attn_k_rel_w), wbuf, nullptr,
                                        no_cl, MatMulPostAct::None, take_msg);
            }
            {
                ChunkedLocalRpeAttnConfig ac;
                ac.S_pos = g.S;
                ac.n_heads = g.n_heads;
                ac.head_dim = g.head_dim;
                ac.chunk_size = g.chunk_size;
                ac.max_past = g.max_past;
                ac.q_scale = ly.q_scale;
                ac.k_scale = ly.k_scale;
                ac.softcap = ly.softcap;
                ac.has_q_dim_scale = (ly.per_dim_q_scale_w != nullptr);
                ac.has_k_dim_scale = (ly.per_dim_k_scale_w != nullptr);
                ac.has_rpe = (ly.attn_k_rel_w != nullptr);
                ac.has_kv_state = (ly.state_in_k != nullptr && ly.state_in_v != nullptr);
                ac.tag_act = kTagActNeuron;
                ac.offset_q = off_q;
                ac.offset_k = off_k;
                ac.offset_v = off_v;
                ac.offset_p_rel = off_p_rel;
                ac.offset_k_hm = off_k_hm;
                ac.offset_v_hm = off_v_hm;
                ac.offset_out = off_attn_out;
                ac.offset_state_in_k = plan.off_state_in_k[il];
                ac.offset_state_in_v = plan.off_state_in_v[il];
                ac.offset_state_out_k = plan.off_state_out_k[il];
                ac.offset_state_out_v = plan.off_state_out_v[il];
                ac.tag_weights = kTagLayerWeights;
                ac.offset_q_dim_scale = ly.per_dim_q_scale_w ? wbuf->offset_of(ly.per_dim_q_scale_w) : 0ULL;
                ac.offset_k_dim_scale = ly.per_dim_k_scale_w ? wbuf->offset_of(ly.per_dim_k_scale_w) : 0ULL;
                ac.tag_dynamic = 10u;
                ac.offset_kq_mask = plan.off_kq_mask;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = take_msg();
                emit_chunked_local_rpe_attn_4core(cmd, ac);
            }
            emit_stream_conf_linear(cmd, g.S, off_attn_out, kTagActNeuron, off_proj_tmp, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.o_w), wbuf, ly.o_b,
                                    ly.o_clamp, MatMulPostAct::None, take_msg);
            uint64_t attn_res_src = off_proj_tmp;
            if (ly.attn_post_norm_w) {
                RmsNormConfig pn;
                pn.M = g.S;
                pn.hidden = g.hidden_size;
                pn.eps = ly.attn_post_norm_eps;
                pn.has_weight = true;
                pn.tag_input = kTagActNeuron;
                pn.offset_input = off_proj_tmp;
                pn.tag_weight = kTagLayerWeights;
                pn.offset_weight = wbuf->offset_of(ly.attn_post_norm_w);
                pn.tag_output = kTagActNeuron;
                pn.offset_output = off_norm;
                pn.emit_end_barrier = true;
                pn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, pn);
                attn_res_src = off_norm;
            }
            // Fused Residual Add + Conv Pre-RMSNorm!
            {
                ResidualRmsNormConfig rrn;
                rrn.M = g.S;
                rrn.hidden = g.hidden_size;
                rrn.eps = ly.conv_norm_pre_eps;
                rrn.tag_a = kTagActNeuron;
                rrn.offset_a = off_hidden;
                rrn.tag_b = kTagActNeuron;
                rrn.offset_b = attn_res_src;
                rrn.tag_weight = kTagLayerWeights;
                rrn.offset_weight = wbuf->offset_of(ly.conv_norm_pre_w);
                rrn.tag_hidden_out = kTagActNeuron;
                rrn.offset_hidden_out = off_hidden;
                rrn.tag_norm_out = kTagActNeuron;
                rrn.offset_norm_out = off_norm;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn);
            }

            // Streaming Causal Conformer Conv Module:
            //   PW1 -> Fused(SplitGLU + state_in/out + Causal DWConv1D) -> [RMSNorm] -> SiLU -> PW2 -> Residual
            emit_stream_conf_linear(cmd, g.S, off_norm, kTagActNeuron, off_ffn_mid, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.conv_pw1_w), wbuf, ly.conv_pw1_b,
                                    ly.conv_pw1_clamp, MatMulPostAct::None, take_msg);
            {
                ConformerDwConvConfig cdc;
                cdc.S = g.S;
                cdc.C = g.hidden_size;
                cdc.kernel_size = ly.conv_kernel_size;
                cdc.pad_left = ly.conv_kernel_size - 1u;
                cdc.pad_right = 0u;
                cdc.fused_glu_sigmoid = true;
                cdc.has_dw_bias = (ly.conv_dw_b != nullptr);
                cdc.has_affine = false;
                cdc.post_act = ly.conv_norm_w ? AudioConvAct::None : AudioConvAct::Silu;
                cdc.has_left_state = (ly.state_in_conv != nullptr);
                cdc.write_left_state = (ly.state_out_conv != nullptr);
                cdc.tag_in = kTagActNeuron;
                cdc.offset_in = off_ffn_mid;
                cdc.tag_out = kTagActNeuron;
                cdc.offset_out = off_proj_tmp;
                cdc.tag_scratch = kTagActNeuron;
                cdc.offset_scratch = off_dw_scratch;
                cdc.tag_dw_w = kTagAudioConvW;
                cdc.offset_dw_w = layer_dw_w_offs[il];
                cdc.tag_params = kTagLayerWeights;
                cdc.offset_dw_b = ly.conv_dw_b ? wbuf->offset_of(ly.conv_dw_b) : 0ULL;
                cdc.tag_state_in = kTagActNeuron;
                cdc.offset_state_in = plan.off_state_in_conv[il];
                cdc.tag_state_out = kTagActNeuron;
                cdc.offset_state_out = plan.off_state_out_conv[il];
                cdc.emit_end_barrier = true;
                cdc.barrier_msg_id = take_msg();
                emit_conformer_dw_conv_4core(cmd, cdc);
            }
            uint64_t pw2_in = off_proj_tmp;
            if (ly.conv_norm_w) {
                RmsNormConfig cn;
                cn.M = g.S;
                cn.hidden = g.hidden_size;
                cn.eps = ly.conv_norm_eps;
                cn.has_weight = true;
                cn.tag_input = kTagActNeuron;
                cn.offset_input = off_proj_tmp;
                cn.tag_weight = kTagLayerWeights;
                cn.offset_weight = wbuf->offset_of(ly.conv_norm_w);
                cn.tag_output = kTagActNeuron;
                cn.offset_output = off_norm;
                cn.emit_end_barrier = true;
                cn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, cn);

                UnaryActConfig ua;
                ua.M = g.S;
                ua.N = g.hidden_size;
                ua.kind = UnaryActKind::Silu;
                ua.tag_input = kTagActNeuron;
                ua.tag_output = kTagActNeuron;
                ua.offset_input = off_norm;
                ua.offset_output = off_norm;
                ua.emit_end_barrier = true;
                ua.barrier_msg_id = take_msg();
                emit_unary_act_4core(cmd, ua);
                pw2_in = off_norm;
            }
            emit_stream_conf_linear(cmd, g.S, pw2_in, kTagActNeuron, off_proj_tmp, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, ly.conv_pw2_w), wbuf, ly.conv_pw2_b,
                                    ly.conv_pw2_clamp, MatMulPostAct::None, take_msg);
            {
                ResidualAddConfig ra;
                ra.M = g.S;
                ra.hidden = g.hidden_size;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_output = kTagActNeuron;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            }

            // FFN 2 (half-step, non-gated SiLU)
            emit_stream_conf_silu_ffn(cmd, g.S, g.hidden_size, off_hidden, off_norm, off_clamp_tmp,
                                      off_ffn_mid, off_proj_tmp, ly.ffn2, plan.wslab, wbuf, take_msg);

            // Optional Layer Output Norm (ln_2)
            if (ly.ln2_w) {
                RmsNormConfig rn;
                rn.M = g.S;
                rn.hidden = g.hidden_size;
                rn.eps = ly.ln2_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = wbuf->offset_of(ly.ln2_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_hidden;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
            }

            if (il + 1u < g.layers.size() && chunk_exceeds_limit()) {
                flush_chunk();
            }
        }

        // 5c. Output Projection + Final RMSNorm + Multimodal Embedder Projection
        uint64_t tail_cur = off_hidden;
        uint32_t tail_dim = g.hidden_size;
        if (g.audio_out_proj_w) {
            emit_stream_conf_linear(cmd, g.S, tail_cur, kTagActNeuron, off_audio_proj, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, g.audio_out_proj_w), wbuf,
                                    g.audio_out_proj_b, g.audio_out_proj_clamp, MatMulPostAct::None, take_msg);
            tail_cur = off_audio_proj;
            tail_dim = static_cast<uint32_t>(g.audio_out_proj_w->ne[1]);
        }
        if (g.has_final_rms_norm) {
            RmsNormConfig rn;
            rn.M = g.S;
            rn.hidden = tail_dim;
            rn.eps = g.final_rms_eps;
            rn.has_weight = (g.final_rms_w != nullptr);
            rn.tag_input = kTagActNeuron;
            rn.offset_input = tail_cur;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = g.final_rms_w ? wbuf->offset_of(g.final_rms_w) : 0ULL;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = off_audio_proj;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
            tail_cur = off_audio_proj;
        }
        if (g.mm_input_proj_w) {
            emit_stream_conf_linear(cmd, g.S, tail_cur, kTagActNeuron, off_enc_out, off_clamp_tmp,
                                    find_whisper_mat(plan.wslab, wbuf, g.mm_input_proj_w, plan.out_dim_pad),
                                    wbuf, g.mm_input_proj_b, g.mm_input_proj_clamp,
                                    MatMulPostAct::None, take_msg);
        } else {
            plan.off_enc_out = tail_cur;
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = cs.stream_enc_plans.emplace(pkey, std::move(plan)).first;
        cs.stream_enc_plan_lru.push_back(pkey);
    }

    auto& plan = it->second;

    // Upload stage 0 input: row 0 = state_in_sscp_0, rows 1..T_raw = transposed mel inp
    {
        auto s0_in = fetch_tensor_as_f32_flat(g.stem_stages[0].state_in);
        auto inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        std::vector<uint16_t> in0_bf16(static_cast<size_t>(plan.raw_frames + 1u) * plan.n_mel);
        f32_to_bf16_vec(s0_in.data(), in0_bf16.data(), plan.n_mel);
        for (uint32_t f = 0; f < plan.n_mel; ++f) {
            const float* src_row = inp_f32.data() + static_cast<size_t>(f) * plan.raw_frames;
            for (uint32_t t = 0; t < plan.raw_frames; ++t) {
                in0_bf16[static_cast<size_t>(t + 1u) * plan.n_mel + f] = f32_to_bf16(src_row[t]);
            }
        }
        plan.act_ion.upload(in0_bf16.data(), in0_bf16.size() * sizeof(uint16_t), plan.off_stem_in[0]);

        // Directly save state_out_sscp_0 (last frame of concat(state_in_sscp_0, transposed_inp))
        if (g.stem_stages[0].state_out) {
            std::vector<float> s0_out(plan.n_mel);
            if (plan.raw_frames > 0) {
                for (uint32_t f = 0; f < plan.n_mel; ++f) {
                    s0_out[f] = inp_f32[static_cast<size_t>(f) * plan.raw_frames + (plan.raw_frames - 1u)];
                }
            } else {
                s0_out = s0_in;
            }
            store_f32_to_tensor(g.stem_stages[0].state_out, s0_out);
        }
    }

    // Upload state_in_sscp_1 into row 0 of off_stem_in[1] (transposed GGML [F_1, C_0] -> NHWC [F_1, C_0])
    {
        auto s1_in = fetch_tensor_as_f32_flat(g.stem_stages[1].state_in);
        std::vector<uint16_t> s1_nhwc(static_cast<size_t>(plan.stem1_w) * plan.stem1_ch);
        for (uint32_t c = 0; c < plan.stem1_ch; ++c) {
            for (uint32_t f = 0; f < plan.stem1_w; ++f) {
                s1_nhwc[static_cast<size_t>(f) * plan.stem1_ch + c] =
                    f32_to_bf16(s1_in[static_cast<size_t>(c) * plan.stem1_w + f]);
            }
        }
        plan.act_ion.upload(s1_nhwc.data(), s1_nhwc.size() * sizeof(uint16_t), plan.off_stem_in[1]);
    }

    // Upload pos_emb [R, H] BF16 and kq_mask [B, C, S_ctx] F32
    if (g.pos_emb) {
        auto pe_f32 = fetch_tensor_as_f32_flat(g.pos_emb);
        std::vector<uint16_t> pe_bf16(pe_f32.size());
        f32_to_bf16_vec(pe_f32.data(), pe_bf16.data(), pe_f32.size());
        plan.act_ion.upload(pe_bf16.data(), pe_bf16.size() * sizeof(uint16_t), plan.off_pos_emb);
    }
    {
        auto mask_f32 = fetch_tensor_as_f32_flat(g.kq_mask);
        plan.dyn_ion.upload(mask_f32.data(), mask_f32.size() * sizeof(float), plan.off_kq_mask);
    }

    // Upload per-layer state_in_{k, v, conv}
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto& ly = g.layers[il];
        if (ly.state_in_k) {
            auto f = fetch_tensor_as_f32_flat(ly.state_in_k);
            std::vector<uint16_t> bf(f.size());
            f32_to_bf16_vec(f.data(), bf.data(), f.size());
            plan.act_ion.upload(bf.data(), bf.size() * sizeof(uint16_t), plan.off_state_in_k[il]);
        }
        if (ly.state_in_v) {
            auto f = fetch_tensor_as_f32_flat(ly.state_in_v);
            std::vector<uint16_t> bf(f.size());
            f32_to_bf16_vec(f.data(), bf.data(), f.size());
            plan.act_ion.upload(bf.data(), bf.size() * sizeof(uint16_t), plan.off_state_in_v[il]);
        }
        if (ly.state_in_conv) {
            // GGML [d_conv, H] (C [H, d_conv]) -> time-major [d_conv, H] BF16
            const uint32_t d_conv = ly.conv_kernel_size - 1u;
            auto f = fetch_tensor_as_f32_flat(ly.state_in_conv);
            std::vector<uint16_t> bf(static_cast<size_t>(d_conv) * plan.H);
            for (uint32_t ch = 0; ch < plan.H; ++ch) {
                for (uint32_t r = 0; r < d_conv; ++r) {
                    bf[static_cast<size_t>(r) * plan.H + ch] = f32_to_bf16(f[static_cast<size_t>(ch) * d_conv + r]);
                }
            }
            plan.act_ion.upload(bf.data(), bf.size() * sizeof(uint16_t), plan.off_state_in_conv[il]);
        }
    }

    // Launch compiled chunk(s)
    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            req.inputs.push_back({plan.conv_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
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

    // Write back ALL streaming state outputs!
    if (g.state_in_pos && g.state_out_pos) {
        auto pin = fetch_tensor_as_f32_flat(g.state_in_pos);
        std::vector<float> pout = {(pin.empty() ? 0.0f : pin[0]) + static_cast<float>(plan.S)};
        store_f32_to_tensor(g.state_out_pos, pout);
    }
    if (g.stem_stages[1].state_out) {
        std::vector<uint16_t> s1_nhwc(static_cast<size_t>(plan.stem1_w) * plan.stem1_ch);
        plan.act_ion.download(s1_nhwc.data(), s1_nhwc.size() * sizeof(uint16_t), plan.off_stem1_last);
        std::vector<float> s1_out(s1_nhwc.size());
        for (uint32_t c = 0; c < plan.stem1_ch; ++c) {
            for (uint32_t f = 0; f < plan.stem1_w; ++f) {
                s1_out[static_cast<size_t>(c) * plan.stem1_w + f] =
                    bf16_to_f32(s1_nhwc[static_cast<size_t>(f) * plan.stem1_ch + c]);
            }
        }
        store_f32_to_tensor(g.stem_stages[1].state_out, s1_out);
    }
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto& ly = g.layers[il];
        if (ly.state_out_k) {
            const size_t n = static_cast<size_t>(plan.P) * plan.H;
            std::vector<uint16_t> bf(n);
            std::vector<float> f(n);
            plan.act_ion.download(bf.data(), n * sizeof(uint16_t), plan.off_state_out_k[il]);
            bf16_to_f32_vec(bf.data(), f.data(), n);
            store_f32_to_tensor(ly.state_out_k, f);
        }
        if (ly.state_out_v) {
            const size_t n = static_cast<size_t>(plan.P) * plan.H;
            std::vector<uint16_t> bf(n);
            std::vector<float> f(n);
            plan.act_ion.download(bf.data(), n * sizeof(uint16_t), plan.off_state_out_v[il]);
            bf16_to_f32_vec(bf.data(), f.data(), n);
            store_f32_to_tensor(ly.state_out_v, f);
        }
        if (ly.state_out_conv) {
            const uint32_t d_conv = ly.conv_kernel_size - 1u;
            const size_t n = static_cast<size_t>(d_conv) * plan.H;
            std::vector<uint16_t> bf(n);
            std::vector<float> f(n);
            plan.act_ion.download(bf.data(), n * sizeof(uint16_t), plan.off_state_out_conv[il]);
            for (uint32_t ch = 0; ch < plan.H; ++ch) {
                for (uint32_t r = 0; r < d_conv; ++r) {
                    f[static_cast<size_t>(ch) * d_conv + r] = bf16_to_f32(bf[static_cast<size_t>(r) * plan.H + ch]);
                }
            }
            store_f32_to_tensor(ly.state_out_conv, f);
        }
    }

    // Read back final embeddings [S, out_dim] F32 into g.output_tensor
    const size_t out_elems = static_cast<size_t>(plan.S) * plan.out_dim;
    std::vector<float> out_f32(out_elems);
    if (plan.out_dim_pad == plan.out_dim) {
        std::vector<uint16_t> out_bf16(out_elems);
        plan.act_ion.download(out_bf16.data(), out_elems * sizeof(uint16_t), plan.off_enc_out);
        bf16_to_f32_vec(out_bf16.data(), out_f32.data(), out_elems);
    } else {
        std::vector<uint16_t> out_bf16(static_cast<size_t>(plan.S) * plan.out_dim_pad);
        plan.act_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_enc_out);
        for (uint32_t t = 0; t < plan.S; ++t) {
            bf16_to_f32_vec(out_bf16.data() + static_cast<size_t>(t) * plan.out_dim_pad,
                            out_f32.data() + static_cast<size_t>(t) * plan.out_dim, plan.out_dim);
        }
    }
    store_f32_to_tensor(g.output_tensor, out_f32);

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status execute_matched_stft_mel(BackendContext& ctx, const MatchedStftMelGraph& g) {
    if (!g.inp_samples || !g.inp_dft || !g.inp_filters || !g.output_tensor) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const uint32_t f_pad = align_up(g.frame_size, 16u);
    const uint32_t n_fft_pad = align_up(g.n_fft_bins, 32u);
    const uint32_t n_mel_pad = align_up(g.n_mel, 32u);

    auto& cs = get_conformer_state(ctx);
    uint64_t skey = g.structural_hash ^
                    (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                    (static_cast<uint64_t>(rt->core_start()) << 48);
    uint32_t sc_bits = 0, bi_bits = 0;
    std::memcpy(&sc_bits, &g.scale, 4u);
    std::memcpy(&bi_bits, &g.bias, 4u);
    skey ^= (static_cast<uint64_t>(sc_bits) << 17) ^ static_cast<uint64_t>(bi_bits);

    auto it = cs.stft_plans.find(skey);
    if (it == cs.stft_plans.end()) {
        if (cs.stft_plans.size() >= 8u) cs.stft_plans.clear();
        ConformerStftPlan plan;
        plan.n_frames = g.n_frames;
        plan.frame_size = g.frame_size;
        plan.frame_size_pad = f_pad;
        plan.n_fft_bins = g.n_fft_bins;
        plan.n_fft_pad = n_fft_pad;
        plan.n_mel = g.n_mel;
        plan.n_mel_pad = n_mel_pad;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();

        const uint64_t in_bytes = align_up_sz(static_cast<size_t>(g.n_frames) * f_pad * 4u, 4096u);
        const uint64_t out_bytes = align_up_sz(static_cast<size_t>(g.n_frames) * n_mel_pad * 4u, 4096u);
        plan.off_in = 0;
        plan.off_out = in_bytes;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(in_bytes + out_bytes));

        const uint64_t wre_bytes = align_up_sz(static_cast<size_t>(n_fft_pad) * f_pad * 4u, 4096u);
        const uint64_t wim_bytes = wre_bytes;
        const uint64_t wmel_bytes = align_up_sz(static_cast<size_t>(n_mel_pad) * n_fft_pad * 4u, 4096u);
        plan.off_w_re = 0;
        plan.off_w_im = wre_bytes;
        plan.off_w_mel = wre_bytes + wim_bytes;
        plan.w_ion = rt->alloc_ion(static_cast<size_t>(wre_bytes + wim_bytes + wmel_bytes));

        StftMelF32Config sc;
        sc.n_frames = g.n_frames;
        sc.frame_size_pad = f_pad;
        sc.n_fft_pad = n_fft_pad;
        sc.n_mel_pad = n_mel_pad;
        sc.scale = g.has_clamp ? 1.0f : g.scale;
        sc.bias = g.has_clamp ? 0.0f : g.bias;
        sc.use_magnitude = g.use_magnitude;
        sc.tag_in = kTagActNeuron;
        sc.tag_w = kTagAudioConvW;
        sc.tag_out = kTagActNeuron;
        sc.offset_in = plan.off_in;
        sc.offset_w_re = plan.off_w_re;
        sc.offset_w_im = plan.off_w_im;
        sc.offset_w_mel = plan.off_w_mel;
        sc.offset_out = plan.off_out;
        sc.emit_end_barrier = true;
        sc.barrier_msg_id = 0x18u;

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18u);
        emit_stft_mel_f32_4core(cmd, sc);
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = cs.stft_plans.emplace(skey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Upload frames [n_frames, f_pad] F32 from strided inp_samples
    {
        auto samples = fetch_tensor_as_f32_flat(g.inp_samples);
        std::vector<float> frames(static_cast<size_t>(g.n_frames) * f_pad, 0.0f);
        for (uint32_t fr = 0; fr < g.n_frames; ++fr) {
            const size_t base = static_cast<size_t>(fr) * g.hop_length;
            const size_t avail = (base < samples.size()) ? std::min<size_t>(g.frame_size, samples.size() - base) : 0u;
            if (avail > 0) {
                std::memcpy(frames.data() + static_cast<size_t>(fr) * f_pad,
                            samples.data() + base, avail * sizeof(float));
            }
        }
        plan.act_ion.upload(frames.data(), frames.size() * sizeof(float), plan.off_in);
    }

    // Upload DFT weights (re/im) & Mel filterbank (small: ~1.5 MiB total)
    {
        auto dft_f32 = fetch_tensor_as_f32_flat(g.inp_dft);
        auto mel_f32 = fetch_tensor_as_f32_flat(g.inp_filters);
        std::vector<float> w_re(static_cast<size_t>(n_fft_pad) * f_pad, 0.0f);
        std::vector<float> w_im(static_cast<size_t>(n_fft_pad) * f_pad, 0.0f);
        for (uint32_t k = 0; k < g.n_fft_bins; ++k) {
            std::memcpy(w_re.data() + static_cast<size_t>(k) * f_pad,
                        dft_f32.data() + static_cast<size_t>(k) * g.frame_size,
                        static_cast<size_t>(g.frame_size) * sizeof(float));
            std::memcpy(w_im.data() + static_cast<size_t>(k) * f_pad,
                        dft_f32.data() + static_cast<size_t>(k + g.n_fft_bins) * g.frame_size,
                        static_cast<size_t>(g.frame_size) * sizeof(float));
        }
        std::vector<float> w_mel(static_cast<size_t>(n_mel_pad) * n_fft_pad, 0.0f);
        for (uint32_t m = 0; m < g.n_mel; ++m) {
            std::memcpy(w_mel.data() + static_cast<size_t>(m) * n_fft_pad,
                        mel_f32.data() + static_cast<size_t>(m) * g.n_fft_bins,
                        static_cast<size_t>(g.n_fft_bins) * sizeof(float));
        }
        plan.w_ion.upload(w_re.data(), w_re.size() * sizeof(float), plan.off_w_re);
        plan.w_ion.upload(w_im.data(), w_im.size() * sizeof(float), plan.off_w_im);
        plan.w_ion.upload(w_mel.data(), w_mel.size() * sizeof(float), plan.off_w_mel);
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({plan.w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    // Download [n_frames, n_mel_pad] F32 and transpose to GGML [n_frames, n_mel] (C [n_mel, n_frames])
    std::vector<float> out_fm(static_cast<size_t>(g.n_frames) * n_mel_pad);
    plan.act_ion.download(out_fm.data(), out_fm.size() * sizeof(float), plan.off_out);
    std::vector<float> out_mf(static_cast<size_t>(g.n_mel) * g.n_frames);
    for (uint32_t fr = 0; fr < g.n_frames; ++fr) {
        const float* src = out_fm.data() + static_cast<size_t>(fr) * n_mel_pad;
        for (uint32_t m = 0; m < g.n_mel; ++m) {
            float v = src[m];
            if (g.has_clamp) v = std::clamp(v, g.clamp_min, g.clamp_max);
            out_mf[static_cast<size_t>(m) * g.n_frames + fr] = v;
        }
    }
    store_f32_to_tensor(g.output_tensor, out_mf);

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

namespace {

inline uint64_t rpe_mix_hash(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline int32_t rpe_op_param_i32(const ggml_tensor* t, int idx) noexcept {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * sizeof(int32_t),
                sizeof(int32_t));
    return v;
}

inline float rpe_op_param_f32(const ggml_tensor* t, int idx) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * sizeof(float),
                sizeof(float));
    return v;
}

const ggml_tensor* rpe_strip_views(const ggml_tensor* t, bool strip_cont = false) noexcept {
    while (t) {
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            if (t->src[0]) {
                t = t->src[0];
                continue;
            }
            if (t->view_src) {
                t = t->view_src;
                continue;
            }
        }
        if (strip_cont && (t->op == GGML_OP_CONT || t->op == GGML_OP_CPY) && t->src[0]) {
            t = t->src[0];
            continue;
        }
        break;
    }
    return t;
}

const ggml_tensor* rpe_strip_reshape(const ggml_tensor* t) noexcept {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

bool rpe_is_leaf_tensor(const ggml_tensor* t) noexcept {
    return t && t->op == GGML_OP_NONE;
}

bool rpe_match_unary(const ggml_tensor* n, ggml_unary_op uop, const ggml_tensor*& out_in) noexcept {
    if (!n || n->op != GGML_OP_UNARY || !n->src[0]) return false;
    if (ggml_get_unary_op(n) != uop) return false;
    out_in = n->src[0];
    return true;
}

// Match LayerNorm: ADD(MUL(NORM(x), w), b) or MUL(NORM(x), w) (allowing REPEAT/RESHAPE on w/b)
bool rpe_match_layernorm(const ggml_tensor* node, const ggml_tensor*& out_x,
                         const ggml_tensor*& out_w, const ggml_tensor*& out_b,
                         float& out_eps) noexcept {
    out_x = out_w = out_b = nullptr;
    out_eps = 1e-5f;
    if (!node) return false;
    const ggml_tensor* cur = rpe_strip_reshape(node);

    auto extract_1d_leaf = [](const ggml_tensor* t) -> const ggml_tensor* {
        if (!t) return nullptr;
        const ggml_tensor* u = t;
        if (u->op == GGML_OP_REPEAT && u->src[0]) u = u->src[0];
        u = rpe_strip_views(u, /*strip_cont=*/true);
        return rpe_is_leaf_tensor(u) ? u : nullptr;
    };

    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* b1 = extract_1d_leaf(cur->src[1]);
        const ggml_tensor* b0 = extract_1d_leaf(cur->src[0]);
        if (b1) {
            out_b = b1;
            cur = rpe_strip_reshape(cur->src[0]);
        } else if (b0) {
            out_b = b0;
            cur = rpe_strip_reshape(cur->src[1]);
        } else {
            return false;
        }
    }
    if (!cur || cur->op != GGML_OP_MUL || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* w1 = extract_1d_leaf(cur->src[1]);
    const ggml_tensor* w0 = extract_1d_leaf(cur->src[0]);
    const ggml_tensor* norm_n = nullptr;
    if (w1) {
        out_w = w1;
        norm_n = rpe_strip_reshape(cur->src[0]);
    } else if (w0) {
        out_w = w0;
        norm_n = rpe_strip_reshape(cur->src[1]);
    } else {
        return false;
    }
    if (!norm_n || norm_n->op != GGML_OP_NORM || !norm_n->src[0]) return false;
    out_eps = rpe_op_param_f32(norm_n, 0);
    out_x = rpe_strip_reshape(norm_n->src[0]);
    if (out_x && out_x->op == GGML_OP_CONT && out_x->src[0]) {
        out_x = rpe_strip_reshape(out_x->src[0]);
    }
    return out_x != nullptr;
}

// Match Linear: optional ADD(MUL_MAT(w, x), bias) with optional RESHAPE/CONT around x & out
bool rpe_match_linear(const ggml_tensor* node, const ggml_tensor*& out_x,
                      const ggml_tensor*& out_w, const ggml_tensor*& out_b) noexcept {
    out_x = out_w = out_b = nullptr;
    if (!node) return false;
    const ggml_tensor* cur = rpe_strip_reshape(node);

    auto extract_bias = [](const ggml_tensor* t) -> const ggml_tensor* {
        if (!t) return nullptr;
        const ggml_tensor* u = t;
        if (u->op == GGML_OP_REPEAT && u->src[0]) u = u->src[0];
        u = rpe_strip_views(u, /*strip_cont=*/true);
        return rpe_is_leaf_tensor(u) ? u : nullptr;
    };

    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* b1 = extract_bias(cur->src[1]);
        const ggml_tensor* b0 = extract_bias(cur->src[0]);
        if (b1 && rpe_strip_reshape(cur->src[0])->op == GGML_OP_MUL_MAT) {
            out_b = b1;
            cur = rpe_strip_reshape(cur->src[0]);
        } else if (b0 && rpe_strip_reshape(cur->src[1])->op == GGML_OP_MUL_MAT) {
            out_b = b0;
            cur = rpe_strip_reshape(cur->src[1]);
        } else {
            return false;
        }
    }
    if (!cur || cur->op != GGML_OP_MUL_MAT || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* w = rpe_strip_reshape(cur->src[0]);
    if (!rpe_is_leaf_tensor(w) || w->ne[2] != 1 || w->ne[3] != 1) return false;
    out_w = w;
    out_x = rpe_strip_reshape(cur->src[1]);
    return out_x != nullptr;
}

// Match TimeMask4d or MaskingModule: MUL(x, [REPEAT(]RESHAPE(CAST(mask_i32))[)])
bool rpe_match_mask_mul(const ggml_tensor* node, const ggml_tensor*& out_x,
                        const ggml_tensor*& out_mask_i32) noexcept {
    out_x = out_mask_i32 = nullptr;
    if (!node) return false;
    const ggml_tensor* cur = rpe_strip_reshape(node);
    if (cur->op != GGML_OP_MUL || !cur->src[0] || !cur->src[1]) return false;
    auto probe_mask = [](const ggml_tensor* t) -> const ggml_tensor* {
        if (!t) return nullptr;
        const ggml_tensor* u = t;
        if (u->op == GGML_OP_REPEAT && u->src[0]) u = u->src[0];
        u = rpe_strip_views(u, /*strip_cont=*/true);
        if (u && (u->op == GGML_OP_CPY || u->op == GGML_OP_CONT) && u->src[0]) u = u->src[0];
        // ggml_cast lowers to GGML_OP_CPY or GGML_OP_UNARY/none depending on version; check I32 leaf
        if (u && u->src[0] && u->src[0]->type == GGML_TYPE_I32 && rpe_is_leaf_tensor(u->src[0])) {
            return u->src[0];
        }
        if (u && u->type == GGML_TYPE_I32 && rpe_is_leaf_tensor(u)) return u;
        return nullptr;
    };
    if (const ggml_tensor* m1 = probe_mask(cur->src[1])) {
        out_mask_i32 = m1;
        out_x = rpe_strip_reshape(cur->src[0]);
        return true;
    }
    if (const ggml_tensor* m0 = probe_mask(cur->src[0])) {
        out_mask_i32 = m0;
        out_x = rpe_strip_reshape(cur->src[1]);
        return true;
    }
    return false;
}

struct MatchedRelPosConfFfn {
    const ggml_tensor* norm_w = nullptr;
    const ggml_tensor* norm_b = nullptr;
    float norm_eps = 1e-5f;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;
    uint32_t ffn_size = 0;
    float res_scale = 1.0f;
};

struct MatchedRelPosConfLayer {
    MatchedRelPosConfFfn ffn1;
    const ggml_tensor* attn_norm_w = nullptr;
    const ggml_tensor* attn_norm_b = nullptr;
    float attn_norm_eps = 1e-5f;
    const ggml_tensor* qkv_w = nullptr; // Packed [H, 3*H] (if fused)
    const ggml_tensor* qkv_b = nullptr;
    const ggml_tensor* q_w = nullptr;   // Separate Q/K/V (if unfused)
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    const ggml_tensor* pos_bias_u = nullptr;
    const ggml_tensor* pos_bias_v = nullptr;
    const ggml_tensor* projected_pos_emb = nullptr;
    float attn_scale = 0.0f;

    const ggml_tensor* conv_norm_w = nullptr;
    const ggml_tensor* conv_norm_b = nullptr;
    float conv_norm_eps = 1e-5f;
    const ggml_tensor* conv_pw1_w = nullptr;
    const ggml_tensor* conv_pw1_b = nullptr;
    const ggml_tensor* conv_dw_w = nullptr;
    const ggml_tensor* conv_dw_b = nullptr;
    const ggml_tensor* conv_bn_w = nullptr;
    const ggml_tensor* conv_bn_b = nullptr;
    const ggml_tensor* conv_pw2_w = nullptr;
    const ggml_tensor* conv_pw2_b = nullptr;
    uint32_t conv_kernel = 9;
    uint32_t conv_pad_left = 4;
    uint32_t conv_pad_right = 4;

    MatchedRelPosConfFfn ffn2;
    const ggml_tensor* out_norm_w = nullptr;
    const ggml_tensor* out_norm_b = nullptr;
    float out_norm_eps = 1e-5f;
};

struct MatchedRelPosStemStage {
    bool is_depthwise = false;
    bool is_pointwise_1x1 = false;
    bool has_relu = false;
    const ggml_tensor* weight = nullptr;
    const ggml_tensor* bias = nullptr;
    const ggml_tensor* time_mask = nullptr;
    uint32_t in_h = 0, in_w = 0, in_c = 0;
    uint32_t out_h = 0, out_w = 0, out_c = 0;
    uint32_t kh = 1, kw = 1;
    uint32_t sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
};

struct MatchedRelPosConformerGraph {
    const ggml_tensor* input = nullptr;       // [F_in, T_in, 1]
    const ggml_tensor* output = nullptr;      // [H, S, 1]
    const ggml_tensor* keep_mask = nullptr;   // [S, 1] I32 (optional)
    const ggml_tensor* key_mask = nullptr;    // [S] F32 (optional)
    const ggml_tensor* pre_enc_out_w = nullptr;
    const ggml_tensor* pre_enc_out_b = nullptr;
    std::vector<MatchedRelPosStemStage> stem_stages;
    std::vector<MatchedRelPosConfLayer> layers;
    uint32_t in_frames = 0;
    uint32_t in_feat = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t structural_hash = 0;
};

bool rpe_match_silu_ffn(const ggml_tensor* branch, const ggml_tensor* expected_in,
                        MatchedRelPosConfFfn& ffn) noexcept {
    if (!branch || !expected_in) return false;
    const ggml_tensor* cur = rpe_strip_reshape(branch);
    ffn.res_scale = 1.0f;
    if (cur->op == GGML_OP_SCALE && cur->src[0]) {
        ffn.res_scale = rpe_op_param_f32(cur, 0);
        cur = rpe_strip_reshape(cur->src[0]);
    }
    const ggml_tensor* act_out = nullptr;
    if (!rpe_match_linear(cur, act_out, ffn.fc2_w, ffn.fc2_b)) return false;
    const ggml_tensor* fc1_out = nullptr;
    if (!rpe_match_unary(act_out, GGML_UNARY_OP_SILU, fc1_out)) return false;
    const ggml_tensor* ln_out = nullptr;
    if (!rpe_match_linear(fc1_out, ln_out, ffn.fc1_w, ffn.fc1_b)) return false;
    const ggml_tensor* x_in = nullptr;
    if (!rpe_match_layernorm(ln_out, x_in, ffn.norm_w, ffn.norm_b, ffn.norm_eps)) return false;
    if (rpe_strip_reshape(x_in) != rpe_strip_reshape(expected_in)) return false;
    ffn.ffn_size = static_cast<uint32_t>(ffn.fc1_w->ne[1]);
    return ffn.ffn_size > 0 && (ffn.ffn_size % 16u) == 0;
}

// Match stem Conv2D: either GGML_OP_CONV_2D or CONT(PERMUTE(RESHAPE(MUL_MAT(IM2COL(w, x), w))))
bool rpe_match_conv2d(const ggml_tensor* node, const ggml_tensor*& out_w, const ggml_tensor*& out_x,
                      uint32_t& sw, uint32_t& sh, uint32_t& pw, uint32_t& ph,
                      uint32_t& dw, uint32_t& dh) noexcept {
    if (!node) return false;
    const ggml_tensor* cur = rpe_strip_views(node, /*strip_cont=*/true);
    if (!cur) return false;
    if (cur->op == GGML_OP_CONV_2D && cur->src[0] && cur->src[1]) {
        const ggml_tensor* w = rpe_strip_views(cur->src[0], true);
        const ggml_tensor* x = cur->src[1];
        if (!rpe_is_leaf_tensor(w)) return false;
        const int32_t s0 = rpe_op_param_i32(cur, 0);
        const int32_t s1 = rpe_op_param_i32(cur, 1);
        const int32_t p0 = rpe_op_param_i32(cur, 2);
        const int32_t p1 = rpe_op_param_i32(cur, 3);
        const int32_t d0 = rpe_op_param_i32(cur, 4);
        const int32_t d1 = rpe_op_param_i32(cur, 5);
        if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;
        out_w = w;
        out_x = x;
        sw = static_cast<uint32_t>(s0);
        sh = static_cast<uint32_t>(s1);
        pw = static_cast<uint32_t>(p0);
        ph = static_cast<uint32_t>(p1);
        dw = static_cast<uint32_t>(d0);
        dh = static_cast<uint32_t>(d1);
        return true;
    }
    if (cur->op == GGML_OP_MUL_MAT && cur->src[0] && cur->src[1]) {
        const ggml_tensor* s0_n = rpe_strip_views(cur->src[0], true);
        const ggml_tensor* s1_n = rpe_strip_views(cur->src[1], true);
        const ggml_tensor* im2col = nullptr;
        const ggml_tensor* w_cand = nullptr;
        if (s0_n && s0_n->op == GGML_OP_IM2COL && s0_n->src[0] && s0_n->src[1]) {
            im2col = s0_n;
            w_cand = s1_n;
        } else if (s1_n && s1_n->op == GGML_OP_IM2COL && s1_n->src[0] && s1_n->src[1]) {
            im2col = s1_n;
            w_cand = s0_n;
        }
        if (im2col && w_cand) {
            const ggml_tensor* w = rpe_strip_views(im2col->src[0], true);
            const ggml_tensor* x = im2col->src[1];
            if (!rpe_is_leaf_tensor(w) || w != w_cand) return false;
            const int32_t s0 = rpe_op_param_i32(im2col, 0);
            const int32_t s1 = rpe_op_param_i32(im2col, 1);
            const int32_t p0 = rpe_op_param_i32(im2col, 2);
            const int32_t p1 = rpe_op_param_i32(im2col, 3);
            const int32_t d0 = rpe_op_param_i32(im2col, 4);
            const int32_t d1 = rpe_op_param_i32(im2col, 5);
            if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;
            out_w = w;
            out_x = x;
            sw = static_cast<uint32_t>(s0);
            sh = static_cast<uint32_t>(s1);
            pw = static_cast<uint32_t>(p0);
            ph = static_cast<uint32_t>(p1);
            dw = static_cast<uint32_t>(d0);
            dh = static_cast<uint32_t>(d1);
            return true;
        }
    }
    return false;
}

bool match_relpos_conformer_encoder_graph(const ggml_cgraph* cgraph, MatchedRelPosConformerGraph& out,
                                          bool /*debug_log*/ = false) {
    out = MatchedRelPosConformerGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 100) return false;

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur || cur->type != GGML_TYPE_F32 || cur->ne[2] != 1 || cur->ne[3] != 1) return false;
    const uint32_t H = static_cast<uint32_t>(cur->ne[0]);
    const uint32_t S = static_cast<uint32_t>(cur->ne[1]);
    if (H < 128u || (H % 16u) != 0 || S == 0) return false;

    // Fast reject: final node must be LayerNorm
    const ggml_tensor* probe_x = nullptr;
    const ggml_tensor* probe_w = nullptr;
    const ggml_tensor* probe_b = nullptr;
    float probe_eps = 0.0f;
    if (!rpe_match_layernorm(cur, probe_x, probe_w, probe_b, probe_eps)) return false;

    out.output = cur;
    out.H = H;
    out.S = S;

    std::vector<MatchedRelPosConfLayer> rev_layers;
    rev_layers.reserve(32u);

    auto match_one_layer = [&](const ggml_tensor* layer_out, const ggml_tensor*& out_prev_x,
                               MatchedRelPosConfLayer& ly) -> bool {
        // 1. Out LayerNorm
        const ggml_tensor* post_ff2 = nullptr;
        if (!rpe_match_layernorm(layer_out, post_ff2, ly.out_norm_w, ly.out_norm_b, ly.out_norm_eps)) {
            return false;
        }
        // 2. FFN2 residual ADD(post_conv, ff2_branch)
        if (!post_ff2 || post_ff2->op != GGML_OP_ADD || !post_ff2->src[0] || !post_ff2->src[1]) {
            return false;
        }
        const ggml_tensor* post_conv = nullptr;
        if (rpe_match_silu_ffn(post_ff2->src[1], post_ff2->src[0], ly.ffn2)) {
            post_conv = post_ff2->src[0];
        } else if (rpe_match_silu_ffn(post_ff2->src[0], post_ff2->src[1], ly.ffn2)) {
            post_conv = post_ff2->src[1];
        } else {
            return false;
        }

        // 3. Conv module residual ADD(post_attn, conv_branch)
        post_conv = rpe_strip_reshape(post_conv);
        if (!post_conv || post_conv->op != GGML_OP_ADD || !post_conv->src[0] || !post_conv->src[1]) {
            return false;
        }
        auto match_conv_branch = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* act_out = nullptr;
            if (!rpe_match_linear(br, act_out, ly.conv_pw2_w, ly.conv_pw2_b)) return false;
            const ggml_tensor* post_dw = nullptr;
            if (!rpe_match_unary(act_out, GGML_UNARY_OP_SILU, post_dw)) return false;
            // Optional channel affine: ADD(MUL(x, bn_w), bn_b)
            post_dw = rpe_strip_reshape(post_dw);
            if (post_dw->op == GGML_OP_ADD && post_dw->src[0] && post_dw->src[1]) {
                auto get_leaf = [](const ggml_tensor* t) -> const ggml_tensor* {
                    if (t && t->op == GGML_OP_REPEAT && t->src[0]) t = t->src[0];
                    t = rpe_strip_views(t, true);
                    return rpe_is_leaf_tensor(t) ? t : nullptr;
                };
                const ggml_tensor* nb = get_leaf(post_dw->src[1]);
                const ggml_tensor* mul_n = post_dw->src[0];
                if (!nb) {
                    nb = get_leaf(post_dw->src[0]);
                    mul_n = post_dw->src[1];
                }
                if (nb && mul_n && mul_n->op == GGML_OP_MUL && mul_n->src[0] && mul_n->src[1]) {
                    const ggml_tensor* nw = get_leaf(mul_n->src[1]);
                    const ggml_tensor* m_in = mul_n->src[0];
                    if (!nw) {
                        nw = get_leaf(mul_n->src[0]);
                        m_in = mul_n->src[1];
                    }
                    if (nw && static_cast<uint32_t>(ggml_nelements(nw)) == H &&
                        static_cast<uint32_t>(ggml_nelements(nb)) == H) {
                        ly.conv_bn_w = nw;
                        ly.conv_bn_b = nb;
                        post_dw = m_in;
                    }
                }
            }
            // Strip transpose/permute/cont/reshape back to optional DW bias + CONV_2D_DW
            const ggml_tensor* dw_out = rpe_strip_views(post_dw, /*strip_cont=*/true);
            if (dw_out && dw_out->op == GGML_OP_ADD && dw_out->src[0] && dw_out->src[1]) {
                auto get_leaf = [](const ggml_tensor* t) -> const ggml_tensor* {
                    if (t && t->op == GGML_OP_REPEAT && t->src[0]) t = t->src[0];
                    t = rpe_strip_views(t, true);
                    return rpe_is_leaf_tensor(t) ? t : nullptr;
                };
                if (const ggml_tensor* b1 = get_leaf(dw_out->src[1])) {
                    ly.conv_dw_b = b1;
                    dw_out = rpe_strip_views(dw_out->src[0], true);
                } else if (const ggml_tensor* b0 = get_leaf(dw_out->src[0])) {
                    ly.conv_dw_b = b0;
                    dw_out = rpe_strip_views(dw_out->src[1], true);
                }
            }
            if (!dw_out || dw_out->op != GGML_OP_CONV_2D_DW || !dw_out->src[0] || !dw_out->src[1]) {
                return false;
            }
            const ggml_tensor* dw_w = rpe_strip_views(dw_out->src[0], true);
            if (!rpe_is_leaf_tensor(dw_w)) return false;
            ly.conv_dw_w = dw_w;
            ly.conv_kernel = static_cast<uint32_t>(dw_out->src[0]->ne[0]);
            const uint32_t conv_pad_w = static_cast<uint32_t>(rpe_op_param_i32(dw_out, 2));
            const ggml_tensor* dw_in = rpe_strip_views(dw_out->src[1], true);
            if (dw_in && dw_in->op == GGML_OP_PAD && dw_in->src[0]) {
                ly.conv_pad_left = static_cast<uint32_t>(rpe_op_param_i32(dw_in, 0));
                ly.conv_pad_right = static_cast<uint32_t>(rpe_op_param_i32(dw_in, 1));
                dw_in = dw_in->src[0];
            } else {
                ly.conv_pad_left = conv_pad_w;
                ly.conv_pad_right = conv_pad_w;
            }
            if (ly.conv_kernel == 0 || ly.conv_pad_left + ly.conv_pad_right != ly.conv_kernel - 1u) {
                return false;
            }
            // Strip transpose/permute/cont back to optional keep_mask -> GLU -> PW1 -> LayerNorm
            const ggml_tensor* glu_out = rpe_strip_views(dw_in, true);
            const ggml_tensor* km_in = nullptr;
            const ggml_tensor* km_t = nullptr;
            if (rpe_match_mask_mul(glu_out, km_in, km_t)) {
                if (!out.keep_mask) out.keep_mask = km_t;
                else if (out.keep_mask != km_t) return false;
                glu_out = rpe_strip_reshape(km_in);
            }
            // Match Split-GLU: MUL(view_0(pw1), SIGMOID([CONT(]view_H(pw1)[)]))
            if (!glu_out || glu_out->op != GGML_OP_MUL || !glu_out->src[0] || !glu_out->src[1]) {
                return false;
            }
            const ggml_tensor* val_v = glu_out->src[0];
            const ggml_tensor* gate_sig = glu_out->src[1];
            const ggml_tensor* gate_v = nullptr;
            if (!rpe_match_unary(gate_sig, GGML_UNARY_OP_SIGMOID, gate_v)) {
                std::swap(val_v, gate_sig);
                if (!rpe_match_unary(gate_sig, GGML_UNARY_OP_SIGMOID, gate_v)) return false;
            }
            const ggml_tensor* pw1_from_val = rpe_strip_views(val_v, true);
            const ggml_tensor* pw1_from_gate = rpe_strip_views(gate_v, true);
            if (!pw1_from_val || pw1_from_val != pw1_from_gate) return false;
            const ggml_tensor* ln_out = nullptr;
            if (!rpe_match_linear(pw1_from_val, ln_out, ly.conv_pw1_w, ly.conv_pw1_b)) return false;
            if (ly.conv_pw1_w->ne[1] != static_cast<int64_t>(2u * H)) return false;
            const ggml_tensor* x_in = nullptr;
            if (!rpe_match_layernorm(ln_out, x_in, ly.conv_norm_w, ly.conv_norm_b, ly.conv_norm_eps)) {
                return false;
            }
            return rpe_strip_reshape(x_in) == rpe_strip_reshape(exp_in);
        };

        const ggml_tensor* post_attn = nullptr;
        if (match_conv_branch(post_conv->src[1], post_conv->src[0])) {
            post_attn = post_conv->src[0];
        } else if (match_conv_branch(post_conv->src[0], post_conv->src[1])) {
            post_attn = post_conv->src[1];
        } else {
            return false;
        }

        // 4. RelPos Self-Attention residual ADD(post_ff1, attn_branch)
        post_attn = rpe_strip_reshape(post_attn);
        if (!post_attn || post_attn->op != GGML_OP_ADD || !post_attn->src[0] || !post_attn->src[1]) {
            return false;
        }
        auto match_attn_branch = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* ctx_flat = nullptr;
            if (!rpe_match_linear(br, ctx_flat, ly.o_w, ly.o_b)) return false;
            const ggml_tensor* ctx_node = rpe_strip_views(ctx_flat, true);
            if (!ctx_node) return false;

            const ggml_tensor* q_u = nullptr;
            const ggml_tensor* q_v = nullptr;
            const ggml_tensor* k_h = nullptr;
            const ggml_tensor* v_h = nullptr;
            const ggml_tensor* p_h = nullptr;
            const ggml_tensor* attn_mask = nullptr;
            uint32_t n_heads = 0;
            uint32_t head_dim = 0;

            if (ctx_node->op == GGML_OP_MUL_MAT && ctx_node->src[0] && ctx_node->src[1]) {
                // Non-flash path: MUL_MAT(v_heads, SOFT_MAX(ADD(AC, BD), mask))
                // Wait: in GGML, MatMulModule(attn, v_heads) computes MUL_MAT(v_T, attn)
                // Let's identify which src is SOFT_MAX and which is V
                const ggml_tensor* sm = rpe_strip_views(ctx_node->src[1], true);
                const ggml_tensor* v_src = ctx_node->src[0];
                if (!sm || sm->op != GGML_OP_SOFT_MAX) {
                    sm = rpe_strip_views(ctx_node->src[0], true);
                    v_src = ctx_node->src[1];
                }
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                ly.attn_scale = rpe_op_param_f32(sm, 0);
                attn_mask = sm->src[1];
                v_h = v_src;

                const ggml_tensor* scores = rpe_strip_views(sm->src[0], true);
                if (!scores || scores->op != GGML_OP_ADD || !scores->src[0] || !scores->src[1]) {
                    return false;
                }
                // Identify matrix_ac (ne[0]==S, direct MUL_MAT) vs matrix_bd (VIEW of MUL_MAT with ne[0]==2*S-1)
                auto is_bd_view = [&](const ggml_tensor* t, const ggml_tensor*& bd_mm) -> bool {
                    if (!t) return false;
                    const ggml_tensor* u = t;
                    if (u->op == GGML_OP_CONT && u->src[0]) u = u->src[0];
                    if (u->op == GGML_OP_VIEW) {
                        const ggml_tensor* base = u->src[0] ? u->src[0] : u->view_src;
                        if (base && base->op == GGML_OP_MUL_MAT &&
                            base->ne[0] == static_cast<int64_t>(2u * S - 1u) &&
                            base->ne[1] == static_cast<int64_t>(S)) {
                            bd_mm = base;
                            return true;
                        }
                    }
                    return false;
                };
                const ggml_tensor* ac_mm = nullptr;
                const ggml_tensor* bd_mm = nullptr;
                if (is_bd_view(scores->src[1], bd_mm)) {
                    ac_mm = rpe_strip_views(scores->src[0], true);
                } else if (is_bd_view(scores->src[0], bd_mm)) {
                    ac_mm = rpe_strip_views(scores->src[1], true);
                } else {
                    return false;
                }
                if (!ac_mm || ac_mm->op != GGML_OP_MUL_MAT || !ac_mm->src[0] || !ac_mm->src[1]) {
                    return false;
                }
                // ac_mm = MUL_MAT(k_heads, q_u) -> ne[0] = S, ne[1] = S, ne[2] = heads
                n_heads = static_cast<uint32_t>(ac_mm->ne[2]);
                if (n_heads == 0 || (H % n_heads) != 0) return false;
                head_dim = H / n_heads;

                // Find which operand of ac_mm is q_u (ADD with pos_bias_u) and which is k_h
                auto extract_q_bias = [&](const ggml_tensor* t, const ggml_tensor*& out_q_h,
                                          const ggml_tensor*& out_pb) -> bool {
                    const ggml_tensor* u = rpe_strip_views(t, true);
                    if (!u || u->op != GGML_OP_ADD || !u->src[0] || !u->src[1]) return false;
                    auto get_pb = [](const ggml_tensor* x) -> const ggml_tensor* {
                        if (x && x->op == GGML_OP_REPEAT && x->src[0]) x = x->src[0];
                        x = rpe_strip_views(x, true);
                        return rpe_is_leaf_tensor(x) ? x : nullptr;
                    };
                    if (const ggml_tensor* b1 = get_pb(u->src[1])) {
                        out_pb = b1;
                        out_q_h = u->src[0];
                        return true;
                    }
                    if (const ggml_tensor* b0 = get_pb(u->src[0])) {
                        out_pb = b0;
                        out_q_h = u->src[1];
                        return true;
                    }
                    return false;
                };
                const ggml_tensor* q_h_u = nullptr;
                if (extract_q_bias(ac_mm->src[1], q_h_u, ly.pos_bias_u)) {
                    q_u = q_h_u;
                    k_h = ac_mm->src[0];
                } else if (extract_q_bias(ac_mm->src[0], q_h_u, ly.pos_bias_u)) {
                    q_u = q_h_u;
                    k_h = ac_mm->src[1];
                } else {
                    return false;
                }
                const ggml_tensor* q_h_v = nullptr;
                if (extract_q_bias(bd_mm->src[1], q_h_v, ly.pos_bias_v)) {
                    q_v = q_h_v;
                    p_h = bd_mm->src[0];
                } else if (extract_q_bias(bd_mm->src[0], q_h_v, ly.pos_bias_v)) {
                    q_v = q_h_v;
                    p_h = bd_mm->src[1];
                } else {
                    return false;
                }
            } else {
                return false;
            }

            if (out.n_heads == 0) {
                out.n_heads = n_heads;
                out.head_dim = head_dim;
            } else if (out.n_heads != n_heads || out.head_dim != head_dim) {
                return false;
            }

            // Trace projected_pos_emb leaf
            const ggml_tensor* p_leaf = rpe_strip_views(p_h, true);
            if (!rpe_is_leaf_tensor(p_leaf) ||
                p_leaf->ne[0] != static_cast<int64_t>(H) ||
                p_leaf->ne[1] != static_cast<int64_t>(2u * S - 1u)) {
                return false;
            }
            ly.projected_pos_emb = p_leaf;

            // Trace optional key_mask (attention_mask = REPEAT(attention_keys))
            if (attn_mask) {
                const ggml_tensor* km = attn_mask;
                if (km->op == GGML_OP_REPEAT && km->src[0]) km = km->src[0];
                km = rpe_strip_views(km, true);
                if (rpe_is_leaf_tensor(km) && km->type == GGML_TYPE_F32 &&
                    static_cast<uint32_t>(ggml_nelements(km)) == S) {
                    if (!out.key_mask) out.key_mask = km;
                    else if (out.key_mask != km) return false;
                } else {
                    return false;
                }
            }

            // Trace Q, K, V back to either fused QKV Linear or 3 separate Linears
            const ggml_tensor* q_base = rpe_strip_views(q_u, true);
            const ggml_tensor* qv_base = rpe_strip_views(q_v, true);
            const ggml_tensor* k_base = rpe_strip_views(k_h, true);
            const ggml_tensor* v_base = rpe_strip_views(v_h, true);
            if (!q_base || q_base != qv_base) return false;

            const ggml_tensor* attn_ln_out = nullptr;
            if (q_base == k_base && q_base == v_base) {
                if (!rpe_match_linear(q_base, attn_ln_out, ly.qkv_w, ly.qkv_b)) return false;
                if (ly.qkv_w->ne[1] != static_cast<int64_t>(3u * H)) return false;
            } else {
                const ggml_tensor* k_ln = nullptr;
                const ggml_tensor* v_ln = nullptr;
                if (!rpe_match_linear(q_base, attn_ln_out, ly.q_w, ly.q_b)) return false;
                if (!rpe_match_linear(k_base, k_ln, ly.k_w, ly.k_b)) return false;
                if (!rpe_match_linear(v_base, v_ln, ly.v_w, ly.v_b)) return false;
                if (rpe_strip_reshape(k_ln) != rpe_strip_reshape(attn_ln_out) ||
                    rpe_strip_reshape(v_ln) != rpe_strip_reshape(attn_ln_out)) {
                    return false;
                }
            }
            const ggml_tensor* x_in = nullptr;
            if (!rpe_match_layernorm(attn_ln_out, x_in, ly.attn_norm_w, ly.attn_norm_b, ly.attn_norm_eps)) {
                return false;
            }
            return rpe_strip_reshape(x_in) == rpe_strip_reshape(exp_in);
        };

        const ggml_tensor* post_ff1 = nullptr;
        if (match_attn_branch(post_attn->src[1], post_attn->src[0])) {
            post_ff1 = post_attn->src[0];
        } else if (match_attn_branch(post_attn->src[0], post_attn->src[1])) {
            post_ff1 = post_attn->src[1];
        } else {
            return false;
        }

        // 5. FFN1 residual ADD(layer_in, ff1_branch)
        post_ff1 = rpe_strip_reshape(post_ff1);
        if (!post_ff1 || post_ff1->op != GGML_OP_ADD || !post_ff1->src[0] || !post_ff1->src[1]) {
            return false;
        }
        if (rpe_match_silu_ffn(post_ff1->src[1], post_ff1->src[0], ly.ffn1)) {
            out_prev_x = post_ff1->src[0];
            return true;
        }
        if (rpe_match_silu_ffn(post_ff1->src[0], post_ff1->src[1], ly.ffn1)) {
            out_prev_x = post_ff1->src[1];
            return true;
        }
        return false;
    };

    const ggml_tensor* cursor = out.output;
    while (cursor) {
        MatchedRelPosConfLayer ly;
        const ggml_tensor* prev_x = nullptr;
        if (!match_one_layer(cursor, prev_x, ly)) break;
        rev_layers.push_back(ly);
        cursor = prev_x;
    }
    if (rev_layers.size() < 2u) {
        return false;
    }
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());

    // Match Pre-Encoder Linear: Linear(pre_enc_out_w, pre_enc_out_b)
    const ggml_tensor* stem_flat = nullptr;
    if (!rpe_match_linear(cursor, stem_flat, out.pre_enc_out_w, out.pre_enc_out_b)) {
        return false;
    }

    // Strip Reshape -> Cont -> Permute({0,2,1,3}) back to last stem conv stage
    const ggml_tensor* stem_cur = rpe_strip_views(stem_flat, /*strip_cont=*/true);

    std::vector<MatchedRelPosStemStage> rev_stem;
    while (stem_cur && !rpe_is_leaf_tensor(stem_cur)) {
        MatchedRelPosStemStage st;
        const ggml_tensor* p = rpe_strip_reshape(stem_cur);

        // Optional ReLU
        const ggml_tensor* relu_in = nullptr;
        if (rpe_match_unary(p, GGML_UNARY_OP_RELU, relu_in)) {
            st.has_relu = true;
            p = rpe_strip_reshape(relu_in);
        }
        // Optional TimeMask4d
        const ggml_tensor* tm_in = nullptr;
        const ggml_tensor* tm_i32 = nullptr;
        if (rpe_match_mask_mul(p, tm_in, tm_i32)) {
            st.time_mask = tm_i32;
            p = rpe_strip_reshape(tm_in);
        }
        // Optional Bias ADD
        if (p && p->op == GGML_OP_ADD && p->src[0] && p->src[1]) {
            auto get_leaf = [](const ggml_tensor* t) -> const ggml_tensor* {
                if (t && t->op == GGML_OP_REPEAT && t->src[0]) t = t->src[0];
                t = rpe_strip_views(t, true);
                return rpe_is_leaf_tensor(t) ? t : nullptr;
            };
            if (const ggml_tensor* b1 = get_leaf(p->src[1])) {
                st.bias = b1;
                p = rpe_strip_reshape(p->src[0]);
            } else if (const ggml_tensor* b0 = get_leaf(p->src[0])) {
                st.bias = b0;
                p = rpe_strip_reshape(p->src[1]);
            }
        }
        // Conv2D_DW or Conv2D
        if (p && p->op == GGML_OP_CONV_2D_DW && p->src[0] && p->src[1]) {
            const ggml_tensor* w = rpe_strip_views(p->src[0], true);
            const ggml_tensor* x = p->src[1];
            if (!rpe_is_leaf_tensor(w) || w->ne[2] != 1 || w->ne[3] != x->ne[2] || x->ne[3] != 1) {
                return false;
            }
            st.is_depthwise = true;
            st.weight = w;
            st.kw = static_cast<uint32_t>(w->ne[0]);
            st.kh = static_cast<uint32_t>(w->ne[1]);
            st.in_c = static_cast<uint32_t>(x->ne[2]);
            st.out_c = static_cast<uint32_t>(p->ne[2]);
            st.in_w = static_cast<uint32_t>(x->ne[0]);
            st.in_h = static_cast<uint32_t>(x->ne[1]);
            st.out_w = static_cast<uint32_t>(p->ne[0]);
            st.out_h = static_cast<uint32_t>(p->ne[1]);
            st.sw = static_cast<uint32_t>(rpe_op_param_i32(p, 0));
            st.sh = static_cast<uint32_t>(rpe_op_param_i32(p, 1));
            st.pw = static_cast<uint32_t>(rpe_op_param_i32(p, 2));
            st.ph = static_cast<uint32_t>(rpe_op_param_i32(p, 3));
            st.dw = static_cast<uint32_t>(rpe_op_param_i32(p, 4));
            st.dh = static_cast<uint32_t>(rpe_op_param_i32(p, 5));
            rev_stem.push_back(st);
            stem_cur = rpe_strip_views(x, true);
        } else {
            const ggml_tensor* w = nullptr;
            const ggml_tensor* x = nullptr;
            if (!rpe_match_conv2d(p, w, x, st.sw, st.sh, st.pw, st.ph, st.dw, st.dh)) {
                return false;
            }
            if (x->ne[3] != 1) return false;
            st.is_depthwise = false;
            st.weight = w;
            st.kw = static_cast<uint32_t>(w->ne[0]);
            st.kh = static_cast<uint32_t>(w->ne[1]);
            st.in_c = static_cast<uint32_t>(w->ne[2]);
            st.out_c = static_cast<uint32_t>(w->ne[3]);
            st.in_w = static_cast<uint32_t>(x->ne[0]);
            st.in_h = static_cast<uint32_t>(x->ne[1]);
            st.out_w = static_cast<uint32_t>(p->ne[0]);
            st.out_h = static_cast<uint32_t>(p->ne[1]);
            st.is_pointwise_1x1 = (st.kh == 1u && st.kw == 1u && st.sh == 1u && st.sw == 1u &&
                                   st.ph == 0u && st.pw == 0u && st.dh == 1u && st.dw == 1u &&
                                   (st.in_c % 16u) == 0 && (st.out_c % 16u) == 0);
            rev_stem.push_back(st);
            stem_cur = rpe_strip_views(x, true);
        }
    }

    if (rev_stem.empty() || !rpe_is_leaf_tensor(stem_cur) || stem_cur->type != GGML_TYPE_F32) {
        return false;
    }
    out.stem_stages.assign(rev_stem.rbegin(), rev_stem.rend());
    out.input = stem_cur;
    out.in_feat = out.stem_stages.front().in_w;
    out.in_frames = out.stem_stages.front().in_h;
    if (out.stem_stages.front().in_c != 1u || out.stem_stages.back().out_h != S) return false;
    if (static_cast<uint64_t>(out.in_frames) * out.in_feat != static_cast<uint64_t>(ggml_nelements(out.input))) {
        return false;
    }

    uint64_t h = 0x52454C504F534331ULL;
    h = rpe_mix_hash(h, (static_cast<uint64_t>(out.in_frames) << 32) | out.in_feat);
    h = rpe_mix_hash(h, (static_cast<uint64_t>(out.S) << 32) | out.H);
    h = rpe_mix_hash(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.head_dim);
    h = rpe_mix_hash(h, (static_cast<uint64_t>(out.layers.size()) << 32) | out.stem_stages.size());
    h = rpe_mix_hash(h, reinterpret_cast<uintptr_t>(out.pre_enc_out_w->data));
    h = rpe_mix_hash(h, reinterpret_cast<uintptr_t>(out.layers.front().o_w->data));
    h = rpe_mix_hash(h, reinterpret_cast<uintptr_t>(out.layers.back().o_w->data));
    h = rpe_mix_hash(h, (out.keep_mask ? 1ULL : 0ULL) | (out.key_mask ? 2ULL : 0ULL));
    out.structural_hash = h;
    return true;
}

} // namespace

bool try_execute_shared_input_linear_batch(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes < 4 || n_nodes > 512) return false;

    // Pure-topology match: every compute node is MUL_MAT(W_i, shared_X) or CPY(mm_i, dst_i)
    struct ProjItem {
        const ggml_tensor* weight = nullptr;
        const ggml_tensor* mm_node = nullptr;
        const ggml_tensor* dst_node = nullptr;
    };
    std::vector<ProjItem> items;
    const ggml_tensor* shared_x = nullptr;
    std::unordered_map<const ggml_tensor*, size_t> mm_to_idx;

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (!n) return false;
        if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_CONT) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1]) {
            const ggml_tensor* w = rpe_strip_reshape(n->src[0]);
            const ggml_tensor* x = rpe_strip_reshape(n->src[1]);
            if (!rpe_is_leaf_tensor(w) || w->ne[2] != 1 || w->ne[3] != 1) return false;
            if (!rpe_is_leaf_tensor(x)) return false;
            if (!shared_x) shared_x = x;
            else if (shared_x != x) return false;
            mm_to_idx[n] = items.size();
            items.push_back(ProjItem{w, n, n});
        } else if (n->op == GGML_OP_CPY && n->src[0] && n->src[1]) {
            const ggml_tensor* src_mm = rpe_strip_reshape(n->src[0]);
            auto it = mm_to_idx.find(src_mm);
            if (it == mm_to_idx.end()) return false;
            if (n->src[1]->type != GGML_TYPE_F32) return false;
            items[it->second].dst_node = n->src[1];
        } else {
            return false;
        }
    }

    if (!shared_x || items.size() < 2u || shared_x->type != GGML_TYPE_F32) return false;
    const uint32_t K = static_cast<uint32_t>(shared_x->ne[0]);
    const uint64_t M64 = static_cast<uint64_t>(shared_x->ne[1]) * shared_x->ne[2] * shared_x->ne[3];
    if (K == 0 || (K % 16u) != 0 || M64 == 0 || M64 > UINT32_MAX) return false;
    const uint32_t M = static_cast<uint32_t>(M64);

    ggml_backend_buffer_t w_ggml_buf = items[0].weight->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;
    for (const auto& it : items) {
        if (!it.weight->buffer || it.weight->buffer != w_ggml_buf) return false;
        if (it.weight->ne[0] != static_cast<int64_t>(K)) return false;
    }

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    uint64_t pkey = 0x53484C494E424154ULL;
    pkey = rpe_mix_hash(pkey, wbuf->base_addr);
    pkey = rpe_mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    pkey = rpe_mix_hash(pkey, (static_cast<uint64_t>(M) << 32) | K);
    pkey = rpe_mix_hash(pkey, items.size());
    for (const auto& it : items) {
        pkey = rpe_mix_hash(pkey, wbuf->offset_of(it.weight));
        pkey = rpe_mix_hash(pkey, static_cast<uint64_t>(it.weight->ne[1]));
    }

    auto& cs = get_conformer_state(ctx);
    auto pit = cs.shared_lin_plans.find(pkey);
    if (pit == cs.shared_lin_plans.end()) {
        if (cs.shared_lin_plans.size() >= ConformerBackendState::kMaxEncPlans && !cs.shared_lin_lru.empty()) {
            cs.shared_lin_plans.erase(cs.shared_lin_lru.front());
            cs.shared_lin_lru.pop_front();
        }
        SharedInputLinearBatchPlan plan;
        plan.hash = pkey;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.M = M;
        plan.K = K;
        plan.K_pad = align_up(K, 16u);
        plan.Ns.reserve(items.size());
        plan.N_pads.reserve(items.size());

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(items.size());
        for (const auto& it : items) {
            const uint32_t N = static_cast<uint32_t>(it.weight->ne[1]);
            const uint32_t N_pad = align_up(N, 16u);
            plan.Ns.push_back(N);
            plan.N_pads.push_back(N_pad);
            wreqs.push_back({it.weight, N_pad});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return false;
        }

        uint64_t act_cur = 0;
        plan.off_in = act_cur;
        act_cur += align_up_sz(static_cast<size_t>(M) * plan.K_pad * sizeof(uint16_t), 4096u);
        plan.off_outs.resize(items.size(), 0ULL);
        for (size_t i = 0; i < items.size(); ++i) {
            plan.off_outs[i] = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(M) * plan.N_pads[i] * sizeof(uint16_t), 4096u);
        }
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18u);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& mat = find_whisper_mat(plan.wslab, wbuf, items[i].weight, plan.N_pads[i]);
            emit_whisper_linear(cmd, M, plan.off_in, kTagActNeuron, plan.off_outs[i], mat, wbuf, nullptr);
        }
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        pit = cs.shared_lin_plans.emplace(pkey, std::move(plan)).first;
        cs.shared_lin_lru.push_back(pkey);
    }

    auto& plan = pit->second;
    {
        auto x_f32 = fetch_tensor_as_f32_flat(shared_x);
        std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * plan.K_pad, 0u);
        f32_to_bf16_vec(x_f32.data(), x_bf16.data(), x_f32.size());
        plan.act_ion.upload(x_bf16.data(), x_bf16.size() * sizeof(uint16_t), plan.off_in);
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    std::vector<uint16_t> out_bf16;
    std::vector<float> out_f32;
    for (size_t i = 0; i < items.size(); ++i) {
        const uint32_t N = plan.Ns[i];
        const uint32_t N_pad = plan.N_pads[i];
        out_bf16.resize(static_cast<size_t>(M) * N_pad);
        out_f32.resize(static_cast<size_t>(M) * N);
        plan.act_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_outs[i]);
        if (N_pad == N) {
            bf16_to_f32_vec(out_bf16.data(), out_f32.data(), out_f32.size());
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                bf16_to_f32_vec(out_bf16.data() + static_cast<size_t>(m) * N_pad,
                                out_f32.data() + static_cast<size_t>(m) * N, N);
            }
        }
        store_f32_to_tensor(items[i].dst_node, out_f32);
    }

    if (ctx.debug) {
        std::fprintf(stderr, "[cv84x6-audio] FUSED SharedInputLinearBatch: projs=%zu M=%u K=%u (1 launch)\n",
                     items.size(), M, K);
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

bool try_execute_relpos_conformer_encoder(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedRelPosConformerGraph g;
    if (!match_relpos_conformer_encoder_graph(cgraph, g, ctx.debug)) {
        return false;
    }

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    ggml_backend_buffer_t w_ggml_buf = g.pre_enc_out_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.pre_enc_out_w)) return false;
    for (const auto& st : g.stem_stages) {
        if (st.is_depthwise && (st.in_c % 16u) != 0) return false;
    }
    for (const auto& ly : g.layers) {
        if (!check_w(ly.ffn1.fc1_w) || !check_w(ly.ffn1.fc2_w) ||
            !check_w(ly.qkv_w) || !check_w(ly.q_w) || !check_w(ly.k_w) || !check_w(ly.v_w) ||
            !check_w(ly.o_w) || !check_w(ly.conv_pw1_w) || !check_w(ly.conv_pw2_w) ||
            !check_w(ly.ffn2.fc1_w) || !check_w(ly.ffn2.fc2_w)) {
            return false;
        }
    }

    constexpr uint8_t kTagRelPosP = 21u;
    auto& cs = get_conformer_state(ctx);
    const uint64_t pkey = g.structural_hash ^
                          wbuf->base_addr ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);

    auto it = cs.relpos_enc_plans.find(pkey);
    if (it == cs.relpos_enc_plans.end()) {
        if (cs.relpos_enc_plans.size() >= ConformerBackendState::kMaxEncPlans && !cs.relpos_enc_lru.empty()) {
            cs.relpos_enc_plans.erase(cs.relpos_enc_lru.front());
            cs.relpos_enc_lru.pop_front();
        }

        RelPosConformerEncPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.in_frames = g.in_frames;
        plan.in_feat = g.in_feat;
        plan.S = g.S;
        plan.H = g.H;
        plan.n_layers = static_cast<uint32_t>(g.layers.size());
        plan.has_keep_mask = (g.keep_mask != nullptr);
        plan.has_key_mask = (g.key_mask != nullptr);

        const auto attn_sp = plan_relpos_self_attn_scratch(g.S, g.n_heads, g.head_dim);
        plan.S_pad = attn_sp.s_pad;

        // 1. Build 2D linear weight slab (zero-copy reuses repacked_map for Q8_0/Q4_K/etc.)
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 10u + 2u);
        wreqs.push_back({g.pre_enc_out_w, 0u});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.ffn1.fc1_w, 0u});
            wreqs.push_back({ly.ffn1.fc2_w, 0u});
            if (ly.qkv_w) {
                wreqs.push_back({ly.qkv_w, 0u});
            } else {
                wreqs.push_back({ly.q_w, 0u});
                wreqs.push_back({ly.k_w, 0u});
                wreqs.push_back({ly.v_w, 0u});
            }
            wreqs.push_back({ly.o_w, 0u});
            wreqs.push_back({ly.conv_pw1_w, 0u});
            wreqs.push_back({ly.conv_pw2_w, 0u});
            wreqs.push_back({ly.ffn2.fc1_w, 0u});
            wreqs.push_back({ly.ffn2.fc2_w, 0u});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return false;
        }

        // 2. Pack all stem conv weights/biases, 1D norm/bias/pos_bias F32 vectors, and DW1D weights into conv_w_ion
        struct Blob {
            uint64_t off = 0;
            std::vector<uint8_t> bytes;
        };
        std::vector<Blob> conv_blobs;
        uint64_t cw_cur = 0;
        auto stage_blob = [&](const void* data, size_t nbytes) -> uint64_t {
            cw_cur = align_up_sz(static_cast<size_t>(cw_cur), 256u);
            const uint64_t off = cw_cur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), data, nbytes);
            conv_blobs.push_back(std::move(b));
            cw_cur += nbytes;
            return off;
        };
        auto stage_f32_tensor = [&](const ggml_tensor* t) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            return stage_blob(v.data(), v.size() * sizeof(float));
        };

        struct PackedStem {
            bool is_dw = false;
            bool is_pw1x1 = false;
            bool has_relu = false;
            bool has_mask = false;
            Conv2dConfig c2d_cfg;
            Conv2dScratchPlan c2d_sp;
            Conv2dDwConfig dw_cfg;
            Conv2dDwScratchPlan dw_sp;
            uint32_t pw_m = 0, pw_k = 0, pw_n = 0;
            uint32_t out_h = 0, out_w = 0, out_c = 0;
            uint64_t w_off = 0;
            uint64_t b_off = 0;
            bool has_bias = false;
        };
        std::vector<PackedStem> stem_packed(g.stem_stages.size());
        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            const auto& st = g.stem_stages[i];
            auto& ps = stem_packed[i];
            ps.is_dw = st.is_depthwise;
            ps.is_pw1x1 = st.is_pointwise_1x1;
            ps.has_relu = st.has_relu;
            ps.has_mask = (st.time_mask != nullptr);
            ps.out_h = st.out_h;
            ps.out_w = st.out_w;
            ps.out_c = st.out_c;
            ps.has_bias = (st.bias != nullptr);

            auto w_f32 = fetch_tensor_as_f32_flat(st.weight);
            if (st.is_depthwise) {
                ps.dw_cfg.IH = st.in_h;
                ps.dw_cfg.IW = st.in_w;
                ps.dw_cfg.C = st.in_c;
                ps.dw_cfg.KH = st.kh;
                ps.dw_cfg.KW = st.kw;
                ps.dw_cfg.stride_h = st.sh;
                ps.dw_cfg.stride_w = st.sw;
                ps.dw_cfg.pad_h = st.ph;
                ps.dw_cfg.pad_w = st.pw;
                ps.dw_cfg.dil_h = st.dh;
                ps.dw_cfg.dil_w = st.dw;
                ps.dw_cfg.has_bias = (st.bias != nullptr);
                ps.dw_cfg.post_act = st.has_relu ? AudioConvAct::Relu : AudioConvAct::None;
                ps.dw_sp = plan_conv2d_dw_scratch(ps.dw_cfg);
                auto packed = pack_conv2d_dw_weight_to_f32(w_f32.data(), st.kw, st.kh, st.in_c);
                ps.w_off = stage_blob(packed.data(), packed.size() * sizeof(float));
                if (st.bias) ps.b_off = stage_f32_tensor(st.bias);
            } else if (st.is_pointwise_1x1) {
                // 1x1 conv on NHWC [H, W, IC] -> [H, W, OC] is pure 2D BF16 MatMul [H*W, IC] @ [OC, IC]^T
                // GGML weight shape [1, 1, IC, OC] -> already [OC, IC] row-major!
                ps.pw_m = st.out_h * st.out_w;
                ps.pw_k = st.in_c;
                ps.pw_n = st.out_c;
                std::vector<uint16_t> w_bf16(w_f32.size());
                f32_to_bf16_vec(w_f32.data(), w_bf16.data(), w_f32.size());
                ps.w_off = stage_blob(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
                if (st.bias) ps.b_off = stage_f32_tensor(st.bias);
            } else {
                ps.c2d_cfg.N = 1u;
                ps.c2d_cfg.IH = st.in_h;
                ps.c2d_cfg.IW = st.in_w;
                ps.c2d_cfg.IC = st.in_c;
                ps.c2d_cfg.OC = st.out_c;
                ps.c2d_cfg.KH = st.kh;
                ps.c2d_cfg.KW = st.kw;
                ps.c2d_cfg.stride_h = st.sh;
                ps.c2d_cfg.stride_w = st.sw;
                ps.c2d_cfg.pad_top = st.ph;
                ps.c2d_cfg.pad_bottom = st.ph;
                ps.c2d_cfg.pad_left = st.pw;
                ps.c2d_cfg.pad_right = st.pw;
                ps.c2d_cfg.dil_h = st.dh;
                ps.c2d_cfg.dil_w = st.dw;
                ps.c2d_cfg.input_is_nchw = false;
                ps.c2d_cfg.output_is_nchw = false;
                ps.c2d_cfg.has_bias = (st.bias != nullptr);
                ps.c2d_cfg.post_act = st.has_relu ? DiffusionActKind::Relu : DiffusionActKind::None;
                ps.c2d_sp = plan_conv2d_scratch(ps.c2d_cfg);
                std::vector<uint16_t> packed_w;
                repack_conv2d_weight_f32_to_bf16(w_f32.data(), st.kw, st.kh, st.in_c, st.out_c,
                                                 ps.c2d_sp.k_pad, ps.c2d_sp.oc_pad, packed_w);
                ps.w_off = stage_blob(packed_w.data(), packed_w.size() * sizeof(uint16_t));
                if (st.bias) {
                    std::vector<float> b_pad(ps.c2d_sp.oc_pad, 0.0f);
                    auto b_f32 = fetch_tensor_as_f32_flat(st.bias);
                    std::memcpy(b_pad.data(), b_f32.data(),
                                std::min(b_pad.size(), b_f32.size()) * sizeof(float));
                    ps.b_off = stage_blob(b_pad.data(), b_pad.size() * sizeof(float));
                }
            }
        }

        const uint64_t off_pre_enc_b = g.pre_enc_out_b ? stage_f32_tensor(g.pre_enc_out_b) : 0ULL;

        struct LayerParamOffs {
            uint64_t ff1_nw = 0, ff1_nb = 0, ff1_b1 = 0, ff1_b2 = 0;
            uint64_t attn_nw = 0, attn_nb = 0, qkv_b = 0, q_b = 0, k_b = 0, v_b = 0, o_b = 0;
            uint64_t pb_u = 0, pb_v = 0;
            uint64_t conv_nw = 0, conv_nb = 0, pw1_b = 0, dw_w = 0, dw_b = 0, bn_w = 0, bn_b = 0, pw2_b = 0;
            uint64_t ff2_nw = 0, ff2_nb = 0, ff2_b1 = 0, ff2_b2 = 0;
            uint64_t out_nw = 0, out_nb = 0;
        };
        std::vector<LayerParamOffs> lpo(g.layers.size());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& po = lpo[il];
            po.ff1_nw = stage_f32_tensor(ly.ffn1.norm_w);
            po.ff1_nb = stage_f32_tensor(ly.ffn1.norm_b);
            po.ff1_b1 = stage_f32_tensor(ly.ffn1.fc1_b);
            po.ff1_b2 = stage_f32_tensor(ly.ffn1.fc2_b);
            po.attn_nw = stage_f32_tensor(ly.attn_norm_w);
            po.attn_nb = stage_f32_tensor(ly.attn_norm_b);
            po.qkv_b = stage_f32_tensor(ly.qkv_b);
            po.q_b = stage_f32_tensor(ly.q_b);
            po.k_b = stage_f32_tensor(ly.k_b);
            po.v_b = stage_f32_tensor(ly.v_b);
            po.o_b = stage_f32_tensor(ly.o_b);
            po.pb_u = stage_f32_tensor(ly.pos_bias_u);
            po.pb_v = stage_f32_tensor(ly.pos_bias_v);
            po.conv_nw = stage_f32_tensor(ly.conv_norm_w);
            po.conv_nb = stage_f32_tensor(ly.conv_norm_b);
            po.pw1_b = stage_f32_tensor(ly.conv_pw1_b);
            {
                auto dw_raw = fetch_tensor_as_f32_flat(ly.conv_dw_w);
                auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel, g.H);
                po.dw_w = stage_blob(dw_tm.data(), dw_tm.size() * sizeof(float));
            }
            po.dw_b = stage_f32_tensor(ly.conv_dw_b);
            po.bn_w = stage_f32_tensor(ly.conv_bn_w);
            po.bn_b = stage_f32_tensor(ly.conv_bn_b);
            po.pw2_b = stage_f32_tensor(ly.conv_pw2_b);
            po.ff2_nw = stage_f32_tensor(ly.ffn2.norm_w);
            po.ff2_nb = stage_f32_tensor(ly.ffn2.norm_b);
            po.ff2_b1 = stage_f32_tensor(ly.ffn2.fc1_b);
            po.ff2_b2 = stage_f32_tensor(ly.ffn2.fc2_b);
            po.out_nw = stage_f32_tensor(ly.out_norm_w);
            po.out_nb = stage_f32_tensor(ly.out_norm_b);
        }

        cw_cur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cw_cur, 4096ULL)), 4096u);
        plan.conv_w_ion = rt->alloc_ion(static_cast<size_t>(cw_cur));
        for (const auto& b : conv_blobs) {
            plan.conv_w_ion.upload(b.bytes.data(), b.bytes.size(), b.off);
        }

        // 3. Allocate p_rel_ion for per-layer projected_pos_emb [2*S - 1, H] BF16
        const uint64_t p_rel_layer_bytes = align_up_sz(
            static_cast<size_t>(2u * g.S - 1u) * g.H * sizeof(uint16_t), 4096u);
        plan.off_p_rels.resize(g.layers.size(), 0ULL);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            plan.off_p_rels[il] = static_cast<uint64_t>(il) * p_rel_layer_bytes;
        }
        plan.p_rel_ion = rt->alloc_ion(static_cast<size_t>(p_rel_layer_bytes * g.layers.size()));

        // 4. Plan activation ION scratch
        uint32_t max_ffn = 0;
        uint32_t max_dw_k = 1;
        for (const auto& ly : g.layers) {
            max_ffn = std::max({max_ffn, ly.ffn1.ffn_size, ly.ffn2.ffn_size});
            max_dw_k = std::max(max_dw_k, ly.conv_kernel);
        }
        uint64_t max_stem_elems = static_cast<uint64_t>(g.in_frames) * g.in_feat;
        uint64_t max_im2col_bytes = 0;
        uint64_t max_dw_scratch_bytes = 0;
        for (const auto& ps : stem_packed) {
            max_stem_elems = std::max(max_stem_elems,
                                      static_cast<uint64_t>(ps.out_h) * ps.out_w * ps.out_c);
            if (ps.is_dw) max_dw_scratch_bytes = std::max(max_dw_scratch_bytes, ps.dw_sp.scratch_bytes);
            else if (!ps.is_pw1x1) max_im2col_bytes = std::max(max_im2col_bytes, ps.c2d_sp.im2col_bytes);
        }
        const auto& last_st = stem_packed.back();
        const uint64_t stem_flat_elems = static_cast<uint64_t>(last_st.out_h) * last_st.out_c * last_st.out_w;

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(g.S) * 3u * g.H);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_k_hm = alloc_bytes(attn_sp.kv_bytes);
        const uint64_t off_v_hm = alloc_bytes(attn_sp.kv_bytes);
        const uint64_t off_p_hm = alloc_bytes(attn_sp.p_bytes);
        const uint64_t off_ffn_mid = alloc_bf16(static_cast<uint64_t>(g.S) * std::max(max_ffn, 2u * g.H));
        const uint64_t off_dw_scratch = alloc_bf16(static_cast<uint64_t>(g.S + max_dw_k) * g.H);

        const uint64_t off_stem_ping = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_pong = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_aux = alloc_bytes(std::max<uint64_t>({max_im2col_bytes, max_dw_scratch_bytes, 4096ULL}));
        const uint64_t off_stem_flat = alloc_bf16(stem_flat_elems);

        plan.off_stem_in = off_stem_ping;
        plan.off_enc_out = off_hidden;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // 5. Dynamic buffer: stem stage masks + keep_mask + key_mask
        uint64_t dyn_cur = 0;
        plan.off_stage_masks.assign(g.stem_stages.size(), 0ULL);
        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            if (g.stem_stages[i].time_mask) {
                plan.off_stage_masks[i] = dyn_cur;
                dyn_cur += align_up_sz(static_cast<size_t>(g.stem_stages[i].out_h) * sizeof(float), 4096u);
            }
        }
        if (plan.has_keep_mask) {
            plan.off_keep_mask = dyn_cur;
            dyn_cur += align_up_sz(static_cast<size_t>(g.S) * sizeof(float), 4096u);
        }
        plan.off_key_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(std::max(plan.S_pad, attn_sp.b_kv)) * sizeof(float), 4096u);
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dyn_cur, 4096ULL)));

        if (!plan.has_key_mask && attn_sp.s_pad > g.S) {
            std::vector<float> tmask(attn_sp.b_kv, 0.0f);
            const uint32_t valid_tail = g.S - (attn_sp.s_pad - attn_sp.b_kv);
            for (uint32_t j = valid_tail; j < attn_sp.b_kv; ++j) tmask[j] = -1e9f;
            plan.dyn_ion.upload(tmask.data(), tmask.size() * sizeof(float), plan.off_key_mask);
        }

        // 6. Emit full encoder program with 20-bit cmd_id_dep auto-chunking
        constexpr uint32_t kMaxChunkCmds = 350000u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            next_msg = 0x18u;
            cmd.emit_all_cores_barrier(take_msg());
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        auto emit_rpe_linear = [&](uint32_t M_rows, uint64_t in_off, uint64_t out_off,
                                   const ggml_tensor* w_t, uint64_t bias_conv_off, bool has_bias,
                                   MatMulPostAct post_act = MatMulPostAct::None) {
            const auto& mat = find_whisper_mat(plan.wslab, wbuf, w_t);
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
                if (has_bias) {
                    BiasAddConfig ba;
                    ba.M = M_rows;
                    ba.N = mat.N_pad;
                    ba.tag_input = kTagActNeuron;
                    ba.offset_input = out_off;
                    ba.tag_bias = kTagAudioConvW;
                    ba.offset_bias = bias_conv_off;
                    ba.tag_output = kTagActNeuron;
                    ba.offset_output = out_off;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = take_msg();
                    emit_bias_add_4core(cmd, ba);
                }
                if (post_act == MatMulPostAct::Silu) {
                    UnaryActConfig ua;
                    ua.M = M_rows;
                    ua.N = mat.N_pad;
                    ua.kind = UnaryActKind::Silu;
                    ua.tag_input = kTagActNeuron;
                    ua.tag_output = kTagActNeuron;
                    ua.offset_input = out_off;
                    ua.offset_output = out_off;
                    ua.emit_end_barrier = true;
                    ua.barrier_msg_id = take_msg();
                    emit_unary_act_4core(cmd, ua);
                } else if (post_act == MatMulPostAct::Relu) {
                    UnaryActConfig ua;
                    ua.M = M_rows;
                    ua.N = mat.N_pad;
                    ua.kind = UnaryActKind::Relu;
                    ua.tag_input = kTagActNeuron;
                    ua.tag_output = kTagActNeuron;
                    ua.offset_input = out_off;
                    ua.offset_output = out_off;
                    ua.emit_end_barrier = true;
                    ua.barrier_msg_id = take_msg();
                    emit_unary_act_4core(cmd, ua);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.has_bias = has_bias;
                mm.tag_bias = kTagAudioConvW;
                mm.offset_bias = bias_conv_off;
                mm.post_act = post_act;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            }
        };

        // 6a. Subsampling Stem (all in NHWC)
        uint64_t cur_in = off_stem_ping;
        uint64_t cur_out = off_stem_pong;
        for (size_t i = 0; i < stem_packed.size(); ++i) {
            const auto& ps = stem_packed[i];
            if (ps.is_dw) {
                Conv2dDwConfig dc = ps.dw_cfg;
                dc.tag_in = kTagActNeuron;
                dc.tag_out = kTagActNeuron;
                dc.tag_scratch = kTagActNeuron;
                dc.tag_weight = kTagAudioConvW;
                dc.tag_bias = kTagAudioConvW;
                dc.offset_in = cur_in;
                dc.offset_out = cur_out;
                dc.offset_scratch = off_stem_aux;
                dc.offset_weight = ps.w_off;
                dc.offset_bias = ps.b_off;
                dc.emit_end_barrier = true;
                dc.barrier_msg_id = take_msg();
                emit_conv2d_dw_4core(cmd, dc);
            } else if (ps.is_pw1x1) {
                Bf16MatMulConfig mm;
                mm.M = ps.pw_m;
                mm.K = ps.pw_k;
                mm.N = ps.pw_n;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = cur_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = cur_out;
                mm.tag_weight = kTagAudioConvW;
                mm.offset_weight = ps.w_off;
                mm.has_bias = ps.has_bias;
                mm.tag_bias = kTagAudioConvW;
                mm.offset_bias = ps.b_off;
                mm.post_act = ps.has_relu ? MatMulPostAct::Relu : MatMulPostAct::None;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                Conv2dConfig cc = ps.c2d_cfg;
                cc.tag_in = kTagActNeuron;
                cc.tag_out = kTagActNeuron;
                cc.tag_scratch = kTagActNeuron;
                cc.tag_weight = kTagAudioConvW;
                cc.tag_bias = kTagAudioConvW;
                cc.offset_in = cur_in;
                cc.offset_out = cur_out;
                cc.offset_im2col = off_stem_aux;
                cc.offset_nhwc_out = 0;
                cc.offset_weight = ps.w_off;
                cc.offset_bias = ps.b_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = take_msg();
                emit_conv2d_4core(cmd, cc);
            }
            std::swap(cur_in, cur_out);

            if (ps.has_mask) {
                RowScaleMaskConfig rm;
                rm.rows = ps.out_h;
                rm.cols = ps.out_w * ps.out_c;
                rm.tag_in = kTagActNeuron;
                rm.tag_out = kTagActNeuron;
                rm.tag_mask = 10u;
                rm.offset_in = cur_in;
                rm.offset_out = cur_in;
                rm.offset_mask = plan.off_stage_masks[i];
                rm.emit_end_barrier = true;
                rm.barrier_msg_id = take_msg();
                emit_row_scale_mask_4core(cmd, rm);
            }
            if (chunk_exceeds_limit()) flush_chunk();
        }

        // Flatten NHWC [T, F, C] -> [T, C, F] via batched 2D transpose, then Pre-Encoder Linear
        {
            BatchedTranspose2dBf16Config bt;
            bt.batch = last_st.out_h;
            bt.rows = last_st.out_w;
            bt.cols = last_st.out_c;
            bt.tag_in = kTagActNeuron;
            bt.offset_in = cur_in;
            bt.tag_out = kTagActNeuron;
            bt.offset_out = off_stem_flat;
            bt.emit_end_barrier = true;
            bt.barrier_msg_id = take_msg();
            emit_batched_transpose_2d_4core(cmd, bt);
        }
        emit_rpe_linear(g.S, off_stem_flat, off_hidden, g.pre_enc_out_w, off_pre_enc_b,
                        g.pre_enc_out_b != nullptr);
        if (chunk_exceeds_limit()) flush_chunk();

        // 6b. 24L RelPos FastConformer Layers
        auto emit_ln = [&](uint64_t in_off, uint64_t out_off, uint64_t w_off, uint64_t b_off,
                           bool has_b, float eps) {
            LayerNormConfig ln;
            ln.M = g.S;
            ln.hidden = g.H;
            ln.eps = eps;
            ln.has_bias = has_b;
            ln.tag_input = kTagActNeuron;
            ln.offset_input = in_off;
            ln.tag_weight = kTagAudioConvW;
            ln.offset_weight = w_off;
            ln.tag_bias = kTagAudioConvW;
            ln.offset_bias = b_off;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = out_off;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = take_msg();
            emit_layernorm_4core(cmd, ln);
        };

        auto emit_res_add = [&](float scale_b) {
            if (scale_b == 1.0f) {
                ResidualAddConfig ra;
                ra.M = g.S;
                ra.hidden = g.H;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_output = kTagActNeuron;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            } else {
                ScaledResidualAddConfig ra;
                ra.M = g.S;
                ra.N = g.H;
                ra.scale_a = 1.0f;
                ra.scale_b = scale_b;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_out = kTagActNeuron;
                ra.offset_out = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_scaled_residual_add_4core(cmd, ra);
            }
        };

        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            const auto& po = lpo[il];

            // FFN 1
            emit_ln(off_hidden, off_norm, po.ff1_nw, po.ff1_nb, ly.ffn1.norm_b != nullptr, ly.ffn1.norm_eps);
            emit_rpe_linear(g.S, off_norm, off_ffn_mid, ly.ffn1.fc1_w, po.ff1_b1,
                            ly.ffn1.fc1_b != nullptr, MatMulPostAct::Silu);
            emit_rpe_linear(g.S, off_ffn_mid, off_proj_tmp, ly.ffn1.fc2_w, po.ff1_b2,
                            ly.ffn1.fc2_b != nullptr);
            if (ly.ffn1.res_scale == 1.0f) {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.attn_norm_eps;
                rln.has_bias = (ly.attn_norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.attn_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.attn_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            } else {
                emit_res_add(ly.ffn1.res_scale);
                emit_ln(off_hidden, off_norm, po.attn_nw, po.attn_nb,
                        ly.attn_norm_b != nullptr, ly.attn_norm_eps);
            }

            // RelPos Self-Attention
            const bool fused_qkv = (ly.qkv_w != nullptr);
            if (fused_qkv) {
                emit_rpe_linear(g.S, off_norm, off_qkv, ly.qkv_w, po.qkv_b, ly.qkv_b != nullptr);
            } else {
                const uint64_t sh_bytes = static_cast<uint64_t>(g.S) * g.H * 2ULL;
                emit_rpe_linear(g.S, off_norm, off_qkv, ly.q_w, po.q_b, ly.q_b != nullptr);
                emit_rpe_linear(g.S, off_norm, off_qkv + sh_bytes, ly.k_w, po.k_b, ly.k_b != nullptr);
                emit_rpe_linear(g.S, off_norm, off_qkv + 2ULL * sh_bytes, ly.v_w, po.v_b, ly.v_b != nullptr);
            }
            {
                RelPosSelfAttnConfig ac;
                ac.S = g.S;
                ac.n_heads = g.n_heads;
                ac.head_dim = g.head_dim;
                ac.attn_scale = ly.attn_scale;
                if (fused_qkv) {
                    ac.q_row_stride = 3u * g.H;
                    ac.k_row_stride = 3u * g.H;
                    ac.v_row_stride = 3u * g.H;
                    ac.offset_q = off_qkv;
                    ac.offset_k = off_qkv + static_cast<uint64_t>(g.H) * 2ULL;
                    ac.offset_v = off_qkv + static_cast<uint64_t>(2u * g.H) * 2ULL;
                } else {
                    const uint64_t sh_bytes = static_cast<uint64_t>(g.S) * g.H * 2ULL;
                    ac.q_row_stride = g.H;
                    ac.k_row_stride = g.H;
                    ac.v_row_stride = g.H;
                    ac.offset_q = off_qkv;
                    ac.offset_k = off_qkv + sh_bytes;
                    ac.offset_v = off_qkv + 2ULL * sh_bytes;
                }
                ac.has_pos_bias = (ly.pos_bias_u != nullptr && ly.pos_bias_v != nullptr);
                ac.has_key_mask = plan.has_key_mask;
                ac.tag_act = kTagActNeuron;
                ac.tag_p_rel = kTagRelPosP;
                ac.offset_p_rel = plan.off_p_rels[il];
                ac.offset_k_hm = off_k_hm;
                ac.offset_v_hm = off_v_hm;
                ac.offset_p_hm = off_p_hm;
                ac.offset_out = off_attn_out;
                ac.tag_weights = kTagAudioConvW;
                ac.offset_pos_bias_u = po.pb_u;
                ac.offset_pos_bias_v = po.pb_v;
                ac.tag_dynamic = 10u;
                ac.offset_key_mask = plan.off_key_mask;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = take_msg();
                emit_relpos_self_attn_4core(cmd, ac);
            }
            emit_rpe_linear(g.S, off_attn_out, off_proj_tmp, ly.o_w, po.o_b, ly.o_b != nullptr);

            // Fused Residual Add + Conv LayerNorm
            {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.conv_norm_eps;
                rln.has_bias = (ly.conv_norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.conv_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.conv_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            }

            // Conv Module: PW1 -> Fused(SplitGLU + keep_mask + SymPad + DWConv1D + Bias + Affine + SiLU) -> PW2
            emit_rpe_linear(g.S, off_norm, off_ffn_mid, ly.conv_pw1_w, po.pw1_b, ly.conv_pw1_b != nullptr);
            {
                ConformerDwConvConfig cdc;
                cdc.S = g.S;
                cdc.C = g.H;
                cdc.kernel_size = ly.conv_kernel;
                cdc.pad_left = ly.conv_pad_left;
                cdc.pad_right = ly.conv_pad_right;
                cdc.fused_glu_sigmoid = true;
                cdc.has_dw_bias = (ly.conv_dw_b != nullptr);
                cdc.has_affine = (ly.conv_bn_w != nullptr && ly.conv_bn_b != nullptr);
                cdc.has_row_mask = plan.has_keep_mask;
                cdc.post_act = AudioConvAct::Silu;
                cdc.tag_in = kTagActNeuron;
                cdc.offset_in = off_ffn_mid;
                cdc.tag_out = kTagActNeuron;
                cdc.offset_out = off_norm;
                cdc.tag_scratch = kTagActNeuron;
                cdc.offset_scratch = off_dw_scratch;
                cdc.tag_dw_w = kTagAudioConvW;
                cdc.offset_dw_w = po.dw_w;
                cdc.tag_params = kTagAudioConvW;
                cdc.offset_dw_b = po.dw_b;
                cdc.offset_norm_w = po.bn_w;
                cdc.offset_norm_b = po.bn_b;
                cdc.tag_row_mask = 10u;
                cdc.offset_row_mask = plan.off_keep_mask;
                cdc.emit_end_barrier = true;
                cdc.barrier_msg_id = take_msg();
                emit_conformer_dw_conv_4core(cmd, cdc);
            }
            emit_rpe_linear(g.S, off_norm, off_proj_tmp, ly.conv_pw2_w, po.pw2_b, ly.conv_pw2_b != nullptr);

            // Fused Residual Add + FFN2 LayerNorm
            {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.ffn2.norm_eps;
                rln.has_bias = (ly.ffn2.norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.ff2_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.ff2_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            }

            // FFN 2 + Final LayerNorm
            emit_rpe_linear(g.S, off_norm, off_ffn_mid, ly.ffn2.fc1_w, po.ff2_b1,
                            ly.ffn2.fc1_b != nullptr, MatMulPostAct::Silu);
            emit_rpe_linear(g.S, off_ffn_mid, off_proj_tmp, ly.ffn2.fc2_w, po.ff2_b2,
                            ly.ffn2.fc2_b != nullptr);
            if (ly.ffn2.res_scale == 1.0f) {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.out_norm_eps;
                rln.has_bias = (ly.out_norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.out_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.out_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_proj_tmp;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_hidden;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            } else {
                emit_res_add(ly.ffn2.res_scale);
                emit_ln(off_hidden, off_hidden, po.out_nw, po.out_nb,
                        ly.out_norm_b != nullptr, ly.out_norm_eps);
            }

            if (il + 1u < g.layers.size() && chunk_exceeds_limit()) {
                flush_chunk();
            }
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = cs.relpos_enc_plans.emplace(pkey, std::move(plan)).first;
        cs.relpos_enc_lru.push_back(pkey);
    }

    auto& plan = it->second;

    // Upload input [in_frames, in_feat] as BF16 directly (already NHWC [H=T, W=F, C=1])
    {
        auto inp_f32 = fetch_tensor_as_f32_flat(g.input);
        std::vector<uint16_t> in_bf16(inp_f32.size());
        f32_to_bf16_vec(inp_f32.data(), in_bf16.data(), inp_f32.size());
        plan.act_ion.upload(in_bf16.data(), in_bf16.size() * sizeof(uint16_t), plan.off_stem_in);
    }

    // Upload per-layer projected_pos_emb [2*S - 1, H] as BF16
    {
        std::vector<uint16_t> p_bf16(static_cast<size_t>(2u * plan.S - 1u) * plan.H);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            auto p_f32 = fetch_tensor_as_f32_flat(g.layers[il].projected_pos_emb);
            f32_to_bf16_vec(p_f32.data(), p_bf16.data(), p_bf16.size());
            plan.p_rel_ion.upload(p_bf16.data(), p_bf16.size() * sizeof(uint16_t), plan.off_p_rels[il]);
        }
    }

    // Upload dynamic masks (stage masks, keep_mask, key_mask)
    auto upload_i32_mask = [&](const ggml_tensor* m_t, uint64_t off) {
        const size_t n = static_cast<size_t>(ggml_nelements(m_t));
        std::vector<int32_t> raw(n, 1);
        read_tensor_to_host(m_t, raw.data(), n * sizeof(int32_t));
        std::vector<float> mf(n);
        for (size_t i = 0; i < n; ++i) mf[i] = static_cast<float>(raw[i]);
        plan.dyn_ion.upload(mf.data(), mf.size() * sizeof(float), off);
    };
    for (size_t i = 0; i < g.stem_stages.size(); ++i) {
        if (g.stem_stages[i].time_mask) {
            upload_i32_mask(g.stem_stages[i].time_mask, plan.off_stage_masks[i]);
        }
    }
    if (g.keep_mask) {
        upload_i32_mask(g.keep_mask, plan.off_keep_mask);
    }
    if (g.key_mask) {
        auto km_raw = fetch_tensor_as_f32_flat(g.key_mask);
        std::vector<float> km(plan.S_pad, -1e9f);
        for (uint32_t i = 0; i < plan.S && i < km_raw.size(); ++i) {
            km[i] = (std::isfinite(km_raw[i]) && km_raw[i] > -1e9f) ? km_raw[i] : -1e9f;
        }
        plan.dyn_ion.upload(km.data(), km.size() * sizeof(float), plan.off_key_mask);
    }

    // Launch compiled chunk(s)
    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            req.inputs.push_back({plan.conv_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
            req.inputs.push_back({plan.p_rel_ion.device_addr(), make_tagged_addr(kTagRelPosP, 0), 0});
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

    // Download [S, H] BF16 -> F32
    const size_t out_elems = static_cast<size_t>(plan.S) * plan.H;
    std::vector<uint16_t> out_bf16(out_elems);
    plan.act_ion.download(out_bf16.data(), out_elems * sizeof(uint16_t), plan.off_enc_out);
    std::vector<float> out_f32(out_elems);
    bf16_to_f32_vec(out_bf16.data(), out_f32.data(), out_elems);
    store_f32_to_tensor(g.output, out_f32);

    if (ctx.debug) {
        std::fprintf(stderr,
                     "[cv84x6-audio] FUSED RelPosConformerEncoder: layers=%u in=%ux%u S=%u H=%u heads=%u chunks=%zu\n",
                     plan.n_layers, plan.in_frames, plan.in_feat, plan.S, plan.H, g.n_heads, plan.progs.size());
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

} // namespace cv84x6::backend
