#include "conformer_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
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

} // namespace cv84x6::backend
