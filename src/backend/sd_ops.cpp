#include "sd_npu.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend::sd_exec {

namespace {

bool lookup_dq2_meta(const ggml_tensor* w, BufferContext*& out_buf, RepackedTensorInfo& out_meta) {
    if (!w || !w->buffer || !is_repackable_weight(w)) return false;
    out_buf = find_buffer(w->buffer);
    if (!out_buf) return false;
    std::lock_guard<std::mutex> lk(out_buf->mu);
    auto it = out_buf->repacked_map.find(out_buf->offset_of(w));
    if (it == out_buf->repacked_map.end()) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    if (K == 0 || (K % it->second.group_size) != 0) return false;
    if ((it->second.weight_bits == 5u || it->second.weight_bits == 6u) && (K % 256u) != 0) return false;
    out_meta = it->second;
    return true;
}

} // namespace

bool SegmentRun::multiaxis_rope() {
    const uint32_t D = seg.rope_head_dim;
    const uint32_t R = seg.rope_rot_dim ? seg.rope_rot_dim : D;
    const uint32_t S = seg.rope_seq;
    const uint32_t H = seg.rope_n_heads;
    if (D == 0 || (D % 8u) != 0 || R == 0 || R > D || (R % 2u) != 0 || S == 0 || H == 0 || !seg.rope_pe) {
        return false;
    }

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    const uint32_t half_R = R / 2u;
    uint64_t pe_cos_abs = 0, pe_sin_abs = 0;
    if (!pool.get_or_stage_pe_cos_sin(seg.rope_pe, seg.rope_pe_tok_offset, S, half_R, pe_cos_abs, pe_sin_abs)) {
        return false;
    }

    const size_t elems = static_cast<size_t>(S) * H * D;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);
    const uint64_t cs_stride = align_up_sz(static_cast<size_t>(S) * half_R * sizeof(float), 256u);
    auto& scratch = pool.scratch_ion(align_up_sz(elems * 2u, 256u));

    uint64_t pk = hash_mix(0x909E0021ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(S) << 32) | (static_cast<uint64_t>(H) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(R) << 24) |
                          (seg.rope_head_major ? 1ULL : 0ULL) |
                          (seg.rope_interleaved ? 2ULL : 0ULL) | (in_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (seg.rope_head_major) {
            TransposeHsdConfig t;
            t.B = 1; t.H = H; t.S = S; t.D = D; t.hsd_to_shd = true;
            t.tag_in = kTagSdIn; t.offset_in = in_rem;
            t.tag_out = kTagSdScratch; t.offset_out = 0;
            t.emit_end_barrier = true; t.barrier_msg_id = 0x19;
            emit_transpose_hsd_4core(cmd, t);
        } else {
            Scale2dConfig cp;
            cp.rows = S; cp.cols = H * D; cp.scale = 1.0f; cp.bias = 0.0f;
            cp.tag_in = kTagSdIn; cp.offset_in = in_rem;
            cp.tag_out = kTagSdScratch; cp.offset_out = 0;
            cp.emit_end_barrier = true; cp.barrier_msg_id = 0x19;
            emit_scale_4core(cmd, cp);
        }
        MultiAxisRopeConfig rc;
        rc.S = S; rc.n_heads = H; rc.head_dim = D; rc.rot_dim = R;
        rc.interleaved = seg.rope_interleaved;
        rc.tag_act = kTagSdScratch;
        rc.tag_rope = kTagSdAux;
        rc.offset_in = 0;
        rc.offset_out = 0;
        rc.offset_cos = 0;
        rc.offset_sin = cs_stride;
        rc.emit_end_barrier = true;
        rc.barrier_msg_id = 0x1A;
        emit_multiaxis_rope_4core(cmd, rc);

        TransposeHsdConfig tb;
        tb.B = 1; tb.H = H; tb.S = S; tb.D = D; tb.hsd_to_shd = false;
        tb.tag_in = kTagSdScratch; tb.offset_in = 0;
        tb.tag_out = kTagSdOut; tb.offset_out = 0;
        tb.emit_end_barrier = true; tb.barrier_msg_id = 0x1B;
        emit_transpose_hsd_4core(cmd, tb);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({pool.aux_ion().device_addr() + pe_cos_abs, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_rope_calls++;
    return true;
}

bool SegmentRun::norm() {
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || H == 0 || (H % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    uint64_t aoff = 0;
    const uint64_t w_off = 0;
    uint64_t b_off = 0;
    if (seg.norm_w) aoff += align_up_sz(H * sizeof(float), 256u);
    if (!seg.norm_rms && seg.norm_b) { b_off = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
    uint64_t aux_base = 0;
    if (aoff > 0) {
        aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
        if (seg.norm_w) stage_f32_to_ion(pool.aux_ion(), aux_base + w_off, fetch_tensor_as_f32_flat(seg.norm_w).data(), H, mmap);
        if (!seg.norm_rms && seg.norm_b) stage_f32_to_ion(pool.aux_ion(), aux_base + b_off, fetch_tensor_as_f32_flat(seg.norm_b).data(), H, mmap);
        if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
    }

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, sizeof(eps_bits));
    uint64_t pk = hash_mix(0x20800022ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(eps_bits) << 8) |
                          (seg.norm_rms ? 1ULL : 0ULL) |
                          (seg.norm_w ? 2ULL : 0ULL) |
                          ((!seg.norm_rms && seg.norm_b) ? 4ULL : 0ULL) | (in_rem << 16));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (seg.norm_rms) {
            RmsNormConfig rn;
            rn.M = M; rn.hidden = H; rn.eps = seg.eps;
            rn.has_weight = (seg.norm_w != nullptr);
            rn.tag_input = kTagSdIn; rn.offset_input = in_rem;
            rn.tag_weight = kTagSdAux; rn.offset_weight = w_off;
            rn.tag_output = kTagSdOut; rn.offset_output = 0;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true;
            emit_rmsnorm_4core(cmd, rn);
        } else if (seg.norm_w != nullptr) {
            LayerNormConfig ln;
            ln.M = M; ln.hidden = H; ln.eps = seg.eps;
            ln.has_bias = (seg.norm_b != nullptr);
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_weight = kTagSdAux; ln.offset_weight = w_off;
            ln.tag_bias = kTagSdAux; ln.offset_bias = b_off;
            ln.tag_output = kTagSdOut; ln.offset_output = 0;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            emit_layernorm_4core(cmd, ln);
        } else {
            AdaLnZeroConfig ln;
            ln.M = M; ln.hidden = H; ln.eps = seg.eps;
            ln.norm_kind = DiffusionNormKind::LayerNorm;
            ln.has_weight = false;
            ln.has_bias = (seg.norm_b != nullptr);
            ln.has_scale = false;
            ln.has_shift = false;
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_bias = kTagSdAux; ln.offset_bias = b_off;
            ln.tag_output = kTagSdOut; ln.offset_output = 0;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            emit_adaln_zero_4core(cmd, ln);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (aoff > 0) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_norm_calls++;
    return true;
}

bool SegmentRun::glu() {
    const uint32_t ffn = static_cast<uint32_t>(seg.output->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.output));
    if (M == 0 || ffn == 0 || (ffn % 64u) != 0) return false;

    uint64_t g_off = 0, u_off = 0;
    size_t g_el = 0, u_el = 0;
    if (!pool.ensure_input_bf16(seg.input, g_off, g_el)) return false;
    const bool dual = (seg.glu_up_input != nullptr);
    if (dual && !pool.ensure_input_bf16(seg.glu_up_input, u_off, u_el)) return false;
    const uint64_t g_base = g_off & ~255ULL, g_rem = g_off & 255ULL;
    const uint64_t u_base = u_off & ~255ULL, u_rem = u_off & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * ffn);

    uint64_t pk = hash_mix(0x61000023ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | ffn);
    pk = hash_mix(pk, (static_cast<uint64_t>(seg.glu_act) << 4) | (dual ? 1ULL : 0ULL) |
                          (seg.glu_swapped ? 2ULL : 0ULL) | (g_rem << 8) | (u_rem << 16));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (dual) {
            SwiGluConfig sg;
            sg.M = M; sg.ffn_size = ffn; sg.act = seg.glu_act;
            sg.tag_gate = kTagSdIn; sg.offset_gate = g_rem;
            sg.tag_up = kTagSdIn2; sg.offset_up = u_rem;
            sg.tag_output = kTagSdOut; sg.offset_output = 0;
            sg.emit_end_barrier = true;
            emit_swiglu_4core(cmd, sg);
        } else {
            SplitGluConfig sg;
            sg.M = M; sg.ffn_size = ffn; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
            sg.tag_input = kTagSdIn; sg.offset_input = g_rem;
            sg.tag_output = kTagSdOut; sg.offset_output = 0;
            sg.emit_end_barrier = true;
            emit_split_glu_4core(cmd, sg);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + g_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (dual) req.inputs.push_back({pool.resident_ion().device_addr() + u_base, make_tagged_addr(kTagSdIn2, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_glu_calls++;
    return true;
}

bool SegmentRun::layout_transform() {
    if (seg.lt_n == 0 || seg.lt_c == 0 || seg.lt_h == 0 || seg.lt_w == 0) return false;
    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const size_t elems = static_cast<size_t>(seg.lt_n) * seg.lt_c * seg.lt_h * seg.lt_w;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);

    LayoutTransform2dConfig cfg;
    cfg.N = seg.lt_n; cfg.C = seg.lt_c; cfg.C_padded = seg.lt_c;
    cfg.H = seg.lt_h; cfg.W = seg.lt_w;
    cfg.nchw_to_nhwc = seg.lt_nchw_to_nhwc;
    cfg.tag_in = kTagSdIn; cfg.offset_in = in_rem;
    cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
    cfg.emit_end_barrier = true;

    uint64_t pk = hash_mix(0x1A700024ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.N) << 48) | (static_cast<uint64_t>(cfg.C) << 32) |
                          (static_cast<uint64_t>(cfg.H) << 16) | cfg.W);
    pk = hash_mix(pk, (cfg.nchw_to_nhwc ? 1ULL : 0ULL) | (in_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_layout_transform_2d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_layout_calls++;
    return true;
}

bool SegmentRun::elementwise() {
    const uint32_t N = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || N == 0) return false;

    uint64_t a_off = 0;
    size_t a_el = 0;
    if (!pool.ensure_input_bf16(seg.input, a_off, a_el)) return false;
    const uint64_t a_base = a_off & ~255ULL, a_rem = a_off & 255ULL;

    if (seg.elem_kind == SdGraphSegment::ElemKind::Add || seg.elem_kind == SdGraphSegment::ElemKind::Mul) {
        uint64_t b_off = 0;
        size_t b_el = 0;
        if (!pool.ensure_input_bf16(seg.elem_b, b_off, b_el)) return false;
        const uint64_t b_base = b_off & ~255ULL, b_rem = b_off & 255ULL;
        const bool bcast_row = !ggml_are_same_shape(seg.input, seg.elem_b);
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N);

        ElemwiseBin2dConfig cfg;
        cfg.M = M; cfg.N = N;
        cfg.op = (seg.elem_kind == SdGraphSegment::ElemKind::Mul) ? DiffusionBinOp::Mul : DiffusionBinOp::Add;
        cfg.b_broadcast_row = bcast_row;
        cfg.b_is_fp32 = false;
        cfg.tag_a = kTagSdIn; cfg.offset_a = a_rem;
        cfg.tag_b = kTagSdIn2; cfg.offset_b = b_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0xE1E20025ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.op) << 1) | (bcast_row ? 1ULL : 0ULL) |
                              (a_rem << 8) | (b_rem << 16));
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_elemwise_bin_4core(cmd, cfg);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + b_base, make_tagged_addr(kTagSdIn2, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_elemwise_calls++;
        return true;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N);
    if (seg.elem_kind == SdGraphSegment::ElemKind::Scale) {
        Scale2dConfig cfg;
        cfg.rows = M; cfg.cols = N; cfg.scale = seg.elem_scale; cfg.bias = seg.elem_bias;
        cfg.tag_in = kTagSdIn; cfg.offset_in = a_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;
        uint32_t sb = 0, bb = 0;
        std::memcpy(&sb, &cfg.scale, 4);
        std::memcpy(&bb, &cfg.bias, 4);
        uint64_t pk = hash_mix(0x5CA10026ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
        pk = hash_mix(pk, (static_cast<uint64_t>(sb) << 32) | bb);
        pk = hash_mix(pk, a_rem);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_scale_4core(cmd, cfg);
        });
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_elemwise_calls++;
        return true;
    }

    // Unary activation
    UnaryActConfig ua;
    ua.M = M; ua.N = N; ua.kind = seg.elem_unary;
    ua.tag_input = kTagSdIn; ua.offset_input = a_rem;
    ua.tag_output = kTagSdOut; ua.offset_output = 0;
    ua.emit_end_barrier = true;
    uint64_t pk = hash_mix(0x04A20027ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
    pk = hash_mix(pk, static_cast<uint64_t>(ua.kind) | (a_rem << 8));
    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_unary_act_4core(cmd, ua);
    });
    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_elemwise_calls++;
    return true;
}

bool SegmentRun::concat() {
    uint64_t a_off = 0, b_off = 0;
    size_t a_el = 0, b_el = 0;
    if (!pool.ensure_input_bf16(seg.input, a_off, a_el)) return false;
    if (!pool.ensure_input_bf16(seg.concat_b, b_off, b_el)) return false;
    const uint64_t a_base = a_off & ~255ULL, a_rem = a_off & 255ULL;
    const uint64_t b_base = b_off & ~255ULL, b_rem = b_off & 255ULL;
    const size_t total_elems = static_cast<size_t>(ggml_nelements(seg.output));
    if (total_elems == 0) return false;

    if (seg.concat_dim == 0) {
        const uint32_t W1 = static_cast<uint32_t>(seg.input->ne[0]);
        const uint32_t W2 = static_cast<uint32_t>(seg.concat_b->ne[0]);
        const uint32_t rows = static_cast<uint32_t>(ggml_nrows(seg.input));
        if (rows == 0 || W1 == 0 || W2 == 0 || W1 > 65535u || W2 > 65535u) return false;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, total_elems);

        ConcatDim0Config cfg;
        cfg.rows = rows; cfg.W1 = W1; cfg.W2 = W2;
        cfg.tag_a = kTagSdIn; cfg.offset_a = a_rem;
        cfg.tag_b = kTagSdIn2; cfg.offset_b = b_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0xCA700028ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(rows) << 32) | (static_cast<uint64_t>(W1) << 16) | W2);
        pk = hash_mix(pk, a_rem | (b_rem << 8));
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_concat_dim0_4core(cmd, cfg);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + b_base, make_tagged_addr(kTagSdIn2, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_concat_calls++;
        return true;
    }

    uint32_t N = 0, C1 = 0, C2 = 0, H = 0, W = 0;
    if (seg.concat_dim == 1) {
        W = static_cast<uint32_t>(seg.input->ne[0]);
        H = 1u;
        C1 = static_cast<uint32_t>(seg.input->ne[1]);
        C2 = static_cast<uint32_t>(seg.concat_b->ne[1]);
        N = static_cast<uint32_t>(seg.input->ne[2] * seg.input->ne[3]);
    } else if (seg.concat_dim == 2) {
        W = static_cast<uint32_t>(seg.input->ne[0]);
        H = static_cast<uint32_t>(seg.input->ne[1]);
        C1 = static_cast<uint32_t>(seg.input->ne[2]);
        C2 = static_cast<uint32_t>(seg.concat_b->ne[2]);
        N = static_cast<uint32_t>(seg.input->ne[3]);
    } else {
        return false;
    }
    if (N == 0 || C1 == 0 || C2 == 0 || H == 0 || W == 0 || W > 65535u) return false;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, total_elems);

    ConcatDim2Config cfg;
    cfg.N = N; cfg.C1 = C1; cfg.C2 = C2; cfg.H = H; cfg.W = W;
    cfg.tag_a = kTagSdIn; cfg.offset_a = a_rem;
    cfg.tag_b = kTagSdIn2; cfg.offset_b = b_rem;
    cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
    cfg.emit_end_barrier = true;

    uint64_t pk = hash_mix(0xCA720028ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C1) << 32) |
                          (static_cast<uint64_t>(C2) << 16) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(W) << 16) | a_rem | (b_rem << 8));
    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_concat_dim2_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + b_base, make_tagged_addr(kTagSdIn2, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_concat_calls++;
    return true;
}

bool SegmentRun::fused_dual_linear_glu(bool with_adaln) {
    BufferContext *wb1 = nullptr, *wb2 = nullptr;
    RepackedTensorInfo rm1, rm2;
    if (!lookup_dq2_meta(seg.weight, wb1, rm1) || !lookup_dq2_meta(seg.weight2, wb2, rm2)) return false;
    if (rm1.group_size != rm2.group_size) return false;

    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0 || (N_out % 64u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    // Optional AdaLNZero prefix into scratch_ion[0]
    AdaLnZeroConfig acfg;
    uint64_t mod_base = 0, mod_rem = 0, sh_base = 0, sh_rem = 0, aux_base = 0, aoff = 0;
    bool mod_resident = false;
    IonBuffer* scratch_ptr = nullptr;
    if (with_adaln) {
        scratch_ptr = &pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * K * 2u, 256u));
        uint64_t sc_res_off = 0, sh_res_off = 0;
        size_t sc_res_el = 0, sh_res_el = 0;
        const bool sc_is_res = pool.lookup_resident_bf16(seg.adaln_scale, sc_res_off, sc_res_el);
        const bool sh_is_res = (!seg.adaln_shift) || pool.lookup_resident_bf16(seg.adaln_shift, sh_res_off, sh_res_el);
        mod_resident = sc_is_res && sh_is_res;

        acfg.M = M; acfg.hidden = K; acfg.eps = seg.eps;
        acfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
        acfg.has_weight = (seg.adaln_norm_w != nullptr);
        acfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
        acfg.has_scale = true;
        acfg.has_shift = (seg.adaln_shift != nullptr);
        acfg.per_token_mod = (ggml_nrows(seg.adaln_scale) == M && M > 1u);
        acfg.mod_is_fp32 = !mod_resident;
        acfg.tag_input = kTagSdIn; acfg.offset_input = in_rem;
        acfg.tag_output = kTagSdScratch; acfg.offset_output = 0;
        acfg.tag_weight = kTagSdAux; acfg.tag_bias = kTagSdAux;
        acfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
        acfg.tag_shift = (mod_resident && acfg.has_shift) ? kTagSdIn4 : 0u;
        acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
        acfg.emit_end_barrier = true; acfg.barrier_msg_id = 0x19;

        if (mod_resident) {
            mod_base = sc_res_off & ~255ULL;
            mod_rem = sc_res_off & 255ULL;
            acfg.offset_scale = mod_rem;
            if (acfg.has_shift) {
                sh_base = sh_res_off & ~255ULL;
                sh_rem = sh_res_off & 255ULL;
                acfg.offset_shift = sh_rem;
            }
        }
        const size_t mod_elems = acfg.per_token_mod ? (static_cast<size_t>(M) * K) : static_cast<size_t>(K);
        if (!mod_resident) {
            acfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
            if (acfg.has_shift) { acfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u); }
        }
        if (acfg.has_weight) { acfg.offset_weight = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
        if (acfg.has_bias) { acfg.offset_bias = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }

        if (aoff > 0) {
            aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
            auto& aux_ion = pool.aux_ion();
            if (!mod_resident) {
                std::vector<float> sc_f, sh_f;
                if (sc_is_res) {
                    pool.sync_npu();
                    sc_f.resize(mod_elems);
                    download_bf16_from_ion(pool.resident_ion(), sc_res_off, sc_f.data(), mod_elems, mmap);
                } else {
                    sc_f = fetch_tensor_as_f32_flat(seg.adaln_scale);
                }
                stage_f32_to_ion(aux_ion, aux_base + acfg.offset_scale, sc_f.data(), mod_elems, mmap);
                if (acfg.has_shift) {
                    if (sh_is_res) {
                        pool.sync_npu();
                        sh_f.resize(mod_elems);
                        download_bf16_from_ion(pool.resident_ion(), sh_res_off, sh_f.data(), mod_elems, mmap);
                    } else {
                        sh_f = fetch_tensor_as_f32_flat(seg.adaln_shift);
                    }
                    stage_f32_to_ion(aux_ion, aux_base + acfg.offset_shift, sh_f.data(), mod_elems, mmap);
                }
            }
            if (acfg.has_weight) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
            if (acfg.has_bias) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
            if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
        }
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);
    const uint64_t w1_base = wb1->base_addr + (rm1.w_offset & ~255ULL), w1_rem = rm1.w_offset & 255ULL;
    const uint64_t q1_base = wb1->base_addr + (rm1.q_offset & ~255ULL), q1_rem = rm1.q_offset & 255ULL;
    const uint64_t w2_base = wb2->base_addr + (rm2.w_offset & ~255ULL), w2_rem = rm2.w_offset & 255ULL;
    const uint64_t q2_base = wb2->base_addr + (rm2.q_offset & ~255ULL), q2_rem = rm2.q_offset & 255ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xF5D60031ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | (rm1.weight_bits << 24) |
                          (rm2.weight_bits << 16) | (rm1.group_size << 4) | static_cast<uint64_t>(seg.glu_act));
    pk = hash_mix(pk, (static_cast<uint64_t>(rm1.sym_zp_bf16) << 32) | rm2.sym_zp_bf16);
    pk = hash_mix(pk, w1_rem | (q1_rem << 8) | (w2_rem << 16) | (q2_rem << 24) | (in_rem << 32) |
                          (mod_rem << 40) | (sh_rem << 48));
    if (with_adaln) {
        pk = hash_mix(pk, (static_cast<uint64_t>(eps_bits) << 8) | (seg.adaln_rms ? 1ULL : 0ULL) |
                              (acfg.has_weight ? 2ULL : 0ULL) | (acfg.has_bias ? 4ULL : 0ULL) |
                              (acfg.has_shift ? 8ULL : 0ULL) | (acfg.per_token_mod ? 16ULL : 0ULL) |
                              (mod_resident ? 32ULL : 0ULL) | 64ULL);
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (with_adaln) emit_adaln_zero_4core(cmd, acfg);
        Dq2FusedSwiGluConfig fg;
        fg.M = M; fg.K = K; fg.N = N_out;
        fg.group_size = rm1.group_size;
        fg.gate_bits = rm1.weight_bits;
        fg.up_bits = rm2.weight_bits;
        fg.act = seg.glu_act;
        fg.gate_sym_zp_bf16 = rm1.sym_zp_bf16;
        fg.up_sym_zp_bf16 = rm2.sym_zp_bf16;
        fg.tag_input = with_adaln ? kTagSdScratch : kTagSdIn;
        fg.offset_input = with_adaln ? 0 : in_rem;
        fg.tag_output = kTagSdOut; fg.offset_output = 0;
        fg.tag_weight = kTagSdWeight; fg.offset_gate_w = w1_rem;
        fg.tag_scale_zp = kTagSdScale; fg.offset_gate_q = q1_rem;
        fg.tag_up_weight = kTagSdWeight2; fg.offset_up_w = w2_rem;
        fg.tag_up_scale_zp = kTagSdScale2; fg.offset_up_q = q2_rem;
        fg.emit_barriers = false;
        emit_dq2_fused_swiglu_4core(cmd, fg);
        cmd.emit_all_cores_barrier(0x1B);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (scratch_ptr) req.inputs.push_back({scratch_ptr->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (with_adaln && mod_resident) req.inputs.push_back({pool.resident_ion().device_addr() + mod_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (with_adaln && mod_resident && acfg.has_shift) req.inputs.push_back({pool.resident_ion().device_addr() + sh_base, make_tagged_addr(kTagSdIn4, 0), 0});
    if (with_adaln && aoff > 0) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w1_base, make_tagged_addr(kTagSdWeight, 0), 0});
    req.inputs.push_back({q1_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.inputs.push_back({w2_base, make_tagged_addr(kTagSdWeight2, 0), 0});
    req.inputs.push_back({q2_base, make_tagged_addr(kTagSdScale2, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_linear_glu() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_proj = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t ffn = N_proj / 2u;
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || (N_proj % 2u) != 0 || (ffn % 64u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    BufferContext* wbuf = nullptr;
    RepackedTensorInfo rmeta;
    const bool is_dq2 = lookup_dq2_meta(seg.weight, wbuf, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_proj, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_proj || wb_bf16.k_pad != K) return false;
    }

    auto& scratch = pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * N_proj * 2u, 256u));
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * ffn);

    uint64_t aux_base = 0;
    if (seg.bias) {
        auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
        aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
    }

    const uint64_t w_base = is_dq2 ? (wbuf->base_addr + (rmeta.w_offset & ~255ULL)) : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? (rmeta.w_offset & 255ULL) : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? (wbuf->base_addr + (rmeta.q_offset & ~255ULL)) : 0ULL;
    const uint64_t q_rem = is_dq2 ? (rmeta.q_offset & 255ULL) : 0ULL;

    uint64_t pk = hash_mix(0xF1610032ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_proj) << 16) | (static_cast<uint64_t>(seg.glu_act) << 4) |
                          (seg.glu_swapped ? 1ULL : 0ULL) | (seg.bias ? 2ULL : 0ULL) | (is_dq2 ? 4ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          (w_rem << 8) | q_rem | (in_rem << 16));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19);
            if (seg.bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_proj;
                ba.tag_input = kTagSdScratch; ba.offset_input = 0;
                ba.tag_bias = kTagSdAux; ba.offset_bias = 0;
                ba.tag_output = kTagSdScratch; ba.offset_output = 0;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1A;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = (seg.bias != nullptr);
            mm.tag_bias = kTagSdAux; mm.offset_bias = 0;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19);
        }
        SplitGluConfig sg;
        sg.M = M; sg.ffn_size = ffn; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
        sg.tag_input = kTagSdScratch; sg.offset_input = 0;
        sg.tag_output = kTagSdOut; sg.offset_output = 0;
        sg.emit_end_barrier = true; sg.barrier_msg_id = 0x1B;
        emit_split_glu_4core(cmd, sg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    if (seg.bias) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_linear_residual() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0) return false;

    uint64_t in_off = 0, r_off = 0;
    size_t in_el = 0, r_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    if (!pool.ensure_input_bf16(seg.lin_residual, r_off, r_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t r_base = r_off & ~255ULL, r_rem = r_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    BufferContext* wbuf = nullptr;
    RepackedTensorInfo rmeta;
    const bool is_dq2 = lookup_dq2_meta(seg.weight, wbuf, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out || wb_bf16.k_pad != K) return false;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);
    IonBuffer* scratch_ptr = is_dq2 ? &pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * N_out * 2u, 256u)) : nullptr;

    uint64_t aux_base = 0;
    if (seg.bias) {
        auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
        aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
    }

    const uint64_t w_base = is_dq2 ? (wbuf->base_addr + (rmeta.w_offset & ~255ULL)) : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? (rmeta.w_offset & 255ULL) : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? (wbuf->base_addr + (rmeta.q_offset & ~255ULL)) : 0ULL;
    const uint64_t q_rem = is_dq2 ? (rmeta.q_offset & 255ULL) : 0ULL;

    uint64_t pk = hash_mix(0xF18E0033ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 16) | (seg.bias ? 1ULL : 0ULL) | (is_dq2 ? 2ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          (w_rem << 8) | q_rem | (in_rem << 16) | (r_rem << 24));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (!is_dq2) {
            // Native in-LMEM bias + residual add inside Bf16MatMul! (0 extra DDR pass!)
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdOut; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = (seg.bias != nullptr);
            mm.tag_bias = kTagSdAux; mm.offset_bias = 0;
            mm.fuse_residual = true;
            mm.tag_residual = kTagSdIn2; mm.offset_residual = r_rem;
            mm.emit_barriers = true;
            emit_bf16_matmul_4core(cmd, mm);
        } else {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19);
            if (seg.bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_out;
                ba.tag_input = kTagSdScratch; ba.offset_input = 0;
                ba.tag_bias = kTagSdAux; ba.offset_bias = 0;
                ba.tag_output = kTagSdScratch; ba.offset_output = 0;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1A;
                emit_bias_add_4core(cmd, ba);
            }
            ElemwiseBin2dConfig eb;
            eb.M = M; eb.N = N_out; eb.op = DiffusionBinOp::Add;
            eb.tag_a = kTagSdScratch; eb.offset_a = 0;
            eb.tag_b = kTagSdIn2; eb.offset_b = r_rem;
            eb.tag_out = kTagSdOut; eb.offset_out = 0;
            eb.emit_end_barrier = true; eb.barrier_msg_id = 0x1B;
            emit_elemwise_bin_4core(cmd, eb);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + r_base, make_tagged_addr(kTagSdIn2, 0), 0});
    if (scratch_ptr) req.inputs.push_back({scratch_ptr->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    if (seg.bias) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_adaln_linear() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0 || (K % 16u) != 0) return false;
    if (seg.bias && (N_out % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    BufferContext* wbuf = nullptr;
    RepackedTensorInfo rmeta;
    const bool is_dq2 = lookup_dq2_meta(seg.weight, wbuf, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out || wb_bf16.k_pad != K) return false;
    }

    uint64_t sc_res_off = 0, sh_res_off = 0;
    size_t sc_res_el = 0, sh_res_el = 0;
    const bool sc_is_res = pool.lookup_resident_bf16(seg.adaln_scale, sc_res_off, sc_res_el);
    const bool sh_is_res = (!seg.adaln_shift) || pool.lookup_resident_bf16(seg.adaln_shift, sh_res_off, sh_res_el);
    const bool mod_resident = sc_is_res && sh_is_res;

    auto& scratch = pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * K * 2u, 256u));
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);

    AdaLnZeroConfig acfg;
    acfg.M = M; acfg.hidden = K; acfg.eps = seg.eps;
    acfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
    acfg.has_weight = (seg.adaln_norm_w != nullptr);
    acfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
    acfg.has_scale = true;
    acfg.has_shift = (seg.adaln_shift != nullptr);
    acfg.per_token_mod = (ggml_nrows(seg.adaln_scale) == M && M > 1u);
    acfg.mod_is_fp32 = !mod_resident;
    acfg.tag_input = kTagSdIn; acfg.offset_input = in_rem;
    acfg.tag_output = kTagSdScratch; acfg.offset_output = 0;
    acfg.tag_weight = kTagSdAux; acfg.tag_bias = kTagSdAux;
    acfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
    acfg.tag_shift = (mod_resident && acfg.has_shift) ? kTagSdIn4 : 0u;
    acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
    acfg.emit_end_barrier = true; acfg.barrier_msg_id = 0x19;

    uint64_t mod_base = 0, mod_rem = 0, sh_base = 0, sh_rem = 0, aoff = 0, bias_off = 0;
    if (mod_resident) {
        mod_base = sc_res_off & ~255ULL; mod_rem = sc_res_off & 255ULL;
        acfg.offset_scale = mod_rem;
        if (acfg.has_shift) {
            sh_base = sh_res_off & ~255ULL; sh_rem = sh_res_off & 255ULL;
            acfg.offset_shift = sh_rem;
        }
    }
    const size_t mod_elems = acfg.per_token_mod ? (static_cast<size_t>(M) * K) : static_cast<size_t>(K);
    if (!mod_resident) {
        acfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
        if (acfg.has_shift) { acfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u); }
    }
    if (acfg.has_weight) { acfg.offset_weight = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
    if (acfg.has_bias) { acfg.offset_bias = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
    if (seg.bias) { bias_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }

    uint64_t aux_base = 0;
    if (aoff > 0) {
        aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
        auto& aux_ion = pool.aux_ion();
        if (!mod_resident) {
            std::vector<float> sc_f, sh_f;
            if (sc_is_res) {
                pool.sync_npu(); sc_f.resize(mod_elems);
                download_bf16_from_ion(pool.resident_ion(), sc_res_off, sc_f.data(), mod_elems, mmap);
            } else sc_f = fetch_tensor_as_f32_flat(seg.adaln_scale);
            stage_f32_to_ion(aux_ion, aux_base + acfg.offset_scale, sc_f.data(), mod_elems, mmap);
            if (acfg.has_shift) {
                if (sh_is_res) {
                    pool.sync_npu(); sh_f.resize(mod_elems);
                    download_bf16_from_ion(pool.resident_ion(), sh_res_off, sh_f.data(), mod_elems, mmap);
                } else sh_f = fetch_tensor_as_f32_flat(seg.adaln_shift);
                stage_f32_to_ion(aux_ion, aux_base + acfg.offset_shift, sh_f.data(), mod_elems, mmap);
            }
        }
        if (acfg.has_weight) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
        if (acfg.has_bias) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
        if (seg.bias) stage_f32_to_ion(aux_ion, aux_base + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_out, mmap);
        if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
    }

    const uint64_t w_base = is_dq2 ? (wbuf->base_addr + (rmeta.w_offset & ~255ULL)) : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? (rmeta.w_offset & 255ULL) : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? (wbuf->base_addr + (rmeta.q_offset & ~255ULL)) : 0ULL;
    const uint64_t q_rem = is_dq2 ? (rmeta.q_offset & 255ULL) : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xFAD10034ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | eps_bits);
    pk = hash_mix(pk, (seg.adaln_rms ? 1ULL : 0ULL) | (acfg.has_weight ? 2ULL : 0ULL) |
                          (acfg.has_bias ? 4ULL : 0ULL) | (acfg.has_shift ? 8ULL : 0ULL) |
                          (acfg.per_token_mod ? 16ULL : 0ULL) | (mod_resident ? 32ULL : 0ULL) |
                          (seg.bias ? 64ULL : 0ULL) | (is_dq2 ? 128ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8) | (in_rem << 16) | (mod_rem << 24));
    pk = hash_mix(pk, sh_rem);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_adaln_zero_4core(cmd, acfg);
        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = kTagSdOut; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
            if (seg.bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_out;
                ba.tag_input = kTagSdOut; ba.offset_input = 0;
                ba.tag_bias = kTagSdAux; ba.offset_bias = bias_off;
                ba.tag_output = kTagSdOut; ba.offset_output = 0;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1B;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = kTagSdOut; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = (seg.bias != nullptr);
            mm.tag_bias = kTagSdAux; mm.offset_bias = bias_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (mod_resident) req.inputs.push_back({pool.resident_ion().device_addr() + mod_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (mod_resident && acfg.has_shift) req.inputs.push_back({pool.resident_ion().device_addr() + sh_base, make_tagged_addr(kTagSdIn4, 0), 0});
    if (aoff > 0) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_linear_norm_gated_res() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0 || (N_out % 16u) != 0) return false;
    if (seg.bias) return false; // Z-Image out/w2 has no bias

    uint64_t in_off = 0, r_off = 0;
    size_t in_el = 0, r_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    if (!pool.ensure_input_bf16(seg.gres_residual, r_off, r_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t r_base = r_off & ~255ULL, r_rem = r_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    BufferContext* wbuf = nullptr;
    RepackedTensorInfo rmeta;
    const bool is_dq2 = lookup_dq2_meta(seg.weight, wbuf, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out || wb_bf16.k_pad != K) return false;
    }

    uint64_t g_res_off = 0;
    size_t g_res_el = 0;
    const bool gate_resident = pool.lookup_resident_bf16(seg.gres_gate, g_res_off, g_res_el);

    const size_t mid_bytes = align_up_sz(static_cast<size_t>(M) * N_out * 2u, 256u);
    auto& scratch = pool.scratch_ion(mid_bytes * 2u);
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);

    const bool per_tok_gate = (ggml_nrows(seg.gres_gate) == M && M > 1u);
    uint64_t aoff = 0, nw_off = 0, g_aux_off = 0;
    if (seg.norm_w) { nw_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }
    const size_t g_elems = per_tok_gate ? (static_cast<size_t>(M) * N_out) : static_cast<size_t>(N_out);
    if (!gate_resident) { g_aux_off = aoff; aoff += align_up_sz(g_elems * sizeof(float), 256u); }

    uint64_t aux_base = 0;
    if (aoff > 0) {
        aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
        if (seg.norm_w) stage_f32_to_ion(pool.aux_ion(), aux_base + nw_off, fetch_tensor_as_f32_flat(seg.norm_w).data(), N_out, mmap);
        if (!gate_resident) stage_f32_to_ion(pool.aux_ion(), aux_base + g_aux_off, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);
        if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
    }

    const uint64_t g_base = gate_resident ? (g_res_off & ~255ULL) : 0ULL;
    const uint64_t g_rem = gate_resident ? (g_res_off & 255ULL) : 0ULL;
    const uint64_t w_base = is_dq2 ? (wbuf->base_addr + (rmeta.w_offset & ~255ULL)) : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? (rmeta.w_offset & 255ULL) : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? (wbuf->base_addr + (rmeta.q_offset & ~255ULL)) : 0ULL;
    const uint64_t q_rem = is_dq2 ? (rmeta.q_offset & 255ULL) : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xF1960035ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | eps_bits);
    pk = hash_mix(pk, (seg.norm_w ? 1ULL : 0ULL) | (per_tok_gate ? 2ULL : 0ULL) |
                          (seg.gres_tanh ? 4ULL : 0ULL) | (gate_resident ? 8ULL : 0ULL) | (is_dq2 ? 16ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8) | (in_rem << 16) | (r_rem << 24) | (g_rem << 32));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
        }
        cmd.emit_all_cores_barrier(0x19);

        RmsNormConfig rn;
        rn.M = M; rn.hidden = N_out; rn.eps = seg.eps;
        rn.has_weight = (seg.norm_w != nullptr);
        rn.tag_input = kTagSdScratch; rn.offset_input = 0;
        rn.tag_weight = kTagSdAux; rn.offset_weight = nw_off;
        rn.tag_output = kTagSdScratch; rn.offset_output = mid_bytes;
        rn.weight_role = PatchRole::None;
        rn.emit_end_barrier = true; rn.barrier_msg_id = 0x1A;
        emit_rmsnorm_4core(cmd, rn);

        GatedResidualConfig gr;
        gr.M = M; gr.hidden = N_out;
        gr.apply_tanh = seg.gres_tanh;
        gr.per_token_gate = per_tok_gate;
        gr.gate_is_fp32 = !gate_resident;
        gr.tag_residual = kTagSdIn2; gr.offset_residual = r_rem;
        gr.tag_x = kTagSdScratch; gr.offset_x = mid_bytes;
        gr.tag_gate = gate_resident ? kTagSdIn3 : kTagSdAux;
        gr.offset_gate = gate_resident ? g_rem : g_aux_off;
        gr.tag_output = kTagSdOut; gr.offset_output = 0;
        gr.emit_end_barrier = true; gr.barrier_msg_id = 0x1B;
        emit_gated_residual_4core(cmd, gr);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + r_base, make_tagged_addr(kTagSdIn2, 0), 0});
    if (gate_resident) req.inputs.push_back({pool.resident_ion().device_addr() + g_base, make_tagged_addr(kTagSdIn3, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aoff > 0) req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

} // namespace cv84x6::backend::sd_exec
