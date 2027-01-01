#include "sd_npu.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend::sd_exec {

namespace {

bool bind_dq2_for_sd(SdRuntimeState& st, BareRuntime& rt, bool mmap,
                     const ggml_tensor* w, SdRuntimeState::LinearDq2Binding& out) {
    out = st.bind_or_pack_linear_dq2(rt, w, mmap);
    return out.valid();
}

inline uint32_t sd_align64(uint32_t v) { return (v + 63u) & ~63u; }
inline uint32_t sd_f32_bits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

inline uint32_t sd_eu_align_elems(uint32_t w, uint32_t elem_b) {
    const uint32_t eu_elems = kEuBytes / elem_b;
    return ((w + eu_elems - 1u) / eu_elems) * eu_elems;
}

inline uint32_t sd_lmem_2d_bytes(uint32_t c, uint32_t w, TiuPrec prec) {
    const uint32_t elem_b = (prec == TiuPrec::Fp32) ? 4u : 2u;
    const uint32_t c_str = sd_eu_align_elems(w, elem_b);
    return div_up(c, kNpuNum) * c_str * elem_b;
}

DmaTensorDesc sd_s2l_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                        DmaFormat fmt, uint8_t tag, uint64_t ddr_off, uint32_t lmem_addr) {
    const uint32_t c_str = sd_eu_align_elems(w, fmt == DmaFormat::Fp32 ? 4u : 2u);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1; d.src_csize = static_cast<uint16_t>(c); d.src_hsize = 1; d.src_wsize = static_cast<uint16_t>(w);
    d.src_nstride = c * ddr_stride; d.src_cstride = ddr_stride; d.src_hstride = w; d.src_wstride = 1;
    d.dst_nsize = 1; d.dst_csize = static_cast<uint16_t>(c); d.dst_hsize = 1; d.dst_wsize = static_cast<uint16_t>(w);
    d.dst_nstride = div_up(c, kNpuNum) * c_str; d.dst_cstride = c_str; d.dst_hstride = w; d.dst_wstride = 1;
    d.src_addr = make_tagged_addr(tag, ddr_off);
    d.dst_addr = make_lmem_dma_addr(lmem_addr);
    return d;
}

DmaTensorDesc sd_l2s_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                        DmaFormat fmt, uint32_t lmem_addr, uint8_t tag, uint64_t ddr_off) {
    const uint32_t c_str = sd_eu_align_elems(w, fmt == DmaFormat::Fp32 ? 4u : 2u);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1; d.src_csize = static_cast<uint16_t>(c); d.src_hsize = 1; d.src_wsize = static_cast<uint16_t>(w);
    d.src_nstride = div_up(c, kNpuNum) * c_str; d.src_cstride = c_str; d.src_hstride = w; d.src_wstride = 1;
    d.dst_nsize = 1; d.dst_csize = static_cast<uint16_t>(c); d.dst_hsize = 1; d.dst_wsize = static_cast<uint16_t>(w);
    d.dst_nstride = c * ddr_stride; d.dst_cstride = ddr_stride; d.dst_hstride = w; d.dst_wstride = 1;
    d.src_addr = make_lmem_dma_addr(lmem_addr);
    d.dst_addr = make_tagged_addr(tag, ddr_off);
    return d;
}

void sd_ar_bin(CoreCmdStream& st, ArEuType eu, TiuPrec prec, uint32_t c, uint32_t w,
               uint32_t dst, uint32_t src0, uint32_t src1) {
    ArDesc a;
    a.tsk_eu_typ = eu; a.tsk_opd_num = 2;
    a.opt_res0_prec = prec; a.opt_opd0_prec = prec; a.opt_opd1_prec = prec;
    a.res0_n = 1; a.res0_c = static_cast<uint16_t>(c); a.res0_h = 1; a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst; a.opd0_addr = src0; a.opd1_addr = src1;
    st.emit_ar(a);
}

void sd_ar_const(CoreCmdStream& st, ArEuType eu, TiuPrec prec, uint32_t c, uint32_t w,
                 uint32_t dst, uint32_t src0, uint32_t imm_bits) {
    ArDesc a;
    a.tsk_eu_typ = eu; a.tsk_opd_num = 2; a.opt_opd1_const = 1;
    a.opt_res0_prec = prec; a.opt_opd0_prec = prec; a.opt_opd1_prec = prec;
    a.res0_n = 1; a.res0_c = static_cast<uint16_t>(c); a.res0_h = 1; a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst; a.opd0_addr = src0; a.opd1_addr = imm_bits;
    st.emit_ar(a);
}

void sd_ar_cast(CoreCmdStream& st, TiuPrec dst_prec, TiuPrec src_prec, uint32_t c, uint32_t w,
                uint32_t dst, uint32_t src) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Cast; a.tsk_opd_num = 1;
    a.opt_res0_prec = dst_prec; a.opt_opd0_prec = src_prec;
    a.res0_n = 1; a.res0_c = static_cast<uint16_t>(c); a.res0_h = 1; a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst; a.opd0_addr = src;
    st.emit_ar(a);
}

} // namespace

void emit_sd_ext_unary_4core(MultiCoreCmdBuffer& cmd_buf,
                             uint32_t M, uint32_t N,
                             uint8_t tag_in, uint64_t off_in,
                             uint8_t tag_out, uint64_t off_out,
                             SdGraphSegment::ElemKind kind,
                             float param,
                             float param2) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const bool shard_n = ((N % (num_cores * 16u)) == 0);
    uint32_t c_start[kCoreNum] = {0}, c_len[kCoreNum] = {0};
    if (shard_n) {
        const uint32_t total_blocks = N / 16u;
        const uint32_t base = total_blocks / num_cores;
        const uint32_t rem = total_blocks % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            c_start[c] = pos;
            c_len[c] = (base + (c < rem ? 1u : 0u)) * 16u;
            pos += c_len[c];
        }
    } else {
        const uint32_t base = M / num_cores;
        const uint32_t rem = M % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            c_start[c] = pos;
            c_len[c] = base + (c < rem ? 1u : 0u);
            pos += c_len[c];
        }
    }

    const uint32_t max_w = shard_n ? *std::max_element(c_len, c_len + num_cores) : N;
    const uint32_t max_m = shard_n ? M : *std::max_element(c_len, c_len + num_cores);

    uint32_t tw_cap = std::min<uint32_t>(max_w, 256u);
    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tw) {
        return sd_align64(sd_lmem_2d_bytes(tm, tw, TiuPrec::Bf16)) +
               7u * sd_align64(sd_lmem_2d_bytes(tm, tw, TiuPrec::Fp32));
    };
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tm_cap > 16u) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tw_cap > 16u) {
        tw_cap = std::max<uint32_t>(16u, tw_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += sd_align64(sz); return a; };
    const uint32_t bf_addr = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t x_f = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t y_f = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t0 = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t1 = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t2 = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t3 = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t4 = alloc(sd_lmem_2d_bytes(tm_cap, tw_cap, TiuPrec::Fp32));

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (c_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t m0 = shard_n ? 0u : c_start[c];
        const uint32_t m_tot = shard_n ? M : c_len[c];
        const uint32_t n0 = shard_n ? c_start[c] : 0u;
        const uint32_t n_tot = shard_n ? c_len[c] : N;

        for (uint32_t lm = 0; lm < m_tot; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, m_tot - lm);
            for (uint32_t ln = 0; ln < n_tot; ln += tw_cap) {
                const uint32_t tw = std::min(tw_cap, n_tot - ln);
                const uint64_t elem_off = (static_cast<uint64_t>(m0 + lm) * N + (n0 + ln)) * 2ULL;

                st.emit_dma_tensor(sd_s2l_2d(tm, tw, N, DmaFormat::Bf16,
                                             tag_in, off_in + elem_off, bf_addr));
                sd_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, bf_addr);
                if (kind == SdGraphSegment::ElemKind::Mish) {
                    emit_lmem_fp32_softplus(st, tm, tw, x_f, y_f, t0, t1, t2, t3, t4);
                    emit_lmem_fp32_tanh(st, tm, tw, y_f, y_f, t0, t1, t2, t3);
                    sd_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, y_f, x_f, y_f);
                } else if (kind == SdGraphSegment::ElemKind::LeakyRelu) {
                    sd_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, t0, x_f, sd_f32_bits(0.0f));
                    sd_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, tw, t1, x_f, sd_f32_bits(0.0f));
                    sd_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, t1, t1, sd_f32_bits(param));
                    sd_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, y_f, t0, t1);
                } else if (kind == SdGraphSegment::ElemKind::Elu) {
                    // Elu: max(x, 0) + (exp(min(x, 0)) - 1)
                    sd_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, t4, x_f, sd_f32_bits(0.0f));
                    sd_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, tw, t3, x_f, sd_f32_bits(0.0f));
                    emit_lmem_fp32_exp(st, tm, tw, t3, y_f, t0, t1, t2);
                    sd_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, y_f, y_f, sd_f32_bits(-1.0f));
                    sd_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, y_f, y_f, t4);
                } else if (kind == SdGraphSegment::ElemKind::Clamp) {
                    sd_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, t0, x_f, sd_f32_bits(param));
                    sd_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, tw, y_f, t0, sd_f32_bits(param2));
                } else if (kind == SdGraphSegment::ElemKind::Exp) {
                    emit_lmem_fp32_exp(st, tm, tw, x_f, y_f, t0, t1, t2);
                } else if (kind == SdGraphSegment::ElemKind::Abs) {
                    sd_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, t0, x_f, sd_f32_bits(-1.0f));
                    sd_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, y_f, x_f, t0);
                } else if (kind == SdGraphSegment::ElemKind::Neg) {
                    sd_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, y_f, x_f, sd_f32_bits(-1.0f));
                } else { // Relu
                    sd_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, y_f, x_f, sd_f32_bits(0.0f));
                }
                sd_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, bf_addr, y_f);
                st.emit_dma_tensor(sd_l2s_2d(tm, tw, N, DmaFormat::Bf16,
                                             bf_addr, tag_out, off_out + elem_off));
            }
        }
    }
    cmd_buf.emit_all_cores_barrier(0x1A);
}

bool SegmentRun::multiaxis_rope() {
    const uint32_t D = seg.rope_head_dim;
    const uint32_t R = seg.rope_rot_dim ? seg.rope_rot_dim : D;
    const uint32_t S = seg.rope_seq;
    const uint32_t H = seg.rope_n_heads;
    if (D == 0 || (D % 8u) != 0 || R == 0 || R > D || (R % 2u) != 0 || S == 0 || H == 0) {
        return false;
    }
    if (!seg.rope_is_ggml_op && !seg.rope_pe && !(seg.rope_cos && seg.rope_sin)) return false;
    if (seg.rope_is_ggml_op && (!seg.rope_node || !seg.rope_node->src[1])) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    const uint32_t half_R = R / 2u;
    const uint64_t cs_stride = align_up_sz(static_cast<size_t>(S) * half_R * sizeof(float), 256u);
    uint64_t pe_cos_dev_addr = 0;
    if (seg.rope_is_ggml_op) {
        const ggml_tensor* rn = seg.rope_node;
        const int32_t n_dims = op_param_i32(rn, 1);
        const int32_t mode = op_param_i32(rn, 2);
        const bool is_multi_pos = (mode & (GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
        const size_t pos_n = is_multi_pos ? (4u * static_cast<size_t>(S)) : static_cast<size_t>(S);
        pool.prepare_cpu_read(rn->src[1]);
        auto pos_i64 = fetch_tensor_i64_flat(rn->src[1]);
        if (pos_i64.size() < pos_n) return false;
        std::vector<int32_t> pos(pos_n, 0);
        for (size_t pi = 0; pi < pos_n; ++pi) pos[pi] = static_cast<int32_t>(pos_i64[pi]);
        std::vector<float> freq_factors;
        const float* ff_ptr = nullptr;
        if (rn->src[2] != nullptr) {
            pool.prepare_cpu_read(rn->src[2]);
            freq_factors = fetch_tensor_as_f32_flat(rn->src[2]);
            ff_ptr = freq_factors.data();
        }
        RopeOpSpec spec{};
        spec.n_dims = n_dims;
        spec.mode = mode;
        spec.no_trunc = op_param_i32(rn, 3);
        spec.n_ctx_orig = op_param_i32(rn, 4);
        spec.freq_base = op_param_f32(rn, 5);
        spec.freq_scale = op_param_f32(rn, 6);
        spec.ext_factor = op_param_f32(rn, 7);
        spec.attn_factor = op_param_f32(rn, 8);
        spec.beta_fast = op_param_f32(rn, 9);
        spec.beta_slow = op_param_f32(rn, 10);
        for (int k = 0; k < 4; ++k) spec.sections[k] = op_param_i32(rn, 11 + k);
        std::vector<float> cos_v(static_cast<size_t>(S) * half_R, 1.0f);
        std::vector<float> sin_v(static_cast<size_t>(S) * half_R, 0.0f);
        compute_ggml_rope_cos_sin(spec, pos.data(), ff_ptr, S, R, cos_v.data(), sin_v.data());
        const size_t aux_sz = static_cast<size_t>(cs_stride * 2u);
        const uint64_t aux_base = pool.alloc_aux(aux_sz);
        stage_f32_to_ion(pool.aux_ion(), aux_base, cos_v.data(), cos_v.size(), mmap);
        stage_f32_to_ion(pool.aux_ion(), aux_base + cs_stride, sin_v.data(), sin_v.size(), mmap);
        if (mmap && pool.aux_ion().is_mapped()) {
            pool.aux_ion().flush(static_cast<size_t>(aux_base), aux_sz);
        }
        pe_cos_dev_addr = pool.aux_ion().device_addr() + aux_base;
    } else if (seg.rope_cos && seg.rope_sin) {
        pool.prepare_cpu_read(seg.rope_cos);
        pool.prepare_cpu_read(seg.rope_sin);
        auto cos_v = fetch_tensor_as_f32_flat(seg.rope_cos);
        auto sin_v = fetch_tensor_as_f32_flat(seg.rope_sin);
        const size_t need = static_cast<size_t>(S) * half_R;
        if (cos_v.size() < need || sin_v.size() < need) return false;
        const size_t aux_sz = static_cast<size_t>(cs_stride * 2u);
        const uint64_t aux_base = pool.alloc_aux(aux_sz);
        stage_f32_to_ion(pool.aux_ion(), aux_base, cos_v.data(), need, mmap);
        stage_f32_to_ion(pool.aux_ion(), aux_base + cs_stride, sin_v.data(), need, mmap);
        if (mmap && pool.aux_ion().is_mapped()) {
            pool.aux_ion().flush(static_cast<size_t>(aux_base), aux_sz);
        }
        pe_cos_dev_addr = pool.aux_ion().device_addr() + aux_base;
    } else {
        if (!pool.get_or_stage_pe_cos_sin(seg.rope_pe, seg.rope_pe_tok_offset, S, half_R, pe_cos_dev_addr)) {
            return false;
        }
    }

    const size_t elems = static_cast<size_t>(S) * H * D;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);
    // Zero-transpose direct path when input & output are both token-major (native GGML_OP_ROPE
    // or direct cos/sin interleaved RoPE) OR when H == 1 (head-major and token-major are identical!).
    const bool direct_io = seg.rope_is_ggml_op || (seg.rope_cos != nullptr) || (H == 1u);

    uint64_t pk = hash_mix(0x909E0021ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(S) << 32) | (static_cast<uint64_t>(H) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(R) << 24) |
                          (seg.rope_head_major ? 1ULL : 0ULL) |
                          (seg.rope_interleaved ? 2ULL : 0ULL) |
                          (direct_io ? 4ULL : 0ULL) | (in_rem << 8));

    if (direct_io) {
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            MultiAxisRopeConfig rc;
            rc.S = S; rc.n_heads = H; rc.head_dim = D; rc.rot_dim = R;
            rc.interleaved = seg.rope_interleaved;
            rc.tag_act = kTagSdIn;
            rc.tag_out = kTagSdOut;
            rc.tag_rope = kTagSdAux;
            rc.offset_in = in_rem;
            rc.offset_out = 0;
            rc.offset_cos = 0;
            rc.offset_sin = cs_stride;
            rc.emit_end_barrier = true;
            rc.barrier_msg_id = 0x1A;
            emit_multiaxis_rope_4core(cmd, rc);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pe_cos_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_rope_calls++;
        return true;
    }

    auto& scratch = pool.scratch_ion(align_up_sz(elems * 2u, 256u));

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
    req.inputs.push_back({pe_cos_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_rope_calls++;
    return true;
}

bool SegmentRun::norm() {
    const bool has_strided_in = seg.copy_src_4d.valid;
    const uint32_t H = static_cast<uint32_t>(seg.output->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.output));
    if (M == 0 || H == 0 || (H % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_eff = in_off + (has_strided_in ? (seg.copy_src_4d.elem_off * sizeof(uint16_t)) : 0ULL);
    const uint64_t in_base = in_eff & ~255ULL, in_rem = in_eff & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);
    IonBuffer* scratch_p = has_strided_in
        ? &pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * H * sizeof(uint16_t), 4096u))
        : nullptr;

    const uint64_t w_off = 0;
    uint64_t b_off = 0;
    uint64_t aux_dev_addr = 0;
    const bool need_w = (seg.norm_w != nullptr);
    const bool need_b = (!seg.norm_rms && seg.norm_b != nullptr);
    if (need_w || need_b) {
        bool cached = false;
        if (need_w && need_b) {
            cached = st.get_or_stage_static_f32_pair(*rt, seg.norm_w, seg.norm_b, H, H, 1.0f, 0.0f,
                                                     mmap, aux_dev_addr, b_off);
        } else if (need_w) {
            cached = st.get_or_stage_static_f32(*rt, seg.norm_w, H, mmap, aux_dev_addr);
        } else {
            cached = st.get_or_stage_static_f32(*rt, seg.norm_b, H, mmap, aux_dev_addr);
            b_off = 0;
        }
        if (!cached) {
            if (need_w) pool.prepare_cpu_read(seg.norm_w);
            if (need_b) pool.prepare_cpu_read(seg.norm_b);
            uint64_t aoff = 0;
            if (need_w) aoff += align_up_sz(H * sizeof(float), 256u);
            if (need_b) { b_off = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
            const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
            if (need_w) stage_f32_to_ion(pool.aux_ion(), aux_base + w_off, fetch_tensor_as_f32_flat(seg.norm_w).data(), H, mmap);
            if (need_b) stage_f32_to_ion(pool.aux_ion(), aux_base + b_off, fetch_tensor_as_f32_flat(seg.norm_b).data(), H, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, sizeof(eps_bits));
    const uint64_t norm_flags = (seg.norm_rms ? 1ULL : 0ULL) |
                                (seg.norm_w ? 2ULL : 0ULL) |
                                ((!seg.norm_rms && seg.norm_b) ? 4ULL : 0ULL) |
                                (has_strided_in ? 8ULL : 0ULL);
    uint64_t pk = hash_mix(0x20800022ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(eps_bits) << 32) | norm_flags);
    pk = hash_mix(pk, (in_rem << 32) | static_cast<uint64_t>(b_off & 0xFFFFFFFFULL));
    if (has_strided_in) {
        const auto& vs = seg.copy_src_4d;
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.ne[3]) << 48) | (static_cast<uint64_t>(vs.ne[2]) << 32) |
                              (static_cast<uint64_t>(vs.ne[1]) << 16) | vs.ne[0]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[1]) << 32) | vs.stride[2]);
        pk = hash_mix(pk, vs.stride[3]);
    }

    const uint8_t norm_tag_in = has_strided_in ? kTagSdScratch : kTagSdIn;
    const uint64_t norm_off_in = has_strided_in ? 0ULL : in_rem;

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (has_strided_in) {
            const auto& vs = seg.copy_src_4d;
            StridedCopy4dConfig sc;
            sc.N = vs.ne[3]; sc.C = vs.ne[2]; sc.H = vs.ne[1]; sc.W = vs.ne[0];
            sc.src_nstride = vs.stride[3]; sc.src_cstride = vs.stride[2]; sc.src_hstride = vs.stride[1];
            sc.dst_hstride = vs.ne[0];
            sc.dst_cstride = vs.ne[0] * vs.ne[1];
            sc.dst_nstride = vs.ne[0] * vs.ne[1] * vs.ne[2];
            sc.fmt = DmaFormat::Bf16;
            sc.tag_in = kTagSdIn; sc.offset_in = in_rem;
            sc.tag_out = kTagSdScratch; sc.offset_out = 0ULL;
            sc.emit_end_barrier = true;
            sc.barrier_msg_id = 0x19;
            emit_strided_copy_4d_4core(cmd, sc);
        }
        if (seg.norm_rms) {
            RmsNormConfig rn;
            rn.M = M; rn.hidden = H; rn.eps = seg.eps;
            rn.has_weight = (seg.norm_w != nullptr);
            rn.tag_input = norm_tag_in; rn.offset_input = norm_off_in;
            rn.tag_weight = kTagSdAux; rn.offset_weight = w_off;
            rn.tag_output = kTagSdOut; rn.offset_output = 0;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true;
            emit_rmsnorm_4core(cmd, rn);
        } else if (seg.norm_w != nullptr) {
            LayerNormConfig ln;
            ln.M = M; ln.hidden = H; ln.eps = seg.eps;
            ln.has_bias = (seg.norm_b != nullptr);
            ln.tag_input = norm_tag_in; ln.offset_input = norm_off_in;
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
            ln.tag_input = norm_tag_in; ln.offset_input = norm_off_in;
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
    if (scratch_p) req.inputs.push_back({scratch_p->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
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
    const bool dual = (seg.glu_up_input != nullptr);
    if (M == 0 || ffn == 0) return false;
    if (!dual && (ffn % 64u) != 0) return false;
    if (dual && (ffn < 16u || ffn > 65500u)) return false;

    uint64_t g_off = 0, u_off = 0;
    size_t g_el = 0, u_el = 0;
    if (!pool.ensure_input_bf16(seg.input, g_off, g_el)) return false;
    if (dual && !pool.ensure_input_bf16(seg.glu_up_input, u_off, u_el)) return false;
    const uint64_t g_base = g_off & ~255ULL, g_rem = g_off & 255ULL;
    const uint64_t u_base = u_off & ~255ULL, u_rem = u_off & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * ffn);

    const uint32_t ffn_pad = dual ? align_up_u32(ffn, 16u) : ffn;
    const bool need_pad = dual && (ffn_pad != ffn);
    const size_t pad_plane_sz = need_pad ? align_up_sz(static_cast<size_t>(M) * ffn_pad * 2u, 256u) : 0u;
    IonBuffer* sc_pad = need_pad ? &pool.scratch_ion(std::max<size_t>(3u * pad_plane_sz, 4096u)) : nullptr;

    uint64_t pk = hash_mix(0x61000023ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | ffn);
    pk = hash_mix(pk, (static_cast<uint64_t>(seg.glu_act) << 4) | (dual ? 1ULL : 0ULL) |
                          (seg.glu_swapped ? 2ULL : 0ULL) | (g_rem << 8) | (u_rem << 16));
    if (need_pad) pk = hash_mix(pk, (static_cast<uint64_t>(ffn_pad) << 32) ^ pad_plane_sz);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (dual && need_pad) {
            const uint64_t g_sc = 0;
            const uint64_t u_sc = pad_plane_sz;
            const uint64_t o_sc = 2u * pad_plane_sz;
            StridedCopy4dConfig cp;
            cp.N = 1u; cp.C = 1u; cp.H = M; cp.W = ffn;
            cp.src_nstride = M * ffn; cp.src_cstride = M * ffn; cp.src_hstride = ffn;
            cp.dst_nstride = M * ffn_pad; cp.dst_cstride = M * ffn_pad; cp.dst_hstride = ffn_pad;
            cp.fmt = DmaFormat::Bf16;
            cp.tag_in = kTagSdIn; cp.offset_in = g_rem;
            cp.tag_out = kTagSdScratch; cp.offset_out = g_sc;
            cp.emit_end_barrier = false;
            emit_strided_copy_4d_4core(cmd, cp);

            DdrZeroRectConfig zc;
            zc.rows = M; zc.cols = ffn_pad - ffn; zc.dst_row_stride = ffn_pad;
            zc.fmt = DmaFormat::Bf16;
            zc.tag_out = kTagSdScratch; zc.offset_out = g_sc + static_cast<uint64_t>(ffn) * 2ULL;
            zc.emit_end_barrier = false;
            emit_ddr_zero_rect_4core(cmd, zc);

            cp.tag_in = kTagSdIn2; cp.offset_in = u_rem;
            cp.offset_out = u_sc;
            emit_strided_copy_4d_4core(cmd, cp);

            zc.offset_out = u_sc + static_cast<uint64_t>(ffn) * 2ULL;
            zc.emit_end_barrier = true; zc.barrier_msg_id = 0x18;
            emit_ddr_zero_rect_4core(cmd, zc);

            SwiGluConfig sg;
            sg.M = M; sg.ffn_size = ffn_pad; sg.act = seg.glu_act;
            sg.tag_gate = kTagSdScratch; sg.offset_gate = g_sc;
            sg.tag_up = kTagSdScratch; sg.offset_up = u_sc;
            sg.tag_output = kTagSdScratch; sg.offset_output = o_sc;
            sg.emit_end_barrier = true; sg.barrier_msg_id = 0x19;
            emit_swiglu_4core(cmd, sg);

            StridedCopy4dConfig unp;
            unp.N = 1u; unp.C = 1u; unp.H = M; unp.W = ffn;
            unp.src_nstride = M * ffn_pad; unp.src_cstride = M * ffn_pad; unp.src_hstride = ffn_pad;
            unp.dst_nstride = M * ffn; unp.dst_cstride = M * ffn; unp.dst_hstride = ffn;
            unp.fmt = DmaFormat::Bf16;
            unp.tag_in = kTagSdScratch; unp.offset_in = o_sc;
            unp.tag_out = kTagSdOut; unp.offset_out = 0ULL;
            unp.emit_end_barrier = true; unp.barrier_msg_id = 0x1A;
            emit_strided_copy_4d_4core(cmd, unp);
        } else if (dual) {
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
    if (sc_pad) req.inputs.push_back({sc_pad->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_glu_calls++;
    return true;
}

bool SegmentRun::layout_transform() {
    if (seg.lt_pad_reflect) {
        if (seg.lt_h == 0 || seg.lt_w == 0 || seg.pl >= seg.lt_w || seg.pr >= seg.lt_w) return false;
        const uint32_t L_out = seg.lt_w + seg.pl + seg.pr;
        if (seg.lt_w > 65535u || L_out > 65535u) return false;
        uint64_t in_off = 0;
        size_t in_el = 0;
        if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
        const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
        const size_t out_elems = static_cast<size_t>(seg.lt_h) * L_out;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

        PadReflect1dConfig cfg;
        cfg.rows = seg.lt_h;
        cfg.L_in = seg.lt_w;
        cfg.pad_left = seg.pl;
        cfg.pad_right = seg.pr;
        cfg.tag_in = kTagSdIn;
        cfg.offset_in = in_rem;
        cfg.tag_out = kTagSdOut;
        cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0x9AD8EF01ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.rows) << 32) | cfg.L_in);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.pad_left) << 32) |
                              (static_cast<uint64_t>(cfg.pad_right) << 16) | in_rem);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_pad_reflect_1d_4core(cmd, cfg);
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
    if (seg.lt_avg_pool_1d) {
        if (seg.lt_c == 0 || seg.lt_w == 0 || seg.lt_h == 0 || seg.sw == 0 || seg.lt_w < seg.lt_h) return false;
        const uint32_t L_out = (seg.lt_w - seg.lt_h) / seg.sw + 1u;
        uint64_t in_off = 0;
        size_t in_el = 0;
        if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
        const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
        const size_t out_elems = static_cast<size_t>(seg.lt_c) * L_out;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

        AvgPool1dConfig cfg;
        cfg.C = seg.lt_c;
        cfg.L_in = seg.lt_w;
        cfg.kernel = seg.lt_h;
        cfg.stride = seg.sw;
        cfg.tag_in = kTagSdIn;
        cfg.offset_in = in_rem;
        cfg.tag_out = kTagSdOut;
        cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0xA690011DULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.C) << 32) | cfg.L_in);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.kernel) << 32) |
                              (static_cast<uint64_t>(cfg.stride) << 16) | in_rem);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_avg_pool_1d_4core(cmd, cfg);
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
    if (seg.lt_strided_copy) {
        if (seg.lt_h == 0 || seg.lt_w == 0 || seg.lt_c < seg.lt_w) return false;
        uint64_t in_off = 0;
        size_t in_el = 0;
        if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
        const uint64_t src_off = in_off + seg.lt_src_elem_off * sizeof(uint16_t);
        const uint64_t in_base = src_off & ~255ULL, in_rem = src_off & 255ULL;
        const size_t elems = static_cast<size_t>(seg.lt_h) * seg.lt_w;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);

        StridedCopy2dConfig cfg;
        cfg.rows = seg.lt_h;
        cfg.cols = seg.lt_w;
        cfg.src_row_stride = seg.lt_c;
        cfg.tag_in = kTagSdIn;
        cfg.offset_in = in_rem;
        cfg.tag_out = kTagSdOut;
        cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0x5C910024ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.rows) << 32) | cfg.cols);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.src_row_stride) << 16) | in_rem);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_strided_copy_2d_4core(cmd, cfg);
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
    const uint32_t N = seg.elem_n ? seg.elem_n : static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t M = seg.elem_m ? seg.elem_m : static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || N == 0) return false;

    uint64_t a_off = 0;
    size_t a_el = 0;
    if (!pool.ensure_input_bf16(seg.input, a_off, a_el)) return false;
    const uint64_t a_eff = a_off + seg.elem_a_elem_off * sizeof(uint16_t);
    const uint64_t a_base = a_eff & ~255ULL, a_rem = a_eff & 255ULL;

    if (seg.elem_kind == SdGraphSegment::ElemKind::Add ||
        seg.elem_kind == SdGraphSegment::ElemKind::Mul ||
        seg.elem_kind == SdGraphSegment::ElemKind::Sub) {
        const bool bcast_col = seg.elem_b_col_bcast;
        const bool bcast_scalar = seg.elem_b_scalar_bcast;
        const bool bcast_row = (!bcast_col && !bcast_scalar &&
                                seg.elem_a_stride == 0 && seg.elem_b_stride == 0 &&
                                !ggml_are_same_shape(seg.input, seg.elem_b));
        bool b_is_fp32 = false;
        uint64_t b_dev_addr = 0;
        uint64_t b_rem = 0;
        if (bcast_scalar && is_static_weight_tensor(seg.elem_b)) {
            if (!st.get_or_stage_static_f32(*rt, seg.elem_b, 1u, mmap, b_dev_addr)) {
                pool.prepare_cpu_read(seg.elem_b);
                auto bf = fetch_tensor_as_f32_flat(seg.elem_b);
                if (bf.empty()) return false;
                const uint64_t aux_base = pool.alloc_aux(sizeof(float));
                upload_f32_to_ion(pool.aux_ion(), aux_base, bf.data(), 1u, mmap);
                b_dev_addr = pool.aux_ion().device_addr() + aux_base;
            }
            b_is_fp32 = true;
            b_rem = 0;
        } else {
            uint64_t b_off = 0;
            size_t b_el = 0;
            if (!pool.ensure_input_bf16(seg.elem_b, b_off, b_el)) return false;
            const uint64_t b_eff = b_off + seg.elem_b_elem_off * sizeof(uint16_t);
            const uint64_t b_base = b_eff & ~255ULL;
            b_rem = b_eff & 255ULL;
            b_dev_addr = pool.resident_ion().device_addr() + b_base;
        }
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N);
        const bool need_scr = (seg.elem_a_stride > 0u || seg.elem_b_stride > 0u);
        const uint64_t plane_sz = align_up_sz(static_cast<size_t>(M) * N * sizeof(uint16_t), 256u);
        uint64_t scr_a_off = 0, scr_b_off = 0;
        IonBuffer* scr_ion = nullptr;
        if (need_scr) {
            uint64_t s_cur = 0;
            if (seg.elem_a_stride > 0u) { scr_a_off = s_cur; s_cur += plane_sz; }
            if (seg.elem_b_stride > 0u) { scr_b_off = s_cur; s_cur += plane_sz; }
            scr_ion = &pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(s_cur, 256u)));
        }

        ElemwiseBin2dConfig cfg;
        cfg.M = M; cfg.N = N;
        cfg.op = (seg.elem_kind == SdGraphSegment::ElemKind::Mul) ? DiffusionBinOp::Mul
               : (seg.elem_kind == SdGraphSegment::ElemKind::Sub) ? DiffusionBinOp::Sub
                                                                  : DiffusionBinOp::Add;
        cfg.b_broadcast_row = bcast_row;
        cfg.b_broadcast_col = bcast_col;
        cfg.b_broadcast_scalar = bcast_scalar;
        cfg.b_is_fp32 = b_is_fp32;
        cfg.b_apply_sigmoid = seg.elem_b_sigmoid;
        cfg.b_post_scale = seg.elem_b_post_scale;
        cfg.tag_a = (seg.elem_a_stride > 0u) ? kTagSdScratch : kTagSdIn;
        cfg.offset_a = (seg.elem_a_stride > 0u) ? scr_a_off : a_rem;
        cfg.tag_b = (seg.elem_b_stride > 0u) ? kTagSdScratch : (b_is_fp32 ? kTagSdAux : kTagSdIn2);
        cfg.offset_b = (seg.elem_b_stride > 0u) ? scr_b_off : b_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint32_t ps_bits = 0;
        std::memcpy(&ps_bits, &cfg.b_post_scale, 4);
        uint64_t pk = hash_mix(0xE1E20025ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.op) << 24) |
                              (bcast_row ? 1ULL : 0ULL) |
                              (bcast_col ? 4ULL : 0ULL) |
                              (bcast_scalar ? 8ULL : 0ULL) |
                              (b_is_fp32 ? 16ULL : 0ULL) |
                              (cfg.b_apply_sigmoid ? 32ULL : 0ULL) |
                              (a_rem << 8) | (b_rem << 16));
        pk = hash_mix(pk, ps_bits);
        if (need_scr) pk = hash_mix(pk, (static_cast<uint64_t>(seg.elem_a_stride) << 32) | seg.elem_b_stride);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            if (seg.elem_a_stride > 0u) {
                StridedCopy2dConfig sc;
                sc.rows = M; sc.cols = N; sc.src_row_stride = seg.elem_a_stride;
                sc.tag_in = kTagSdIn; sc.offset_in = a_rem;
                sc.tag_out = kTagSdScratch; sc.offset_out = scr_a_off;
                sc.emit_end_barrier = (seg.elem_b_stride == 0u);
                emit_strided_copy_2d_4core(cmd, sc);
            }
            if (seg.elem_b_stride > 0u) {
                StridedCopy2dConfig sc;
                sc.rows = M; sc.cols = N; sc.src_row_stride = seg.elem_b_stride;
                sc.tag_in = kTagSdIn2; sc.offset_in = b_rem;
                sc.tag_out = kTagSdScratch; sc.offset_out = scr_b_off;
                sc.emit_end_barrier = true;
                emit_strided_copy_2d_4core(cmd, sc);
            }
            emit_elemwise_bin_4core(cmd, cfg);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + a_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({b_dev_addr, make_tagged_addr(b_is_fp32 ? kTagSdAux : kTagSdIn2, 0), 0});
        if (scr_ion) req.inputs.push_back({scr_ion->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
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
        cfg.apply_sigmoid = seg.elem_scale_sigmoid;
        cfg.tag_in = kTagSdIn; cfg.offset_in = a_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;
        uint32_t sb = 0, bb = 0;
        std::memcpy(&sb, &cfg.scale, 4);
        std::memcpy(&bb, &cfg.bias, 4);
        uint64_t pk = hash_mix(0x5CA10026ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
        pk = hash_mix(pk, (static_cast<uint64_t>(sb) << 32) | bb);
        pk = hash_mix(pk, (cfg.apply_sigmoid ? 1ULL : 0ULL) | (a_rem << 8));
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

    if (seg.elem_kind == SdGraphSegment::ElemKind::Mish ||
        seg.elem_kind == SdGraphSegment::ElemKind::LeakyRelu ||
        seg.elem_kind == SdGraphSegment::ElemKind::Elu ||
        seg.elem_kind == SdGraphSegment::ElemKind::Clamp ||
        seg.elem_kind == SdGraphSegment::ElemKind::Exp ||
        seg.elem_kind == SdGraphSegment::ElemKind::Abs ||
        seg.elem_kind == SdGraphSegment::ElemKind::Neg ||
        seg.elem_kind == SdGraphSegment::ElemKind::Relu) {
        const float p1 = (seg.elem_kind == SdGraphSegment::ElemKind::Clamp) ? seg.elem_clamp_min : seg.elem_scale;
        const float p2 = (seg.elem_kind == SdGraphSegment::ElemKind::Clamp) ? seg.elem_clamp_max : 0.0f;
        uint32_t pb1 = 0, pb2 = 0;
        std::memcpy(&pb1, &p1, 4);
        std::memcpy(&pb2, &p2, 4);
        uint64_t pk = hash_mix(0xE0A20029ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | N);
        pk = hash_mix(pk, (static_cast<uint64_t>(seg.elem_kind) << 32) | pb1);
        pk = hash_mix(pk, (static_cast<uint64_t>(pb2) << 16) | a_rem);
        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            emit_sd_ext_unary_4core(cmd, M, N, kTagSdIn, a_rem, kTagSdOut, 0,
                                    seg.elem_kind, p1, p2);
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
    if (seg.concat_a_4d.valid && seg.concat_b_4d.valid) {
        const auto& va = seg.concat_a_4d;
        const auto& vb = seg.concat_b_4d;
        const int32_t dim = seg.concat_dim;
        if (dim < 0 || dim > 3) return false;
        const uint32_t d0 = static_cast<uint32_t>(seg.output->ne[0]);
        const uint32_t d1 = static_cast<uint32_t>(seg.output->ne[1]);
        const uint32_t d2 = static_cast<uint32_t>(seg.output->ne[2]);
        const uint32_t d3 = static_cast<uint32_t>(seg.output->ne[3]);
        const size_t total_elems = static_cast<size_t>(ggml_nelements(seg.output));
        if (total_elems == 0 || d0 == 0 || d0 > 65535u) return false;

        auto resolve_src = [&](const SdGraphSegment::Strided4dViewSpec& v,
                               uint64_t& out_dev_addr, bool& out_is_f32) -> bool {
            uint64_t roff = 0;
            size_t rel = 0;
            if (pool.lookup_resident_bf16(v.base, roff, rel)) {
                out_dev_addr = pool.resident_ion().device_addr() + roff + v.elem_off * sizeof(uint16_t);
                out_is_f32 = false;
                return true;
            }
            if (v.base && v.base->view_src == nullptr && v.base->type == GGML_TYPE_F32 && v.base->buffer &&
                !ggml_backend_buffer_is_host(v.base->buffer)) {
                if (auto* bctx = find_buffer(v.base->buffer)) {
                    if (bctx->ion.valid()) {
                        pool.prepare_device_ion_read(v.base);
                        out_dev_addr = bctx->ion.device_addr() + bctx->offset_of(v.base) +
                                       v.elem_off * sizeof(float);
                        out_is_f32 = true;
                        return true;
                    }
                }
            }
            if (!pool.ensure_input_bf16(v.base, roff, rel)) return false;
            out_dev_addr = pool.resident_ion().device_addr() + roff + v.elem_off * sizeof(uint16_t);
            out_is_f32 = false;
            return true;
        };

        uint64_t a_dev = 0, b_dev = 0;
        bool a_f32 = false, b_f32 = false;
        if (!resolve_src(va, a_dev, a_f32) || !resolve_src(vb, b_dev, b_f32)) return false;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, total_elems);
        // Re-resolve resident offsets if alloc_output_bf16 grew resident_ion!
        if (!a_f32) {
            uint64_t roff = 0; size_t rel = 0;
            if (!pool.lookup_resident_bf16(va.base, roff, rel)) return false;
            a_dev = pool.resident_ion().device_addr() + roff + va.elem_off * sizeof(uint16_t);
        }
        if (!b_f32) {
            uint64_t roff = 0; size_t rel = 0;
            if (!pool.lookup_resident_bf16(vb.base, roff, rel)) return false;
            b_dev = pool.resident_ion().device_addr() + roff + vb.elem_off * sizeof(uint16_t);
        }

        const uint64_t a_base = a_dev & ~255ULL, a_rem = a_dev & 255ULL;
        const uint64_t b_base = b_dev & ~255ULL, b_rem = b_dev & 255ULL;
        const uint32_t out_hstride = d0;
        const uint32_t out_cstride = d0 * d1;
        const uint32_t out_nstride = d0 * d1 * d2;
        uint64_t b_dst_byte_off = 0;
        if (dim == 0) b_dst_byte_off = static_cast<uint64_t>(va.ne[0]) * sizeof(uint16_t);
        else if (dim == 1) b_dst_byte_off = static_cast<uint64_t>(va.ne[1]) * out_hstride * sizeof(uint16_t);
        else if (dim == 2) b_dst_byte_off = static_cast<uint64_t>(va.ne[2]) * out_cstride * sizeof(uint16_t);
        else b_dst_byte_off = static_cast<uint64_t>(va.ne[3]) * out_nstride * sizeof(uint16_t);

        uint64_t pk = hash_mix(0xCA74D001ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(dim) << 60) | (static_cast<uint64_t>(d3) << 44) |
                              (static_cast<uint64_t>(d2) << 28) | (static_cast<uint64_t>(d1) << 12) | (d0 & 0xFFFu));
        pk = hash_mix(pk, (static_cast<uint64_t>(va.ne[0]) << 48) | (static_cast<uint64_t>(va.ne[1]) << 32) |
                              (static_cast<uint64_t>(va.ne[2]) << 16) | va.ne[3]);
        pk = hash_mix(pk, (static_cast<uint64_t>(va.stride[1]) << 32) | va.stride[2]);
        pk = hash_mix(pk, (static_cast<uint64_t>(va.stride[3]) << 32) | vb.stride[1]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vb.stride[2]) << 32) | vb.stride[3]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vb.ne[0]) << 48) | (static_cast<uint64_t>(vb.ne[1]) << 32) |
                              (static_cast<uint64_t>(vb.ne[2]) << 16) | vb.ne[3]);
        pk = hash_mix(pk, a_rem | (b_rem << 8) | (a_f32 ? (1ULL << 16) : 0ULL) | (b_f32 ? (1ULL << 17) : 0ULL));

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            auto emit_part = [&](const SdGraphSegment::Strided4dViewSpec& v, bool is_f32,
                                 uint8_t tag_in, uint64_t off_in, uint64_t off_out, bool barrier) {
                if (is_f32) {
                    CastStrided4dConfig cc;
                    cc.N = v.ne[3]; cc.C = v.ne[2]; cc.H = v.ne[1]; cc.W = v.ne[0];
                    cc.src_nstride = v.stride[3]; cc.src_cstride = v.stride[2]; cc.src_hstride = v.stride[1];
                    cc.dst_nstride = out_nstride; cc.dst_cstride = out_cstride; cc.dst_hstride = out_hstride;
                    cc.src_is_f32 = true;
                    cc.tag_in = tag_in; cc.offset_in = off_in;
                    cc.tag_out = kTagSdOut; cc.offset_out = off_out;
                    cc.emit_end_barrier = barrier;
                    cc.barrier_msg_id = barrier ? 0x19 : 0x18;
                    emit_cast_strided_4d_4core(cmd, cc);
                } else {
                    StridedCopy4dConfig sc;
                    sc.N = v.ne[3]; sc.C = v.ne[2]; sc.H = v.ne[1]; sc.W = v.ne[0];
                    sc.src_nstride = v.stride[3]; sc.src_cstride = v.stride[2]; sc.src_hstride = v.stride[1];
                    sc.dst_nstride = out_nstride; sc.dst_cstride = out_cstride; sc.dst_hstride = out_hstride;
                    sc.fmt = DmaFormat::Bf16;
                    sc.tag_in = tag_in; sc.offset_in = off_in;
                    sc.tag_out = kTagSdOut; sc.offset_out = off_out;
                    sc.emit_end_barrier = barrier;
                    sc.barrier_msg_id = barrier ? 0x19 : 0x18;
                    emit_strided_copy_4d_4core(cmd, sc);
                }
            };
            emit_part(va, a_f32, kTagSdIn, a_rem, 0ULL, /*barrier=*/false);
            emit_part(vb, b_f32, kTagSdIn2, b_rem, b_dst_byte_off, /*barrier=*/true);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({a_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({b_base, make_tagged_addr(kTagSdIn2, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_concat_calls++;
        return true;
    }

    uint64_t a_off = 0, b_off = 0;
    size_t a_el = 0, b_el = 0;
    if (!pool.ensure_input_bf16(seg.input, a_off, a_el)) return false;
    if (!pool.ensure_input_bf16(seg.concat_b, b_off, b_el)) return false;
    const uint64_t a_eff = a_off + seg.concat_a_elem_off * sizeof(uint16_t);
    const uint64_t b_eff = b_off + seg.concat_b_elem_off * sizeof(uint16_t);
    const uint64_t a_base = a_eff & ~255ULL, a_rem = a_eff & 255ULL;
    const uint64_t b_base = b_eff & ~255ULL, b_rem = b_eff & 255ULL;
    const size_t total_elems = static_cast<size_t>(ggml_nelements(seg.output));
    if (total_elems == 0) return false;

    if (seg.concat_dim == 0) {
        const uint32_t W1 = seg.concat_w1 ? seg.concat_w1 : static_cast<uint32_t>(seg.input->ne[0]);
        const uint32_t W2 = seg.concat_w2 ? seg.concat_w2 : static_cast<uint32_t>(seg.concat_b->ne[0]);
        const uint32_t rows = seg.concat_rows ? seg.concat_rows : static_cast<uint32_t>(ggml_nrows(seg.input));
        if (rows == 0 || W1 == 0 || W2 == 0 || W1 > 65535u || W2 > 65535u) return false;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, total_elems);

        ConcatDim0Config cfg;
        cfg.rows = rows; cfg.W1 = W1; cfg.W2 = W2;
        cfg.src_stride_a = seg.concat_a_stride;
        cfg.src_stride_b = seg.concat_b_stride;
        cfg.tag_a = kTagSdIn; cfg.offset_a = a_rem;
        cfg.tag_b = kTagSdIn2; cfg.offset_b = b_rem;
        cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
        cfg.emit_end_barrier = true;

        uint64_t pk = hash_mix(0xCA700028ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(rows) << 32) | (static_cast<uint64_t>(W1) << 16) | W2);
        pk = hash_mix(pk, a_rem | (b_rem << 8));
        if (cfg.src_stride_a || cfg.src_stride_b) {
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.src_stride_a) << 32) | cfg.src_stride_b);
        }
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

bool SegmentRun::direct_copy_4d() {
    if (!seg.copy_src_4d.valid || !seg.output) return false;
    const auto& vs = seg.copy_src_4d;
    const uint32_t W = vs.ne[0], H = vs.ne[1], C = vs.ne[2], N = vs.ne[3];
    if (W == 0 || W > 65535u || H == 0 || C == 0 || N == 0) return false;

    uint64_t src_dev = 0;
    bool src_is_f32 = false;
    {
        uint64_t roff = 0; size_t rel = 0;
        if (pool.lookup_resident_bf16(vs.base, roff, rel)) {
            src_dev = pool.resident_ion().device_addr() + roff + vs.elem_off * sizeof(uint16_t);
            src_is_f32 = false;
        } else if (vs.base && vs.base->view_src == nullptr && vs.base->type == GGML_TYPE_F32 && vs.base->buffer &&
                   !ggml_backend_buffer_is_host(vs.base->buffer)) {
            auto* bctx = find_buffer(vs.base->buffer);
            if (bctx && bctx->ion.valid()) {
                pool.prepare_device_ion_read(vs.base);
                src_dev = bctx->ion.device_addr() + bctx->offset_of(vs.base) + vs.elem_off * sizeof(float);
                src_is_f32 = true;
            }
        }
        if (src_dev == 0) {
            if (!pool.ensure_input_bf16(vs.base, roff, rel)) return false;
            src_dev = pool.resident_ion().device_addr() + roff + vs.elem_off * sizeof(uint16_t);
            src_is_f32 = false;
        }
    }

    if (!seg.copy_is_cpy) {
        // 4D strided CONT -> contiguous resident BF16 output
        const size_t total_elems = static_cast<size_t>(ggml_nelements(seg.output));
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, total_elems);
        if (!src_is_f32) {
            uint64_t roff = 0; size_t rel = 0;
            if (!pool.lookup_resident_bf16(vs.base, roff, rel)) return false;
            src_dev = pool.resident_ion().device_addr() + roff + vs.elem_off * sizeof(uint16_t);
        }
        const uint64_t s_base = src_dev & ~255ULL, s_rem = src_dev & 255ULL;
        const uint32_t out_hstride = W, out_cstride = W * H, out_nstride = W * H * C;

        uint64_t pk = hash_mix(0xC0974D01ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) |
                              (static_cast<uint64_t>(H) << 16) | W);
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[1]) << 32) | vs.stride[2]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[3]) << 16) | s_rem | (src_is_f32 ? (1ULL << 15) : 0ULL));

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            if (src_is_f32) {
                CastStrided4dConfig cc;
                cc.N = N; cc.C = C; cc.H = H; cc.W = W;
                cc.src_nstride = vs.stride[3]; cc.src_cstride = vs.stride[2]; cc.src_hstride = vs.stride[1];
                cc.dst_nstride = out_nstride; cc.dst_cstride = out_cstride; cc.dst_hstride = out_hstride;
                cc.src_is_f32 = true;
                cc.tag_in = kTagSdIn; cc.offset_in = s_rem;
                cc.tag_out = kTagSdOut; cc.offset_out = 0ULL;
                cc.emit_end_barrier = true;
                emit_cast_strided_4d_4core(cmd, cc);
            } else {
                StridedCopy4dConfig sc;
                sc.N = N; sc.C = C; sc.H = H; sc.W = W;
                sc.src_nstride = vs.stride[3]; sc.src_cstride = vs.stride[2]; sc.src_hstride = vs.stride[1];
                sc.dst_nstride = out_nstride; sc.dst_cstride = out_cstride; sc.dst_hstride = out_hstride;
                sc.fmt = DmaFormat::Bf16;
                sc.tag_in = kTagSdIn; sc.offset_in = s_rem;
                sc.tag_out = kTagSdOut; sc.offset_out = 0ULL;
                sc.emit_end_barrier = true;
                emit_strided_copy_4d_4core(cmd, sc);
            }
        });
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({s_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_layout_calls++;
        return true;
    }

    // 4D strided CPY -> direct write into external CV84X6 ION F32 buffer (zero CPU bounce!)
    if (!seg.copy_dst_4d.valid || !seg.copy_dst_4d.base) return false;
    const auto& vd = seg.copy_dst_4d;
    auto* dst_bctx = find_buffer(vd.base->buffer);
    if (!dst_bctx || !dst_bctx->ion.valid()) return false;

    const uint64_t dst_byte_off = vd.elem_off * sizeof(float);
    const uint64_t dst_dev = dst_bctx->ion.device_addr() + dst_bctx->offset_of(vd.base) + dst_byte_off;
    const uint64_t s_base = src_dev & ~255ULL, s_rem = src_dev & 255ULL;
    const uint64_t d_base = dst_dev & ~255ULL, d_rem = dst_dev & 255ULL;

    const uint64_t span_elems =
        static_cast<uint64_t>(vd.ne[0] - 1u) +
        static_cast<uint64_t>(vd.ne[1] - 1u) * vd.stride[1] +
        static_cast<uint64_t>(vd.ne[2] - 1u) * vd.stride[2] +
        static_cast<uint64_t>(vd.ne[3] - 1u) * vd.stride[3] + 1ULL;
    pool.on_direct_device_write(vd.base, dst_byte_off, span_elems * sizeof(float));

    uint64_t pk = hash_mix(0xC974D002ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) |
                          (static_cast<uint64_t>(H) << 16) | W);
    pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[1]) << 32) | vs.stride[2]);
    pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[3]) << 32) | vd.stride[1]);
    pk = hash_mix(pk, (static_cast<uint64_t>(vd.stride[2]) << 32) | vd.stride[3]);
    pk = hash_mix(pk, s_rem | (d_rem << 8) | (src_is_f32 ? (1ULL << 16) : 0ULL));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (src_is_f32) {
            StridedCopy4dConfig sc;
            sc.N = N; sc.C = C; sc.H = H; sc.W = W;
            sc.src_nstride = vs.stride[3]; sc.src_cstride = vs.stride[2]; sc.src_hstride = vs.stride[1];
            sc.dst_nstride = vd.stride[3]; sc.dst_cstride = vd.stride[2]; sc.dst_hstride = vd.stride[1];
            sc.fmt = DmaFormat::Fp32;
            sc.tag_in = kTagSdIn; sc.offset_in = s_rem;
            sc.tag_out = kTagSdOut; sc.offset_out = d_rem;
            sc.emit_end_barrier = true;
            emit_strided_copy_4d_4core(cmd, sc);
        } else {
            CastStrided4dConfig cc;
            cc.N = N; cc.C = C; cc.H = H; cc.W = W;
            cc.src_nstride = vs.stride[3]; cc.src_cstride = vs.stride[2]; cc.src_hstride = vs.stride[1];
            cc.dst_nstride = vd.stride[3]; cc.dst_cstride = vd.stride[2]; cc.dst_hstride = vd.stride[1];
            cc.src_is_f32 = false;
            cc.tag_in = kTagSdIn; cc.offset_in = s_rem;
            cc.tag_out = kTagSdOut; cc.offset_out = d_rem;
            cc.emit_end_barrier = true;
            emit_cast_strided_4d_4core(cmd, cc);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({s_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.outputs.push_back({d_base, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_layout_calls++;
    return true;
}

bool SegmentRun::fused_dual_linear_glu(bool with_adaln) {
    SdRuntimeState::LinearDq2Binding rm1, rm2;
    if (!bind_dq2_for_sd(st, *rt, mmap, seg.weight, rm1) ||
        !bind_dq2_for_sd(st, *rt, mmap, seg.weight2, rm2)) return false;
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
        const bool strided_mod = (seg.adaln_mod_row_stride > 0u);
        const bool sc_is_res = strided_mod ? pool.ensure_input_bf16(seg.adaln_scale, sc_res_off, sc_res_el)
                                           : pool.lookup_resident_bf16(seg.adaln_scale, sc_res_off, sc_res_el);
        const bool sh_is_res = (!seg.adaln_shift) ||
                               (strided_mod ? pool.ensure_input_bf16(seg.adaln_shift, sh_res_off, sh_res_el)
                                            : pool.lookup_resident_bf16(seg.adaln_shift, sh_res_off, sh_res_el));
        if (strided_mod && (!sc_is_res || !sh_is_res)) return false;
        mod_resident = sc_is_res && sh_is_res;

        acfg.M = M; acfg.hidden = K; acfg.eps = seg.eps;
        acfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
        acfg.has_weight = (seg.adaln_norm_w != nullptr);
        acfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
        acfg.has_scale = true;
        acfg.has_shift = (seg.adaln_shift != nullptr);
        acfg.per_token_mod = strided_mod || (ggml_nrows(seg.adaln_scale) == M && M > 1u);
        acfg.mod_is_fp32 = !mod_resident;
        acfg.mod_row_stride = seg.adaln_mod_row_stride;
        acfg.tag_input = kTagSdIn; acfg.offset_input = in_rem;
        acfg.tag_output = kTagSdScratch; acfg.offset_output = 0;
        acfg.tag_weight = kTagSdAux; acfg.tag_bias = kTagSdAux;
        acfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
        acfg.tag_shift = (mod_resident && acfg.has_shift) ? kTagSdIn4 : 0u;
        acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
        acfg.emit_end_barrier = true; acfg.barrier_msg_id = 0x19;

        if (mod_resident) {
            const uint64_t sc_eff = sc_res_off + seg.adaln_scale_elem_off * sizeof(uint16_t);
            mod_base = sc_eff & ~255ULL;
            mod_rem = sc_eff & 255ULL;
            acfg.offset_scale = mod_rem;
            if (acfg.has_shift) {
                const uint64_t sh_eff = sh_res_off + seg.adaln_shift_elem_off * sizeof(uint16_t);
                sh_base = sh_eff & ~255ULL;
                sh_rem = sh_eff & 255ULL;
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

        uint64_t aux_dev_addr = 0;
        if (aoff > 0) {
            bool cached = false;
            if (mod_resident) {
                uint64_t rel2 = 0, rel3 = 0;
                cached = st.get_or_stage_static_f32_triple(
                    *rt, acfg.has_weight ? seg.adaln_norm_w : nullptr,
                    acfg.has_bias ? seg.adaln_norm_b : nullptr,
                    nullptr, acfg.has_weight ? K : 0u, acfg.has_bias ? K : 0u, 0u,
                    mmap, aux_dev_addr, rel2, rel3);
                if (cached) {
                    if (acfg.has_weight) acfg.offset_weight = 0;
                    if (acfg.has_bias) acfg.offset_bias = rel2;
                }
            }
            if (!cached) {
                const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
                auto& aux_ion = pool.aux_ion();
                if (!mod_resident) {
                    std::vector<float> sc_f, sh_f;
                    if (sc_is_res) {
                        pool.sync_npu();
                        sc_f.resize(mod_elems);
                        download_bf16_from_ion(pool.resident_ion(), sc_res_off, sc_f.data(), mod_elems, mmap);
                    } else {
                        pool.prepare_cpu_read(seg.adaln_scale);
                        sc_f = fetch_tensor_as_f32_flat(seg.adaln_scale);
                    }
                    stage_f32_to_ion(aux_ion, ab + acfg.offset_scale, sc_f.data(), mod_elems, mmap);
                    if (acfg.has_shift) {
                        if (sh_is_res) {
                            pool.sync_npu();
                            sh_f.resize(mod_elems);
                            download_bf16_from_ion(pool.resident_ion(), sh_res_off, sh_f.data(), mod_elems, mmap);
                        } else {
                            pool.prepare_cpu_read(seg.adaln_shift);
                            sh_f = fetch_tensor_as_f32_flat(seg.adaln_shift);
                        }
                        stage_f32_to_ion(aux_ion, ab + acfg.offset_shift, sh_f.data(), mod_elems, mmap);
                    }
                }
                if (acfg.has_weight) stage_f32_to_ion(aux_ion, ab + acfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
                if (acfg.has_bias) stage_f32_to_ion(aux_ion, ab + acfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
                if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
                aux_dev_addr = aux_ion.device_addr() + ab;
            }
        }
        aux_base = aux_dev_addr;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);
    const uint64_t w1_base = rm1.w_base, w1_rem = rm1.w_rem;
    const uint64_t q1_base = rm1.q_base, q1_rem = rm1.q_rem;
    const uint64_t w2_base = rm2.w_base, w2_rem = rm2.w_rem;
    const uint64_t q2_base = rm2.q_base, q2_rem = rm2.q_rem;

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
        if (acfg.mod_row_stride > 0u) pk = hash_mix(pk, acfg.mod_row_stride);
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
    if (with_adaln && aux_base != 0) req.inputs.push_back({aux_base, make_tagged_addr(kTagSdAux, 0), 0});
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
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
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

    uint64_t bias_dev_addr = 0;
    if (seg.bias) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, N_proj, mmap, bias_dev_addr)) {
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            const uint64_t aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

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
    if (seg.bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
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
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    bool need_pad_k = false;
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out) return false;
        need_pad_k = (wb_bf16.k_pad != K);
        if (need_pad_k && wb_bf16.k_pad > 65535u) return false;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);
    const size_t sc_need = is_dq2 ? align_up_sz(static_cast<size_t>(M) * N_out * 2u, 256u)
                                  : (need_pad_k ? align_up_sz(static_cast<size_t>(M) * wb_bf16.k_pad * 2u, 256u) : 0u);
    IonBuffer* scratch_ptr = (sc_need > 0u) ? &pool.scratch_ion(std::max<size_t>(sc_need, 4096u)) : nullptr;

    uint64_t bias_dev_addr = 0;
    if (seg.bias) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, N_out, mmap, bias_dev_addr)) {
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            const uint64_t aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint64_t pk = hash_mix(0xF18E0033ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 16) | (seg.bias ? 1ULL : 0ULL) |
                          (is_dq2 ? 2ULL : 0ULL) | (need_pad_k ? 4ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20))
                              : (need_pad_k ? (static_cast<uint64_t>(wb_bf16.k_pad) << 32) : 0ULL)) |
                          (w_rem << 8) | q_rem | (in_rem << 16) | (r_rem << 24));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (!is_dq2) {
            if (need_pad_k) {
                StridedCopy4dConfig cp;
                cp.N = 1u; cp.C = 1u; cp.H = M; cp.W = K;
                cp.src_nstride = M * K; cp.src_cstride = M * K; cp.src_hstride = K;
                cp.dst_nstride = M * wb_bf16.k_pad; cp.dst_cstride = M * wb_bf16.k_pad; cp.dst_hstride = wb_bf16.k_pad;
                cp.fmt = DmaFormat::Bf16;
                cp.tag_in = kTagSdIn; cp.offset_in = in_rem;
                cp.tag_out = kTagSdScratch; cp.offset_out = 0ULL;
                cp.emit_end_barrier = false;
                emit_strided_copy_4d_4core(cmd, cp);

                DdrZeroRectConfig zc;
                zc.rows = M; zc.cols = wb_bf16.k_pad - K; zc.dst_row_stride = wb_bf16.k_pad;
                zc.fmt = DmaFormat::Bf16;
                zc.tag_out = kTagSdScratch; zc.offset_out = static_cast<uint64_t>(K) * 2ULL;
                zc.emit_end_barrier = true; zc.barrier_msg_id = 0x18;
                emit_ddr_zero_rect_4core(cmd, zc);
            }
            // Native in-LMEM bias + residual add inside Bf16MatMul! (0 extra DDR pass!)
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = wb_bf16.k_pad; mm.N = N_out;
            mm.tag_input = need_pad_k ? kTagSdScratch : kTagSdIn;
            mm.offset_input = need_pad_k ? 0ULL : in_rem;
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
    if (seg.bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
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
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out || wb_bf16.k_pad != K) return false;
    }

    uint64_t sc_res_off = 0, sc1_res_off = 0, sh_res_off = 0, sh1_res_off = 0;
    size_t sc_res_el = 0, sc1_res_el = 0, sh_res_el = 0, sh1_res_el = 0;
    const bool dual_mask = (seg.adaln_mask != nullptr && seg.adaln_scale1 != nullptr &&
                            (!seg.adaln_shift || seg.adaln_shift1 != nullptr));
    const bool strided_mod = (!dual_mask && seg.adaln_mod_row_stride > 0u);
    const bool sc_is_res = strided_mod ? pool.ensure_input_bf16(seg.adaln_scale, sc_res_off, sc_res_el)
                                       : pool.lookup_resident_bf16(seg.adaln_scale, sc_res_off, sc_res_el);
    const bool sc1_is_res = (!dual_mask) || pool.lookup_resident_bf16(seg.adaln_scale1, sc1_res_off, sc1_res_el);
    const bool sh_is_res = (!seg.adaln_shift) ||
                           (strided_mod ? pool.ensure_input_bf16(seg.adaln_shift, sh_res_off, sh_res_el)
                                        : pool.lookup_resident_bf16(seg.adaln_shift, sh_res_off, sh_res_el));
    const bool sh1_is_res = (!dual_mask || !seg.adaln_shift) ||
                            pool.lookup_resident_bf16(seg.adaln_shift1, sh1_res_off, sh1_res_el);
    if (strided_mod && (!sc_is_res || !sh_is_res)) return false;
    const bool mod_resident = sc_is_res && sc1_is_res && sh_is_res && sh1_is_res;

    auto& scratch = pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * K * 2u, 256u));
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);

    AdaLnZeroConfig acfg;
    acfg.M = M; acfg.hidden = K; acfg.eps = seg.eps;
    acfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
    acfg.has_weight = (seg.adaln_norm_w != nullptr);
    acfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
    acfg.has_scale = true;
    acfg.has_shift = (seg.adaln_shift != nullptr);
    acfg.per_token_mod = !dual_mask && (strided_mod || (ggml_nrows(seg.adaln_scale) == M && M > 1u));
    acfg.dual_mask_mod = dual_mask;
    acfg.mod_is_fp32 = !mod_resident;
    acfg.mod_row_stride = strided_mod ? seg.adaln_mod_row_stride : 0u;
    acfg.tag_input = kTagSdIn; acfg.offset_input = in_rem;
    acfg.tag_output = kTagSdScratch; acfg.offset_output = 0;
    acfg.tag_weight = kTagSdAux; acfg.tag_bias = kTagSdAux;
    acfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
    acfg.tag_shift = (mod_resident && acfg.has_shift) ? kTagSdIn4 : 0u;
    acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
    acfg.emit_end_barrier = true; acfg.barrier_msg_id = 0x19;

    uint64_t mod_base = 0, mod_rem = 0, sh_base = 0, sh_rem = 0, aoff = 0, bias_off = 0;
    if (mod_resident) {
        const uint64_t sc_eff = sc_res_off + seg.adaln_scale_elem_off * sizeof(uint16_t);
        mod_base = dual_mask ? (std::min(sc_eff, sc1_res_off) & ~255ULL) : (sc_eff & ~255ULL);
        mod_rem = sc_eff - mod_base;
        acfg.offset_scale = mod_rem;
        if (dual_mask) acfg.offset_scale1 = sc1_res_off - mod_base;
        if (acfg.has_shift) {
            const uint64_t sh_eff = sh_res_off + seg.adaln_shift_elem_off * sizeof(uint16_t);
            sh_base = dual_mask ? (std::min(sh_eff, sh1_res_off) & ~255ULL) : (sh_eff & ~255ULL);
            sh_rem = sh_eff - sh_base;
            acfg.offset_shift = sh_rem;
            if (dual_mask) acfg.offset_shift1 = sh1_res_off - sh_base;
        }
    }
    const size_t mod_elems = acfg.per_token_mod ? (static_cast<size_t>(M) * K) : static_cast<size_t>(K);
    if (!mod_resident) {
        acfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
        if (dual_mask) { acfg.offset_scale1 = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
        if (acfg.has_shift) {
            acfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
            if (dual_mask) { acfg.offset_shift1 = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
        }
    }
    if (acfg.has_weight) { acfg.offset_weight = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
    if (acfg.has_bias) { acfg.offset_bias = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
    if (seg.bias) { bias_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }

    uint64_t aux_dev_addr = 0;
    uint64_t mask_dev_addr = 0;
    bool aux_uses_pool = false;
    if (aoff > 0) {
        bool cached = false;
        if (mod_resident) {
            uint64_t rel2 = 0, rel3 = 0;
            cached = st.get_or_stage_static_f32_triple(
                *rt, acfg.has_weight ? seg.adaln_norm_w : nullptr,
                acfg.has_bias ? seg.adaln_norm_b : nullptr,
                seg.bias,
                acfg.has_weight ? K : 0u,
                acfg.has_bias ? K : 0u,
                seg.bias ? N_out : 0u,
                mmap, aux_dev_addr, rel2, rel3);
            if (cached) {
                if (acfg.has_weight) acfg.offset_weight = 0;
                if (acfg.has_bias) acfg.offset_bias = rel2;
                if (seg.bias) bias_off = rel3;
            }
        }
        if (!cached) {
            aux_uses_pool = true;
            if (dual_mask) {
                acfg.tag_mask = kTagSdAux;
                acfg.offset_mask = aoff;
                aoff += align_up_sz(static_cast<size_t>(M) * sizeof(float), 256u);
            }
            const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
            auto& aux_ion = pool.aux_ion();
            auto fetch_mod = [&](const ggml_tensor* t, bool is_res, uint64_t res_off, size_t n_el) {
                std::vector<float> v;
                if (is_res) {
                    pool.sync_npu(); v.resize(n_el);
                    download_bf16_from_ion(pool.resident_ion(), res_off, v.data(), n_el, mmap);
                } else { pool.prepare_cpu_read(t); v = fetch_tensor_as_f32_flat(t); }
                return v;
            };
            if (!mod_resident) {
                auto sc_f = fetch_mod(seg.adaln_scale, sc_is_res, sc_res_off, mod_elems);
                stage_f32_to_ion(aux_ion, aux_base + acfg.offset_scale, sc_f.data(), mod_elems, mmap);
                if (dual_mask) {
                    auto sc1_f = fetch_mod(seg.adaln_scale1, sc1_is_res, sc1_res_off, K);
                    stage_f32_to_ion(aux_ion, aux_base + acfg.offset_scale1, sc1_f.data(), K, mmap);
                }
                if (acfg.has_shift) {
                    auto sh_f = fetch_mod(seg.adaln_shift, sh_is_res, sh_res_off, mod_elems);
                    stage_f32_to_ion(aux_ion, aux_base + acfg.offset_shift, sh_f.data(), mod_elems, mmap);
                    if (dual_mask) {
                        auto sh1_f = fetch_mod(seg.adaln_shift1, sh1_is_res, sh1_res_off, K);
                        stage_f32_to_ion(aux_ion, aux_base + acfg.offset_shift1, sh1_f.data(), K, mmap);
                    }
                }
            }
            if (acfg.has_weight) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
            if (acfg.has_bias) stage_f32_to_ion(aux_ion, aux_base + acfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
            if (seg.bias) stage_f32_to_ion(aux_ion, aux_base + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_out, mmap);
            if (dual_mask) {
                pool.prepare_cpu_read(seg.adaln_mask);
                auto mf = fetch_tensor_as_f32_flat(seg.adaln_mask);
                if (mf.size() < M) return false;
                stage_f32_to_ion(aux_ion, aux_base + acfg.offset_mask, mf.data(), M, mmap);
            }
            if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
            aux_dev_addr = aux_ion.device_addr() + aux_base;
        }
    }
    if (dual_mask && !aux_uses_pool) {
        if (!pool.get_or_stage_f32_aux(seg.adaln_mask, M, mask_dev_addr)) return false;
        acfg.tag_mask = kTagSdIn2;
        acfg.offset_mask = 0;
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xFAD10034ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | eps_bits);
    pk = hash_mix(pk, (seg.adaln_rms ? 1ULL : 0ULL) | (acfg.has_weight ? 2ULL : 0ULL) |
                          (acfg.has_bias ? 4ULL : 0ULL) | (acfg.has_shift ? 8ULL : 0ULL) |
                          (acfg.per_token_mod ? 16ULL : 0ULL) | (mod_resident ? 32ULL : 0ULL) |
                          (seg.bias ? 64ULL : 0ULL) | (is_dq2 ? 128ULL : 0ULL) |
                          (dual_mask ? 256ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8) | (in_rem << 16) | ((mod_rem & 0xFFULL) << 24));
    pk = hash_mix(pk, sh_rem ^ (bias_off << 16));
    if (acfg.mod_row_stride > 0u) pk = hash_mix(pk, acfg.mod_row_stride);
    if (dual_mask) {
        pk = hash_mix(pk, acfg.offset_scale ^ (acfg.offset_scale1 << 1));
        pk = hash_mix(pk, acfg.offset_shift ^ (acfg.offset_shift1 << 1));
        pk = hash_mix(pk, (static_cast<uint64_t>(acfg.tag_mask) << 48) ^ acfg.offset_mask);
    }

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
    if (mask_dev_addr != 0) req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn2, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (mod_resident) req.inputs.push_back({pool.resident_ion().device_addr() + mod_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (mod_resident && acfg.has_shift) req.inputs.push_back({pool.resident_ion().device_addr() + sh_base, make_tagged_addr(kTagSdIn4, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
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
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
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
    const bool strided_gate = (seg.gres_gate_row_stride > 0u);
    const bool gate_resident = strided_gate ? pool.ensure_input_bf16(seg.gres_gate, g_res_off, g_res_el)
                                            : pool.lookup_resident_bf16(seg.gres_gate, g_res_off, g_res_el);
    if (strided_gate && !gate_resident) return false;

    const size_t mid_bytes = align_up_sz(static_cast<size_t>(M) * N_out * 2u, 256u);
    auto& scratch = pool.scratch_ion(mid_bytes * 2u);
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);

    const bool per_tok_gate = strided_gate || (ggml_nrows(seg.gres_gate) == M && M > 1u);
    uint64_t aoff = 0, nw_off = 0, g_aux_off = 0;
    if (seg.norm_w) { nw_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }
    const size_t g_elems = per_tok_gate ? (static_cast<size_t>(M) * N_out) : static_cast<size_t>(N_out);
    if (!gate_resident) { g_aux_off = aoff; aoff += align_up_sz(g_elems * sizeof(float), 256u); }

    uint64_t aux_dev_addr = 0;
    if (aoff > 0) {
        bool cached = false;
        if (gate_resident && seg.norm_w) {
            cached = st.get_or_stage_static_f32(*rt, seg.norm_w, N_out, mmap, aux_dev_addr);
        } else if (!gate_resident && is_static_weight_tensor(seg.gres_gate)) {
            if (seg.norm_w) {
                cached = st.get_or_stage_static_f32_pair(*rt, seg.norm_w, seg.gres_gate, N_out, g_elems,
                                                         1.0f, 1.0f, mmap, aux_dev_addr, g_aux_off);
            } else {
                cached = st.get_or_stage_static_f32(*rt, seg.gres_gate, g_elems, mmap, aux_dev_addr);
                g_aux_off = 0;
            }
        }
        if (!cached) {
            const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
            if (seg.norm_w) pool.prepare_cpu_read(seg.norm_w);
            if (!gate_resident) pool.prepare_cpu_read(seg.gres_gate);
            if (seg.norm_w) stage_f32_to_ion(pool.aux_ion(), aux_base + nw_off, fetch_tensor_as_f32_flat(seg.norm_w).data(), N_out, mmap);
            if (!gate_resident) stage_f32_to_ion(pool.aux_ion(), aux_base + g_aux_off, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    const uint64_t g_eff = gate_resident ? (g_res_off + seg.gres_gate_elem_off * sizeof(uint16_t)) : 0ULL;
    const uint64_t g_base = gate_resident ? (g_eff & ~255ULL) : 0ULL;
    const uint64_t g_rem = gate_resident ? (g_eff & 255ULL) : 0ULL;
    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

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
    if (seg.gres_gate_row_stride > 0u) pk = hash_mix(pk, seg.gres_gate_row_stride);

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
        gr.gate_row_stride = seg.gres_gate_row_stride;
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
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_norm_linear(bool with_glu) {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_proj = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t ffn = with_glu ? (N_proj / 2u) : N_proj;
    if (M == 0 || K == 0 || N_proj == 0 || (K % 16u) != 0) return false;
    if (with_glu && ((N_proj % 2u) != 0 || (ffn % 64u) != 0)) return false;
    if (seg.bias && (N_proj % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_proj, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_proj || wb_bf16.k_pad != K) return false;
    }

    const size_t norm_bytes = align_up_sz(static_cast<size_t>(M) * K * 2u, 256u);
    const size_t proj_bytes = with_glu ? align_up_sz(static_cast<size_t>(M) * N_proj * 2u, 256u) : 0u;
    auto& scratch = pool.scratch_ion(norm_bytes + proj_bytes);
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * ffn);

    const bool has_nw = (seg.norm_w != nullptr);
    const bool has_nb = (!seg.norm_rms && seg.norm_b != nullptr);
    const bool has_bias = (seg.bias != nullptr);
    uint64_t nw_off = 0, nb_off = 0, bias_off = 0, aux_dev_addr = 0;
    if (has_nw || has_nb || has_bias) {
        if (!st.get_or_stage_static_f32_triple(
                *rt, has_nw ? seg.norm_w : nullptr, has_nb ? seg.norm_b : nullptr,
                has_bias ? seg.bias : nullptr,
                has_nw ? K : 0u, has_nb ? K : 0u, has_bias ? N_proj : 0u,
                mmap, aux_dev_addr, nb_off, bias_off)) {
            uint64_t aoff = 0;
            if (has_nw) { nw_off = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
            if (has_nb) { nb_off = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
            if (has_bias) { bias_off = aoff; aoff += align_up_sz(N_proj * sizeof(float), 256u); }
            const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
            if (has_nw) pool.prepare_cpu_read(seg.norm_w);
            if (has_nb) pool.prepare_cpu_read(seg.norm_b);
            if (has_bias) pool.prepare_cpu_read(seg.bias);
            if (has_nw) stage_f32_to_ion(pool.aux_ion(), ab + nw_off, fetch_tensor_as_f32_flat(seg.norm_w).data(), K, mmap);
            if (has_nb) stage_f32_to_ion(pool.aux_ion(), ab + nb_off, fetch_tensor_as_f32_flat(seg.norm_b).data(), K, mmap);
            if (has_bias) stage_f32_to_ion(pool.aux_ion(), ab + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_proj, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + ab;
        }
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(with_glu ? 0xF2160036ULL : 0xF2100036ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_proj) << 32) | eps_bits);
    pk = hash_mix(pk, (seg.norm_rms ? 1ULL : 0ULL) | (has_nw ? 2ULL : 0ULL) | (has_nb ? 4ULL : 0ULL) |
                          (has_bias ? 8ULL : 0ULL) | (is_dq2 ? 16ULL : 0ULL) |
                          (with_glu ? ((static_cast<uint64_t>(seg.glu_act) << 6) | (seg.glu_swapped ? 32ULL : 0ULL)) : 0ULL));
    pk = hash_mix(pk, is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) |
                                (static_cast<uint64_t>(rmeta.group_size) << 32) |
                                static_cast<uint64_t>(rmeta.sym_zp_bf16))
                             : 0ULL);
    pk = hash_mix(pk, w_rem | (q_rem << 8) | (in_rem << 16) |
                          ((nb_off & 0xFFFFULL) << 24) | ((bias_off & 0xFFFFULL) << 40));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (seg.norm_rms) {
            RmsNormConfig rn;
            rn.M = M; rn.hidden = K; rn.eps = seg.eps;
            rn.has_weight = has_nw;
            rn.tag_input = kTagSdIn; rn.offset_input = in_rem;
            rn.tag_weight = kTagSdAux; rn.offset_weight = nw_off;
            rn.tag_output = kTagSdScratch; rn.offset_output = 0;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true; rn.barrier_msg_id = 0x19;
            emit_rmsnorm_4core(cmd, rn);
        } else if (has_nw) {
            LayerNormConfig ln;
            ln.M = M; ln.hidden = K; ln.eps = seg.eps;
            ln.has_bias = has_nb;
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_weight = kTagSdAux; ln.offset_weight = nw_off;
            ln.tag_bias = kTagSdAux; ln.offset_bias = nb_off;
            ln.tag_output = kTagSdScratch; ln.offset_output = 0;
            ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true; ln.barrier_msg_id = 0x19;
            emit_layernorm_4core(cmd, ln);
        } else {
            AdaLnZeroConfig ln;
            ln.M = M; ln.hidden = K; ln.eps = seg.eps;
            ln.norm_kind = DiffusionNormKind::LayerNorm;
            ln.has_weight = false; ln.has_bias = has_nb;
            ln.has_scale = false; ln.has_shift = false;
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_bias = kTagSdAux; ln.offset_bias = nb_off;
            ln.tag_output = kTagSdScratch; ln.offset_output = 0;
            ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true; ln.barrier_msg_id = 0x19;
            emit_adaln_zero_4core(cmd, ln);
        }

        const uint8_t mm_out_tag = with_glu ? kTagSdScratch : kTagSdOut;
        const uint64_t mm_out_off = with_glu ? norm_bytes : 0ULL;
        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = mm_out_tag; mm.offset_output = mm_out_off;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
            if (has_bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_proj;
                ba.tag_input = mm_out_tag; ba.offset_input = mm_out_off;
                ba.tag_bias = kTagSdAux; ba.offset_bias = bias_off;
                ba.tag_output = mm_out_tag; ba.offset_output = mm_out_off;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1B;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = mm_out_tag; mm.offset_output = mm_out_off;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = has_bias;
            mm.tag_bias = kTagSdAux; mm.offset_bias = bias_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }

        if (with_glu) {
            SplitGluConfig sg;
            sg.M = M; sg.ffn_size = ffn; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
            sg.tag_input = kTagSdScratch; sg.offset_input = norm_bytes;
            sg.tag_output = kTagSdOut; sg.offset_output = 0;
            sg.emit_end_barrier = true; sg.barrier_msg_id = 0x1C;
            emit_split_glu_4core(cmd, sg);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_linear_gated_res() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0 || (N_out % 16u) != 0) return false;

    uint64_t in_off = 0, r_off = 0;
    size_t in_el = 0, r_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    if (!pool.ensure_input_bf16(seg.gres_residual, r_off, r_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t r_base = r_off & ~255ULL, r_rem = r_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_out || wb_bf16.k_pad != K) return false;
    }

    uint64_t g_res_off = 0, g1_res_off = 0;
    size_t g_res_el = 0, g1_res_el = 0;
    const bool dual_mask = (seg.gres_mask != nullptr && seg.gres_gate1 != nullptr);
    const bool strided_gate = (!dual_mask && seg.gres_gate_row_stride > 0u);
    const bool g0_is_res = strided_gate ? pool.ensure_input_bf16(seg.gres_gate, g_res_off, g_res_el)
                                        : pool.lookup_resident_bf16(seg.gres_gate, g_res_off, g_res_el);
    const bool g1_is_res = (!dual_mask) || pool.lookup_resident_bf16(seg.gres_gate1, g1_res_off, g1_res_el);
    if (strided_gate && !g0_is_res) return false;
    const bool gate_resident = g0_is_res && g1_is_res;
    const bool per_tok_gate = !dual_mask && (strided_gate || (ggml_nrows(seg.gres_gate) == M && M > 1u));
    const size_t g_elems = per_tok_gate ? (static_cast<size_t>(M) * N_out) : static_cast<size_t>(N_out);

    auto& scratch = pool.scratch_ion(align_up_sz(static_cast<size_t>(M) * N_out * 2u, 256u));
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * N_out);

    const bool has_bias = (seg.bias != nullptr);
    uint64_t bias_off = 0, gate_aux_off = 0, gate1_aux_off = 0, mask_aux_off = 0;
    uint64_t aux_dev_addr = 0, mask_dev_addr = 0;
    uint8_t mask_tag = 0;
    bool aux_uses_pool = false;
    if (has_bias || !gate_resident) {
        bool cached = false;
        if (!dual_mask) {
            if (has_bias && !gate_resident) {
                cached = st.get_or_stage_static_f32_pair(*rt, seg.bias, seg.gres_gate, N_out, g_elems,
                                                         0.0f, 1.0f, mmap, aux_dev_addr, gate_aux_off);
            } else if (has_bias) {
                cached = st.get_or_stage_static_f32(*rt, seg.bias, N_out, mmap, aux_dev_addr);
            } else {
                cached = st.get_or_stage_static_f32(*rt, seg.gres_gate, g_elems, mmap, aux_dev_addr);
                gate_aux_off = 0;
            }
        } else if (gate_resident && has_bias) {
            cached = st.get_or_stage_static_f32(*rt, seg.bias, N_out, mmap, aux_dev_addr);
        }
        if (!cached) {
            aux_uses_pool = true;
            uint64_t aoff = 0;
            if (has_bias) { bias_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }
            if (!gate_resident) {
                gate_aux_off = aoff; aoff += align_up_sz(g_elems * sizeof(float), 256u);
                if (dual_mask) { gate1_aux_off = aoff; aoff += align_up_sz(N_out * sizeof(float), 256u); }
            }
            if (dual_mask) {
                mask_tag = kTagSdAux;
                mask_aux_off = aoff; aoff += align_up_sz(static_cast<size_t>(M) * sizeof(float), 256u);
            }
            const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
            if (has_bias) {
                pool.prepare_cpu_read(seg.bias);
                stage_f32_to_ion(pool.aux_ion(), ab + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_out, mmap);
            }
            if (!gate_resident) {
                auto fetch_g = [&](const ggml_tensor* t, bool is_res, uint64_t res_off, size_t n_el) {
                    std::vector<float> v;
                    if (is_res) {
                        pool.sync_npu(); v.resize(n_el);
                        download_bf16_from_ion(pool.resident_ion(), res_off, v.data(), n_el, mmap);
                    } else { pool.prepare_cpu_read(t); v = fetch_tensor_as_f32_flat(t); }
                    return v;
                };
                auto g0_f = fetch_g(seg.gres_gate, g0_is_res, g_res_off, g_elems);
                stage_f32_to_ion(pool.aux_ion(), ab + gate_aux_off, g0_f.data(), g_elems, mmap);
                if (dual_mask) {
                    auto g1_f = fetch_g(seg.gres_gate1, g1_is_res, g1_res_off, N_out);
                    stage_f32_to_ion(pool.aux_ion(), ab + gate1_aux_off, g1_f.data(), N_out, mmap);
                }
            }
            if (dual_mask) {
                pool.prepare_cpu_read(seg.gres_mask);
                auto mf = fetch_tensor_as_f32_flat(seg.gres_mask);
                if (mf.size() < M) return false;
                stage_f32_to_ion(pool.aux_ion(), ab + mask_aux_off, mf.data(), M, mmap);
            }
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + ab;
        }
    }
    if (dual_mask && !aux_uses_pool) {
        if (!pool.get_or_stage_f32_aux(seg.gres_mask, M, mask_dev_addr)) return false;
        mask_tag = kTagSdIn4;
        mask_aux_off = 0;
    }

    const uint64_t g_eff = gate_resident ? (g_res_off + seg.gres_gate_elem_off * sizeof(uint16_t)) : 0ULL;
    const uint64_t g_base = gate_resident ? (dual_mask ? (std::min(g_eff, g1_res_off) & ~255ULL) : (g_eff & ~255ULL)) : 0ULL;
    const uint64_t g_rem = gate_resident ? (g_eff - g_base) : 0ULL;
    const uint64_t g1_rem = (gate_resident && dual_mask) ? (g1_res_off - g_base) : 0ULL;
    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint64_t pk = hash_mix(0xF1690037ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 16) | (has_bias ? 1ULL : 0ULL) |
                          (per_tok_gate ? 2ULL : 0ULL) | (seg.gres_tanh ? 4ULL : 0ULL) |
                          (gate_resident ? 8ULL : 0ULL) | (is_dq2 ? 16ULL : 0ULL) |
                          (dual_mask ? 32ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8) | (in_rem << 16) | (r_rem << 24) | ((g_rem & 0xFFULL) << 32));
    if (seg.gres_gate_row_stride > 0u && !dual_mask) pk = hash_mix(pk, seg.gres_gate_row_stride);
    if (dual_mask) {
        const uint64_t off_g0 = gate_resident ? g_rem : gate_aux_off;
        const uint64_t off_g1 = gate_resident ? g1_rem : gate1_aux_off;
        pk = hash_mix(pk, off_g0 ^ (off_g1 << 1));
        pk = hash_mix(pk, (static_cast<uint64_t>(mask_tag) << 48) ^ mask_aux_off ^ (bias_off << 16));
    }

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
            cmd.emit_all_cores_barrier(0x19);
            if (has_bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_out;
                ba.tag_input = kTagSdScratch; ba.offset_input = 0;
                ba.tag_bias = kTagSdAux; ba.offset_bias = bias_off;
                ba.tag_output = kTagSdScratch; ba.offset_output = 0;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1A;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdScratch; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = has_bias;
            mm.tag_bias = kTagSdAux; mm.offset_bias = bias_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19);
        }

        GatedResidualConfig gr;
        gr.M = M; gr.hidden = N_out;
        gr.apply_tanh = seg.gres_tanh;
        gr.per_token_gate = per_tok_gate;
        gr.dual_mask_gate = dual_mask;
        gr.gate_is_fp32 = !gate_resident;
        gr.gate_row_stride = strided_gate ? seg.gres_gate_row_stride : 0u;
        gr.tag_residual = kTagSdIn2; gr.offset_residual = r_rem;
        gr.tag_x = kTagSdScratch; gr.offset_x = 0;
        gr.tag_gate = gate_resident ? kTagSdIn3 : kTagSdAux;
        gr.offset_gate = gate_resident ? g_rem : gate_aux_off;
        if (dual_mask) {
            gr.offset_gate1 = gate_resident ? g1_rem : gate1_aux_off;
            gr.tag_mask = mask_tag;
            gr.offset_mask = mask_aux_off;
        }
        gr.tag_output = kTagSdOut; gr.offset_output = 0;
        gr.emit_end_barrier = true; gr.barrier_msg_id = 0x1B;
        emit_gated_residual_4core(cmd, gr);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + r_base, make_tagged_addr(kTagSdIn2, 0), 0});
    if (gate_resident) req.inputs.push_back({pool.resident_ion().device_addr() + g_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (mask_dev_addr != 0) req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn4, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_adaln_linear_glu() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_proj = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t ffn = N_proj / 2u;
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || (K % 16u) != 0 || (N_proj % 2u) != 0 || (ffn % 64u) != 0) return false;
    if (seg.bias && (N_proj % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_proj, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_proj || wb_bf16.k_pad != K) return false;
    }

    uint64_t sc_res_off = 0, sh_res_off = 0;
    size_t sc_res_el = 0, sh_res_el = 0;
    const bool strided_mod = (seg.adaln_mod_row_stride > 0u);
    const bool sc_is_res = strided_mod ? pool.ensure_input_bf16(seg.adaln_scale, sc_res_off, sc_res_el)
                                       : pool.lookup_resident_bf16(seg.adaln_scale, sc_res_off, sc_res_el);
    const bool sh_is_res = (!seg.adaln_shift) ||
                           (strided_mod ? pool.ensure_input_bf16(seg.adaln_shift, sh_res_off, sh_res_el)
                                        : pool.lookup_resident_bf16(seg.adaln_shift, sh_res_off, sh_res_el));
    if (strided_mod && (!sc_is_res || !sh_is_res)) return false;
    const bool mod_resident = sc_is_res && sh_is_res;

    const size_t norm_bytes = align_up_sz(static_cast<size_t>(M) * K * 2u, 256u);
    const size_t proj_bytes = align_up_sz(static_cast<size_t>(M) * N_proj * 2u, 256u);
    auto& scratch = pool.scratch_ion(norm_bytes + proj_bytes);
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * ffn);

    AdaLnZeroConfig acfg;
    acfg.M = M; acfg.hidden = K; acfg.eps = seg.eps;
    acfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
    acfg.has_weight = (seg.adaln_norm_w != nullptr);
    acfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
    acfg.has_scale = true;
    acfg.has_shift = (seg.adaln_shift != nullptr);
    acfg.per_token_mod = strided_mod || (ggml_nrows(seg.adaln_scale) == M && M > 1u);
    acfg.mod_is_fp32 = !mod_resident;
    acfg.mod_row_stride = seg.adaln_mod_row_stride;
    acfg.tag_input = kTagSdIn; acfg.offset_input = in_rem;
    acfg.tag_output = kTagSdScratch; acfg.offset_output = 0;
    acfg.tag_weight = kTagSdAux; acfg.tag_bias = kTagSdAux;
    acfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
    acfg.tag_shift = (mod_resident && acfg.has_shift) ? kTagSdIn4 : 0u;
    acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
    acfg.emit_end_barrier = true; acfg.barrier_msg_id = 0x19;

    uint64_t mod_base = 0, mod_rem = 0, sh_base = 0, sh_rem = 0, aoff = 0, bias_off = 0;
    if (mod_resident) {
        const uint64_t sc_eff = sc_res_off + seg.adaln_scale_elem_off * sizeof(uint16_t);
        mod_base = sc_eff & ~255ULL; mod_rem = sc_eff & 255ULL;
        acfg.offset_scale = mod_rem;
        if (acfg.has_shift) {
            const uint64_t sh_eff = sh_res_off + seg.adaln_shift_elem_off * sizeof(uint16_t);
            sh_base = sh_eff & ~255ULL; sh_rem = sh_eff & 255ULL;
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
    if (seg.bias) { bias_off = aoff; aoff += align_up_sz(N_proj * sizeof(float), 256u); }

    uint64_t aux_dev_addr = 0;
    if (aoff > 0) {
        bool cached = false;
        if (mod_resident) {
            uint64_t rel2 = 0, rel3 = 0;
            cached = st.get_or_stage_static_f32_triple(
                *rt, acfg.has_weight ? seg.adaln_norm_w : nullptr,
                acfg.has_bias ? seg.adaln_norm_b : nullptr, seg.bias,
                acfg.has_weight ? K : 0u, acfg.has_bias ? K : 0u, seg.bias ? N_proj : 0u,
                mmap, aux_dev_addr, rel2, rel3);
            if (cached) {
                if (acfg.has_weight) acfg.offset_weight = 0;
                if (acfg.has_bias) acfg.offset_bias = rel2;
                if (seg.bias) bias_off = rel3;
            }
        }
        if (!cached) {
            const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
            auto& aux_ion = pool.aux_ion();
            if (!mod_resident) {
                std::vector<float> sc_f, sh_f;
                if (sc_is_res) {
                    pool.sync_npu(); sc_f.resize(mod_elems);
                    download_bf16_from_ion(pool.resident_ion(), sc_res_off, sc_f.data(), mod_elems, mmap);
                } else { pool.prepare_cpu_read(seg.adaln_scale); sc_f = fetch_tensor_as_f32_flat(seg.adaln_scale); }
                stage_f32_to_ion(aux_ion, ab + acfg.offset_scale, sc_f.data(), mod_elems, mmap);
                if (acfg.has_shift) {
                    if (sh_is_res) {
                        pool.sync_npu(); sh_f.resize(mod_elems);
                        download_bf16_from_ion(pool.resident_ion(), sh_res_off, sh_f.data(), mod_elems, mmap);
                    } else { pool.prepare_cpu_read(seg.adaln_shift); sh_f = fetch_tensor_as_f32_flat(seg.adaln_shift); }
                    stage_f32_to_ion(aux_ion, ab + acfg.offset_shift, sh_f.data(), mod_elems, mmap);
                }
            }
            if (acfg.has_weight) stage_f32_to_ion(aux_ion, ab + acfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
            if (acfg.has_bias) stage_f32_to_ion(aux_ion, ab + acfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
            if (seg.bias) stage_f32_to_ion(aux_ion, ab + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_proj, mmap);
            if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
            aux_dev_addr = aux_ion.device_addr() + ab;
        }
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xFAD60038ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_proj) << 32) | eps_bits);
    pk = hash_mix(pk, (seg.adaln_rms ? 1ULL : 0ULL) | (acfg.has_weight ? 2ULL : 0ULL) |
                          (acfg.has_bias ? 4ULL : 0ULL) | (acfg.has_shift ? 8ULL : 0ULL) |
                          (acfg.per_token_mod ? 16ULL : 0ULL) | (mod_resident ? 32ULL : 0ULL) |
                          (seg.bias ? 64ULL : 0ULL) | (is_dq2 ? 128ULL : 0ULL) |
                          (static_cast<uint64_t>(seg.glu_act) << 9) | (seg.glu_swapped ? 256ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8) | (in_rem << 16) | (mod_rem << 24));
    pk = hash_mix(pk, sh_rem);
    if (acfg.mod_row_stride > 0u) pk = hash_mix(pk, acfg.mod_row_stride);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_adaln_zero_4core(cmd, acfg);
        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = kTagSdScratch; mm.offset_output = norm_bytes;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
            if (seg.bias) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_proj;
                ba.tag_input = kTagSdScratch; ba.offset_input = norm_bytes;
                ba.tag_bias = kTagSdAux; ba.offset_bias = bias_off;
                ba.tag_output = kTagSdScratch; ba.offset_output = norm_bytes;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = 0x1B;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_proj;
            mm.tag_input = kTagSdScratch; mm.offset_input = 0;
            mm.tag_output = kTagSdScratch; mm.offset_output = norm_bytes;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = (seg.bias != nullptr);
            mm.tag_bias = kTagSdAux; mm.offset_bias = bias_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }
        SplitGluConfig sg;
        sg.M = M; sg.ffn_size = ffn; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
        sg.tag_input = kTagSdScratch; sg.offset_input = norm_bytes;
        sg.tag_output = kTagSdOut; sg.offset_output = 0;
        sg.emit_end_barrier = true; sg.barrier_msg_id = 0x1C;
        emit_split_glu_4core(cmd, sg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (mod_resident) req.inputs.push_back({pool.resident_ion().device_addr() + mod_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (mod_resident && acfg.has_shift) req.inputs.push_back({pool.resident_ion().device_addr() + sh_base, make_tagged_addr(kTagSdIn4, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::batched_linear() {
    const size_t B = seg.batch_items.size();
    if (B < 2u || !seg.weight) return false;
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_proj = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t final_cols = seg.has_glu ? (N_proj / 2u) : N_proj;
    if (K == 0 || N_proj == 0) return false;
    if (seg.has_glu && ((N_proj % 2u) != 0 || (final_cols % 64u) != 0)) return false;
    if (seg.bias && (N_proj % 16u) != 0) return false;

    bool any_adaln = false;
    for (size_t b = 0; b < B; ++b) {
        if (seg.batch_items[b].has_adaln) any_adaln = true;
    }
    const bool with_post_gres = seg.batch_items[0].has_post_gres;
    if (any_adaln && (K % 16u) != 0) return false;
    if (with_post_gres && (N_proj % 16u) != 0) return false;

    SdRuntimeState::LinearBf16Binding wb_bf16;
    SdRuntimeState::LinearDq2Binding rmeta;
    const bool is_dq2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rmeta);
    if (!is_dq2) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) {
            return false;
        }
        wb_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_proj, K, mmap);
        if (!wb_bf16.valid() || wb_bf16.n_pad != N_proj || wb_bf16.k_pad != K) return false;
    }

    std::vector<uint32_t> M_list(B, 0u);
    std::vector<uint32_t> row_off(B, 0u);
    std::vector<uint64_t> in_offs(B, 0ULL);
    std::vector<uint64_t> res_offs(B, 0ULL);
    std::vector<uint64_t> sc_offs(B, 0ULL);
    std::vector<uint64_t> sh_offs(B, 0ULL);
    std::vector<uint64_t> gate_offs(B, 0ULL);
    uint32_t M_total = 0;

    for (size_t b = 0; b < B; ++b) {
        const auto& it = seg.batch_items[b];
        const uint32_t mb = static_cast<uint32_t>(ggml_nrows(it.input));
        if (mb == 0 || static_cast<uint32_t>(it.input->ne[0]) != K) return false;
        M_list[b] = mb;
        row_off[b] = M_total;
        M_total += mb;
        size_t el = 0;
        if (!pool.ensure_input_bf16(it.input, in_offs[b], el)) return false;
        if (it.has_adaln) {
            if (!pool.ensure_input_bf16(it.adaln_scale, sc_offs[b], el)) return false;
            sc_offs[b] += it.adaln_scale_elem_off * sizeof(uint16_t);
            if (it.adaln_shift) {
                if (!pool.ensure_input_bf16(it.adaln_shift, sh_offs[b], el)) return false;
                sh_offs[b] += it.adaln_shift_elem_off * sizeof(uint16_t);
            }
        }
        if (with_post_gres) {
            if (!pool.ensure_input_bf16(it.post_gres_residual, res_offs[b], el)) return false;
            if (!pool.ensure_input_bf16(it.post_gres_gate, gate_offs[b], el)) return false;
            gate_offs[b] += it.post_gres_gate_elem_off * sizeof(uint16_t);
        }
    }

    // Check zero-copy contiguous input (e.g. out_proj reading adjacent slices of `attended`!)
    bool direct_contig_in = !any_adaln;
    for (size_t b = 1; b < B && direct_contig_in; ++b) {
        if (in_offs[b] != in_offs[0] + static_cast<uint64_t>(row_off[b]) * K * 2ULL) {
            direct_contig_in = false;
        }
    }

    uint64_t in_min = in_offs[0];
    for (size_t b = 1; b < B; ++b) in_min = std::min(in_min, in_offs[b]);
    in_min &= ~255ULL;

    uint64_t res_min = 0;
    if (with_post_gres) {
        res_min = res_offs[0];
        for (size_t b = 1; b < B; ++b) res_min = std::min(res_min, res_offs[b]);
        res_min &= ~255ULL;
    }

    uint64_t mod_min = UINT64_MAX;
    if (any_adaln) {
        for (size_t b = 0; b < B; ++b) {
            if (!seg.batch_items[b].has_adaln) continue;
            mod_min = std::min(mod_min, sc_offs[b]);
            if (seg.batch_items[b].adaln_shift) mod_min = std::min(mod_min, sh_offs[b]);
        }
    }
    if (with_post_gres) {
        for (size_t b = 0; b < B; ++b) mod_min = std::min(mod_min, gate_offs[b]);
    }
    if (mod_min == UINT64_MAX) mod_min = 0ULL;
    mod_min &= ~255ULL;

    const bool need_pre_scratch = !direct_contig_in;
    const bool need_mid_scratch = seg.has_glu || with_post_gres;
    const size_t pre_bytes = need_pre_scratch ? align_up_sz(static_cast<size_t>(M_total) * K * 2u, 256u) : 0u;
    const size_t mid_bytes = need_mid_scratch ? align_up_sz(static_cast<size_t>(M_total) * N_proj * 2u, 256u) : 0u;
    IonBuffer* scratch_ptr = (pre_bytes + mid_bytes > 0) ? &pool.scratch_ion(pre_bytes + mid_bytes) : nullptr;

    uint64_t out_off = 0;
    if (seg.batch_concat_out) {
        out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M_total) * final_cols);
    } else {
        std::vector<const ggml_tensor*> outs(B);
        std::vector<size_t> elems_per(B);
        for (size_t b = 0; b < B; ++b) {
            outs[b] = seg.batch_items[b].output;
            elems_per[b] = static_cast<size_t>(M_list[b]) * final_cols;
        }
        out_off = pool.alloc_batched_outputs_bf16(outs, elems_per);
    }

    // Static F32 aux: (adaln_norm_w, adaln_norm_b, bias)
    const bool has_nw = any_adaln && (seg.adaln_norm_w != nullptr);
    const bool has_nb = any_adaln && !seg.adaln_rms && (seg.adaln_norm_b != nullptr);
    const bool has_bias = (seg.bias != nullptr);
    uint64_t nw_off = 0, nb_off = 0, bias_off = 0, aux_dev_addr = 0;
    if (has_nw || has_nb || has_bias) {
        if (!st.get_or_stage_static_f32_triple(
                *rt, has_nw ? seg.adaln_norm_w : nullptr, has_nb ? seg.adaln_norm_b : nullptr,
                has_bias ? seg.bias : nullptr,
                has_nw ? K : 0u, has_nb ? K : 0u, has_bias ? N_proj : 0u,
                mmap, aux_dev_addr, nb_off, bias_off)) {
            uint64_t aoff = 0;
            if (has_nw) { nw_off = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
            if (has_nb) { nb_off = aoff; aoff += align_up_sz(K * sizeof(float), 256u); }
            if (has_bias) { bias_off = aoff; aoff += align_up_sz(N_proj * sizeof(float), 256u); }
            const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
            if (has_nw) stage_f32_to_ion(pool.aux_ion(), ab + nw_off, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), K, mmap);
            if (has_nb) stage_f32_to_ion(pool.aux_ion(), ab + nb_off, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), K, mmap);
            if (has_bias) stage_f32_to_ion(pool.aux_ion(), ab + bias_off, fetch_tensor_as_f32_flat(seg.bias).data(), N_proj, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + ab;
        }
    }

    const uint64_t w_base = is_dq2 ? rmeta.w_base : wb_bf16.base_addr;
    const uint64_t w_rem = is_dq2 ? rmeta.w_rem : wb_bf16.rem_bytes;
    const uint64_t q_base = is_dq2 ? rmeta.q_base : 0ULL;
    const uint64_t q_rem = is_dq2 ? rmeta.q_rem : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xBA710039ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(B) << 48) | (static_cast<uint64_t>(M_total) << 24) | K);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_proj) << 32) | eps_bits);
    pk = hash_mix(pk, (any_adaln ? 1ULL : 0ULL) | (with_post_gres ? 2ULL : 0ULL) |
                          (seg.has_glu ? 4ULL : 0ULL) | (direct_contig_in ? 8ULL : 0ULL) |
                          (has_nw ? 16ULL : 0ULL) | (has_nb ? 32ULL : 0ULL) | (has_bias ? 64ULL : 0ULL) |
                          (is_dq2 ? 128ULL : 0ULL) | (seg.adaln_rms ? 256ULL : 0ULL) |
                          (static_cast<uint64_t>(seg.glu_act) << 10) | (seg.glu_swapped ? 512ULL : 0ULL));
    pk = hash_mix(pk, (is_dq2 ? ((static_cast<uint64_t>(rmeta.weight_bits) << 48) | (static_cast<uint64_t>(rmeta.group_size) << 36) |
                                 (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 20)) : 0ULL) |
                          w_rem | (q_rem << 8));
    for (size_t b = 0; b < B; ++b) {
        const auto& it = seg.batch_items[b];
        pk = hash_mix(pk, (static_cast<uint64_t>(M_list[b]) << 32) | ((in_offs[b] - in_min) << 1) |
                              (it.has_adaln ? 1ULL : 0ULL));
        if (it.has_adaln) {
            const bool pt = (it.adaln_mod_row_stride > 0u) || (ggml_nrows(it.adaln_scale) == M_list[b] && M_list[b] > 1u);
            pk = hash_mix(pk, ((sc_offs[b] - mod_min) << 1) | (pt ? 1ULL : 0ULL));
            if (it.adaln_shift) pk = hash_mix(pk, (sh_offs[b] - mod_min) | 0x8000000000000000ULL);
            if (it.adaln_mod_row_stride > 0u) pk = hash_mix(pk, it.adaln_mod_row_stride);
        }
        if (with_post_gres) {
            const bool pt = (it.post_gres_gate_row_stride > 0u) || (ggml_nrows(it.post_gres_gate) == M_list[b] && M_list[b] > 1u);
            pk = hash_mix(pk, ((res_offs[b] - res_min) << 2) | (pt ? 1ULL : 0ULL) | (it.post_gres_tanh ? 2ULL : 0ULL));
            pk = hash_mix(pk, gate_offs[b] - mod_min);
            if (it.post_gres_gate_row_stride > 0u) pk = hash_mix(pk, it.post_gres_gate_row_stride);
        }
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x19;
        if (any_adaln || !direct_contig_in) {
            for (size_t b = 0; b < B; ++b) {
                const auto& it = seg.batch_items[b];
                if (it.has_adaln) {
                    AdaLnZeroConfig acfg;
                    acfg.M = M_list[b]; acfg.hidden = K; acfg.eps = it.adaln_eps;
                    acfg.norm_kind = it.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
                    acfg.has_weight = has_nw; acfg.has_bias = has_nb;
                    acfg.has_scale = true; acfg.has_shift = (it.adaln_shift != nullptr);
                    acfg.per_token_mod = (it.adaln_mod_row_stride > 0u) || (ggml_nrows(it.adaln_scale) == M_list[b] && M_list[b] > 1u);
                    acfg.mod_is_fp32 = false;
                    acfg.mod_row_stride = it.adaln_mod_row_stride;
                    acfg.tag_input = kTagSdIn; acfg.offset_input = in_offs[b] - in_min;
                    acfg.tag_output = kTagSdScratch; acfg.offset_output = static_cast<uint64_t>(row_off[b]) * K * 2ULL;
                    acfg.tag_weight = kTagSdAux; acfg.offset_weight = nw_off;
                    acfg.tag_bias = kTagSdAux; acfg.offset_bias = nb_off;
                    acfg.tag_mod = kTagSdIn3; acfg.offset_scale = sc_offs[b] - mod_min;
                    acfg.tag_shift = 0u; acfg.offset_shift = acfg.has_shift ? (sh_offs[b] - mod_min) : 0ULL;
                    acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
                    acfg.emit_end_barrier = (b + 1u == B);
                    acfg.barrier_msg_id = msg;
                    emit_adaln_zero_4core(cmd, acfg);
                } else {
                    Scale2dConfig cp;
                    cp.rows = M_list[b]; cp.cols = K; cp.scale = 1.0f; cp.bias = 0.0f;
                    cp.tag_in = kTagSdIn; cp.offset_in = in_offs[b] - in_min;
                    cp.tag_out = kTagSdScratch; cp.offset_out = static_cast<uint64_t>(row_off[b]) * K * 2ULL;
                    cp.emit_end_barrier = (b + 1u == B);
                    cp.barrier_msg_id = msg;
                    emit_scale_4core(cmd, cp);
                }
            }
            ++msg;
        }

        const uint8_t mm_in_tag = direct_contig_in ? kTagSdIn : kTagSdScratch;
        const uint64_t mm_in_off = direct_contig_in ? (in_offs[0] - in_min) : 0ULL;
        const uint8_t mm_out_tag = need_mid_scratch ? kTagSdScratch : kTagSdOut;
        const uint64_t mm_out_off = need_mid_scratch ? pre_bytes : 0ULL;

        if (is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = M_total; mm.K = K; mm.N = N_proj;
            mm.weight_bits = rmeta.weight_bits; mm.group_size = rmeta.group_size;
            mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
            mm.tag_input = mm_in_tag; mm.offset_input = mm_in_off;
            mm.tag_output = mm_out_tag; mm.offset_output = mm_out_off;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
            if (has_bias) {
                BiasAddConfig ba;
                ba.M = M_total; ba.N = N_proj;
                ba.tag_input = mm_out_tag; ba.offset_input = mm_out_off;
                ba.tag_bias = kTagSdAux; ba.offset_bias = bias_off;
                ba.tag_output = mm_out_tag; ba.offset_output = mm_out_off;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = msg++;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M_total; mm.K = K; mm.N = N_proj;
            mm.tag_input = mm_in_tag; mm.offset_input = mm_in_off;
            mm.tag_output = mm_out_tag; mm.offset_output = mm_out_off;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.has_bias = has_bias;
            mm.tag_bias = kTagSdAux; mm.offset_bias = bias_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
        }

        if (seg.has_glu) {
            SplitGluConfig sg;
            sg.M = M_total; sg.ffn_size = final_cols; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
            sg.tag_input = kTagSdScratch; sg.offset_input = pre_bytes;
            sg.tag_output = kTagSdOut; sg.offset_output = 0;
            sg.emit_end_barrier = true; sg.barrier_msg_id = msg++;
            emit_split_glu_4core(cmd, sg);
        } else if (with_post_gres) {
            for (size_t b = 0; b < B; ++b) {
                const auto& it = seg.batch_items[b];
                GatedResidualConfig gr;
                gr.M = M_list[b]; gr.hidden = N_proj;
                gr.apply_tanh = it.post_gres_tanh;
                gr.per_token_gate = (it.post_gres_gate_row_stride > 0u) || (ggml_nrows(it.post_gres_gate) == M_list[b] && M_list[b] > 1u);
                gr.gate_is_fp32 = false;
                gr.gate_row_stride = it.post_gres_gate_row_stride;
                gr.tag_residual = kTagSdIn2; gr.offset_residual = res_offs[b] - res_min;
                gr.tag_x = kTagSdScratch; gr.offset_x = pre_bytes + static_cast<uint64_t>(row_off[b]) * N_proj * 2ULL;
                gr.tag_gate = kTagSdIn3; gr.offset_gate = gate_offs[b] - mod_min;
                gr.tag_output = kTagSdOut; gr.offset_output = static_cast<uint64_t>(row_off[b]) * N_proj * 2ULL;
                gr.emit_end_barrier = (b + 1u == B);
                gr.barrier_msg_id = msg;
                emit_gated_residual_4core(cmd, gr);
            }
            ++msg;
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_min, make_tagged_addr(kTagSdIn, 0), 0});
    if (with_post_gres) req.inputs.push_back({pool.resident_ion().device_addr() + res_min, make_tagged_addr(kTagSdIn2, 0), 0});
    if (any_adaln || with_post_gres) req.inputs.push_back({pool.resident_ion().device_addr() + mod_min, make_tagged_addr(kTagSdIn3, 0), 0});
    if (scratch_ptr) req.inputs.push_back({scratch_ptr->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (is_dq2) req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::batched_mlp_block() {
    const size_t B = seg.batch_items.size();
    if (B < 2u || !seg.weight || !seg.weight2) return false;
    const uint32_t H = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_fc1 = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t FFN = N_fc1 / 2u;
    const uint32_t H2 = static_cast<uint32_t>(seg.weight2->ne[1]);
    const bool has_w0 = (seg.weight0 != nullptr);
    const uint32_t K0 = has_w0 ? static_cast<uint32_t>(seg.weight0->ne[0]) : H;
    if (H == 0 || (H % 16u) != 0 || (N_fc1 % 2u) != 0 || (FFN % 64u) != 0 ||
        static_cast<uint32_t>(seg.weight2->ne[0]) != FFN || H2 != H) {
        return false;
    }
    if (has_w0 && (K0 == 0 || static_cast<uint32_t>(seg.weight0->ne[1]) != H)) return false;
    if ((seg.bias0 && (H % 16u) != 0) || (seg.bias && (N_fc1 % 16u) != 0) || (seg.bias2 && (H % 16u) != 0)) {
        return false;
    }
    // Keep aux simple: bias0 only supported when bias1/bias2/nb aren't all simultaneously set
    if (seg.bias0 && (seg.bias || seg.bias2)) return false;

    SdRuntimeState::LinearBf16Binding wb0_bf16, wb1_bf16, wb2_bf16;
    SdRuntimeState::LinearDq2Binding rm0, rm1, rm2;
    const bool dq2_0 = has_w0 && bind_dq2_for_sd(st, *rt, mmap, seg.weight0, rm0);
    const bool dq2_1 = bind_dq2_for_sd(st, *rt, mmap, seg.weight, rm1);
    const bool dq2_2 = bind_dq2_for_sd(st, *rt, mmap, seg.weight2, rm2);
    if (has_w0 && !dq2_0) {
        if (seg.weight0->type != GGML_TYPE_BF16 && seg.weight0->type != GGML_TYPE_F16 &&
            seg.weight0->type != GGML_TYPE_F32) return false;
        wb0_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight0, H, K0, mmap);
        if (!wb0_bf16.valid() || wb0_bf16.n_pad != H || wb0_bf16.k_pad != K0) return false;
    }
    if (!dq2_1) {
        if (seg.weight->type != GGML_TYPE_BF16 && seg.weight->type != GGML_TYPE_F16 &&
            seg.weight->type != GGML_TYPE_F32) return false;
        wb1_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_fc1, H, mmap);
        if (!wb1_bf16.valid() || wb1_bf16.n_pad != N_fc1 || wb1_bf16.k_pad != H) return false;
    }
    if (!dq2_2) {
        if (seg.weight2->type != GGML_TYPE_BF16 && seg.weight2->type != GGML_TYPE_F16 &&
            seg.weight2->type != GGML_TYPE_F32) return false;
        wb2_bf16 = st.bind_or_pack_linear_bf16(*rt, seg.weight2, H, FFN, mmap);
        if (!wb2_bf16.valid() || wb2_bf16.n_pad != H || wb2_bf16.k_pad != FFN) return false;
    }

    std::vector<uint32_t> M_list(B, 0u), row_off(B, 0u);
    std::vector<uint64_t> in_offs(B, 0ULL), res_offs(B, 0ULL);
    std::vector<uint64_t> g0_offs(B, 0ULL), sc_offs(B, 0ULL), sh_offs(B, 0ULL), g1_offs(B, 0ULL);
    uint32_t M_total = 0;

    for (size_t b = 0; b < B; ++b) {
        const auto& it = seg.batch_items[b];
        const uint32_t mb = static_cast<uint32_t>(ggml_nrows(it.input));
        if (mb == 0 || static_cast<uint32_t>(it.input->ne[0]) != K0) return false;
        M_list[b] = mb;
        row_off[b] = M_total;
        M_total += mb;
        size_t el = 0;
        if (!pool.ensure_input_bf16(it.input, in_offs[b], el)) return false;
        if (!pool.ensure_input_bf16(it.pre_gres_residual, res_offs[b], el)) return false;
        if (!pool.ensure_input_bf16(it.pre_gres_gate, g0_offs[b], el)) return false;
        g0_offs[b] += it.pre_gres_gate_elem_off * sizeof(uint16_t);
        if (!pool.ensure_input_bf16(it.adaln_scale, sc_offs[b], el)) return false;
        sc_offs[b] += it.adaln_scale_elem_off * sizeof(uint16_t);
        if (it.adaln_shift) {
            if (!pool.ensure_input_bf16(it.adaln_shift, sh_offs[b], el)) return false;
            sh_offs[b] += it.adaln_shift_elem_off * sizeof(uint16_t);
        }
        if (!pool.ensure_input_bf16(it.post_gres_gate, g1_offs[b], el)) return false;
        g1_offs[b] += it.post_gres_gate_elem_off * sizeof(uint16_t);
    }

    bool w0_contig_in = has_w0;
    for (size_t b = 1; b < B && w0_contig_in; ++b) {
        if (in_offs[b] != in_offs[0] + static_cast<uint64_t>(row_off[b]) * K0 * 2ULL) {
            w0_contig_in = false;
        }
    }

    uint64_t in_min = in_offs[0], res_min = res_offs[0], mod_min = g0_offs[0];
    for (size_t b = 0; b < B; ++b) {
        in_min = std::min(in_min, in_offs[b]);
        res_min = std::min(res_min, res_offs[b]);
        mod_min = std::min({mod_min, g0_offs[b], sc_offs[b], g1_offs[b]});
        if (seg.batch_items[b].adaln_shift) mod_min = std::min(mod_min, sh_offs[b]);
    }
    in_min &= ~255ULL;
    res_min &= ~255ULL;
    mod_min &= ~255ULL;

    // Scratch layout (reuse dead slabs cleanly across sequential stages!):
    //   off_res = 0                              : res_all [M_total, H] (live from pre_gres through post_gres)
    //   off_h   = off_res + res_bytes            : w0_in(if !contig) / h_all [M_total, H] -> reused as mid_all [M_total, FFN]
    //   off_fc1 = off_h + max(w0_in, h, mid)     : w0_out [M_total, H] -> reused as fc1_all [M_total, 2*FFN] -> reused as mlp_all [M_total, H]
    const size_t res_bytes = align_up_sz(static_cast<size_t>(M_total) * H * 2u, 256u);
    const size_t w0_in_bytes = (has_w0 && !w0_contig_in) ? align_up_sz(static_cast<size_t>(M_total) * K0 * 2u, 256u) : 0u;
    const size_t mid_bytes = align_up_sz(static_cast<size_t>(M_total) * FFN * 2u, 256u);
    const size_t fc1_bytes = align_up_sz(static_cast<size_t>(M_total) * N_fc1 * 2u, 256u);
    const uint64_t off_res = 0ULL;
    const uint64_t off_h = res_bytes;
    const uint64_t off_mid = off_h;
    const uint64_t off_fc1 = off_h + std::max({res_bytes, mid_bytes, w0_in_bytes});
    const uint64_t off_w0_out = off_fc1;
    const uint64_t off_mlp = off_fc1;
    const size_t total_scratch = static_cast<size_t>(off_fc1) + std::max(fc1_bytes, res_bytes);
    auto& scratch = pool.scratch_ion(total_scratch);

    uint64_t out_off = 0;
    if (seg.batch_concat_out) {
        out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M_total) * H);
    } else {
        std::vector<const ggml_tensor*> outs(B);
        std::vector<size_t> elems_per(B);
        for (size_t b = 0; b < B; ++b) {
            outs[b] = seg.batch_items[b].output;
            elems_per[b] = static_cast<size_t>(M_list[b]) * H;
        }
        out_off = pool.alloc_batched_outputs_bf16(outs, elems_per);
    }

    const bool has_nw = (seg.adaln_norm_w != nullptr);
    const bool has_nb = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
    const bool has_b0 = (has_w0 && seg.bias0 != nullptr);
    const bool has_b1 = (seg.bias != nullptr);
    const bool has_b2 = (seg.bias2 != nullptr);
    if (has_nb && (has_b0 || has_b1 || has_b2)) return false;
    uint64_t nw_off = 0, b1_off = 0, b2_off = 0, aux_dev_addr = 0;
    if (has_nw || has_nb || has_b0 || has_b1 || has_b2) {
        const ggml_tensor* t2 = has_nb ? seg.adaln_norm_b : (has_b0 ? seg.bias0 : seg.bias);
        const size_t n2 = has_nb ? H : (has_b0 ? H : (has_b1 ? N_fc1 : 0u));
        const ggml_tensor* t3 = has_b2 ? seg.bias2 : nullptr;
        const size_t n3 = has_b2 ? H : 0u;
        if (!st.get_or_stage_static_f32_triple(
                *rt, has_nw ? seg.adaln_norm_w : nullptr, t2, t3,
                has_nw ? H : 0u, n2, n3, mmap, aux_dev_addr, b1_off, b2_off)) {
            uint64_t aoff = 0;
            if (has_nw) { nw_off = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
            if (t2) { b1_off = aoff; aoff += align_up_sz(n2 * sizeof(float), 256u); }
            if (t3) { b2_off = aoff; aoff += align_up_sz(n3 * sizeof(float), 256u); }
            const uint64_t ab = pool.alloc_aux(static_cast<size_t>(aoff));
            if (has_nw) stage_f32_to_ion(pool.aux_ion(), ab + nw_off, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), H, mmap);
            if (t2) stage_f32_to_ion(pool.aux_ion(), ab + b1_off, fetch_tensor_as_f32_flat(t2).data(), n2, mmap);
            if (t3) stage_f32_to_ion(pool.aux_ion(), ab + b2_off, fetch_tensor_as_f32_flat(t3).data(), n3, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(ab), static_cast<size_t>(aoff));
            aux_dev_addr = pool.aux_ion().device_addr() + ab;
        }
    }

    const uint64_t w0_base = has_w0 ? (dq2_0 ? rm0.w_base : wb0_bf16.base_addr) : 0ULL;
    const uint64_t w0_rem = has_w0 ? (dq2_0 ? rm0.w_rem : wb0_bf16.rem_bytes) : 0ULL;
    const uint64_t q0_base = (has_w0 && dq2_0) ? rm0.q_base : 0ULL;
    const uint64_t q0_rem = (has_w0 && dq2_0) ? rm0.q_rem : 0ULL;

    const uint64_t w1_base = dq2_1 ? rm1.w_base : wb1_bf16.base_addr;
    const uint64_t w1_rem = dq2_1 ? rm1.w_rem : wb1_bf16.rem_bytes;
    const uint64_t q1_base = dq2_1 ? rm1.q_base : 0ULL;
    const uint64_t q1_rem = dq2_1 ? rm1.q_rem : 0ULL;

    const uint64_t w2_base = dq2_2 ? rm2.w_base : wb2_bf16.base_addr;
    const uint64_t w2_rem = dq2_2 ? rm2.w_rem : wb2_bf16.rem_bytes;
    const uint64_t q2_base = dq2_2 ? rm2.q_base : 0ULL;
    const uint64_t q2_rem = dq2_2 ? rm2.q_rem : 0ULL;

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.eps, 4);
    uint64_t pk = hash_mix(0xBA72003AULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(B) << 48) | (static_cast<uint64_t>(M_total) << 24) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(FFN) << 32) | eps_bits);
    pk = hash_mix(pk, (static_cast<uint64_t>(K0) << 16) | (has_w0 ? 1ULL : 0ULL) |
                          (w0_contig_in ? 2ULL : 0ULL) | (dq2_0 ? 4ULL : 0ULL) | (has_b0 ? 8ULL : 0ULL));
    pk = hash_mix(pk, (seg.adaln_rms ? 1ULL : 0ULL) | (has_nw ? 2ULL : 0ULL) | (has_nb ? 4ULL : 0ULL) |
                          (has_b1 ? 8ULL : 0ULL) | (has_b2 ? 16ULL : 0ULL) |
                          (dq2_1 ? 32ULL : 0ULL) | (dq2_2 ? 64ULL : 0ULL) |
                          (static_cast<uint64_t>(seg.glu_act) << 8) | (seg.glu_swapped ? 128ULL : 0ULL));
    if (has_w0) {
        pk = hash_mix(pk, (dq2_0 ? ((static_cast<uint64_t>(rm0.weight_bits) << 48) | (static_cast<uint64_t>(rm0.group_size) << 36) |
                                    (static_cast<uint64_t>(rm0.sym_zp_bf16) << 20)) : 0ULL) ^
                              (w0_rem | (q0_rem << 8)));
    }
    pk = hash_mix(pk, (dq2_1 ? ((static_cast<uint64_t>(rm1.weight_bits) << 48) | (static_cast<uint64_t>(rm1.group_size) << 36) |
                                (static_cast<uint64_t>(rm1.sym_zp_bf16) << 20)) : 0ULL) ^
                          (w1_rem | (q1_rem << 8)));
    pk = hash_mix(pk, (dq2_2 ? ((static_cast<uint64_t>(rm2.weight_bits) << 48) | (static_cast<uint64_t>(rm2.group_size) << 36) |
                                (static_cast<uint64_t>(rm2.sym_zp_bf16) << 20)) : 0ULL) ^
                          (w2_rem | (q2_rem << 8)));
    for (size_t b = 0; b < B; ++b) {
        const auto& it = seg.batch_items[b];
        pk = hash_mix(pk, (static_cast<uint64_t>(M_list[b]) << 32) | (in_offs[b] - in_min));
        pk = hash_mix(pk, (res_offs[b] - res_min) ^ ((g0_offs[b] - mod_min) << 1));
        pk = hash_mix(pk, (sc_offs[b] - mod_min) ^ ((g1_offs[b] - mod_min) << 1));
        const uint64_t bfl = (it.pre_gres_tanh ? 1ULL : 0ULL) | (it.post_gres_tanh ? 2ULL : 0ULL) |
                             (((it.pre_gres_gate_row_stride > 0u) || (ggml_nrows(it.pre_gres_gate) == M_list[b] && M_list[b] > 1u)) ? 4ULL : 0ULL) |
                             (((it.adaln_mod_row_stride > 0u) || (ggml_nrows(it.adaln_scale) == M_list[b] && M_list[b] > 1u)) ? 8ULL : 0ULL) |
                             (((it.post_gres_gate_row_stride > 0u) || (ggml_nrows(it.post_gres_gate) == M_list[b] && M_list[b] > 1u)) ? 16ULL : 0ULL) |
                             (it.adaln_shift ? 32ULL : 0ULL);
        pk = hash_mix(pk, bfl | (it.adaln_shift ? ((sh_offs[b] - mod_min) << 6) : 0ULL));
        if (it.pre_gres_gate_row_stride || it.adaln_mod_row_stride || it.post_gres_gate_row_stride) {
            pk = hash_mix(pk, (static_cast<uint64_t>(it.pre_gres_gate_row_stride) << 32) | it.adaln_mod_row_stride);
            pk = hash_mix(pk, it.post_gres_gate_row_stride);
        }
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x19;
        // 0. Optional batched W_out GEMM: in[0..M_total, K0] -> scratch[off_w0_out] (1x weight read!)
        if (has_w0) {
            if (!w0_contig_in) {
                for (size_t b = 0; b < B; ++b) {
                    Scale2dConfig cp;
                    cp.rows = M_list[b]; cp.cols = K0; cp.scale = 1.0f; cp.bias = 0.0f;
                    cp.tag_in = kTagSdIn; cp.offset_in = in_offs[b] - in_min;
                    cp.tag_out = kTagSdScratch; cp.offset_out = off_h + static_cast<uint64_t>(row_off[b]) * K0 * 2ULL;
                    cp.emit_end_barrier = (b + 1u == B);
                    cp.barrier_msg_id = msg;
                    emit_scale_4core(cmd, cp);
                }
                ++msg;
            }
            const uint8_t w0_in_tag = w0_contig_in ? kTagSdIn : kTagSdScratch;
            const uint64_t w0_in_off = w0_contig_in ? (in_offs[0] - in_min) : off_h;
            if (dq2_0) {
                Dq2MatMulConfig mm;
                mm.M = M_total; mm.K = K0; mm.N = H;
                mm.weight_bits = rm0.weight_bits; mm.group_size = rm0.group_size;
                mm.sym_zp_bf16 = rm0.sym_zp_bf16;
                mm.tag_input = w0_in_tag; mm.offset_input = w0_in_off;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_w0_out;
                mm.tag_weight = kTagSdWeight3; mm.offset_weight = w0_rem;
                mm.tag_scale_zp = kTagSdScale3; mm.offset_scale_zp = q0_rem;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(msg++);
                if (has_b0) {
                    BiasAddConfig ba;
                    ba.M = M_total; ba.N = H;
                    ba.tag_input = kTagSdScratch; ba.offset_input = off_w0_out;
                    ba.tag_bias = kTagSdAux; ba.offset_bias = b1_off;
                    ba.tag_output = kTagSdScratch; ba.offset_output = off_w0_out;
                    ba.bias_role = PatchRole::None;
                    ba.emit_end_barrier = true; ba.barrier_msg_id = msg++;
                    emit_bias_add_4core(cmd, ba);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = M_total; mm.K = K0; mm.N = H;
                mm.tag_input = w0_in_tag; mm.offset_input = w0_in_off;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_w0_out;
                mm.tag_weight = kTagSdWeight3; mm.offset_weight = w0_rem;
                mm.has_bias = has_b0;
                mm.tag_bias = kTagSdAux; mm.offset_bias = b1_off;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(msg++);
            }
        }

        // 1. Per-branch pre-GatedResidual: res_all[row_off[b]] = x_b + proj_b * gate0_b
        for (size_t b = 0; b < B; ++b) {
            const auto& it = seg.batch_items[b];
            GatedResidualConfig gr;
            gr.M = M_list[b]; gr.hidden = H;
            gr.apply_tanh = it.pre_gres_tanh;
            gr.per_token_gate = (it.pre_gres_gate_row_stride > 0u) || (ggml_nrows(it.pre_gres_gate) == M_list[b] && M_list[b] > 1u);
            gr.gate_is_fp32 = false;
            gr.gate_row_stride = it.pre_gres_gate_row_stride;
            gr.tag_residual = kTagSdIn2; gr.offset_residual = res_offs[b] - res_min;
            gr.tag_x = has_w0 ? kTagSdScratch : kTagSdIn;
            gr.offset_x = has_w0 ? (off_w0_out + static_cast<uint64_t>(row_off[b]) * H * 2ULL)
                                 : (in_offs[b] - in_min);
            gr.tag_gate = kTagSdIn3; gr.offset_gate = g0_offs[b] - mod_min;
            gr.tag_output = kTagSdScratch; gr.offset_output = off_res + static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            gr.emit_end_barrier = (b + 1u == B);
            gr.barrier_msg_id = msg;
            emit_gated_residual_4core(cmd, gr);
        }
        ++msg;

        // 2. Per-branch AdaLNZero: h_all[row_off[b]] = adaln(res_all[row_off[b]], mod1_b)
        for (size_t b = 0; b < B; ++b) {
            const auto& it = seg.batch_items[b];
            AdaLnZeroConfig acfg;
            acfg.M = M_list[b]; acfg.hidden = H; acfg.eps = it.adaln_eps;
            acfg.norm_kind = it.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
            acfg.has_weight = has_nw; acfg.has_bias = has_nb;
            acfg.has_scale = true; acfg.has_shift = (it.adaln_shift != nullptr);
            acfg.per_token_mod = (it.adaln_mod_row_stride > 0u) || (ggml_nrows(it.adaln_scale) == M_list[b] && M_list[b] > 1u);
            acfg.mod_is_fp32 = false;
            acfg.mod_row_stride = it.adaln_mod_row_stride;
            acfg.tag_input = kTagSdScratch; acfg.offset_input = off_res + static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            acfg.tag_output = kTagSdScratch; acfg.offset_output = off_h + static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            acfg.tag_weight = kTagSdAux; acfg.offset_weight = nw_off;
            acfg.tag_bias = kTagSdAux; acfg.offset_bias = b1_off;
            acfg.tag_mod = kTagSdIn3; acfg.offset_scale = sc_offs[b] - mod_min;
            acfg.tag_shift = 0u; acfg.offset_shift = acfg.has_shift ? (sh_offs[b] - mod_min) : 0ULL;
            acfg.weight_role = PatchRole::None; acfg.bias_role = PatchRole::None;
            acfg.emit_end_barrier = (b + 1u == B);
            acfg.barrier_msg_id = msg;
            emit_adaln_zero_4core(cmd, acfg);
        }
        ++msg;

        // 3. Single Batched W_fc1 GEMM (1x weight read across all modalities!)
        if (dq2_1) {
            Dq2MatMulConfig mm;
            mm.M = M_total; mm.K = H; mm.N = N_fc1;
            mm.weight_bits = rm1.weight_bits; mm.group_size = rm1.group_size;
            mm.sym_zp_bf16 = rm1.sym_zp_bf16;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_h;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_fc1;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w1_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q1_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
            if (has_b1) {
                BiasAddConfig ba;
                ba.M = M_total; ba.N = N_fc1;
                ba.tag_input = kTagSdScratch; ba.offset_input = off_fc1;
                ba.tag_bias = kTagSdAux; ba.offset_bias = b1_off;
                ba.tag_output = kTagSdScratch; ba.offset_output = off_fc1;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = msg++;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M_total; mm.K = H; mm.N = N_fc1;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_h;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_fc1;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w1_rem;
            mm.has_bias = has_b1;
            mm.tag_bias = kTagSdAux; mm.offset_bias = b1_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
        }

        // 4. Single Batched Split-GLU: fc1_all -> mid_all (reuses off_h!)
        SplitGluConfig sg;
        sg.M = M_total; sg.ffn_size = FFN; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
        sg.tag_input = kTagSdScratch; sg.offset_input = off_fc1;
        sg.tag_output = kTagSdScratch; sg.offset_output = off_mid;
        sg.emit_end_barrier = true; sg.barrier_msg_id = msg++;
        emit_split_glu_4core(cmd, sg);

        // 5. Single Batched W_fc2 GEMM (1x weight read across all modalities!, reuses off_fc1!)
        if (dq2_2) {
            Dq2MatMulConfig mm;
            mm.M = M_total; mm.K = FFN; mm.N = H;
            mm.weight_bits = rm2.weight_bits; mm.group_size = rm2.group_size;
            mm.sym_zp_bf16 = rm2.sym_zp_bf16;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_mid;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_mlp;
            mm.tag_weight = kTagSdWeight2; mm.offset_weight = w2_rem;
            mm.tag_scale_zp = kTagSdScale2; mm.offset_scale_zp = q2_rem;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
            if (has_b2) {
                BiasAddConfig ba;
                ba.M = M_total; ba.N = H;
                ba.tag_input = kTagSdScratch; ba.offset_input = off_mlp;
                ba.tag_bias = kTagSdAux; ba.offset_bias = b2_off;
                ba.tag_output = kTagSdScratch; ba.offset_output = off_mlp;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true; ba.barrier_msg_id = msg++;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = M_total; mm.K = FFN; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_mid;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_mlp;
            mm.tag_weight = kTagSdWeight2; mm.offset_weight = w2_rem;
            mm.has_bias = has_b2;
            mm.tag_bias = kTagSdAux; mm.offset_bias = b2_off;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(msg++);
        }

        // 6. Per-branch post-GatedResidual: out[row_off[b]] = res_all[row_off[b]] + mlp_all[row_off[b]] * gate1_b
        for (size_t b = 0; b < B; ++b) {
            const auto& it = seg.batch_items[b];
            GatedResidualConfig gr;
            gr.M = M_list[b]; gr.hidden = H;
            gr.apply_tanh = it.post_gres_tanh;
            gr.per_token_gate = (it.post_gres_gate_row_stride > 0u) || (ggml_nrows(it.post_gres_gate) == M_list[b] && M_list[b] > 1u);
            gr.gate_is_fp32 = false;
            gr.gate_row_stride = it.post_gres_gate_row_stride;
            gr.tag_residual = kTagSdScratch; gr.offset_residual = off_res + static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            gr.tag_x = kTagSdScratch; gr.offset_x = off_mlp + static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            gr.tag_gate = kTagSdIn3; gr.offset_gate = g1_offs[b] - mod_min;
            gr.tag_output = kTagSdOut; gr.offset_output = static_cast<uint64_t>(row_off[b]) * H * 2ULL;
            gr.emit_end_barrier = (b + 1u == B);
            gr.barrier_msg_id = msg;
            emit_gated_residual_4core(cmd, gr);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_min, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + res_min, make_tagged_addr(kTagSdIn2, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + mod_min, make_tagged_addr(kTagSdIn3, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w1_base, make_tagged_addr(kTagSdWeight, 0), 0});
    if (dq2_1) req.inputs.push_back({q1_base, make_tagged_addr(kTagSdScale, 0), 0});
    req.inputs.push_back({w2_base, make_tagged_addr(kTagSdWeight2, 0), 0});
    if (dq2_2) req.inputs.push_back({q2_base, make_tagged_addr(kTagSdScale2, 0), 0});
    if (has_w0) {
        req.inputs.push_back({w0_base, make_tagged_addr(kTagSdWeight3, 0), 0});
        if (dq2_0) req.inputs.push_back({q0_base, make_tagged_addr(kTagSdScale3, 0), 0});
    }
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_vit_block() {
    if (!seg.input || !seg.output || !seg.weight || !seg.weight0 || !seg.weight2 || !seg.vit_fc2_w) return false;
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t N_qkv = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t D = seg.attn_head_dim;
    const uint32_t H_q = seg.attn_n_heads;
    const uint32_t H_kv = seg.attn_n_kv_heads;
    const uint32_t N_fc1 = static_cast<uint32_t>(seg.weight2->ne[1]);
    const bool use_glu = seg.has_glu;
    const uint32_t FFN = use_glu ? (N_fc1 / 2u) : N_fc1;
    if (M == 0 || H == 0 || (H % 16u) != 0 || N_qkv == 0 || (N_qkv % 16u) != 0 ||
        D == 0 || (D % 8u) != 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0 ||
        (use_glu ? ((N_fc1 % 2u) != 0 || (FFN % 64u) != 0) : ((FFN % 16u) != 0))) {
        return false;
    }

    auto wb_qkv = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_qkv, H, mmap);
    auto wb_out = st.bind_or_pack_linear_bf16(*rt, seg.weight0, H, H_q * D, mmap);
    auto wb_fc1 = st.bind_or_pack_linear_bf16(*rt, seg.weight2, N_fc1, H, mmap);
    auto wb_fc2 = st.bind_or_pack_linear_bf16(*rt, seg.vit_fc2_w, H, FFN, mmap);
    if (!wb_qkv.valid() || wb_qkv.n_pad != N_qkv || wb_qkv.k_pad != H ||
        !wb_out.valid() || wb_out.n_pad != H || wb_out.k_pad != H_q * D ||
        !wb_fc1.valid() || wb_fc1.n_pad != N_fc1 || wb_fc1.k_pad != H ||
        !wb_fc2.valid() || wb_fc2.n_pad != H || wb_fc2.k_pad != FFN) {
        return false;
    }

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    // Stage optional PE RoPE cos/sin BEFORE alloc_output_bf16 (ggml_gallocr alias safety)
    const uint32_t R = (seg.attn_rot_dim > 0u) ? seg.attn_rot_dim : D;
    const uint32_t half_R = R / 2u;
    uint64_t pe_cos_dev_addr = 0;
    if (seg.attn_apply_rope) {
        if (!pool.get_or_stage_pe_cos_sin(seg.attn_pe, seg.attn_pe_tok_offset, M, half_R, pe_cos_dev_addr)) {
            return false;
        }
    }
    const uint64_t cs_stride_bytes = align_up_sz(static_cast<size_t>(M) * half_R * sizeof(float), 256u);

    // Scratch layout (100% disjoint across every sequential stage):
    //   off_a = 0                               : norm1_out [M,H] -> attn_out [M,Hq*D] -> x_mid [M,H] (live to Res2)
    //   off_b = off_a + max(h, att)             : qkv [M,N_qkv] -> proj_out [M,H] -> norm2_out [M,H] -> mid_ffn [M,FFN]
    //   off_k_scratch = off_b + qkv_bytes       : JointAttention K/V scratch (only live during Attn)
    //   off_c = off_b + max(h, ffn)             : fc1_out [M,N_fc1] -> mlp_out [M,H]
    const auto sp_attn = plan_joint_attention_scratch(M, M, H_kv, D, false);
    const size_t h_bytes = align_up_sz(static_cast<size_t>(M) * H * 2u, 256u);
    const size_t att_bytes = align_up_sz(static_cast<size_t>(M) * H_q * D * 2u, 256u);
    const size_t qkv_bytes = align_up_sz(static_cast<size_t>(M) * N_qkv * 2u, 256u);
    const size_t ffn_bytes = align_up_sz(static_cast<size_t>(M) * FFN * 2u, 256u);
    const size_t fc1_bytes = align_up_sz(static_cast<size_t>(M) * N_fc1 * 2u, 256u);

    const uint64_t off_a = 0ULL;
    const uint64_t off_b = off_a + std::max(h_bytes, att_bytes);
    const uint64_t off_k_scratch = off_b + qkv_bytes;
    const uint64_t off_v_scratch = off_k_scratch + sp_attn.k_scratch_bytes;
    const uint64_t off_c = off_b + std::max(h_bytes, ffn_bytes);
    const size_t total_scratch = static_cast<size_t>(
        std::max<uint64_t>(off_v_scratch + sp_attn.v_scratch_bytes, off_c + std::max(fc1_bytes, h_bytes)));
    auto& scratch = pool.scratch_ion(std::max<size_t>(total_scratch, 4096u));

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    // Pack ALL static F32 vectors for the ViT block into ONE persistent static_f32_ion slab on kTagSdAux!
    const bool has_n1_w = (seg.norm_w != nullptr);
    const bool has_n1_b = (!seg.norm_rms && seg.norm_b != nullptr);
    const bool has_qkv_b = (seg.bias != nullptr);
    const bool qk_norm_w = seg.attn_has_qk_norm && seg.attn_has_qk_norm_weight &&
                           seg.attn_q_norm_w != nullptr && seg.attn_k_norm_w != nullptr;
    const bool has_out_b = (seg.bias0 != nullptr);
    const bool has_g1 = (seg.vit_gate1 != nullptr);
    const bool has_n2_w = (seg.vit_norm2_w != nullptr);
    const bool has_n2_b = (!seg.vit_norm2_rms && seg.vit_norm2_b != nullptr);
    const bool has_fc1_b = (seg.bias2 != nullptr);
    const bool has_fc2_b = (seg.vit_fc2_b != nullptr);
    const bool has_g2 = (seg.vit_gate2 != nullptr);

    uint64_t slab_cursor = 0;
    auto alloc_slot = [&](bool present, size_t elems) -> uint64_t {
        if (!present) return 0ULL;
        const uint64_t off = slab_cursor;
        slab_cursor += align_up_sz(elems * sizeof(float), 256u);
        return off;
    };
    const uint64_t off_n1_w = alloc_slot(has_n1_w, H);
    const uint64_t off_n1_b = alloc_slot(has_n1_b, H);
    const uint64_t off_qkv_b = alloc_slot(has_qkv_b, N_qkv);
    const uint64_t off_qnw = alloc_slot(qk_norm_w, D);
    const uint64_t off_knw = alloc_slot(qk_norm_w, D);
    const uint64_t off_tmask = alloc_slot(true, sp_attn.b_kv);
    const uint64_t off_out_b = alloc_slot(has_out_b, H);
    const uint64_t off_g1 = alloc_slot(has_g1, H);
    const uint64_t off_n2_w = alloc_slot(has_n2_w, H);
    const uint64_t off_n2_b = alloc_slot(has_n2_b, H);
    const uint64_t off_fc1_b = alloc_slot(has_fc1_b, N_fc1);
    const uint64_t off_fc2_b = alloc_slot(has_fc2_b, H);
    const uint64_t off_g2 = alloc_slot(has_g2, H);

    const uint32_t tail_valid = ((M % sp_attn.b_kv) == 0u) ? sp_attn.b_kv : (M % sp_attn.b_kv);
    auto build_aux_slab = [&]() -> std::vector<float> {
        std::vector<float> slab(static_cast<size_t>(slab_cursor / sizeof(float)), 0.0f);
        auto put = [&](bool present, uint64_t byte_off, const ggml_tensor* t, size_t n) {
            if (!present || !t) return;
            auto v = fetch_tensor_as_f32_flat(t);
            const size_t cp = std::min(v.size(), n);
            std::memcpy(slab.data() + (byte_off / sizeof(float)), v.data(), cp * sizeof(float));
        };
        put(has_n1_w, off_n1_w, seg.norm_w, H);
        put(has_n1_b, off_n1_b, seg.norm_b, H);
        put(has_qkv_b, off_qkv_b, seg.bias, N_qkv);
        put(qk_norm_w, off_qnw, seg.attn_q_norm_w, D);
        put(qk_norm_w, off_knw, seg.attn_k_norm_w, D);
        float* tm = slab.data() + (off_tmask / sizeof(float));
        for (uint32_t c = tail_valid; c < sp_attn.b_kv; ++c) tm[c] = -1e9f;
        put(has_out_b, off_out_b, seg.bias0, H);
        put(has_g1, off_g1, seg.vit_gate1, H);
        put(has_n2_w, off_n2_w, seg.vit_norm2_w, H);
        put(has_n2_b, off_n2_b, seg.vit_norm2_b, H);
        put(has_fc1_b, off_fc1_b, seg.bias2, N_fc1);
        put(has_fc2_b, off_fc2_b, seg.vit_fc2_b, H);
        put(has_g2, off_g2, seg.vit_gate2, H);
        return slab;
    };

    const ggml_tensor* static_ts[] = {
        has_n1_w ? seg.norm_w : nullptr,
        has_n1_b ? seg.norm_b : nullptr,
        has_qkv_b ? seg.bias : nullptr,
        qk_norm_w ? seg.attn_q_norm_w : nullptr,
        qk_norm_w ? seg.attn_k_norm_w : nullptr,
        has_out_b ? seg.bias0 : nullptr,
        has_g1 ? seg.vit_gate1 : nullptr,
        has_n2_w ? seg.vit_norm2_w : nullptr,
        has_n2_b ? seg.vit_norm2_b : nullptr,
        has_fc1_b ? seg.bias2 : nullptr,
        has_fc2_b ? seg.vit_fc2_b : nullptr,
        has_g2 ? seg.vit_gate2 : nullptr,
    };
    bool all_static_weights = is_static_weight_tensor(seg.weight);
    ggml_backend_buffer_t owner_buf = all_static_weights ? seg.weight->buffer : nullptr;
    uint64_t aux_key = hash_mix(0xF17B0041ULL, (static_cast<uint64_t>(M) << 32) | H);
    aux_key = hash_mix(aux_key, (static_cast<uint64_t>(sp_attn.b_kv) << 16) | tail_valid);
    for (const ggml_tensor* t : static_ts) {
        if (!t) {
            aux_key = hash_mix(aux_key, 0ULL);
            continue;
        }
        if (!is_static_weight_tensor(t)) all_static_weights = false;
        const ggml_tensor* base = t;
        while (base->view_src) base = base->view_src;
        if (all_static_weights && owner_buf && base->buffer != owner_buf) all_static_weights = false;
        aux_key = hash_mix(aux_key, reinterpret_cast<uintptr_t>(t->data) ^
                                        (reinterpret_cast<uintptr_t>(base->buffer) * 0x9e3779b97f4a7c15ULL));
    }

    uint64_t aux_dev_addr = 0;
    if (!all_static_weights ||
        !st.get_or_stage_static_f32_vec(*rt, aux_key, owner_buf, build_aux_slab, mmap, aux_dev_addr)) {
        auto slab = build_aux_slab();
        const uint64_t ab = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), ab, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + ab;
    }

    const uint32_t q_h_stride = seg.attn_q_head_stride ? seg.attn_q_head_stride : D;
    const uint32_t k_h_stride = seg.attn_k_head_stride ? seg.attn_k_head_stride : D;
    const uint32_t v_h_stride = seg.attn_v_head_stride ? seg.attn_v_head_stride : D;
    const uint32_t q_stride = seg.attn_q_row_stride ? seg.attn_q_row_stride : (H_q * q_h_stride);
    const uint32_t k_stride = seg.attn_k_row_stride ? seg.attn_k_row_stride : (H_kv * k_h_stride);
    const uint32_t v_stride = seg.attn_v_row_stride ? seg.attn_v_row_stride : (H_kv * v_h_stride);
    const uint64_t q_col_b = static_cast<uint64_t>(seg.attn_q_col_offset) * 2ULL;
    const uint64_t k_col_b = static_cast<uint64_t>(seg.attn_k_col_offset) * 2ULL;
    const uint64_t v_col_b = static_cast<uint64_t>(seg.attn_v_col_offset) * 2ULL;

    uint32_t eps1_b = 0, eps2_b = 0, qkeps_b = 0, sc_b = 0;
    std::memcpy(&eps1_b, &seg.eps, 4);
    std::memcpy(&eps2_b, &seg.vit_norm2_eps, 4);
    std::memcpy(&qkeps_b, &seg.attn_qk_norm_eps, 4);
    std::memcpy(&sc_b, &seg.attn_scale, 4);

    const uint64_t flags = (seg.norm_rms ? 1ULL : 0ULL) | (has_n1_w ? 2ULL : 0ULL) | (has_n1_b ? 4ULL : 0ULL) |
                           (has_qkv_b ? 8ULL : 0ULL) | (seg.attn_has_qk_norm ? 16ULL : 0ULL) |
                           (qk_norm_w ? 32ULL : 0ULL) | (seg.attn_apply_rope ? 64ULL : 0ULL) |
                           (seg.attn_rope_interleaved ? 128ULL : 0ULL) | (has_out_b ? 256ULL : 0ULL) |
                           (has_g1 ? 512ULL : 0ULL) | (seg.vit_gate1_tanh ? 1024ULL : 0ULL) |
                           (seg.vit_norm2_rms ? 2048ULL : 0ULL) | (has_n2_w ? 4096ULL : 0ULL) |
                           (has_n2_b ? 8192ULL : 0ULL) | (has_fc1_b ? 16384ULL : 0ULL) |
                           (has_fc2_b ? 32768ULL : 0ULL) | (has_g2 ? 65536ULL : 0ULL) |
                           (seg.vit_gate2_tanh ? 131072ULL : 0ULL) | (seg.glu_swapped ? 262144ULL : 0ULL) |
                           (use_glu ? (1ULL << 19) : 0ULL) | (static_cast<uint64_t>(seg.glu_act) << 20) |
                           (static_cast<uint64_t>(seg.elem_unary) << 24);

    uint64_t pk = hash_mix(0xF17B0042ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(N_qkv) << 32) | N_fc1);
    pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | (static_cast<uint64_t>(H_kv) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(R) << 40) | (static_cast<uint64_t>(q_stride) << 20) | k_stride);
    pk = hash_mix(pk, (static_cast<uint64_t>(v_stride) << 40) | (static_cast<uint64_t>(q_h_stride) << 24) |
                          (static_cast<uint64_t>(k_h_stride) << 12) | v_h_stride);
    pk = hash_mix(pk, (q_col_b << 32) ^ (k_col_b << 16) ^ v_col_b);
    pk = hash_mix(pk, (static_cast<uint64_t>(eps1_b) << 32) | eps2_b);
    pk = hash_mix(pk, (static_cast<uint64_t>(qkeps_b) << 32) | sc_b);
    pk = hash_mix(pk, flags);
    pk = hash_mix(pk, in_rem | (wb_qkv.rem_bytes << 8) | (wb_out.rem_bytes << 16) |
                          (wb_fc1.rem_bytes << 24) | (wb_fc2.rem_bytes << 32));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        auto emit_norm = [&](bool is_rms, float eps, bool hw, bool hb, uint64_t w_off, uint64_t b_off,
                             uint8_t in_tag, uint64_t in_o, uint8_t out_tag, uint64_t out_o, uint16_t msg_id) {
            if (is_rms) {
                RmsNormConfig rn;
                rn.M = M; rn.hidden = H; rn.eps = eps;
                rn.has_weight = hw;
                rn.tag_input = in_tag; rn.offset_input = in_o;
                rn.tag_weight = kTagSdAux; rn.offset_weight = w_off;
                rn.tag_output = out_tag; rn.offset_output = out_o;
                rn.weight_role = PatchRole::None;
                rn.emit_end_barrier = true; rn.barrier_msg_id = msg_id;
                emit_rmsnorm_4core(cmd, rn);
            } else if (hw) {
                LayerNormConfig ln;
                ln.M = M; ln.hidden = H; ln.eps = eps;
                ln.has_bias = hb;
                ln.tag_input = in_tag; ln.offset_input = in_o;
                ln.tag_weight = kTagSdAux; ln.offset_weight = w_off;
                ln.tag_bias = kTagSdAux; ln.offset_bias = b_off;
                ln.tag_output = out_tag; ln.offset_output = out_o;
                ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true; ln.barrier_msg_id = msg_id;
                emit_layernorm_4core(cmd, ln);
            } else {
                AdaLnZeroConfig ln;
                ln.M = M; ln.hidden = H; ln.eps = eps;
                ln.norm_kind = DiffusionNormKind::LayerNorm;
                ln.has_weight = false; ln.has_bias = hb;
                ln.has_scale = false; ln.has_shift = false;
                ln.tag_input = in_tag; ln.offset_input = in_o;
                ln.tag_bias = kTagSdAux; ln.offset_bias = b_off;
                ln.tag_output = out_tag; ln.offset_output = out_o;
                ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true; ln.barrier_msg_id = msg_id;
                emit_adaln_zero_4core(cmd, ln);
            }
        };

        // 1. Norm1: x_in -> Scratch[off_a]
        emit_norm(seg.norm_rms, seg.eps, has_n1_w, has_n1_b, off_n1_w, off_n1_b,
                  kTagSdIn, in_rem, kTagSdScratch, off_a, 0x19);

        // 2. QKV: Scratch[off_a] -> Scratch[off_b]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = N_qkv;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = wb_qkv.rem_bytes;
            mm.has_bias = has_qkv_b;
            mm.tag_bias = kTagSdAux; mm.offset_bias = off_qkv_b;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }

        // 3. JointAttention: Scratch[off_b + col] -> Scratch[off_a] (uses 0x1B + internal mid 0x1C!)
        {
            JointAttentionConfig ac;
            ac.S_q = M; ac.S_kv = M;
            ac.n_heads = H_q; ac.n_kv_heads = H_kv;
            ac.head_dim = D; ac.rot_dim = R;
            ac.attn_scale = seg.attn_scale;
            ac.has_qk_norm = seg.attn_has_qk_norm;
            ac.has_qk_norm_weight = qk_norm_w;
            ac.qk_norm_eps = seg.attn_qk_norm_eps;
            ac.apply_rope = seg.attn_apply_rope;
            ac.rope_interleaved = seg.attn_rope_interleaved;
            ac.has_attn_mask = false;
            ac.q_row_stride = q_stride; ac.k_row_stride = k_stride; ac.v_row_stride = v_stride;
            ac.q_head_stride = q_h_stride; ac.k_head_stride = k_h_stride; ac.v_head_stride = v_h_stride;
            ac.out_row_stride = H_q * D;
            ac.tag_act = kTagSdScratch;
            ac.tag_q = kTagSdScratch; ac.offset_q = off_b + q_col_b;
            ac.tag_k = kTagSdScratch; ac.offset_k = off_b + k_col_b;
            ac.tag_v = kTagSdScratch; ac.offset_v = off_b + v_col_b;
            ac.tag_out = kTagSdScratch; ac.offset_out = off_a;
            ac.offset_k_scratch = off_k_scratch;
            ac.offset_v_scratch = off_v_scratch;
            ac.tag_weights = kTagSdAux;
            ac.offset_q_norm_w = off_qnw;
            ac.offset_k_norm_w = off_knw;
            ac.tag_dynamic = kTagSdAux;
            ac.offset_tail_mask = off_tmask;
            ac.tag_rope = kTagSdIn4;
            ac.offset_q_cos = 0; ac.offset_q_sin = cs_stride_bytes;
            ac.offset_k_cos = 0; ac.offset_k_sin = cs_stride_bytes;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = 0x1B;
            emit_joint_attention_4core(cmd, ac);
        }

        // 4. OutProj: Scratch[off_a] -> Scratch[off_b]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H_q * D; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdScale; mm.offset_weight = wb_out.rem_bytes;
            mm.has_bias = has_out_b;
            mm.tag_bias = kTagSdAux; mm.offset_bias = off_out_b;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1D);
        }

        // 5. Res1 / Gres1: x_in + proj_out [* gate1] -> Scratch[off_a] (x_mid)
        if (has_g1) {
            GatedResidualConfig gr;
            gr.M = M; gr.hidden = H;
            gr.per_token_gate = false; gr.gate_is_fp32 = true;
            gr.apply_tanh = seg.vit_gate1_tanh;
            gr.tag_residual = kTagSdIn; gr.offset_residual = in_rem;
            gr.tag_x = kTagSdScratch; gr.offset_x = off_b;
            gr.tag_gate = kTagSdAux; gr.offset_gate = off_g1;
            gr.tag_output = kTagSdScratch; gr.offset_output = off_a;
            gr.emit_end_barrier = true; gr.barrier_msg_id = 0x1E;
            emit_gated_residual_4core(cmd, gr);
        } else {
            ElemwiseBin2dConfig eb;
            eb.M = M; eb.N = H; eb.op = DiffusionBinOp::Add;
            eb.b_broadcast_row = false; eb.b_is_fp32 = false;
            eb.tag_a = kTagSdIn; eb.offset_a = in_rem;
            eb.tag_b = kTagSdScratch; eb.offset_b = off_b;
            eb.tag_out = kTagSdScratch; eb.offset_out = off_a;
            eb.emit_end_barrier = true; eb.barrier_msg_id = 0x1E;
            emit_elemwise_bin_4core(cmd, eb);
        }

        // 6. Norm2: Scratch[off_a] (x_mid) -> Scratch[off_b]
        emit_norm(seg.vit_norm2_rms, seg.vit_norm2_eps, has_n2_w, has_n2_b, off_n2_w, off_n2_b,
                  kTagSdScratch, off_a, kTagSdScratch, off_b, 0x1F);

        // 7-9. FFN: either FC1 -> SplitGlu -> FC2 (when use_glu) or FC1(+post_act) -> FC2 (non-GLU MLP)
        const uint64_t mlp_out_off = use_glu ? off_c : off_b;
        if (use_glu) {
            // 7. FC1: Scratch[off_b] -> Scratch[off_c]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = H; mm.N = N_fc1;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_b;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_c;
                mm.tag_weight = kTagSdWeight2; mm.offset_weight = wb_fc1.rem_bytes;
                mm.has_bias = has_fc1_b;
                mm.tag_bias = kTagSdAux; mm.offset_bias = off_fc1_b;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(0x20);
            }

            // 8. SplitGlu: Scratch[off_c] -> Scratch[off_b]
            {
                SplitGluConfig sg;
                sg.M = M; sg.ffn_size = FFN; sg.act = seg.glu_act; sg.swapped = seg.glu_swapped;
                sg.tag_input = kTagSdScratch; sg.offset_input = off_c;
                sg.tag_output = kTagSdScratch; sg.offset_output = off_b;
                sg.emit_end_barrier = true; sg.barrier_msg_id = 0x21;
                emit_split_glu_4core(cmd, sg);
            }

            // 9. FC2: Scratch[off_b] -> Scratch[off_c]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = FFN; mm.N = H;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_b;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_c;
                mm.tag_weight = kTagSdScale2; mm.offset_weight = wb_fc2.rem_bytes;
                mm.has_bias = has_fc2_b;
                mm.tag_bias = kTagSdAux; mm.offset_bias = off_fc2_b;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(0x22);
            }
        } else {
            // 7. FC1 (+ fused in-LMEM post_act): Scratch[off_b] -> Scratch[off_c]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = H; mm.N = FFN;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_b;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_c;
                mm.tag_weight = kTagSdWeight2; mm.offset_weight = wb_fc1.rem_bytes;
                mm.has_bias = has_fc1_b;
                mm.tag_bias = kTagSdAux; mm.offset_bias = off_fc1_b;
                if (seg.elem_unary == UnaryActKind::GeluTanh) mm.post_act = MatMulPostAct::GeluTanh;
                else if (seg.elem_unary == UnaryActKind::GeluErf) mm.post_act = MatMulPostAct::GeluErf;
                else if (seg.elem_unary == UnaryActKind::Relu) mm.post_act = MatMulPostAct::Relu;
                else if (seg.elem_unary == UnaryActKind::Silu) mm.post_act = MatMulPostAct::Silu;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(0x20);
            }
            // 9. FC2: Scratch[off_c] -> Scratch[off_b] (off_a holds x_mid, off_b is free and >= h_bytes)
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = FFN; mm.N = H;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_c;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
                mm.tag_weight = kTagSdScale2; mm.offset_weight = wb_fc2.rem_bytes;
                mm.has_bias = has_fc2_b;
                mm.tag_bias = kTagSdAux; mm.offset_bias = off_fc2_b;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(0x22);
            }
        }

        // 10. Res2 / Gres2: Scratch[off_a] (x_mid) + Scratch[mlp_out_off] [* gate2] -> kTagSdOut
        if (has_g2) {
            GatedResidualConfig gr;
            gr.M = M; gr.hidden = H;
            gr.per_token_gate = false; gr.gate_is_fp32 = true;
            gr.apply_tanh = seg.vit_gate2_tanh;
            gr.tag_residual = kTagSdScratch; gr.offset_residual = off_a;
            gr.tag_x = kTagSdScratch; gr.offset_x = mlp_out_off;
            gr.tag_gate = kTagSdAux; gr.offset_gate = off_g2;
            gr.tag_output = kTagSdOut; gr.offset_output = 0;
            gr.emit_end_barrier = true; gr.barrier_msg_id = 0x23;
            emit_gated_residual_4core(cmd, gr);
        } else {
            ElemwiseBin2dConfig eb;
            eb.M = M; eb.N = H; eb.op = DiffusionBinOp::Add;
            eb.b_broadcast_row = false; eb.b_is_fp32 = false;
            eb.tag_a = kTagSdScratch; eb.offset_a = off_a;
            eb.tag_b = kTagSdScratch; eb.offset_b = mlp_out_off;
            eb.tag_out = kTagSdOut; eb.offset_out = 0;
            eb.emit_end_barrier = true; eb.barrier_msg_id = 0x23;
            emit_elemwise_bin_4core(cmd, eb);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    if (seg.attn_apply_rope) {
        req.inputs.push_back({pe_cos_dev_addr, make_tagged_addr(kTagSdIn4, 0), 0});
    }
    req.inputs.push_back({wb_qkv.base_addr, make_tagged_addr(kTagSdWeight, 0), 0});
    req.inputs.push_back({wb_out.base_addr, make_tagged_addr(kTagSdScale, 0), 0});
    req.inputs.push_back({wb_fc1.base_addr, make_tagged_addr(kTagSdWeight2, 0), 0});
    req.inputs.push_back({wb_fc2.base_addr, make_tagged_addr(kTagSdScale2, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_cfg_dit_block() {
    if (!seg.cfg_dit || !seg.input || !seg.output) return false;
    const auto& sp = *seg.cfg_dit;
    const uint32_t B = seg.attn_batch;
    const uint32_t T = seg.attn_s_q;
    const uint32_t M = B * T;
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t H_q = seg.attn_n_heads;
    const uint32_t H_kv = seg.attn_n_kv_heads;
    const uint32_t D = seg.attn_head_dim;
    const uint32_t FFN = static_cast<uint32_t>(sp.fc1_w->ne[1]);
    const uint32_t ada_chunks = sp.has_conv ? 9u : 6u;
    const uint32_t N_ada = ada_chunks * H;
    const bool has_precomp_ada = (sp.ada_precomputed != nullptr);
    const bool has_fused_qkv = (sp.w_qkv != nullptr);
    const uint32_t S_kv = sp.has_att_cache ? (T + sp.att_t_cache) : T;
    if (B == 0 || B > 4u || T == 0 || H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0 ||
        H_q == 0 || H_kv != H_q || D == 0 || (D % 8u) != 0 || H_q * D != H || S_kv < T) {
        return false;
    }
    if (!has_precomp_ada && (!sp.cond_in || !sp.ada_w)) return false;
    if (!has_fused_qkv && (!sp.w_q || !sp.w_k || !sp.w_v)) return false;

    // 0. Resolve optional external ION F32 buffers (streaming att_cache / cnn_cache / precomputed ada)
    auto resolve_view_dev = [&](const SdGraphSegment::Strided4dViewSpec& vs, uint64_t& out_dev) -> bool {
        if (!vs.valid || !vs.base || vs.base->type != GGML_TYPE_F32) return false;
        auto* bc = find_buffer(vs.base->buffer);
        if (!bc || !bc->ion.valid()) return false;
        out_dev = bc->ion.device_addr() + bc->offset_of(vs.base) + vs.elem_off * sizeof(float);
        return true;
    };
    uint64_t att_k_in_dev = 0, att_v_in_dev = 0, att_dst_base = 0;
    std::vector<uint64_t> att_write_rel_offs;
    if (sp.has_att_cache) {
        if (sp.att_t_cache == 0 || !resolve_view_dev(sp.att_k_in, att_k_in_dev) ||
            !resolve_view_dev(sp.att_v_in, att_v_in_dev)) {
            return false;
        }
        if (!sp.att_writes.empty()) {
            std::vector<uint64_t> devs(sp.att_writes.size(), 0ULL);
            uint64_t min_dev = ~0ULL;
            for (size_t i = 0; i < sp.att_writes.size(); ++i) {
                const auto& aw = sp.att_writes[i];
                if (aw.frames == 0 || aw.src_t_off + aw.frames > S_kv ||
                    !resolve_view_dev(aw.dst, devs[i])) {
                    return false;
                }
                if (devs[i] < min_dev) min_dev = devs[i];
            }
            att_dst_base = min_dev & ~255ULL;
            att_write_rel_offs.resize(sp.att_writes.size());
            for (size_t i = 0; i < sp.att_writes.size(); ++i) {
                att_write_rel_offs[i] = devs[i] - att_dst_base;
            }
        }
    }
    uint64_t cnn_c1_in_dev = 0, cnn_c2_in_dev = 0, cnn_dst_dev = 0;
    if (sp.has_cnn_cache) {
        if (!sp.has_conv || sp.cnn_pad == 0 ||
            !resolve_view_dev(sp.cnn_c1_in, cnn_c1_in_dev) ||
            !resolve_view_dev(sp.cnn_c2_in, cnn_c2_in_dev)) {
            return false;
        }
        if (sp.has_cnn_write && !resolve_view_dev(sp.cnn_dst, cnn_dst_dev)) {
            return false;
        }
    }

    // 1. Pack ALL BF16 block weights into ONE persistent cached slab on kTagSdWeight!
    uint64_t w_cursor = 0;
    auto alloc_w = [&](size_t elems) -> uint64_t {
        const uint64_t off = w_cursor;
        w_cursor += align_up_sz(elems * sizeof(uint16_t), 256u);
        return off;
    };
    const uint64_t woff_ada  = has_precomp_ada ? 0ULL : alloc_w(static_cast<size_t>(N_ada) * H);
    uint64_t woff_q = 0, woff_k = 0, woff_v = 0;
    if (has_fused_qkv) {
        woff_q = alloc_w(static_cast<size_t>(3u * H) * H);
        woff_k = woff_q + static_cast<uint64_t>(H) * H * sizeof(uint16_t);
        woff_v = woff_k + static_cast<uint64_t>(H) * H * sizeof(uint16_t);
    } else {
        woff_q = alloc_w(static_cast<size_t>(H) * H);
        woff_k = alloc_w(static_cast<size_t>(H) * H);
        woff_v = alloc_w(static_cast<size_t>(H) * H);
    }
    const uint64_t woff_proj = alloc_w(static_cast<size_t>(H) * H);
    const uint32_t conv_k_pad = sp.has_conv ? align_up_u32(sp.conv_k * H, 16u) : 0u;
    const uint32_t conv_oc_pad = sp.has_conv ? align_up_u32(H, 16u) : 0u;
    const uint64_t woff_c1   = sp.has_conv ? alloc_w(static_cast<size_t>(conv_oc_pad) * conv_k_pad) : 0ULL;
    const uint64_t woff_c2   = sp.has_conv ? alloc_w(static_cast<size_t>(conv_oc_pad) * conv_k_pad) : 0ULL;
    const uint64_t woff_fc1  = alloc_w(static_cast<size_t>(FFN) * H);
    const uint64_t woff_fc2  = alloc_w(static_cast<size_t>(H) * FFN);

    const ggml_tensor* w_list[] = {
        sp.ada_w, sp.w_qkv, sp.w_q, sp.w_k, sp.w_v, sp.w_proj,
        sp.has_conv ? sp.conv1_w : nullptr,
        sp.has_conv ? sp.conv2_w : nullptr,
        sp.fc1_w, sp.fc2_w,
    };
    const ggml_tensor* first_w = sp.ada_w ? sp.ada_w : (sp.w_qkv ? sp.w_qkv : sp.w_q);
    ggml_backend_buffer_t w_owner = first_w ? first_w->buffer : nullptr;
    uint64_t w_key = hash_mix(0xCF6D1701ULL, (static_cast<uint64_t>(H) << 32) | FFN);
    for (const ggml_tensor* wt : w_list) {
        if (!wt) { w_key = hash_mix(w_key, 0ULL); continue; }
        const ggml_tensor* wb = wt;
        while (wb->view_src) wb = wb->view_src;
        w_key = hash_mix(w_key, reinterpret_cast<uintptr_t>(wt->data) ^
                                    (reinterpret_cast<uintptr_t>(wb->buffer) * 0x9e3779b97f4a7c15ULL));
    }
    auto w_slab = st.get_or_pack_bf16_slab(*rt, w_key, w_owner, static_cast<size_t>(w_cursor), mmap,
        [&](uint16_t* dst) {
            if (!has_precomp_ada) {
                SdRuntimeState::pack_linear_bf16_into(sp.ada_w, N_ada, H, mmap, dst + woff_ada / 2u);
            }
            if (has_fused_qkv) {
                SdRuntimeState::pack_linear_bf16_into(sp.w_qkv, 3u * H, H, mmap, dst + woff_q / 2u);
            } else {
                SdRuntimeState::pack_linear_bf16_into(sp.w_q, H, H, mmap, dst + woff_q / 2u);
                SdRuntimeState::pack_linear_bf16_into(sp.w_k, H, H, mmap, dst + woff_k / 2u);
                SdRuntimeState::pack_linear_bf16_into(sp.w_v, H, H, mmap, dst + woff_v / 2u);
            }
            SdRuntimeState::pack_linear_bf16_into(sp.w_proj, H, H, mmap, dst + woff_proj / 2u);
            if (sp.has_conv) {
                SdRuntimeState::pack_conv1d_bf16_into(sp.conv1_w, H, H, sp.conv_k, mmap, dst + woff_c1 / 2u);
                SdRuntimeState::pack_conv1d_bf16_into(sp.conv2_w, H, H, sp.conv_k, mmap, dst + woff_c2 / 2u);
            }
            SdRuntimeState::pack_linear_bf16_into(sp.fc1_w, FFN, H, mmap, dst + woff_fc1 / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.fc2_w, H, FFN, mmap, dst + woff_fc2 / 2u);
        });
    if (!w_slab.ion) return false;
    const uint64_t w_base = w_slab.ion->device_addr() + (w_slab.arena_off & ~255ULL);
    const uint64_t w_rem = w_slab.arena_off & 255ULL;

    // 2. Ensure resident inputs x_in [M, H] and cond_in [B, H] (or precomputed ada_base [B, N_ada])
    uint64_t in_off = 0, c_off = 0;
    size_t in_el = 0, c_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    bool ada_precomp_is_ion_f32 = false;
    uint64_t ada_precomp_ion_base = 0;
    uint64_t c_rem = 0;
    if (has_precomp_ada) {
        auto* ab = find_buffer(sp.ada_precomputed->buffer);
        if (ab && ab->ion.valid() && sp.ada_precomputed->type == GGML_TYPE_F32) {
            pool.prepare_device_ion_read(sp.ada_precomputed);
            const uint64_t a_dev = ab->ion.device_addr() + ab->offset_of(sp.ada_precomputed);
            ada_precomp_ion_base = a_dev & ~255ULL;
            c_rem = a_dev & 255ULL;
            ada_precomp_is_ion_f32 = true;
        } else {
            if (!pool.ensure_input_bf16(sp.ada_precomputed, c_off, c_el)) return false;
            c_rem = c_off & 255ULL;
        }
    } else {
        if (!pool.ensure_input_bf16(sp.cond_in, c_off, c_el)) return false;
        c_rem = c_off & 255ULL;
    }
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t c_base  = c_off  & ~255ULL;

    // Coherency sync for external ION F32 reads (async for NPU-to-NPU)
    if (sp.has_att_cache) {
        pool.prepare_device_ion_read(sp.att_k_in.base);
        pool.prepare_device_ion_read(sp.att_v_in.base);
    }
    if (sp.has_cnn_cache) {
        pool.prepare_device_ion_read(sp.cnn_c1_in.base);
        pool.prepare_device_ion_read(sp.cnn_c2_in.base);
    }

    // 3. Plan attention & conv scratch (100% disjoint layout)
    const bool has_mask = (seg.attn_mask != nullptr);
    const bool mask_per_batch = has_mask && seg.attn_mask_per_batch && B > 1u &&
                                ((seg.attn_mask->ne[2] == static_cast<int64_t>(B) && seg.attn_mask->ne[3] == 1) ||
                                 (seg.attn_mask->ne[2] == 1 && seg.attn_mask->ne[3] == static_cast<int64_t>(B)));
    const auto sp_attn = plan_joint_attention_scratch(T, S_kv, H_kv, D, has_mask);
    const uint32_t conv_L_in = sp.has_cnn_cache ? (T + sp.cnn_pad) : T;
    AudioConv1dConfig conv_proto;
    AudioConv1dScratchPlan sp_conv{};
    if (sp.has_conv) {
        conv_proto.N = B; conv_proto.IC = H; conv_proto.L_in = conv_L_in; conv_proto.OC = H;
        conv_proto.K = sp.conv_k; conv_proto.stride = 1; conv_proto.dil = 1;
        conv_proto.pad_left = sp.has_cnn_cache ? 0u : sp.conv_pad_l;
        conv_proto.pad_right = sp.has_cnn_cache ? 0u : sp.conv_pad_r;
        sp_conv = plan_audio_conv1d_scratch(conv_proto);
        if (sp_conv.L_out != T) return false;
    }

    const size_t ada_bytes  = align_up_sz(static_cast<size_t>(B) * N_ada * 2u, 256u);
    const size_t h_bytes    = align_up_sz(static_cast<size_t>(M) * H * 2u, 256u);
    const size_t ffn_bytes  = align_up_sz(static_cast<size_t>(M) * FFN * 2u, 256u);
    const size_t kv_tot_bytes = align_up_sz(static_cast<size_t>(B) * S_kv * H * 2u, 256u);
    const size_t conv_in_bytes = align_up_sz(static_cast<size_t>(B) * conv_L_in * H * 2u, 256u);
    const uint64_t off_ada = 0ULL;
    const uint64_t off_x1  = off_ada + ada_bytes;
    const uint64_t off_x2  = off_x1  + h_bytes;
    const uint64_t off_a   = off_x2  + h_bytes;
    const uint64_t off_b   = off_a   + h_bytes;
    const uint64_t off_k   = off_b   + std::max(h_bytes, ffn_bytes);
    const uint64_t off_v   = off_k   + h_bytes;
    const uint64_t off_k_tot = sp.has_att_cache ? (off_v + h_bytes) : off_k;
    const uint64_t off_v_tot = sp.has_att_cache ? (off_k_tot + kv_tot_bytes) : off_v;
    const uint64_t off_k_s = sp.has_att_cache ? (off_v_tot + kv_tot_bytes) : (off_v + h_bytes);
    const uint64_t off_v_s = off_k_s + sp_attn.k_scratch_bytes;
    uint64_t total_scratch = off_v_s + sp_attn.v_scratch_bytes;
    // Conv scratch shares region starting at off_k (disjoint from off_ada, off_x1, off_x2, off_a, off_b)
    uint64_t off_c_nlc_in = 0, off_c_im2col = 0, off_c_nlc_out = 0;
    uint64_t off_c_ncl_in = 0, off_c_ncl_out = 0, off_c_joined = 0;
    if (sp.has_conv) {
        uint64_t cc = off_k;
        off_c_nlc_in  = cc; cc += sp_conv.nlc_in_bytes;
        off_c_im2col  = cc; cc += sp_conv.im2col_bytes;
        off_c_nlc_out = cc; cc += sp_conv.nlc_out_bytes;
        cc = align_up_sz(static_cast<size_t>(cc), 256u);
        off_c_ncl_in  = cc; cc += conv_in_bytes;
        off_c_ncl_out = cc; cc += h_bytes;
        if (sp.has_cnn_cache) {
            off_c_joined = cc; cc += conv_in_bytes;
        }
        total_scratch = std::max(total_scratch, cc);
    }
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(total_scratch, 4096u)));

    // 4. Stage optional attention mask [tail_mask, mask_batches x T x s_kv_pad] F32 on kTagSdIn3 (before alloc_output!)
    const uint64_t tmask_bytes = align_up_sz(static_cast<size_t>(sp_attn.b_kv) * sizeof(float), 256u);
    const uint64_t mask_plane_bytes = align_up_sz(static_cast<size_t>(T) * sp_attn.s_kv_pad * sizeof(float), 256u);
    const uint32_t tail_valid = ((S_kv % sp_attn.b_kv) == 0u) ? sp_attn.b_kv : (S_kv % sp_attn.b_kv);
    uint64_t mask_dev_addr = 0;
    if (has_mask) {
        const uint32_t m_batches = mask_per_batch ? B : 1u;
        pool.prepare_cpu_read(seg.attn_mask);
        auto m_f32 = fetch_tensor_as_f32_flat(seg.attn_mask);
        const size_t m_cols = static_cast<size_t>(seg.attn_mask->ne[0]);
        const size_t m_rows = static_cast<size_t>(seg.attn_mask->ne[1]);
        const size_t tm_f32 = static_cast<size_t>(tmask_bytes / sizeof(float));
        const size_t plane_f32 = static_cast<size_t>(mask_plane_bytes / sizeof(float));
        std::vector<float> packed_mask(tm_f32 + static_cast<size_t>(m_batches) * plane_f32, -1e9f);
        for (uint32_t c = 0; c < tail_valid; ++c) packed_mask[c] = 0.0f;
        for (uint32_t mb = 0; mb < m_batches; ++mb) {
            for (uint32_t iq = 0; iq < T; ++iq) {
                float* dst = packed_mask.data() + tm_f32 + static_cast<size_t>(mb) * plane_f32 +
                             static_cast<size_t>(iq) * sp_attn.s_kv_pad;
                const float* mr = m_f32.data() + (static_cast<size_t>(mb) * m_rows + (iq % m_rows)) * m_cols;
                for (uint32_t ik = 0; ik < S_kv; ++ik) {
                    const float mv = (ik < m_cols) ? mr[ik] : -1e9f;
                    dst[ik] = (!std::isfinite(mv) || mv < -1e8f) ? -1e9f : mv;
                }
            }
        }
        const uint64_t mb_off = pool.alloc_aux(packed_mask.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), mb_off, packed_mask.data(), packed_mask.size(), mmap);
        mask_dev_addr = pool.aux_ion().device_addr() + mb_off;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    // Register direct ION F32 writebacks for coherency tracking
    auto register_direct_write = [&](const SdGraphSegment::Strided4dViewSpec& vd) {
        const uint64_t span_elems =
            static_cast<uint64_t>(vd.ne[0] - 1u) +
            static_cast<uint64_t>(vd.ne[1] - 1u) * vd.stride[1] +
            static_cast<uint64_t>(vd.ne[2] - 1u) * vd.stride[2] +
            static_cast<uint64_t>(vd.ne[3] - 1u) * vd.stride[3] + 1ULL;
        pool.on_direct_device_write(vd.base, vd.elem_off * sizeof(float), span_elems * sizeof(float));
    };
    if (sp.has_att_cache) {
        for (const auto& aw : sp.att_writes) register_direct_write(aw.dst);
    }
    if (sp.has_cnn_cache && sp.has_cnn_write) {
        register_direct_write(sp.cnn_dst);
    }

    // 5. Pack ALL static F32 vectors into ONE persistent static_f32_ion slab on kTagSdAux!
    const bool has_b_q = has_fused_qkv ? (sp.b_qkv != nullptr) : (sp.b_q != nullptr);
    const bool has_b_k = has_fused_qkv ? (sp.b_qkv != nullptr) : (sp.b_k != nullptr);
    const bool has_b_v = has_fused_qkv ? (sp.b_qkv != nullptr) : (sp.b_v != nullptr);
    uint64_t aux_cursor = 0;
    auto alloc_aux_slot = [&](bool present, size_t elems) -> uint64_t {
        if (!present) return 0ULL;
        const uint64_t off = aux_cursor;
        aux_cursor += align_up_sz(elems * sizeof(float), 256u);
        return off;
    };
    const uint64_t off_b_ada   = alloc_aux_slot(sp.ada_b != nullptr, N_ada);
    const uint64_t off_n1_w    = alloc_aux_slot(sp.norm1_w != nullptr, H);
    const uint64_t off_n1_b    = alloc_aux_slot(!sp.norm1_rms && sp.norm1_b != nullptr, H);
    const uint64_t off_b_q     = alloc_aux_slot(has_b_q, H);
    const uint64_t off_b_k     = alloc_aux_slot(has_b_k, H);
    const uint64_t off_b_v     = alloc_aux_slot(has_b_v, H);
    const uint64_t off_qn_w    = alloc_aux_slot(sp.has_qk_norm && sp.q_norm_w != nullptr, D);
    const uint64_t off_qn_b    = alloc_aux_slot(sp.has_qk_norm && !sp.qk_norm_rms && sp.q_norm_b != nullptr, D);
    const uint64_t off_kn_w    = alloc_aux_slot(sp.has_qk_norm && sp.k_norm_w != nullptr, D);
    const uint64_t off_kn_b    = alloc_aux_slot(sp.has_qk_norm && !sp.qk_norm_rms && sp.k_norm_b != nullptr, D);
    const uint64_t off_tmask   = alloc_aux_slot(true, sp_attn.b_kv);
    const uint64_t off_b_proj  = alloc_aux_slot(sp.b_proj != nullptr, H);
    const uint64_t off_n3_w    = alloc_aux_slot(sp.has_conv && sp.norm3_w != nullptr, H);
    const uint64_t off_n3_b    = alloc_aux_slot(sp.has_conv && !sp.norm3_rms && sp.norm3_b != nullptr, H);
    const uint64_t off_b_c1    = alloc_aux_slot(sp.has_conv && sp.conv1_b != nullptr, conv_oc_pad);
    const uint64_t off_cln_w   = alloc_aux_slot(sp.has_conv && sp.conv_norm_w != nullptr, H);
    const uint64_t off_cln_b   = alloc_aux_slot(sp.has_conv && !sp.conv_norm_rms && sp.conv_norm_b != nullptr, H);
    const uint64_t off_b_c2    = alloc_aux_slot(sp.has_conv && sp.conv2_b != nullptr, conv_oc_pad);
    const uint64_t off_n2_w    = alloc_aux_slot(sp.norm2_w != nullptr, H);
    const uint64_t off_n2_b    = alloc_aux_slot(!sp.norm2_rms && sp.norm2_b != nullptr, H);
    const uint64_t off_b_fc1   = alloc_aux_slot(sp.fc1_b != nullptr, FFN);
    const uint64_t off_b_fc2   = alloc_aux_slot(sp.fc2_b != nullptr, H);

    auto build_aux_slab = [&]() -> std::vector<float> {
        std::vector<float> slab(static_cast<size_t>(aux_cursor / sizeof(float)), 0.0f);
        auto put = [&](bool present, uint64_t byte_off, const ggml_tensor* t, size_t n) {
            if (!present || !t) return;
            auto v = fetch_tensor_as_f32_flat(t);
            std::memcpy(slab.data() + (byte_off / sizeof(float)), v.data(), std::min(v.size(), n) * sizeof(float));
        };
        put(sp.ada_b != nullptr, off_b_ada, sp.ada_b, N_ada);
        put(sp.norm1_w != nullptr, off_n1_w, sp.norm1_w, H);
        put(!sp.norm1_rms && sp.norm1_b != nullptr, off_n1_b, sp.norm1_b, H);
        if (has_fused_qkv && sp.b_qkv) {
            auto v = fetch_tensor_as_f32_flat(sp.b_qkv);
            if (v.size() >= static_cast<size_t>(3u * H)) {
                std::memcpy(slab.data() + (off_b_q / sizeof(float)), v.data(), H * sizeof(float));
                std::memcpy(slab.data() + (off_b_k / sizeof(float)), v.data() + H, H * sizeof(float));
                std::memcpy(slab.data() + (off_b_v / sizeof(float)), v.data() + 2u * H, H * sizeof(float));
            }
        } else {
            put(sp.b_q != nullptr, off_b_q, sp.b_q, H);
            put(sp.b_k != nullptr, off_b_k, sp.b_k, H);
            put(sp.b_v != nullptr, off_b_v, sp.b_v, H);
        }
        put(sp.has_qk_norm && sp.q_norm_w != nullptr, off_qn_w, sp.q_norm_w, D);
        put(sp.has_qk_norm && !sp.qk_norm_rms && sp.q_norm_b != nullptr, off_qn_b, sp.q_norm_b, D);
        put(sp.has_qk_norm && sp.k_norm_w != nullptr, off_kn_w, sp.k_norm_w, D);
        put(sp.has_qk_norm && !sp.qk_norm_rms && sp.k_norm_b != nullptr, off_kn_b, sp.k_norm_b, D);
        float* tm = slab.data() + (off_tmask / sizeof(float));
        for (uint32_t c = tail_valid; c < sp_attn.b_kv; ++c) tm[c] = -1e9f;
        put(sp.b_proj != nullptr, off_b_proj, sp.b_proj, H);
        put(sp.has_conv && sp.norm3_w != nullptr, off_n3_w, sp.norm3_w, H);
        put(sp.has_conv && !sp.norm3_rms && sp.norm3_b != nullptr, off_n3_b, sp.norm3_b, H);
        put(sp.has_conv && sp.conv1_b != nullptr, off_b_c1, sp.conv1_b, H);
        put(sp.has_conv && sp.conv_norm_w != nullptr, off_cln_w, sp.conv_norm_w, H);
        put(sp.has_conv && !sp.conv_norm_rms && sp.conv_norm_b != nullptr, off_cln_b, sp.conv_norm_b, H);
        put(sp.has_conv && sp.conv2_b != nullptr, off_b_c2, sp.conv2_b, H);
        put(sp.norm2_w != nullptr, off_n2_w, sp.norm2_w, H);
        put(!sp.norm2_rms && sp.norm2_b != nullptr, off_n2_b, sp.norm2_b, H);
        put(sp.fc1_b != nullptr, off_b_fc1, sp.fc1_b, FFN);
        put(sp.fc2_b != nullptr, off_b_fc2, sp.fc2_b, H);
        return slab;
    };

    const ggml_tensor* static_ts[] = {
        sp.ada_b, sp.norm1_w, sp.norm1_b, sp.b_qkv, sp.b_q, sp.b_k, sp.b_v,
        sp.q_norm_w, sp.q_norm_b, sp.k_norm_w, sp.k_norm_b, sp.b_proj,
        sp.has_conv ? sp.norm3_w : nullptr, sp.has_conv ? sp.norm3_b : nullptr,
        sp.has_conv ? sp.conv1_b : nullptr, sp.has_conv ? sp.conv_norm_w : nullptr,
        sp.has_conv ? sp.conv_norm_b : nullptr, sp.has_conv ? sp.conv2_b : nullptr,
        sp.norm2_w, sp.norm2_b, sp.fc1_b, sp.fc2_b,
    };
    bool all_static = is_static_weight_tensor(first_w);
    uint64_t aux_key = hash_mix(0xCF6D1702ULL, (static_cast<uint64_t>(S_kv) << 32) | H);
    aux_key = hash_mix(aux_key, (static_cast<uint64_t>(sp_attn.b_kv) << 16) | tail_valid);
    for (const ggml_tensor* t : static_ts) {
        if (!t) { aux_key = hash_mix(aux_key, 0ULL); continue; }
        if (!is_static_weight_tensor(t)) all_static = false;
        const ggml_tensor* base = t;
        while (base->view_src) base = base->view_src;
        if (all_static && w_owner && base->buffer != w_owner) all_static = false;
        aux_key = hash_mix(aux_key, reinterpret_cast<uintptr_t>(t->data) ^
                                        (reinterpret_cast<uintptr_t>(base->buffer) * 0x9e3779b97f4a7c15ULL));
    }
    uint64_t aux_dev_addr = 0;
    if (!all_static ||
        !st.get_or_stage_static_f32_vec(*rt, aux_key, w_owner, build_aux_slab, mmap, aux_dev_addr)) {
        auto slab = build_aux_slab();
        const uint64_t ab = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), ab, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + ab;
    }

    // 6. Compile ONE shared StaticProgram across all identical blocks!
    const uint64_t att_k_in_base = att_k_in_dev & ~255ULL, att_k_in_rem = att_k_in_dev & 255ULL;
    const uint64_t att_v_in_base = att_v_in_dev & ~255ULL, att_v_in_rem = att_v_in_dev & 255ULL;
    const uint64_t cnn_c1_in_base = cnn_c1_in_dev & ~255ULL, cnn_c1_in_rem = cnn_c1_in_dev & 255ULL;
    const uint64_t cnn_c2_in_base = cnn_c2_in_dev & ~255ULL, cnn_c2_in_rem = cnn_c2_in_dev & 255ULL;
    const uint64_t cnn_dst_base = cnn_dst_dev & ~255ULL, cnn_dst_rem = cnn_dst_dev & 255ULL;

    uint64_t flags = ((sp.ada_b != nullptr) ? 1ULL : 0ULL) | (sp.norm1_rms ? 2ULL : 0ULL) |
                     (sp.norm1_w ? 4ULL : 0ULL) | (sp.norm1_b ? 8ULL : 0ULL) |
                     (has_b_q ? 16ULL : 0ULL) | (has_b_k ? 32ULL : 0ULL) |
                     (has_b_v ? 64ULL : 0ULL) | (sp.has_qk_norm ? 128ULL : 0ULL) |
                     (sp.qk_norm_rms ? 256ULL : 0ULL) | (sp.q_norm_w ? 512ULL : 0ULL) |
                     (sp.q_norm_b ? 1024ULL : 0ULL) | (sp.k_norm_w ? 2048ULL : 0ULL) |
                     (sp.k_norm_b ? 4096ULL : 0ULL) | (sp.b_proj ? 8192ULL : 0ULL) |
                     (sp.has_conv ? 16384ULL : 0ULL) | (sp.norm3_rms ? 32768ULL : 0ULL) |
                     (sp.norm3_w ? 65536ULL : 0ULL) | (sp.norm3_b ? 131072ULL : 0ULL) |
                     (sp.conv1_b ? 262144ULL : 0ULL) | (sp.conv_norm_rms ? 524288ULL : 0ULL) |
                     (sp.conv_norm_w ? 1048576ULL : 0ULL) | (sp.conv_norm_b ? 2097152ULL : 0ULL) |
                     (sp.conv2_b ? 4194304ULL : 0ULL) | (sp.norm2_rms ? 8388608ULL : 0ULL) |
                     (sp.norm2_w ? 16777216ULL : 0ULL) | (sp.norm2_b ? 33554432ULL : 0ULL) |
                     (sp.fc1_b ? 67108864ULL : 0ULL) | (sp.fc2_b ? 134217728ULL : 0ULL) |
                     (has_mask ? 268435456ULL : 0ULL) | (mask_per_batch ? 536870912ULL : 0ULL) |
                     (sp.msa_gate_tanh ? (1ULL << 30) : 0ULL) |
                     (sp.conv_gate_tanh ? (1ULL << 31) : 0ULL) |
                     (sp.mlp_gate_tanh ? (1ULL << 32) : 0ULL) |
                     (static_cast<uint64_t>(sp.mlp_act) << 34) |
                     (has_precomp_ada ? (1ULL << 38) : 0ULL) |
                     (ada_precomp_is_ion_f32 ? (1ULL << 39) : 0ULL) |
                     (sp.has_att_cache ? (1ULL << 40) : 0ULL) |
                     (sp.has_cnn_cache ? (1ULL << 41) : 0ULL) |
                     (sp.has_cnn_write ? (1ULL << 42) : 0ULL);

    uint64_t pk = hash_mix(0xCF6D1703ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(B) << 48) | (static_cast<uint64_t>(T) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(FFN) << 32) | (static_cast<uint64_t>(H_q) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(S_kv) << 32) | sp.cnn_pad);
    pk = hash_mix(pk, (static_cast<uint64_t>(sp.conv_k) << 32) | (static_cast<uint64_t>(sp.conv_pad_l) << 16) | sp.conv_pad_r);
    pk = hash_mix(pk, (static_cast<uint64_t>(sd_f32_bits(sp.norm1_eps)) << 32) | sd_f32_bits(sp.norm2_eps));
    pk = hash_mix(pk, (static_cast<uint64_t>(sd_f32_bits(sp.norm3_eps)) << 32) | sd_f32_bits(sp.qk_norm_eps));
    pk = hash_mix(pk, (static_cast<uint64_t>(sd_f32_bits(sp.conv_norm_eps)) << 32) | sd_f32_bits(seg.attn_scale));
    pk = hash_mix(pk, (static_cast<uint64_t>(sp.msa_shift_idx) << 0) | (static_cast<uint64_t>(sp.msa_scale_idx) << 4) |
                          (static_cast<uint64_t>(sp.msa_gate_idx) << 8) | (static_cast<uint64_t>(sp.conv_shift_idx) << 12) |
                          (static_cast<uint64_t>(sp.conv_scale_idx) << 16) | (static_cast<uint64_t>(sp.conv_gate_idx) << 20) |
                          (static_cast<uint64_t>(sp.mlp_shift_idx) << 24) | (static_cast<uint64_t>(sp.mlp_scale_idx) << 28) |
                          (static_cast<uint64_t>(sp.mlp_gate_idx) << 32));
    pk = hash_mix(pk, flags);
    pk = hash_mix(pk, in_rem | (c_rem << 8) | (w_rem << 16));
    if (sp.has_att_cache) {
        pk = hash_mix(pk, att_k_in_rem | (att_v_in_rem << 8) | (static_cast<uint64_t>(sp.att_writes.size()) << 16));
        pk = hash_mix(pk, (static_cast<uint64_t>(sp.att_k_in.stride[1]) << 32) | sp.att_k_in.stride[2]);
        pk = hash_mix(pk, (static_cast<uint64_t>(sp.att_k_in.stride[3]) << 32) | sp.att_v_in.stride[1]);
        pk = hash_mix(pk, (static_cast<uint64_t>(sp.att_v_in.stride[2]) << 32) | sp.att_v_in.stride[3]);
        for (size_t i = 0; i < sp.att_writes.size(); ++i) {
            const auto& aw = sp.att_writes[i];
            pk = hash_mix(pk, (aw.is_v ? 1ULL : 0ULL) | (static_cast<uint64_t>(aw.src_t_off) << 1) |
                                  (static_cast<uint64_t>(aw.frames) << 17) | (att_write_rel_offs[i] << 33));
            pk = hash_mix(pk, (static_cast<uint64_t>(aw.dst.stride[1]) << 32) | aw.dst.stride[2]);
            pk = hash_mix(pk, aw.dst.stride[3]);
        }
    }
    if (sp.has_cnn_cache) {
        pk = hash_mix(pk, cnn_c1_in_rem | (cnn_c2_in_rem << 8) | (cnn_dst_rem << 16));
        pk = hash_mix(pk, (static_cast<uint64_t>(sp.cnn_c1_in.stride[1]) << 32) | sp.cnn_c1_in.stride[2]);
        pk = hash_mix(pk, (static_cast<uint64_t>(sp.cnn_c2_in.stride[1]) << 32) | sp.cnn_c2_in.stride[2]);
        if (sp.has_cnn_write) {
            pk = hash_mix(pk, (static_cast<uint64_t>(sp.cnn_dst.stride[1]) << 32) | sp.cnn_dst.stride[2]);
        }
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x18;
        auto next_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        const uint64_t frame_bytes = static_cast<uint64_t>(T) * H * sizeof(uint16_t);
        const uint64_t kv_frame_bytes = static_cast<uint64_t>(S_kv) * H * sizeof(uint16_t);
        const uint64_t conv_in_frame_bytes = static_cast<uint64_t>(conv_L_in) * H * sizeof(uint16_t);
        auto ada_slot_off = [&](uint32_t b, uint32_t chunk_idx) -> uint64_t {
            return off_ada + (static_cast<uint64_t>(b) * N_ada + static_cast<uint64_t>(chunk_idx) * H) * sizeof(uint16_t);
        };
        auto emit_adaln_b = [&](bool is_rms, float eps, bool hw, bool hb, uint64_t w_o, uint64_t b_o,
                                uint32_t sh_idx, uint32_t sc_idx,
                                uint8_t in_tag, uint64_t in_o, uint8_t out_tag, uint64_t out_o) {
            for (uint32_t b = 0; b < B; ++b) {
                AdaLnZeroConfig ac;
                ac.M = T; ac.hidden = H; ac.eps = eps;
                ac.norm_kind = is_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
                ac.has_weight = hw; ac.has_bias = hb;
                ac.has_scale = true; ac.has_shift = true;
                ac.per_token_mod = false; ac.mod_is_fp32 = false;
                ac.tag_input = in_tag; ac.offset_input = in_o + static_cast<uint64_t>(b) * frame_bytes;
                ac.tag_output = out_tag; ac.offset_output = out_o + static_cast<uint64_t>(b) * frame_bytes;
                ac.tag_weight = kTagSdAux; ac.offset_weight = w_o;
                ac.tag_bias = kTagSdAux; ac.offset_bias = b_o;
                ac.tag_mod = kTagSdScratch; ac.offset_scale = ada_slot_off(b, sc_idx);
                ac.tag_shift = kTagSdScratch; ac.offset_shift = ada_slot_off(b, sh_idx);
                ac.weight_role = PatchRole::None; ac.bias_role = PatchRole::None;
                ac.emit_end_barrier = (b + 1u == B);
                ac.barrier_msg_id = next_msg();
                emit_adaln_zero_4core(cmd, ac);
            }
        };
        auto emit_gres_b = [&](uint32_t gate_idx, bool tanh_g,
                               uint8_t res_tag, uint64_t res_o, uint8_t x_tag, uint64_t x_o,
                               uint8_t out_tag, uint64_t out_o) {
            for (uint32_t b = 0; b < B; ++b) {
                GatedResidualConfig gr;
                gr.M = T; gr.hidden = H;
                gr.per_token_gate = false; gr.gate_is_fp32 = false;
                gr.apply_tanh = tanh_g;
                gr.tag_residual = res_tag; gr.offset_residual = res_o + static_cast<uint64_t>(b) * frame_bytes;
                gr.tag_x = x_tag; gr.offset_x = x_o + static_cast<uint64_t>(b) * frame_bytes;
                gr.tag_gate = kTagSdScratch; gr.offset_gate = ada_slot_off(b, gate_idx);
                gr.tag_output = out_tag; gr.offset_output = out_o + static_cast<uint64_t>(b) * frame_bytes;
                gr.emit_end_barrier = (b + 1u == B);
                gr.barrier_msg_id = next_msg();
                emit_gated_residual_4core(cmd, gr);
            }
        };
        auto emit_norm_2d = [&](uint32_t rows, uint32_t hidden, bool is_rms, float eps,
                                bool hw, bool hb, uint64_t w_o, uint64_t b_o,
                                uint64_t in_o, uint64_t out_o) {
            if (is_rms) {
                RmsNormConfig rn;
                rn.M = rows; rn.hidden = hidden; rn.eps = eps; rn.has_weight = hw;
                rn.tag_input = kTagSdScratch; rn.offset_input = in_o;
                rn.tag_weight = kTagSdAux; rn.offset_weight = w_o;
                rn.tag_output = kTagSdScratch; rn.offset_output = out_o;
                rn.weight_role = PatchRole::None;
                rn.emit_end_barrier = true; rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else if (hw) {
                LayerNormConfig ln;
                ln.M = rows; ln.hidden = hidden; ln.eps = eps; ln.has_bias = hb;
                ln.tag_input = kTagSdScratch; ln.offset_input = in_o;
                ln.tag_weight = kTagSdAux; ln.offset_weight = w_o;
                ln.tag_bias = kTagSdAux; ln.offset_bias = b_o;
                ln.tag_output = kTagSdScratch; ln.offset_output = out_o;
                ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true; ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            } else {
                AdaLnZeroConfig ln;
                ln.M = rows; ln.hidden = hidden; ln.eps = eps;
                ln.norm_kind = DiffusionNormKind::LayerNorm;
                ln.has_weight = false; ln.has_bias = hb;
                ln.has_scale = false; ln.has_shift = false;
                ln.tag_input = kTagSdScratch; ln.offset_input = in_o;
                ln.tag_bias = kTagSdAux; ln.offset_bias = b_o;
                ln.tag_output = kTagSdScratch; ln.offset_output = out_o;
                ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true; ln.barrier_msg_id = next_msg();
                emit_adaln_zero_4core(cmd, ln);
            }
        };

        // 0. AdaLN modulation: either precomputed ada_base (+ optional ada_b) -> off_ada, or SiLU(c_in) -> Linear(W_ada, b_ada) -> off_ada
        if (has_precomp_ada) {
            if (sp.ada_b != nullptr) {
                const uint32_t w_tile = std::min<uint32_t>(H, 1024u);
                const uint32_t l_a = 0u;
                const uint32_t l_b = l_a + sd_lmem_2d_bytes(ada_chunks, w_tile, TiuPrec::Fp32);
                const uint32_t l_out = l_b + sd_lmem_2d_bytes(ada_chunks, w_tile, TiuPrec::Fp32);
                auto& cst = cmd.core(0);
                for (uint32_t b = 0; b < B; ++b) {
                    for (uint32_t wc = 0; wc < H; wc += w_tile) {
                        const uint32_t tw = std::min<uint32_t>(w_tile, H - wc);
                        if (ada_precomp_is_ion_f32) {
                            const uint64_t s_off = c_rem + (static_cast<uint64_t>(b) * N_ada + wc) * sizeof(float);
                            cst.emit_dma_tensor(sd_s2l_2d(ada_chunks, tw, H, DmaFormat::Fp32, kTagSdIn2, s_off, l_a));
                        } else {
                            const uint64_t s_off = c_rem + (static_cast<uint64_t>(b) * N_ada + wc) * sizeof(uint16_t);
                            cst.emit_dma_tensor(sd_s2l_2d(ada_chunks, tw, H, DmaFormat::Bf16, kTagSdIn2, s_off, l_out));
                            sd_ar_cast(cst, TiuPrec::Fp32, TiuPrec::Bf16, ada_chunks, tw, l_a, l_out);
                        }
                        cst.emit_dma_tensor(sd_s2l_2d(ada_chunks, tw, H, DmaFormat::Fp32, kTagSdAux,
                                                      off_b_ada + static_cast<uint64_t>(wc) * sizeof(float), l_b));
                        sd_ar_bin(cst, ArEuType::Add, TiuPrec::Fp32, ada_chunks, tw, l_a, l_a, l_b);
                        sd_ar_cast(cst, TiuPrec::Bf16, TiuPrec::Fp32, ada_chunks, tw, l_out, l_a);
                        const uint64_t d_off = off_ada + (static_cast<uint64_t>(b) * N_ada + wc) * sizeof(uint16_t);
                        cst.emit_dma_tensor(sd_l2s_2d(ada_chunks, tw, H, DmaFormat::Bf16, l_out, kTagSdScratch, d_off));
                    }
                }
                cmd.emit_all_cores_barrier(next_msg());
            } else if (ada_precomp_is_ion_f32) {
                CastStrided4dConfig cc;
                cc.N = 1u; cc.C = B; cc.H = ada_chunks; cc.W = H;
                cc.src_nstride = B * N_ada; cc.src_cstride = N_ada; cc.src_hstride = H;
                cc.dst_nstride = B * N_ada; cc.dst_cstride = N_ada; cc.dst_hstride = H;
                cc.src_is_f32 = true;
                cc.tag_in = kTagSdIn2; cc.offset_in = c_rem;
                cc.tag_out = kTagSdScratch; cc.offset_out = off_ada;
                cc.emit_end_barrier = true; cc.barrier_msg_id = next_msg();
                emit_cast_strided_4d_4core(cmd, cc);
            } else {
                StridedCopy4dConfig sc;
                sc.N = 1u; sc.C = B; sc.H = ada_chunks; sc.W = H;
                sc.src_nstride = B * N_ada; sc.src_cstride = N_ada; sc.src_hstride = H;
                sc.dst_nstride = B * N_ada; sc.dst_cstride = N_ada; sc.dst_hstride = H;
                sc.fmt = DmaFormat::Bf16;
                sc.tag_in = kTagSdIn2; sc.offset_in = c_rem;
                sc.tag_out = kTagSdScratch; sc.offset_out = off_ada;
                sc.emit_end_barrier = true; sc.barrier_msg_id = next_msg();
                emit_strided_copy_4d_4core(cmd, sc);
            }
        } else {
            {
                UnaryActConfig uc;
                uc.M = B; uc.N = H; uc.kind = UnaryActKind::Silu;
                uc.tag_input = kTagSdIn2; uc.offset_input = c_rem;
                uc.tag_output = kTagSdScratch; uc.offset_output = off_a;
                uc.emit_end_barrier = true; uc.barrier_msg_id = next_msg();
                emit_unary_act_4core(cmd, uc);
            }
            {
                Bf16MatMulConfig mm;
                mm.M = B; mm.K = H; mm.N = N_ada;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_ada;
                mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_ada;
                mm.has_bias = (sp.ada_b != nullptr);
                mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_ada;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }
        }

        // 1. Sub-block 1: Attention
        emit_adaln_b(sp.norm1_rms, sp.norm1_eps, sp.norm1_w != nullptr, !sp.norm1_rms && sp.norm1_b != nullptr,
                     off_n1_w, off_n1_b, sp.msa_shift_idx, sp.msa_scale_idx,
                     kTagSdIn, in_rem, kTagSdScratch, off_a);
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_q;
            mm.has_bias = has_b_q; mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_q;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            mm.offset_output = off_k; mm.offset_weight = w_rem + woff_k;
            mm.has_bias = has_b_k; mm.offset_bias = off_b_k;
            emit_bf16_matmul_4core(cmd, mm);
            mm.offset_output = off_v; mm.offset_weight = w_rem + woff_v;
            mm.has_bias = has_b_v; mm.offset_bias = off_b_v;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }
        if (sp.has_qk_norm) {
            emit_norm_2d(M * H_q, D, sp.qk_norm_rms, sp.qk_norm_eps,
                         sp.q_norm_w != nullptr, !sp.qk_norm_rms && sp.q_norm_b != nullptr,
                         off_qn_w, off_qn_b, off_b, off_b);
            emit_norm_2d(M * H_kv, D, sp.qk_norm_rms, sp.qk_norm_eps,
                         sp.k_norm_w != nullptr, !sp.qk_norm_rms && sp.k_norm_b != nullptr,
                         off_kn_w, off_kn_b, off_k, off_k);
        }
        if (sp.has_att_cache) {
            // Assemble K_tot [B, S_kv, H] and V_tot [B, S_kv, H]:
            //   [0..T) = K_cur / V_cur, [T..S_kv) = external ION F32 att_k_in / att_v_in
            {
                StridedCopy4dConfig sc;
                sc.N = 1u; sc.C = B; sc.H = T; sc.W = H;
                sc.src_nstride = B * T * H; sc.src_cstride = T * H; sc.src_hstride = H;
                sc.dst_nstride = B * S_kv * H; sc.dst_cstride = S_kv * H; sc.dst_hstride = H;
                sc.fmt = DmaFormat::Bf16;
                sc.tag_in = kTagSdScratch; sc.offset_in = off_k;
                sc.tag_out = kTagSdScratch; sc.offset_out = off_k_tot;
                sc.emit_end_barrier = false;
                emit_strided_copy_4d_4core(cmd, sc);
                sc.offset_in = off_v; sc.offset_out = off_v_tot;
                sc.emit_end_barrier = true; sc.barrier_msg_id = next_msg();
                emit_strided_copy_4d_4core(cmd, sc);
            }
            {
                CastStrided4dConfig ck;
                ck.N = B; ck.C = H_q; ck.H = sp.att_t_cache; ck.W = D;
                ck.src_nstride = sp.att_k_in.stride[3];
                ck.src_cstride = sp.att_k_in.stride[2];
                ck.src_hstride = sp.att_k_in.stride[1];
                ck.dst_nstride = S_kv * H; ck.dst_cstride = D; ck.dst_hstride = H;
                ck.src_is_f32 = true;
                ck.tag_in = kTagSdIn4; ck.offset_in = att_k_in_rem;
                ck.tag_out = kTagSdScratch;
                ck.offset_out = off_k_tot + static_cast<uint64_t>(T) * H * sizeof(uint16_t);
                ck.emit_end_barrier = true; ck.barrier_msg_id = next_msg();
                emit_cast_strided_4d_4core(cmd, ck);
            }
            {
                CastStrided4dConfig cv;
                cv.N = B; cv.C = sp.att_t_cache; cv.H = H_q; cv.W = D;
                cv.src_nstride = sp.att_v_in.stride[3];
                cv.src_cstride = sp.att_v_in.stride[2];
                cv.src_hstride = sp.att_v_in.stride[1];
                cv.dst_nstride = S_kv * H; cv.dst_cstride = H; cv.dst_hstride = D;
                cv.src_is_f32 = true;
                cv.tag_in = kTagSdWeight3; cv.offset_in = att_v_in_rem;
                cv.tag_out = kTagSdScratch;
                cv.offset_out = off_v_tot + static_cast<uint64_t>(T) * H * sizeof(uint16_t);
                cv.emit_end_barrier = true; cv.barrier_msg_id = next_msg();
                emit_cast_strided_4d_4core(cmd, cv);
            }
            // Write updated external ION F32 att_cache slices directly from K_tot / V_tot
            for (size_t i = 0; i < sp.att_writes.size(); ++i) {
                const auto& aw = sp.att_writes[i];
                CastStrided4dConfig cw;
                cw.N = B; cw.C = H_q; cw.H = aw.frames; cw.W = D;
                cw.src_nstride = S_kv * H; cw.src_cstride = D; cw.src_hstride = H;
                cw.dst_nstride = aw.dst.stride[3];
                cw.dst_cstride = aw.dst.stride[2];
                cw.dst_hstride = aw.dst.stride[1];
                cw.src_is_f32 = false;
                cw.tag_in = kTagSdScratch;
                cw.offset_in = (aw.is_v ? off_v_tot : off_k_tot) +
                               static_cast<uint64_t>(aw.src_t_off) * H * sizeof(uint16_t);
                cw.tag_out = kTagSdWeight2; cw.offset_out = att_write_rel_offs[i];
                cw.emit_end_barrier = (i + 1u == sp.att_writes.size());
                cw.barrier_msg_id = next_msg();
                emit_cast_strided_4d_4core(cmd, cw);
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            JointAttentionConfig ac;
            ac.S_q = T; ac.S_kv = S_kv;
            ac.n_heads = H_q; ac.n_kv_heads = H_kv;
            ac.head_dim = D; ac.rot_dim = D;
            ac.attn_scale = seg.attn_scale;
            ac.has_qk_norm = false; ac.apply_rope = false;
            ac.has_attn_mask = has_mask;
            ac.q_row_stride = H; ac.k_row_stride = H; ac.v_row_stride = H;
            ac.q_head_stride = D; ac.k_head_stride = D; ac.v_head_stride = D;
            ac.out_row_stride = H;
            ac.tag_act = kTagSdScratch;
            ac.tag_q = kTagSdScratch; ac.offset_q = off_b + static_cast<uint64_t>(b) * frame_bytes;
            ac.tag_k = kTagSdScratch; ac.offset_k = off_k_tot + static_cast<uint64_t>(b) * kv_frame_bytes;
            ac.tag_v = kTagSdScratch; ac.offset_v = off_v_tot + static_cast<uint64_t>(b) * kv_frame_bytes;
            ac.tag_out = kTagSdScratch; ac.offset_out = off_a + static_cast<uint64_t>(b) * frame_bytes;
            ac.offset_k_scratch = off_k_s; ac.offset_v_scratch = off_v_s;
            if (has_mask) {
                ac.tag_dynamic = kTagSdIn3;
                ac.offset_tail_mask = 0ULL;
                ac.offset_attn_mask = tmask_bytes + (mask_per_batch ? (static_cast<uint64_t>(b) * mask_plane_bytes) : 0ULL);
            } else {
                ac.tag_dynamic = kTagSdAux;
                ac.offset_tail_mask = off_tmask;
            }
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = next_msg();
            (void)next_msg(); // reserve internal mid-barrier msg_id+1 used by emit_joint_attention_4core
            emit_joint_attention_4core(cmd, ac);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_proj;
            mm.has_bias = (sp.b_proj != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_proj;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }
        emit_gres_b(sp.msa_gate_idx, sp.msa_gate_tanh,
                    kTagSdIn, in_rem, kTagSdScratch, off_b, kTagSdScratch, off_x1);

        // 2. Sub-block 2 (optional): AdaLN -> CausalConv1D -> Norm -> Mish -> CausalConv1D -> GatedRes
        uint64_t off_x_mlp_in = off_x1;
        if (sp.has_conv) {
            auto emit_conv_nlc = [&](uint64_t src_o, uint64_t dst_o, uint64_t cw_off, bool hb, uint64_t cb_off,
                                     uint8_t c_in_tag, uint64_t c_in_rem,
                                     const SdGraphSegment::Strided4dViewSpec& c_in_spec, bool is_c2) {
                uint64_t nlc_src = src_o;
                if (sp.has_cnn_cache) {
                    CastStrided4dConfig cp;
                    cp.N = 1u; cp.C = B; cp.H = sp.cnn_pad; cp.W = H;
                    cp.src_nstride = B * c_in_spec.stride[2];
                    cp.src_cstride = c_in_spec.stride[2];
                    cp.src_hstride = c_in_spec.stride[1];
                    cp.dst_nstride = B * conv_L_in * H;
                    cp.dst_cstride = conv_L_in * H;
                    cp.dst_hstride = H;
                    cp.src_is_f32 = true;
                    cp.tag_in = c_in_tag; cp.offset_in = c_in_rem;
                    cp.tag_out = kTagSdScratch; cp.offset_out = off_c_joined;
                    cp.emit_end_barrier = true; cp.barrier_msg_id = next_msg();
                    emit_cast_strided_4d_4core(cmd, cp);

                    StridedCopy4dConfig cs;
                    cs.N = 1u; cs.C = B; cs.H = T; cs.W = H;
                    cs.src_nstride = B * T * H; cs.src_cstride = T * H; cs.src_hstride = H;
                    cs.dst_nstride = B * conv_L_in * H; cs.dst_cstride = conv_L_in * H; cs.dst_hstride = H;
                    cs.fmt = DmaFormat::Bf16;
                    cs.tag_in = kTagSdScratch; cs.offset_in = src_o;
                    cs.tag_out = kTagSdScratch;
                    cs.offset_out = off_c_joined + static_cast<uint64_t>(sp.cnn_pad) * H * sizeof(uint16_t);
                    cs.emit_end_barrier = true; cs.barrier_msg_id = next_msg();
                    emit_strided_copy_4d_4core(cmd, cs);

                    if (sp.has_cnn_write) {
                        CastStrided4dConfig cw;
                        cw.N = 1u; cw.C = B; cw.H = sp.cnn_pad; cw.W = H;
                        cw.src_nstride = B * conv_L_in * H;
                        cw.src_cstride = conv_L_in * H;
                        cw.src_hstride = H;
                        cw.dst_nstride = B * sp.cnn_dst.stride[2];
                        cw.dst_cstride = sp.cnn_dst.stride[2];
                        cw.dst_hstride = sp.cnn_dst.stride[1];
                        cw.src_is_f32 = false;
                        cw.tag_in = kTagSdScratch;
                        cw.offset_in = off_c_joined + static_cast<uint64_t>(T) * H * sizeof(uint16_t);
                        cw.tag_out = kTagSdScale2;
                        cw.offset_out = cnn_dst_rem + (is_c2 ? (static_cast<uint64_t>(H) * sizeof(float)) : 0ULL);
                        cw.emit_end_barrier = true; cw.barrier_msg_id = next_msg();
                        emit_cast_strided_4d_4core(cmd, cw);
                    }
                    nlc_src = off_c_joined;
                }
                for (uint32_t b = 0; b < B; ++b) {
                    Transpose2dBf16Config tc;
                    tc.rows = conv_L_in; tc.cols = H;
                    tc.tag_input = kTagSdScratch; tc.offset_input = nlc_src + static_cast<uint64_t>(b) * conv_in_frame_bytes;
                    tc.tag_output = kTagSdScratch; tc.offset_output = off_c_ncl_in + static_cast<uint64_t>(b) * conv_in_frame_bytes;
                    tc.emit_end_barrier = (b + 1u == B);
                    tc.barrier_msg_id = next_msg();
                    emit_transpose_2d_4core(cmd, tc);
                }
                AudioConv1dConfig cc = conv_proto;
                cc.has_bias = hb;
                cc.tag_in = kTagSdScratch; cc.offset_in = off_c_ncl_in;
                cc.tag_out = kTagSdScratch; cc.offset_out = off_c_ncl_out;
                cc.tag_scratch = kTagSdScratch;
                cc.offset_nlc_in = off_c_nlc_in; cc.offset_im2col = off_c_im2col; cc.offset_nlc_out = off_c_nlc_out;
                cc.tag_weight = kTagSdWeight; cc.offset_weight = w_rem + cw_off;
                cc.tag_bias = kTagSdAux; cc.offset_bias = cb_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = next_msg();
                emit_audio_conv1d_4core(cmd, cc);
                for (uint32_t b = 0; b < B; ++b) {
                    Transpose2dBf16Config tc;
                    tc.rows = H; tc.cols = T;
                    tc.tag_input = kTagSdScratch; tc.offset_input = off_c_ncl_out + static_cast<uint64_t>(b) * frame_bytes;
                    tc.tag_output = kTagSdScratch; tc.offset_output = dst_o + static_cast<uint64_t>(b) * frame_bytes;
                    tc.emit_end_barrier = (b + 1u == B);
                    tc.barrier_msg_id = next_msg();
                    emit_transpose_2d_4core(cmd, tc);
                }
            };
            emit_adaln_b(sp.norm3_rms, sp.norm3_eps, sp.norm3_w != nullptr, !sp.norm3_rms && sp.norm3_b != nullptr,
                         off_n3_w, off_n3_b, sp.conv_shift_idx, sp.conv_scale_idx,
                         kTagSdScratch, off_x1, kTagSdScratch, off_a);
            emit_conv_nlc(off_a, off_b, woff_c1, sp.conv1_b != nullptr, off_b_c1,
                          kTagSdScale, cnn_c1_in_rem, sp.cnn_c1_in, false);
            emit_norm_2d(M, H, sp.conv_norm_rms, sp.conv_norm_eps,
                         sp.conv_norm_w != nullptr, !sp.conv_norm_rms && sp.conv_norm_b != nullptr,
                         off_cln_w, off_cln_b, off_b, off_a);
            emit_sd_ext_unary_4core(cmd, M, H, kTagSdScratch, off_a, kTagSdScratch, off_b,
                                    SdGraphSegment::ElemKind::Mish, 0.0f);
            emit_conv_nlc(off_b, off_a, woff_c2, sp.conv2_b != nullptr, off_b_c2,
                          kTagSdScale3, cnn_c2_in_rem, sp.cnn_c2_in, true);
            emit_gres_b(sp.conv_gate_idx, sp.conv_gate_tanh,
                        kTagSdScratch, off_x1, kTagSdScratch, off_a, kTagSdScratch, off_x2);
            off_x_mlp_in = off_x2;
        }

        // 3. Sub-block 3: AdaLN -> FC1(fused post_act) -> FC2 -> GatedRes -> kTagSdOut
        emit_adaln_b(sp.norm2_rms, sp.norm2_eps, sp.norm2_w != nullptr, !sp.norm2_rms && sp.norm2_b != nullptr,
                     off_n2_w, off_n2_b, sp.mlp_shift_idx, sp.mlp_scale_idx,
                     kTagSdScratch, off_x_mlp_in, kTagSdScratch, off_a);
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = FFN;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_fc1;
            mm.has_bias = (sp.fc1_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_fc1;
            mm.post_act = (sp.mlp_act == UnaryActKind::GeluTanh) ? MatMulPostAct::GeluTanh
                        : (sp.mlp_act == UnaryActKind::GeluErf)  ? MatMulPostAct::GeluErf
                                                                  : MatMulPostAct::Silu;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = FFN; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_b;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_a;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_fc2;
            mm.has_bias = (sp.fc2_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_fc2;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }
        emit_gres_b(sp.mlp_gate_idx, sp.mlp_gate_tanh,
                    kTagSdScratch, off_x_mlp_in, kTagSdScratch, off_a, kTagSdOut, 0ULL);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (has_precomp_ada && ada_precomp_is_ion_f32) {
        req.inputs.push_back({ada_precomp_ion_base, make_tagged_addr(kTagSdIn2, 0), 0});
    } else {
        req.inputs.push_back({pool.resident_ion().device_addr() + c_base, make_tagged_addr(kTagSdIn2, 0), 0});
    }
    if (has_mask) {
        req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn3, 0), 0});
    }
    if (sp.has_att_cache) {
        req.inputs.push_back({att_k_in_base, make_tagged_addr(kTagSdIn4, 0), 0});
        req.inputs.push_back({att_v_in_base, make_tagged_addr(kTagSdWeight3, 0), 0});
    }
    if (sp.has_cnn_cache) {
        req.inputs.push_back({cnn_c1_in_base, make_tagged_addr(kTagSdScale, 0), 0});
        req.inputs.push_back({cnn_c2_in_base, make_tagged_addr(kTagSdScale3, 0), 0});
    }
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    if (sp.has_att_cache && !sp.att_writes.empty()) {
        req.outputs.push_back({att_dst_base, make_tagged_addr(kTagSdWeight2, 0), 0});
    }
    if (sp.has_cnn_cache && sp.has_cnn_write) {
        req.outputs.push_back({cnn_dst_base, make_tagged_addr(kTagSdScale2, 0), 0});
    }
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_post_ln_encoder_block() {
    if (!seg.post_ln_enc || !seg.input || !seg.output) return false;
    const auto& sp = *seg.post_ln_enc;
    const uint32_t B = seg.attn_batch;
    const uint32_t T = seg.attn_s_q;
    const uint32_t M = B * T;
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t H_q = seg.attn_n_heads;
    const uint32_t H_kv = seg.attn_n_kv_heads;
    const uint32_t D = seg.attn_head_dim;
    const uint32_t FFN = static_cast<uint32_t>(sp.fc1_w->ne[1]);
    if (B == 0 || B > 4u || T == 0 || H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0 ||
        H_q == 0 || H_kv != H_q || D == 0 || (D % 8u) != 0 || H_q * D != H) {
        return false;
    }

    // 1. Pack ALL 6 BF16 weight matrices into ONE persistent cached slab on kTagSdWeight!
    uint64_t w_cursor = 0;
    auto alloc_w = [&](size_t elems) -> uint64_t {
        const uint64_t off = w_cursor;
        w_cursor += align_up_sz(elems * sizeof(uint16_t), 256u);
        return off;
    };
    const uint64_t woff_q    = alloc_w(static_cast<size_t>(H) * H);
    const uint64_t woff_k    = alloc_w(static_cast<size_t>(H) * H);
    const uint64_t woff_v    = alloc_w(static_cast<size_t>(H) * H);
    const uint64_t woff_proj = alloc_w(static_cast<size_t>(H) * H);
    const uint64_t woff_fc1  = alloc_w(static_cast<size_t>(FFN) * H);
    const uint64_t woff_fc2  = alloc_w(static_cast<size_t>(H) * FFN);

    const ggml_tensor* w_list[] = {sp.w_q, sp.w_k, sp.w_v, sp.w_proj, sp.fc1_w, sp.fc2_w};
    ggml_backend_buffer_t w_owner = sp.w_q->buffer;
    uint64_t w_key = hash_mix(0x90571E01ULL, (static_cast<uint64_t>(H) << 32) | FFN);
    for (const ggml_tensor* wt : w_list) {
        const ggml_tensor* wb = wt;
        while (wb->view_src) wb = wb->view_src;
        w_key = hash_mix(w_key, reinterpret_cast<uintptr_t>(wt->data) ^
                                    (reinterpret_cast<uintptr_t>(wb->buffer) * 0x9e3779b97f4a7c15ULL));
    }
    auto w_slab = st.get_or_pack_bf16_slab(*rt, w_key, w_owner, static_cast<size_t>(w_cursor), mmap,
        [&](uint16_t* dst) {
            SdRuntimeState::pack_linear_bf16_into(sp.w_q,    H,   H,   mmap, dst + woff_q    / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.w_k,    H,   H,   mmap, dst + woff_k    / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.w_v,    H,   H,   mmap, dst + woff_v    / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.w_proj, H,   H,   mmap, dst + woff_proj / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.fc1_w,  FFN, H,   mmap, dst + woff_fc1  / 2u);
            SdRuntimeState::pack_linear_bf16_into(sp.fc2_w,  H,   FFN, mmap, dst + woff_fc2  / 2u);
        });
    if (!w_slab.ion) return false;
    const uint64_t w_base = w_slab.ion->device_addr() + (w_slab.arena_off & ~255ULL);
    const uint64_t w_rem = w_slab.arena_off & 255ULL;

    // 2. Ensure resident input x_in [M, H]
    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    // 3. Plan scratch (disjoint layout: q/a, k, v, h1, ffn, k_s, v_s)
    const bool has_mask = (seg.attn_mask != nullptr);
    const bool mask_per_batch = has_mask && seg.attn_mask_per_batch && B > 1u &&
                                ((seg.attn_mask->ne[2] == static_cast<int64_t>(B) && seg.attn_mask->ne[3] == 1) ||
                                 (seg.attn_mask->ne[2] == 1 && seg.attn_mask->ne[3] == static_cast<int64_t>(B)));
    const auto sp_attn = plan_joint_attention_scratch(T, T, H_kv, D, has_mask);
    const size_t h_bytes   = align_up_sz(static_cast<size_t>(M) * H * 2u, 256u);
    const size_t ffn_bytes = align_up_sz(static_cast<size_t>(M) * FFN * 2u, 256u);
    const uint64_t off_h1  = 0ULL;
    const uint64_t off_a   = off_h1 + h_bytes;
    const uint64_t off_b   = off_a  + std::max(h_bytes, ffn_bytes);
    const uint64_t off_k   = off_b  + h_bytes;
    const uint64_t off_v   = off_k  + h_bytes;
    const uint64_t off_k_s = off_v  + h_bytes;
    const uint64_t off_v_s = off_k_s + sp_attn.k_scratch_bytes;
    const uint64_t total_scratch = off_v_s + sp_attn.v_scratch_bytes;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(total_scratch, 4096u)));

    // 4. Stage optional attention mask on kTagSdIn3 (before alloc_output!)
    const uint64_t tmask_bytes = align_up_sz(static_cast<size_t>(sp_attn.b_kv) * sizeof(float), 256u);
    const uint64_t mask_plane_bytes = align_up_sz(static_cast<size_t>(T) * sp_attn.s_kv_pad * sizeof(float), 256u);
    const uint32_t tail_valid = ((T % sp_attn.b_kv) == 0u) ? sp_attn.b_kv : (T % sp_attn.b_kv);
    uint64_t mask_dev_addr = 0;
    if (has_mask) {
        const uint32_t m_batches = mask_per_batch ? B : 1u;
        pool.prepare_cpu_read(seg.attn_mask);
        auto m_f32 = fetch_tensor_as_f32_flat(seg.attn_mask);
        const size_t m_cols = static_cast<size_t>(seg.attn_mask->ne[0]);
        const size_t m_rows = static_cast<size_t>(seg.attn_mask->ne[1]);
        const size_t tm_f32 = static_cast<size_t>(tmask_bytes / sizeof(float));
        const size_t plane_f32 = static_cast<size_t>(mask_plane_bytes / sizeof(float));
        std::vector<float> packed_mask(tm_f32 + static_cast<size_t>(m_batches) * plane_f32, -1e9f);
        for (uint32_t c = 0; c < tail_valid; ++c) packed_mask[c] = 0.0f;
        for (uint32_t mb = 0; mb < m_batches; ++mb) {
            for (uint32_t iq = 0; iq < T; ++iq) {
                float* dst = packed_mask.data() + tm_f32 + static_cast<size_t>(mb) * plane_f32 +
                             static_cast<size_t>(iq) * sp_attn.s_kv_pad;
                const float* mr = m_f32.data() + (static_cast<size_t>(mb) * m_rows + (iq % m_rows)) * m_cols;
                for (uint32_t ik = 0; ik < T; ++ik) {
                    const float mv = (ik < m_cols) ? mr[ik] : -1e9f;
                    dst[ik] = (!std::isfinite(mv) || mv < -1e8f) ? -1e9f : mv;
                }
            }
        }
        const uint64_t mb_off = pool.alloc_aux(packed_mask.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), mb_off, packed_mask.data(), packed_mask.size(), mmap);
        mask_dev_addr = pool.aux_ion().device_addr() + mb_off;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    // 5. Pack ALL static F32 vectors (biases + LN1/LN2 weights + tail_mask) into ONE cached slab on kTagSdAux!
    uint64_t aux_cursor = 0;
    auto alloc_aux_slot = [&](bool present, size_t elems) -> uint64_t {
        if (!present) return 0ULL;
        const uint64_t off = aux_cursor;
        aux_cursor += align_up_sz(elems * sizeof(float), 256u);
        return off;
    };
    const uint64_t off_b_q    = alloc_aux_slot(sp.b_q != nullptr, H);
    const uint64_t off_b_k    = alloc_aux_slot(sp.b_k != nullptr, H);
    const uint64_t off_b_v    = alloc_aux_slot(sp.b_v != nullptr, H);
    const uint64_t off_tmask  = alloc_aux_slot(true, sp_attn.b_kv);
    const uint64_t off_b_proj = alloc_aux_slot(sp.b_proj != nullptr, H);
    const uint64_t off_n1_w   = alloc_aux_slot(sp.norm1_w != nullptr, H);
    const uint64_t off_n1_b   = alloc_aux_slot(!sp.norm1_rms && sp.norm1_b != nullptr, H);
    const uint64_t off_b_fc1  = alloc_aux_slot(sp.fc1_b != nullptr, FFN);
    const uint64_t off_b_fc2  = alloc_aux_slot(sp.fc2_b != nullptr, H);
    const uint64_t off_n2_w   = alloc_aux_slot(sp.norm2_w != nullptr, H);
    const uint64_t off_n2_b   = alloc_aux_slot(!sp.norm2_rms && sp.norm2_b != nullptr, H);

    auto build_aux_slab = [&]() -> std::vector<float> {
        std::vector<float> slab(static_cast<size_t>(aux_cursor / sizeof(float)), 0.0f);
        auto put = [&](bool present, uint64_t byte_off, const ggml_tensor* t, size_t n) {
            if (!present || !t) return;
            auto v = fetch_tensor_as_f32_flat(t);
            std::memcpy(slab.data() + (byte_off / sizeof(float)), v.data(), std::min(v.size(), n) * sizeof(float));
        };
        put(sp.b_q != nullptr, off_b_q, sp.b_q, H);
        put(sp.b_k != nullptr, off_b_k, sp.b_k, H);
        put(sp.b_v != nullptr, off_b_v, sp.b_v, H);
        float* tm = slab.data() + (off_tmask / sizeof(float));
        for (uint32_t c = tail_valid; c < sp_attn.b_kv; ++c) tm[c] = -1e9f;
        put(sp.b_proj != nullptr, off_b_proj, sp.b_proj, H);
        put(sp.norm1_w != nullptr, off_n1_w, sp.norm1_w, H);
        put(!sp.norm1_rms && sp.norm1_b != nullptr, off_n1_b, sp.norm1_b, H);
        put(sp.fc1_b != nullptr, off_b_fc1, sp.fc1_b, FFN);
        put(sp.fc2_b != nullptr, off_b_fc2, sp.fc2_b, H);
        put(sp.norm2_w != nullptr, off_n2_w, sp.norm2_w, H);
        put(!sp.norm2_rms && sp.norm2_b != nullptr, off_n2_b, sp.norm2_b, H);
        return slab;
    };

    const ggml_tensor* static_ts[] = {
        sp.b_q, sp.b_k, sp.b_v, sp.b_proj, sp.norm1_w, sp.norm1_b,
        sp.fc1_b, sp.fc2_b, sp.norm2_w, sp.norm2_b,
    };
    bool all_static = is_static_weight_tensor(sp.w_q);
    uint64_t aux_key = hash_mix(0x90571E02ULL, (static_cast<uint64_t>(T) << 32) | H);
    aux_key = hash_mix(aux_key, (static_cast<uint64_t>(sp_attn.b_kv) << 16) | tail_valid);
    for (const ggml_tensor* t : static_ts) {
        if (!t) { aux_key = hash_mix(aux_key, 0ULL); continue; }
        if (!is_static_weight_tensor(t)) all_static = false;
        const ggml_tensor* base = t;
        while (base->view_src) base = base->view_src;
        if (all_static && w_owner && base->buffer != w_owner) all_static = false;
        aux_key = hash_mix(aux_key, reinterpret_cast<uintptr_t>(t->data) ^
                                        (reinterpret_cast<uintptr_t>(base->buffer) * 0x9e3779b97f4a7c15ULL));
    }
    uint64_t aux_dev_addr = 0;
    if (!all_static ||
        !st.get_or_stage_static_f32_vec(*rt, aux_key, w_owner, build_aux_slab, mmap, aux_dev_addr)) {
        auto slab = build_aux_slab();
        const uint64_t ab = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), ab, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + ab;
    }

    // 6. Compile ONE shared StaticProgram across all identical Post-LN encoder layers!
    uint64_t flags = (sp.b_q ? 1ULL : 0ULL) | (sp.b_k ? 2ULL : 0ULL) | (sp.b_v ? 4ULL : 0ULL) |
                     (sp.b_proj ? 8ULL : 0ULL) | (sp.norm1_rms ? 16ULL : 0ULL) |
                     (sp.norm1_w ? 32ULL : 0ULL) | (sp.norm1_b ? 64ULL : 0ULL) |
                     (sp.fc1_b ? 128ULL : 0ULL) | (sp.fc2_b ? 256ULL : 0ULL) |
                     (sp.norm2_rms ? 512ULL : 0ULL) | (sp.norm2_w ? 1024ULL : 0ULL) |
                     (sp.norm2_b ? 2048ULL : 0ULL) | (has_mask ? 4096ULL : 0ULL) |
                     (mask_per_batch ? 8192ULL : 0ULL) | (static_cast<uint64_t>(sp.mlp_act) << 16);

    uint64_t pk = hash_mix(0x90571E03ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(B) << 48) | (static_cast<uint64_t>(T) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(FFN) << 32) | (static_cast<uint64_t>(H_q) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(sd_f32_bits(sp.norm1_eps)) << 32) | sd_f32_bits(sp.norm2_eps));
    pk = hash_mix(pk, sd_f32_bits(seg.attn_scale));
    pk = hash_mix(pk, flags);
    pk = hash_mix(pk, in_rem | (w_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x18;
        auto next_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        const uint64_t frame_bytes = static_cast<uint64_t>(T) * H * sizeof(uint16_t);

        // 1. Q, K, V projections from kTagSdIn -> Scratch[off_b, off_k, off_v]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = H;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_weight = kTagSdWeight; mm.tag_bias = kTagSdAux;
            mm.tag_output = kTagSdScratch; mm.emit_barriers = false;

            mm.offset_weight = w_rem + woff_q; mm.offset_output = off_b;
            mm.has_bias = (sp.b_q != nullptr); mm.offset_bias = off_b_q;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());

            mm.offset_weight = w_rem + woff_k; mm.offset_output = off_k;
            mm.has_bias = (sp.b_k != nullptr); mm.offset_bias = off_b_k;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());

            mm.offset_weight = w_rem + woff_v; mm.offset_output = off_v;
            mm.has_bias = (sp.b_v != nullptr); mm.offset_bias = off_b_v;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 2. JointAttention (per batch) -> Scratch[off_a]
        for (uint32_t b = 0; b < B; ++b) {
            JointAttentionConfig ac;
            ac.S_q = T; ac.S_kv = T;
            ac.n_heads = H_q; ac.n_kv_heads = H_kv;
            ac.head_dim = D; ac.rot_dim = D;
            ac.attn_scale = seg.attn_scale;
            ac.has_qk_norm = false; ac.apply_rope = false;
            ac.has_attn_mask = has_mask;
            ac.q_row_stride = H; ac.k_row_stride = H; ac.v_row_stride = H;
            ac.q_head_stride = D; ac.k_head_stride = D; ac.v_head_stride = D;
            ac.out_row_stride = H;
            ac.tag_act = kTagSdScratch;
            ac.tag_q = kTagSdScratch; ac.offset_q = off_b + static_cast<uint64_t>(b) * frame_bytes;
            ac.tag_k = kTagSdScratch; ac.offset_k = off_k + static_cast<uint64_t>(b) * frame_bytes;
            ac.tag_v = kTagSdScratch; ac.offset_v = off_v + static_cast<uint64_t>(b) * frame_bytes;
            ac.tag_out = kTagSdScratch; ac.offset_out = off_a + static_cast<uint64_t>(b) * frame_bytes;
            ac.offset_k_scratch = off_k_s; ac.offset_v_scratch = off_v_s;
            if (has_mask) {
                ac.tag_dynamic = kTagSdIn3;
                ac.offset_tail_mask = 0ULL;
                ac.offset_attn_mask = tmask_bytes + (mask_per_batch ? (static_cast<uint64_t>(b) * mask_plane_bytes) : 0ULL);
            } else {
                ac.tag_dynamic = kTagSdAux;
                ac.offset_tail_mask = off_tmask;
            }
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = next_msg();
            (void)next_msg();
            emit_joint_attention_4core(cmd, ac);
        }

        // 3. OutProj + fused residual (kTagSdIn) -> Scratch[off_b]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_proj;
            mm.has_bias = (sp.b_proj != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_proj;
            mm.fuse_residual = true; mm.tag_residual = kTagSdIn; mm.offset_residual = in_rem;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 4. LN1: Scratch[off_b] -> Scratch[off_h1]
        {
            AdaLnZeroConfig ac;
            ac.M = M; ac.hidden = H; ac.eps = sp.norm1_eps;
            ac.norm_kind = sp.norm1_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
            ac.has_weight = (sp.norm1_w != nullptr);
            ac.has_bias = (!sp.norm1_rms && sp.norm1_b != nullptr);
            ac.has_scale = false; ac.has_shift = false;
            ac.tag_input = kTagSdScratch; ac.offset_input = off_b;
            ac.tag_output = kTagSdScratch; ac.offset_output = off_h1;
            ac.tag_weight = kTagSdAux; ac.offset_weight = off_n1_w;
            ac.tag_bias = kTagSdAux; ac.offset_bias = off_n1_b;
            ac.emit_end_barrier = true; ac.barrier_msg_id = next_msg();
            emit_adaln_zero_4core(cmd, ac);
        }

        // 5. FC1 + fused post_act: Scratch[off_h1] -> Scratch[off_a]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = FFN;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_h1;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_a;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_fc1;
            mm.has_bias = (sp.fc1_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_fc1;
            mm.post_act = (sp.mlp_act == UnaryActKind::GeluTanh) ? MatMulPostAct::GeluTanh
                        : (sp.mlp_act == UnaryActKind::GeluErf)  ? MatMulPostAct::GeluErf
                        : (sp.mlp_act == UnaryActKind::Relu)     ? MatMulPostAct::Relu
                                                                  : MatMulPostAct::Silu;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 6. FC2 + fused residual (Scratch[off_h1]) -> Scratch[off_b]
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = FFN; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woff_fc2;
            mm.has_bias = (sp.fc2_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = off_b_fc2;
            mm.fuse_residual = true; mm.tag_residual = kTagSdScratch; mm.offset_residual = off_h1;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 7. LN2: Scratch[off_b] -> kTagSdOut
        {
            AdaLnZeroConfig ac;
            ac.M = M; ac.hidden = H; ac.eps = sp.norm2_eps;
            ac.norm_kind = sp.norm2_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
            ac.has_weight = (sp.norm2_w != nullptr);
            ac.has_bias = (!sp.norm2_rms && sp.norm2_b != nullptr);
            ac.has_scale = false; ac.has_shift = false;
            ac.tag_input = kTagSdScratch; ac.offset_input = off_b;
            ac.tag_output = kTagSdOut; ac.offset_output = 0ULL;
            ac.tag_weight = kTagSdAux; ac.offset_weight = off_n2_w;
            ac.tag_bias = kTagSdAux; ac.offset_bias = off_n2_b;
            ac.emit_end_barrier = true; ac.barrier_msg_id = next_msg();
            emit_adaln_zero_4core(cmd, ac);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (has_mask) {
        req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn3, 0), 0});
    }
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_adaln_mlp_stack() {
    if (!seg.adaln_mlp_stack || !seg.input || !seg.output || seg.adaln_mlp_stack->layers.empty()) return false;
    const auto& sp = *seg.adaln_mlp_stack;
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const size_t K_layers = sp.layers.size();
    if (M == 0 || H == 0 || (H % 16u) != 0 || !sp.cond_in) return false;

    // 1. Pack ALL K_layers BF16 weights (W_ada, W_fc1, W_fc2) into ONE cached slab on kTagSdWeight!
    struct LayerWOff { uint64_t ada = 0, fc1 = 0, fc2 = 0; uint32_t ffn = 0; };
    std::vector<LayerWOff> woffs(K_layers);
    uint64_t w_cursor = 0;
    auto alloc_w = [&](size_t elems) -> uint64_t {
        const uint64_t off = w_cursor;
        w_cursor += align_up_sz(elems * sizeof(uint16_t), 256u);
        return off;
    };
    ggml_backend_buffer_t w_owner = sp.layers[0].ada_w->buffer;
    uint64_t w_key = hash_mix(0xAD41A001ULL, (static_cast<uint64_t>(K_layers) << 32) | H);
    uint32_t max_ffn = 0;
    for (size_t l = 0; l < K_layers; ++l) {
        const auto& ly = sp.layers[l];
        const uint32_t FFN = static_cast<uint32_t>(ly.fc1_w->ne[1]);
        if (FFN == 0 || (FFN % 16u) != 0) return false;
        max_ffn = std::max(max_ffn, FFN);
        woffs[l].ffn = FFN;
        woffs[l].ada = alloc_w(static_cast<size_t>(3u * H) * H);
        woffs[l].fc1 = alloc_w(static_cast<size_t>(FFN) * H);
        woffs[l].fc2 = alloc_w(static_cast<size_t>(H) * FFN);
        for (const ggml_tensor* wt : {ly.ada_w, ly.fc1_w, ly.fc2_w}) {
            const ggml_tensor* wb = wt;
            while (wb->view_src) wb = wb->view_src;
            w_key = hash_mix(w_key, reinterpret_cast<uintptr_t>(wt->data) ^
                                        (reinterpret_cast<uintptr_t>(wb->buffer) * 0x9e3779b97f4a7c15ULL));
        }
    }
    auto w_slab = st.get_or_pack_bf16_slab(*rt, w_key, w_owner, static_cast<size_t>(w_cursor), mmap,
        [&](uint16_t* dst) {
            for (size_t l = 0; l < K_layers; ++l) {
                const auto& ly = sp.layers[l];
                SdRuntimeState::pack_linear_bf16_into(ly.ada_w, 3u * H, H, mmap, dst + woffs[l].ada / 2u);
                SdRuntimeState::pack_linear_bf16_into(ly.fc1_w, woffs[l].ffn, H, mmap, dst + woffs[l].fc1 / 2u);
                SdRuntimeState::pack_linear_bf16_into(ly.fc2_w, H, woffs[l].ffn, mmap, dst + woffs[l].fc2 / 2u);
            }
        });
    if (!w_slab.ion) return false;
    const uint64_t w_base = w_slab.ion->device_addr() + (w_slab.arena_off & ~255ULL);
    const uint64_t w_rem = w_slab.arena_off & 255ULL;

    // 2. Ensure resident inputs x_in [M, H] and cond_in [M, H]
    uint64_t in_off = 0, c_off = 0;
    size_t in_el = 0, c_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    if (!pool.ensure_input_bf16(sp.cond_in, c_off, c_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t c_base  = c_off  & ~255ULL, c_rem  = c_off  & 255ULL;

    // 3. Scratch layout (disjoint ping-pong: ada[3H], x_cur[H], x_nxt[H], mod[H], ffn[max_ffn])
    const size_t h_bytes   = align_up_sz(static_cast<size_t>(M) * H * 2u, 256u);
    const size_t ada_bytes = align_up_sz(static_cast<size_t>(M) * 3u * H * 2u, 256u);
    const size_t ffn_bytes = align_up_sz(static_cast<size_t>(M) * max_ffn * 2u, 256u);
    const uint64_t off_ada = 0ULL;
    const uint64_t off_x0  = off_ada + ada_bytes;
    const uint64_t off_x1  = off_x0  + h_bytes;
    const uint64_t off_mod = off_x1  + h_bytes;
    const uint64_t off_ffn = off_mod + h_bytes;
    const uint64_t total_scratch = off_ffn + ffn_bytes;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(total_scratch, 4096u)));

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    // 4. Pack ALL static F32 vectors across K_layers into ONE cached slab on kTagSdAux!
    struct LayerAuxOff { uint64_t b_ada = 0, nw = 0, nb = 0, b_fc1 = 0, b_fc2 = 0; };
    std::vector<LayerAuxOff> aoffs(K_layers);
    uint64_t aux_cursor = 0;
    auto alloc_aux_slot = [&](bool present, size_t elems) -> uint64_t {
        if (!present) return 0ULL;
        const uint64_t off = aux_cursor;
        aux_cursor += align_up_sz(elems * sizeof(float), 256u);
        return off;
    };
    bool all_static = is_static_weight_tensor(sp.layers[0].ada_w);
    uint64_t aux_key = hash_mix(0xAD41A002ULL, (static_cast<uint64_t>(K_layers) << 32) | H);
    for (size_t l = 0; l < K_layers; ++l) {
        const auto& ly = sp.layers[l];
        aoffs[l].b_ada = alloc_aux_slot(ly.ada_b != nullptr, 3u * H);
        aoffs[l].nw    = alloc_aux_slot(ly.norm_w != nullptr, H);
        aoffs[l].nb    = alloc_aux_slot(!ly.norm_rms && ly.norm_b != nullptr, H);
        aoffs[l].b_fc1 = alloc_aux_slot(ly.fc1_b != nullptr, woffs[l].ffn);
        aoffs[l].b_fc2 = alloc_aux_slot(ly.fc2_b != nullptr, H);
        for (const ggml_tensor* t : {ly.ada_b, ly.norm_w, ly.norm_b, ly.fc1_b, ly.fc2_b}) {
            if (!t) { aux_key = hash_mix(aux_key, 0ULL); continue; }
            if (!is_static_weight_tensor(t)) all_static = false;
            const ggml_tensor* base = t;
            while (base->view_src) base = base->view_src;
            if (all_static && w_owner && base->buffer != w_owner) all_static = false;
            aux_key = hash_mix(aux_key, reinterpret_cast<uintptr_t>(t->data) ^
                                            (reinterpret_cast<uintptr_t>(base->buffer) * 0x9e3779b97f4a7c15ULL));
        }
    }
    auto build_aux_slab = [&]() -> std::vector<float> {
        std::vector<float> slab(static_cast<size_t>(std::max<uint64_t>(aux_cursor, 256u) / sizeof(float)), 0.0f);
        auto put = [&](bool present, uint64_t byte_off, const ggml_tensor* t, size_t n) {
            if (!present || !t) return;
            auto v = fetch_tensor_as_f32_flat(t);
            std::memcpy(slab.data() + (byte_off / sizeof(float)), v.data(), std::min(v.size(), n) * sizeof(float));
        };
        for (size_t l = 0; l < K_layers; ++l) {
            const auto& ly = sp.layers[l];
            put(ly.ada_b != nullptr, aoffs[l].b_ada, ly.ada_b, 3u * H);
            put(ly.norm_w != nullptr, aoffs[l].nw, ly.norm_w, H);
            put(!ly.norm_rms && ly.norm_b != nullptr, aoffs[l].nb, ly.norm_b, H);
            put(ly.fc1_b != nullptr, aoffs[l].b_fc1, ly.fc1_b, woffs[l].ffn);
            put(ly.fc2_b != nullptr, aoffs[l].b_fc2, ly.fc2_b, H);
        }
        return slab;
    };
    uint64_t aux_dev_addr = 0;
    if (!all_static ||
        !st.get_or_stage_static_f32_vec(*rt, aux_key, w_owner, build_aux_slab, mmap, aux_dev_addr)) {
        auto slab = build_aux_slab();
        const uint64_t ab = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), ab, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + ab;
    }

    // 5. Compile ONE shared StaticProgram across identical stacks (e.g. all 4 Euler steps)!
    uint64_t pk = hash_mix(0xAD41A003ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(K_layers) << 40) | (static_cast<uint64_t>(M) << 20) | H);
    pk = hash_mix(pk, in_rem | (c_rem << 8) | (w_rem << 16));
    for (size_t l = 0; l < K_layers; ++l) {
        const auto& ly = sp.layers[l];
        uint64_t lf = (ly.ada_b ? 1ULL : 0ULL) | (ly.norm_rms ? 2ULL : 0ULL) |
                      (ly.norm_w ? 4ULL : 0ULL) | (ly.norm_b ? 8ULL : 0ULL) |
                      (ly.fc1_b ? 16ULL : 0ULL) | (ly.fc2_b ? 32ULL : 0ULL) |
                      (static_cast<uint64_t>(ly.shift_idx) << 8) |
                      (static_cast<uint64_t>(ly.scale_idx) << 12) |
                      (static_cast<uint64_t>(ly.gate_idx) << 16) |
                      (static_cast<uint64_t>(ly.mlp_act) << 20) |
                      (static_cast<uint64_t>(woffs[l].ffn) << 32);
        pk = hash_mix(pk, lf);
        pk = hash_mix(pk, sd_f32_bits(ly.norm_eps));
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x18;
        auto next_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        for (size_t l = 0; l < K_layers; ++l) {
            const auto& ly = sp.layers[l];
            const uint8_t x_in_tag = (l == 0) ? kTagSdIn : kTagSdScratch;
            const uint64_t x_in_off = (l == 0) ? in_rem : ((l & 1u) ? off_x0 : off_x1);
            const uint8_t x_out_tag = (l + 1u == K_layers) ? kTagSdOut : kTagSdScratch;
            const uint64_t x_out_off = (l + 1u == K_layers) ? 0ULL : ((l & 1u) ? off_x1 : off_x0);

            // a. ada = cond_in @ W_ada + b_ada -> Scratch[off_ada]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = H; mm.N = 3u * H;
                mm.tag_input = kTagSdIn2; mm.offset_input = c_rem;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_ada;
                mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woffs[l].ada;
                mm.has_bias = (ly.ada_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = aoffs[l].b_ada;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }
            // b. AdaLN: Norm(x_in) * (1 + scale) + shift -> Scratch[off_mod]
            {
                AdaLnZeroConfig ac;
                ac.M = M; ac.hidden = H; ac.eps = ly.norm_eps;
                ac.norm_kind = ly.norm_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
                ac.has_weight = (ly.norm_w != nullptr);
                ac.has_bias = (!ly.norm_rms && ly.norm_b != nullptr);
                ac.has_scale = true; ac.has_shift = true;
                ac.per_token_mod = (M > 1u);
                ac.mod_is_fp32 = false;
                ac.tag_input = x_in_tag; ac.offset_input = x_in_off;
                ac.tag_output = kTagSdScratch; ac.offset_output = off_mod;
                ac.tag_weight = kTagSdAux; ac.offset_weight = aoffs[l].nw;
                ac.tag_bias = kTagSdAux; ac.offset_bias = aoffs[l].nb;
                ac.tag_mod = kTagSdScratch;
                ac.offset_scale = off_ada + static_cast<uint64_t>(ly.scale_idx) * H * sizeof(uint16_t);
                ac.offset_shift = off_ada + static_cast<uint64_t>(ly.shift_idx) * H * sizeof(uint16_t);
                ac.emit_end_barrier = true; ac.barrier_msg_id = next_msg();
                emit_adaln_zero_4core(cmd, ac);
            }
            // c. FC1 + fused post_act: Scratch[off_mod] -> Scratch[off_ffn]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = H; mm.N = woffs[l].ffn;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_mod;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_ffn;
                mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woffs[l].fc1;
                mm.has_bias = (ly.fc1_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = aoffs[l].b_fc1;
                mm.post_act = (ly.mlp_act == UnaryActKind::GeluTanh) ? MatMulPostAct::GeluTanh
                            : (ly.mlp_act == UnaryActKind::GeluErf)  ? MatMulPostAct::GeluErf
                            : (ly.mlp_act == UnaryActKind::Relu)     ? MatMulPostAct::Relu
                                                                      : MatMulPostAct::Silu;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }
            // d. FC2: Scratch[off_ffn] -> Scratch[off_mod]
            {
                Bf16MatMulConfig mm;
                mm.M = M; mm.K = woffs[l].ffn; mm.N = H;
                mm.tag_input = kTagSdScratch; mm.offset_input = off_ffn;
                mm.tag_output = kTagSdScratch; mm.offset_output = off_mod;
                mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem + woffs[l].fc2;
                mm.has_bias = (ly.fc2_b != nullptr); mm.tag_bias = kTagSdAux; mm.offset_bias = aoffs[l].b_fc2;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }
            // e. GatedResidual: x_in + gate * Scratch[off_mod] -> x_out
            {
                GatedResidualConfig gr;
                gr.M = M; gr.hidden = H;
                gr.per_token_gate = (M > 1u);
                gr.gate_is_fp32 = false;
                gr.apply_tanh = false;
                gr.tag_residual = x_in_tag; gr.offset_residual = x_in_off;
                gr.tag_x = kTagSdScratch; gr.offset_x = off_mod;
                gr.tag_gate = kTagSdScratch;
                gr.offset_gate = off_ada + static_cast<uint64_t>(ly.gate_idx) * H * sizeof(uint16_t);
                gr.tag_output = x_out_tag; gr.offset_output = x_out_off;
                gr.emit_end_barrier = true; gr.barrier_msg_id = next_msg();
                emit_gated_residual_4core(cmd, gr);
            }
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + c_base, make_tagged_addr(kTagSdIn2, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::fused_norm_mlp_res() {
    if (!seg.input || !seg.output || !seg.weight || !seg.weight2) return false;
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t FFN = static_cast<uint32_t>(seg.weight->ne[1]);
    if (M == 0 || H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0) return false;

    auto wb1 = st.bind_or_pack_linear_bf16(*rt, seg.weight, FFN, H, mmap);
    auto wb2 = st.bind_or_pack_linear_bf16(*rt, seg.weight2, H, FFN, mmap);
    if (!wb1.valid() || wb1.n_pad != FFN || wb1.k_pad != H ||
        !wb2.valid() || wb2.n_pad != H || wb2.k_pad != FFN) {
        return false;
    }

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    const size_t h_bytes = align_up_sz(static_cast<size_t>(M) * H * 2u, 256u);
    const size_t ffn_bytes = align_up_sz(static_cast<size_t>(M) * FFN * 2u, 256u);
    const uint64_t off_a = 0ULL;
    const uint64_t off_b = h_bytes;
    auto& scratch = pool.scratch_ion(std::max<size_t>(h_bytes + ffn_bytes, 4096u));
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(M) * H);

    const bool has_nw = (seg.norm_w != nullptr);
    const bool has_nb = (!seg.norm_rms && seg.norm_b != nullptr);
    const bool has_b1 = (seg.bias != nullptr);
    const bool has_b2 = (seg.bias2 != nullptr);

    uint64_t acur = 0;
    auto aslot = [&](bool p, size_t n) -> uint64_t {
        if (!p) return 0ULL;
        uint64_t o = acur;
        acur += align_up_sz(n * sizeof(float), 256u);
        return o;
    };
    const uint64_t off_nw = aslot(has_nw, H);
    const uint64_t off_nb = aslot(has_nb, H);
    const uint64_t off_b1 = aslot(has_b1, FFN);
    const uint64_t off_b2 = aslot(has_b2, H);

    uint64_t aux_dev_addr = 0;
    if (acur > 0) {
        auto build_aux = [&]() -> std::vector<float> {
            std::vector<float> s(static_cast<size_t>(acur / sizeof(float)), 0.0f);
            auto put = [&](bool p, uint64_t o, const ggml_tensor* t, size_t n) {
                if (!p || !t) return;
                auto v = fetch_tensor_as_f32_flat(t);
                std::memcpy(s.data() + (o / sizeof(float)), v.data(), std::min(v.size(), n) * sizeof(float));
            };
            put(has_nw, off_nw, seg.norm_w, H);
            put(has_nb, off_nb, seg.norm_b, H);
            put(has_b1, off_b1, seg.bias, FFN);
            put(has_b2, off_b2, seg.bias2, H);
            return s;
        };
        const ggml_tensor* ts[] = { has_nw ? seg.norm_w : nullptr, has_nb ? seg.norm_b : nullptr,
                                    has_b1 ? seg.bias : nullptr, has_b2 ? seg.bias2 : nullptr };
        bool all_st = is_static_weight_tensor(seg.weight);
        ggml_backend_buffer_t obuf = all_st ? seg.weight->buffer : nullptr;
        uint64_t akey = hash_mix(0x4E4D4C50ULL, (static_cast<uint64_t>(H) << 32) | FFN);
        for (const ggml_tensor* t : ts) {
            if (!t) { akey = hash_mix(akey, 0ULL); continue; }
            if (!is_static_weight_tensor(t)) all_st = false;
            const ggml_tensor* base = t;
            while (base->view_src) base = base->view_src;
            if (all_st && obuf && base->buffer != obuf) all_st = false;
            akey = hash_mix(akey, reinterpret_cast<uintptr_t>(t->data) ^
                                      (reinterpret_cast<uintptr_t>(base->buffer) * 0x9e3779b97f4a7c15ULL));
        }
        if (!all_st || !st.get_or_stage_static_f32_vec(*rt, akey, obuf, build_aux, mmap, aux_dev_addr)) {
            auto s = build_aux();
            const uint64_t ab = pool.alloc_aux(s.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), ab, s.data(), s.size(), mmap);
            aux_dev_addr = pool.aux_ion().device_addr() + ab;
        }
    }

    uint64_t pk = hash_mix(0x4E4D4C51ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(FFN) << 32) | sd_f32_bits(seg.eps));
    pk = hash_mix(pk, (seg.norm_rms ? 1ULL : 0ULL) | (has_nw ? 2ULL : 0ULL) | (has_nb ? 4ULL : 0ULL) |
                          (has_b1 ? 8ULL : 0ULL) | (has_b2 ? 16ULL : 0ULL) |
                          (static_cast<uint64_t>(seg.elem_unary) << 8) |
                          (in_rem << 16) | (wb1.rem_bytes << 24) | (wb2.rem_bytes << 32));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (seg.norm_rms) {
            RmsNormConfig rn;
            rn.M = M; rn.hidden = H; rn.eps = seg.eps; rn.has_weight = has_nw;
            rn.tag_input = kTagSdIn; rn.offset_input = in_rem;
            rn.tag_weight = kTagSdAux; rn.offset_weight = off_nw;
            rn.tag_output = kTagSdScratch; rn.offset_output = off_a;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true; rn.barrier_msg_id = 0x19;
            emit_rmsnorm_4core(cmd, rn);
        } else if (has_nw) {
            LayerNormConfig ln;
            ln.M = M; ln.hidden = H; ln.eps = seg.eps; ln.has_bias = has_nb;
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_weight = kTagSdAux; ln.offset_weight = off_nw;
            ln.tag_bias = kTagSdAux; ln.offset_bias = off_nb;
            ln.tag_output = kTagSdScratch; ln.offset_output = off_a;
            ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true; ln.barrier_msg_id = 0x19;
            emit_layernorm_4core(cmd, ln);
        } else {
            AdaLnZeroConfig ln;
            ln.M = M; ln.hidden = H; ln.eps = seg.eps;
            ln.norm_kind = DiffusionNormKind::LayerNorm;
            ln.has_weight = false; ln.has_bias = has_nb;
            ln.has_scale = false; ln.has_shift = false;
            ln.tag_input = kTagSdIn; ln.offset_input = in_rem;
            ln.tag_bias = kTagSdAux; ln.offset_bias = off_nb;
            ln.tag_output = kTagSdScratch; ln.offset_output = off_a;
            ln.weight_role = PatchRole::None; ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true; ln.barrier_msg_id = 0x19;
            emit_adaln_zero_4core(cmd, ln);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = H; mm.N = FFN;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_a;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_b;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = wb1.rem_bytes;
            mm.has_bias = has_b1; mm.tag_bias = kTagSdAux; mm.offset_bias = off_b1;
            mm.post_act = (seg.elem_unary == UnaryActKind::GeluTanh) ? MatMulPostAct::GeluTanh
                        : (seg.elem_unary == UnaryActKind::GeluErf)  ? MatMulPostAct::GeluErf
                        : (seg.elem_unary == UnaryActKind::Silu)     ? MatMulPostAct::Silu
                                                                     : MatMulPostAct::Relu;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = FFN; mm.N = H;
            mm.tag_input = kTagSdScratch; mm.offset_input = off_b;
            mm.tag_output = kTagSdScratch; mm.offset_output = off_a;
            mm.tag_weight = kTagSdWeight2; mm.offset_weight = wb2.rem_bytes;
            mm.has_bias = has_b2; mm.tag_bias = kTagSdAux; mm.offset_bias = off_b2;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1B);
        }
        {
            ElemwiseBin2dConfig eb;
            eb.M = M; eb.N = H; eb.op = DiffusionBinOp::Add;
            eb.b_broadcast_row = false; eb.b_is_fp32 = false;
            eb.tag_a = kTagSdIn; eb.offset_a = in_rem;
            eb.tag_b = kTagSdScratch; eb.offset_b = off_a;
            eb.tag_out = kTagSdOut; eb.offset_out = 0;
            eb.emit_end_barrier = true; eb.barrier_msg_id = 0x1C;
            emit_elemwise_bin_4core(cmd, eb);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.inputs.push_back({wb1.base_addr, make_tagged_addr(kTagSdWeight, 0), 0});
    req.inputs.push_back({wb2.base_addr, make_tagged_addr(kTagSdWeight2, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::relpos_self_attn() {
    if (!seg.attn_q || !seg.attn_k || !seg.attn_v || !seg.attn_p_rel || !seg.output) return false;
    const uint32_t S_q = seg.attn_s_q;
    const uint32_t S_kv = seg.attn_s_kv ? seg.attn_s_kv : S_q;
    const uint32_t H_q = seg.attn_n_heads;
    const uint32_t D = seg.attn_head_dim;
    const uint32_t H = H_q * D;
    const bool apply_shift = seg.attn_relpos_shift;
    const uint32_t Tp = apply_shift ? (2u * S_kv - 1u) : S_kv;
    if (S_q == 0 || S_kv == 0 || S_q > S_kv || H_q == 0 || D == 0 || (D % 8u) != 0 || (H % 16u) != 0) return false;

    uint64_t q_off = 0, k_off = 0, v_off = 0, p_off = 0;
    size_t q_el = 0, k_el = 0, v_el = 0, p_el = 0;
    if (!pool.ensure_input_bf16(seg.attn_q, q_off, q_el)) return false;
    if (!pool.ensure_input_bf16(seg.attn_k, k_off, k_el)) return false;
    if (!pool.ensure_input_bf16(seg.attn_v, v_off, v_el)) return false;
    if (!pool.ensure_input_bf16(seg.attn_p_rel, p_off, p_el)) return false;
    if (q_el < static_cast<size_t>(S_q) * H || k_el < static_cast<size_t>(S_kv) * H ||
        v_el < static_cast<size_t>(S_kv) * H || p_el < static_cast<size_t>(Tp) * H) {
        return false;
    }

    const size_t out_el = static_cast<size_t>(S_q) * H;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_el);
    if (!pool.ensure_input_bf16(seg.attn_q, q_off, q_el) || !pool.ensure_input_bf16(seg.attn_k, k_off, k_el) ||
        !pool.ensure_input_bf16(seg.attn_v, v_off, v_el) || !pool.ensure_input_bf16(seg.attn_p_rel, p_off, p_el)) {
        return false;
    }

    const bool has_pb = (seg.attn_pos_u != nullptr && seg.attn_pos_v != nullptr);
    uint64_t pb_dev_addr = 0;
    uint64_t off_pb_u = 0, off_pb_v = 0;
    if (has_pb) {
        off_pb_u = 0;
        off_pb_v = align_up_sz(static_cast<size_t>(H) * sizeof(float), 256u);
        const size_t pb_elems = (off_pb_v + align_up_sz(static_cast<size_t>(H) * sizeof(float), 256u)) / sizeof(float);
        uint64_t pb_key = hash_mix(0x52504249415301ULL, reinterpret_cast<uintptr_t>(seg.attn_pos_u->data));
        pb_key = hash_mix(pb_key, reinterpret_cast<uintptr_t>(seg.attn_pos_v->data));
        if (!st.get_or_stage_static_f32_vec(*rt, pb_key, seg.attn_pos_u->buffer,
                [&]() -> std::vector<float> {
                    std::vector<float> buf(pb_elems, 0.0f);
                    auto bu = fetch_tensor_as_f32_flat(seg.attn_pos_u);
                    auto bv = fetch_tensor_as_f32_flat(seg.attn_pos_v);
                    std::memcpy(buf.data(), bu.data(), std::min(bu.size(), static_cast<size_t>(H)) * sizeof(float));
                    std::memcpy(buf.data() + off_pb_v / sizeof(float), bv.data(),
                                std::min(bv.size(), static_cast<size_t>(H)) * sizeof(float));
                    return buf;
                }, mmap, pb_dev_addr)) {
            return false;
        }
    }

    const bool has_key_mask = (seg.attn_mask != nullptr);
    const bool mask_is_2d = has_key_mask && (seg.attn_mask->ne[1] == static_cast<int64_t>(S_q)) && (S_q > 1u);

    // General asymmetric / non-shifted / 2D-mask path:
    //   1-launch 4-core NPU `emit_relpos_bd_prep_4core` (Q_u + per-head scaled BD score bias)
    //   followed immediately by `emit_joint_attention_4core` (Q_u @ K^T * scale + bd_bias -> Softmax -> V).
    if (S_q != S_kv || !apply_shift || mask_is_2d) {
        const auto sp_ja = plan_joint_attention_scratch(S_q, S_kv, H_q, D, /*has_attn_mask=*/true);
        const uint32_t s_pad = sp_ja.s_kv_pad;
        const bool has_tail_pad = (s_pad > S_kv);

        // Stage dynamic slab on kTagSdScale: [tail_mask (b_kv F32)] + [optional key_mask (S_pad or S_q*S_pad F32)]
        const uint64_t off_kmask = align_up_sz(static_cast<size_t>(sp_ja.b_kv) * sizeof(float), 256u);
        const size_t kmask_elems = has_key_mask ? (mask_is_2d ? static_cast<size_t>(S_q) * s_pad : static_cast<size_t>(s_pad)) : 0u;
        const size_t dyn_bytes = static_cast<size_t>(off_kmask) + align_up_sz(kmask_elems * sizeof(float), 256u);
        std::vector<float> dyn_buf(dyn_bytes / sizeof(float), 0.0f);
        if (has_tail_pad) {
            const uint32_t valid_tail = S_kv - (s_pad - sp_ja.b_kv);
            for (uint32_t c = valid_tail; c < sp_ja.b_kv; ++c) dyn_buf[c] = -1e9f;
        }
        if (has_key_mask) {
            pool.prepare_cpu_read(seg.attn_mask);
            auto mv = fetch_tensor_as_f32_flat(seg.attn_mask);
            const uint32_t m_stride = static_cast<uint32_t>(seg.attn_mask->ne[0]);
            float* km = dyn_buf.data() + off_kmask / sizeof(float);
            if (mask_is_2d) {
                for (uint32_t r = 0; r < S_q; ++r) {
                    for (uint32_t c = 0; c < S_kv; ++c) {
                        const size_t idx = static_cast<size_t>(r) * m_stride + c;
                        km[static_cast<size_t>(r) * s_pad + c] = (idx < mv.size() && mv[idx] > 0.5f) ? 0.0f : -1e9f;
                    }
                    for (uint32_t c = S_kv; c < s_pad; ++c) km[static_cast<size_t>(r) * s_pad + c] = 0.0f;
                }
            } else {
                for (uint32_t c = 0; c < S_kv; ++c) {
                    km[c] = (c < mv.size() && mv[c] > 0.5f) ? 0.0f : -1e9f;
                }
                for (uint32_t c = S_kv; c < s_pad; ++c) km[c] = 0.0f;
            }
        }
        const uint64_t dyn_aux_off = pool.alloc_aux(dyn_bytes);
        upload_f32_to_ion(pool.aux_ion(), dyn_aux_off, dyn_buf.data(), dyn_buf.size(), mmap);
        const uint64_t dyn_dev_addr = pool.aux_ion().device_addr() + dyn_aux_off;

        // Scratch layout on kTagSdScratch:
        //   [off_qu: Q_u BF16] + [off_bd: per-head bd_scores F32] + [off_k_sc] + [off_v_sc] + [off_tmask_sc] + [optional off_raw]
        uint64_t sc_cur = 0;
        const uint64_t off_qu = sc_cur; sc_cur += align_up_sz(static_cast<size_t>(S_q) * H * sizeof(uint16_t), 4096u);
        const uint64_t off_bd = sc_cur; sc_cur += align_up_sz(static_cast<size_t>(H_q) * S_q * s_pad * sizeof(float), 4096u);
        const uint64_t off_k_sc = sc_cur; sc_cur += sp_ja.k_scratch_bytes;
        const uint64_t off_v_sc = sc_cur; sc_cur += sp_ja.v_scratch_bytes;
        const uint64_t off_tmask_sc = sc_cur; sc_cur += 256u;
        const uint64_t off_raw = sc_cur;
        if (apply_shift) {
            sc_cur += align_up_sz(static_cast<size_t>(kCoreNum) * 64u * Tp * sizeof(float), 4096u);
        }
        IonBuffer& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(sc_cur, 4096u)));

        const uint64_t q_base = q_off & ~255ULL, q_rem = q_off & 255ULL;
        const uint64_t k_base = k_off & ~255ULL, k_rem = k_off & 255ULL;
        const uint64_t v_base = v_off & ~255ULL, v_rem = v_off & 255ULL;
        const uint64_t p_base = p_off & ~255ULL, p_rem = p_off & 255ULL;

        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &seg.attn_scale, sizeof(uint32_t));
        uint64_t pk = hash_mix(0x52454C504F5302ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(S_q) << 32) | S_kv);
        pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | (static_cast<uint64_t>(D) << 16) | Tp);
        pk = hash_mix(pk, (static_cast<uint64_t>(scale_bits) << 8) | (has_pb ? 1ULL : 0ULL) |
                              (has_key_mask ? 2ULL : 0ULL) | (mask_is_2d ? 4ULL : 0ULL) |
                              (apply_shift ? 8ULL : 0ULL));
        pk = hash_mix(pk, q_rem | (k_rem << 16) | (v_rem << 32) | (p_rem << 48));

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            RelPosBdPrepConfig pc;
            pc.S_q = S_q; pc.S_kv = S_kv; pc.Tp = Tp; pc.S_pad = s_pad;
            pc.n_heads = H_q; pc.head_dim = D;
            pc.attn_scale = seg.attn_scale;
            pc.apply_rel_shift = apply_shift;
            pc.has_pos_bias = has_pb;
            pc.has_key_mask = has_key_mask;
            pc.mask_is_2d = mask_is_2d;
            pc.tag_q = kTagSdIn; pc.offset_q = q_rem;
            pc.tag_p = kTagSdIn4; pc.offset_p = p_rem;
            pc.tag_aux = kTagSdAux; pc.offset_pos_u = off_pb_u; pc.offset_pos_v = off_pb_v;
            pc.tag_mask = kTagSdScale; pc.offset_mask = off_kmask;
            pc.tag_scratch = kTagSdScratch;
            pc.offset_out_qu = off_qu;
            pc.offset_out_bd = off_bd;
            pc.offset_raw_scratch = off_raw;
            pc.offset_zero_tmask = off_tmask_sc;
            pc.init_zero_tmask = has_tail_pad;
            pc.emit_end_barrier = true;
            pc.barrier_msg_id = 0x19;
            emit_relpos_bd_prep_4core(cmd, pc);

            JointAttentionConfig ac;
            ac.S_q = S_q; ac.S_kv = S_kv;
            ac.n_heads = H_q; ac.n_kv_heads = H_q; ac.head_dim = D;
            ac.attn_scale = seg.attn_scale;
            ac.has_attn_mask = true;
            ac.attn_mask_head_stride = static_cast<uint64_t>(S_q) * s_pad * sizeof(float);
            ac.tag_act = kTagSdScratch;
            ac.tag_q = kTagSdScratch; ac.offset_q = off_qu;
            ac.tag_k = kTagSdIn2;     ac.offset_k = k_rem;
            ac.tag_v = kTagSdIn3;     ac.offset_v = v_rem;
            ac.tag_out = kTagSdOut;   ac.offset_out = 0ULL;
            ac.offset_k_scratch = off_k_sc;
            ac.offset_v_scratch = off_v_sc;
            ac.tag_dynamic = kTagSdScratch;
            ac.offset_attn_mask = off_bd;
            ac.offset_tail_mask = off_tmask_sc;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = 0x1A;
            emit_joint_attention_4core(cmd, ac);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + q_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + k_base, make_tagged_addr(kTagSdIn2, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + v_base, make_tagged_addr(kTagSdIn3, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + p_base, make_tagged_addr(kTagSdIn4, 0), 0});
        req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
        if (pb_dev_addr != 0) req.inputs.push_back({pb_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
        req.inputs.push_back({dyn_dev_addr, make_tagged_addr(kTagSdScale, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_attn_calls++;
        return true;
    }

    const uint32_t S = S_q;
    const auto sp = plan_relpos_self_attn_scratch(S, H_q, D);
    const bool has_tail_pad = (sp.s_pad > S);
    uint64_t mask_dev_addr = 0;
    if (has_key_mask) {
        pool.prepare_cpu_read(seg.attn_mask);
        auto mv = fetch_tensor_as_f32_flat(seg.attn_mask);
        std::vector<float> km(sp.s_pad, -1e9f);
        for (uint32_t j = 0; j < S; ++j) {
            km[j] = (j < mv.size() && mv[j] > 0.5f) ? 0.0f : -1e9f;
        }
        const uint64_t aux_off = pool.alloc_aux(km.size() * sizeof(float));
        stage_f32_to_ion(pool.aux_ion(), aux_off, km.data(), km.size(), mmap);
        mask_dev_addr = pool.aux_ion().device_addr() + aux_off;
    } else if (has_tail_pad) {
        std::vector<float> tm(sp.b_kv, 0.0f);
        const uint32_t valid_tail = S - (sp.s_pad - sp.b_kv);
        for (uint32_t c = valid_tail; c < sp.b_kv; ++c) tm[c] = -1e9f;
        const uint64_t aux_off = pool.alloc_aux(tm.size() * sizeof(float));
        stage_f32_to_ion(pool.aux_ion(), aux_off, tm.data(), tm.size(), mmap);
        mask_dev_addr = pool.aux_ion().device_addr() + aux_off;
    }

    // Scratch layout on kTagSdScratch: [Q_copy, K_copy, V_copy, out_copy, k_hm, v_hm, p_hm]
    const uint64_t sh_sz = align_up_sz(static_cast<size_t>(S) * H * sizeof(uint16_t), 4096u);
    uint64_t sc_cur = 0;
    const uint64_t off_q_sc = sc_cur; sc_cur += sh_sz;
    const uint64_t off_k_sc = sc_cur; sc_cur += sh_sz;
    const uint64_t off_v_sc = sc_cur; sc_cur += sh_sz;
    const uint64_t off_o_sc = sc_cur; sc_cur += sh_sz;
    const uint64_t off_k_hm = sc_cur; sc_cur += sp.kv_bytes;
    const uint64_t off_v_hm = sc_cur; sc_cur += sp.kv_bytes;
    const uint64_t off_p_hm = sc_cur; sc_cur += sp.p_bytes;
    IonBuffer& scratch = st.ensure_act_ion(*rt, sc_cur, mmap);

    const uint64_t q_base = q_off & ~255ULL, q_rem = q_off & 255ULL;
    const uint64_t k_base = k_off & ~255ULL, k_rem = k_off & 255ULL;
    const uint64_t v_base = v_off & ~255ULL, v_rem = v_off & 255ULL;
    const uint64_t p_base = p_off & ~255ULL, p_rem = p_off & 255ULL;

    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &seg.attn_scale, sizeof(uint32_t));
    uint64_t pk = hash_mix(0x52454C504F5301ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(S) << 32) | (static_cast<uint64_t>(H_q) << 16) | D);
    pk = hash_mix(pk, (static_cast<uint64_t>(scale_bits) << 8) | (has_pb ? 1ULL : 0ULL) | (has_key_mask ? 2ULL : 0ULL));
    pk = hash_mix(pk, q_rem | (k_rem << 16) | (v_rem << 32) | (p_rem << 48));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        auto emit_copy_bf16 = [&](uint8_t src_tag, uint64_t src_off, uint8_t dst_tag, uint64_t dst_off, uint16_t mid) {
            Scale2dConfig cp;
            cp.rows = S; cp.cols = H;
            cp.scale = 1.0f; cp.bias = 0.0f;
            cp.apply_sigmoid = false;
            cp.tag_in = src_tag; cp.offset_in = src_off;
            cp.tag_out = dst_tag; cp.offset_out = dst_off;
            cp.emit_end_barrier = true; cp.barrier_msg_id = mid;
            emit_scale_4core(cmd, cp);
        };
        emit_copy_bf16(kTagSdIn,  q_rem, kTagSdScratch, off_q_sc, 0x18);
        emit_copy_bf16(kTagSdIn2, k_rem, kTagSdScratch, off_k_sc, 0x19);
        emit_copy_bf16(kTagSdIn3, v_rem, kTagSdScratch, off_v_sc, 0x1A);

        RelPosSelfAttnConfig ac;
        ac.S = S; ac.n_heads = H_q; ac.head_dim = D;
        ac.attn_scale = seg.attn_scale;
        ac.has_pos_bias = has_pb;
        ac.has_key_mask = has_key_mask;
        ac.tag_act = kTagSdScratch;
        ac.offset_q = off_q_sc;
        ac.offset_k = off_k_sc;
        ac.offset_v = off_v_sc;
        ac.offset_k_hm = off_k_hm;
        ac.offset_v_hm = off_v_hm;
        ac.offset_p_hm = off_p_hm;
        ac.offset_out = off_o_sc;
        ac.tag_p_rel = kTagSdIn4;
        ac.offset_p_rel = p_rem;
        ac.tag_weights = kTagSdAux;
        ac.offset_pos_bias_u = off_pb_u;
        ac.offset_pos_bias_v = off_pb_v;
        ac.tag_dynamic = kTagSdScale;
        ac.offset_key_mask = 0;
        ac.emit_end_barrier = true;
        ac.barrier_msg_id = 0x1B;
        emit_relpos_self_attn_4core(cmd, ac);

        emit_copy_bf16(kTagSdScratch, off_o_sc, kTagSdOut, 0, 0x1C);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + q_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + k_base, make_tagged_addr(kTagSdIn2, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + v_base, make_tagged_addr(kTagSdIn3, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + p_base, make_tagged_addr(kTagSdIn4, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (pb_dev_addr != 0) req.inputs.push_back({pb_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    if (mask_dev_addr != 0) req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdScale, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_attn_calls++;
    return true;
}

} // namespace cv84x6::backend::sd_exec
