#include "sd_npu.hpp"
#include "conversion.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend::sd_exec {

bool SegmentRun::conv() {
    const uint32_t IW = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t IH = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t IC = seg.conv_ic ? seg.conv_ic : static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t N = seg.conv_n ? seg.conv_n : static_cast<uint32_t>(seg.input->ne[3]);
    const uint32_t KW = seg.lt_w ? seg.lt_w : static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t KH = seg.lt_h ? seg.lt_h : static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t OC = seg.lt_c ? seg.lt_c : static_cast<uint32_t>(seg.weight->ne[3]);
    if (N == 0 || IC == 0 || OC == 0 || (seg.dh != 1u || seg.dw != 1u)) return false;

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base_off = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    const bool is_q8 = (seg.weight->type == GGML_TYPE_Q8_0);
    Conv2dConfig cfg;
    cfg.N = N; cfg.IC = IC; cfg.IH = IH; cfg.IW = IW;
    cfg.OC = OC; cfg.KH = KH; cfg.KW = KW;
    cfg.stride_h = seg.sh; cfg.stride_w = seg.sw;
    cfg.pad_top = seg.pt; cfg.pad_bottom = seg.pb;
    cfg.pad_left = seg.pl; cfg.pad_right = seg.pr;
    cfg.dil_h = seg.dh; cfg.dil_w = seg.dw;
    cfg.input_is_nchw = true;
    cfg.output_is_nchw = true;
    cfg.is_quantized = is_q8;
    if (is_q8) {
        cfg.weight_bits = 8u;
        cfg.group_size = 32u;
        cfg.weight_signed = false;
        cfg.sym_zp_bf16 = 0u;
    }
    cfg.has_bias = (seg.bias != nullptr);
    cfg.post_act = seg.act;
    cfg.tag_in = kTagSdIn;
    cfg.tag_out = kTagSdOut;
    cfg.tag_scratch = kTagSdScratch;
    cfg.tag_weight = kTagSdWeight;
    cfg.tag_scale_zp = kTagSdWeight;
    cfg.tag_bias = kTagSdAux;
    cfg.emit_end_barrier = true;

    auto sp = plan_conv2d_scratch(cfg);
    if (sp.OH == 0 || sp.OW == 0) return false;

    uint64_t w_dev_addr = 0;
    uint64_t q_scale_off = 0;
    SdRuntimeState::CachedWeight w_cw;
    if (!is_static_weight_tensor(seg.weight)) {
        pool.prepare_cpu_read(seg.weight);
    }
    if (is_q8) {
        const ggml_tensor* w_base = seg.weight;
        while (w_base && w_base->view_src) w_base = w_base->view_src;
        ggml_backend_buffer_t w_buf = w_base ? w_base->buffer : seg.weight->buffer;
        const bool cacheable = is_static_weight_tensor(seg.weight);
        uint64_t qwk = 0;
        const uint64_t w_bytes = static_cast<uint64_t>(sp.oc_pad) * sp.k_pad;
        q_scale_off = align_up_sz(w_bytes, 256u);
        const uint64_t q_bytes = static_cast<uint64_t>(sp.oc_pad) * (sp.k_pad / 32u) * sizeof(uint32_t);
        const uint64_t total_bytes = align_up_sz(q_scale_off + q_bytes, 4096u);
        if (cacheable) {
            qwk = hash_mix(
                sd_tensor_static_key(seg.weight),
                (static_cast<uint64_t>(OC) << 32) ^ (static_cast<uint64_t>(IC) << 16) ^
                (static_cast<uint64_t>(KH) << 8) ^ KW ^ 0xC02D0808ULL);
            w_cw = st.find_cached_weight(qwk);
        }
        if (!w_cw.ion) {
            st.stats.weight_cache_misses++;
            auto w_f32 = fetch_tensor_as_f32_flat(seg.weight);
            std::vector<float> tap(static_cast<size_t>(sp.oc_pad) * sp.k_pad, 0.0f);
            for (uint32_t oc = 0; oc < OC; ++oc) {
                float* dst_row = tap.data() + static_cast<size_t>(oc) * sp.k_pad;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t ky = 0; ky < KH; ++ky) {
                        for (uint32_t kx = 0; kx < KW; ++kx) {
                            const size_t sidx = (((static_cast<size_t>(oc) * IC + ic) * KH + ky) * KW + kx);
                            const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                            dst_row[didx] = w_f32[sidx];
                        }
                    }
                }
            }
            auto pw = repack_float_to_dq2_w8_g32(tap.data(), sp.oc_pad, sp.k_pad);
            auto ion = cacheable
                           ? std::make_shared<IonBuffer>(rt->alloc_ion(static_cast<size_t>(total_bytes)))
                           : st.alloc_transient_weight(*rt, static_cast<size_t>(total_bytes), mmap);
            ion->upload(pw.weights.data(), pw.weights.size(), 0u);
            ion->upload(pw.scale_zp.data(), pw.scale_zp.size() * sizeof(uint32_t), static_cast<size_t>(q_scale_off));
            if (cacheable) {
                st.insert_cached_weight(qwk, ion, 0ULL, w_buf, sp.oc_pad, sp.k_pad, total_bytes);
            }
            w_cw = SdRuntimeState::CachedWeight{std::move(ion), 0ULL, w_buf, sp.oc_pad, sp.k_pad, total_bytes, {}};
        } else {
            st.stats.weight_cache_hits++;
        }
        w_dev_addr = w_cw.device_addr();
    } else {
        uint32_t oc_pad = 0, k_pad = 0;
        w_cw = st.get_or_pack_conv_weight(*rt, seg.weight, IC, OC, KH, KW, mmap, oc_pad, k_pad);
        w_dev_addr = w_cw.device_addr();
    }

    const size_t out_elems = static_cast<size_t>(N) * OC * sp.OH * sp.OW;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

    uint64_t soff = 0;
    cfg.offset_in = in_rem;
    cfg.offset_out = 0;
    cfg.offset_nhwc_in = soff; soff += sp.nhwc_in_bytes;
    cfg.offset_im2col = soff; soff += sp.im2col_bytes;
    cfg.offset_nhwc_out = soff; soff += sp.nhwc_out_bytes;
    cfg.offset_weight = 0;
    cfg.offset_scale_zp = q_scale_off;
    cfg.offset_bias = 0;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(soff, 4096u)));

    uint64_t bias_dev_addr = 0;
    if (cfg.has_bias) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, sp.oc_pad, mmap, bias_dev_addr)) {
            pool.prepare_cpu_read(seg.bias);
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            b_f32.resize(sp.oc_pad, 0.0f);
            const uint64_t aux_off = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_off, b_f32.data(), b_f32.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_off;
        }
    }

    uint64_t pk = hash_mix(is_q8 ? 0xC02D0811ULL : 0xC02D0011ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(IC) << 32) |
                          (static_cast<uint64_t>(IH) << 16) | IW);
    pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(KH) << 16) | KW);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.stride_h) << 40) | (static_cast<uint64_t>(cfg.stride_w) << 32) |
                          (static_cast<uint64_t>(cfg.pad_top) << 24) | (static_cast<uint64_t>(cfg.pad_bottom) << 16) |
                          (static_cast<uint64_t>(cfg.pad_left) << 8) | cfg.pad_right);
    pk = hash_mix(pk, (cfg.has_bias ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act) | (in_rem << 8));
    if (is_q8) pk = hash_mix(pk, q_scale_off);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_conv2d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base_off, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_dev_addr, make_tagged_addr(kTagSdWeight, 0), 0});
    if (cfg.has_bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_conv2d_calls++;
    return true;
}

bool SegmentRun::conv3d() {
    const uint32_t IW = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t IH = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t ID = static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t IC = seg.conv_ic;
    const uint32_t N = seg.conv_n;
    const uint32_t KW = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t KH = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t KD = static_cast<uint32_t>(seg.weight->ne[2]);
    if (N != 1u || IC == 0 || KD == 0 || (seg.weight->ne[3] % IC) != 0 ||
        seg.dw != 1u || seg.dh != 1u || seg.dd != 1u || seg.sd == 0) {
        return false;
    }
    const uint32_t OC = static_cast<uint32_t>(seg.weight->ne[3] / IC);
    if (OC == 0 || ID + seg.pd_l + seg.pd_r < KD) return false;
    const uint32_t OD = (ID + seg.pd_l + seg.pd_r - KD) / seg.sd + 1u;
    if (OD == 0) return false;

    // Pre-validate every output temporal frame has at least one in-bounds input tap.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> frame_taps(OD);
    for (uint32_t od = 0; od < OD; ++od) {
        for (uint32_t kd = 0; kd < KD; ++kd) {
            const int64_t id = static_cast<int64_t>(od) * seg.sd + static_cast<int64_t>(kd) -
                               static_cast<int64_t>(seg.pd_l);
            if (id >= 0 && id < static_cast<int64_t>(ID)) {
                frame_taps[od].emplace_back(kd, static_cast<uint32_t>(id));
            }
        }
        if (frame_taps[od].empty()) return false;
    }

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base_off = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    uint32_t oc_pad = 0, k_pad = 0;
    if (!is_static_weight_tensor(seg.weight)) {
        pool.prepare_cpu_read(seg.weight);
    }
    auto w_cw = st.get_or_pack_conv3d_weight(*rt, seg.weight, IC, OC, KD, KH, KW, mmap, oc_pad, k_pad);
    const uint64_t w_slice_bytes =
        align_up_sz(static_cast<size_t>(oc_pad) * k_pad * sizeof(uint16_t), 256u);

    Conv2dConfig slice_cfg;
    slice_cfg.N = 1u;
    slice_cfg.IC = IC;
    slice_cfg.IH = IH;
    slice_cfg.IW = IW;
    slice_cfg.OC = oc_pad; // Keep write_nhwc_scratch=false so fuse_residual works in-LMEM!
    slice_cfg.KH = KH;
    slice_cfg.KW = KW;
    slice_cfg.stride_h = seg.sh;
    slice_cfg.stride_w = seg.sw;
    slice_cfg.pad_top = seg.pt;
    slice_cfg.pad_bottom = seg.pb;
    slice_cfg.pad_left = seg.pl;
    slice_cfg.pad_right = seg.pr;
    slice_cfg.dil_h = 1u;
    slice_cfg.dil_w = 1u;
    slice_cfg.input_is_nchw = false;
    slice_cfg.output_is_nchw = false;
    slice_cfg.is_quantized = false;
    slice_cfg.post_act = DiffusionActKind::None;
    slice_cfg.tag_in = kTagSdScratch;
    slice_cfg.tag_out = kTagSdScratch;
    slice_cfg.tag_scratch = kTagSdScratch;
    slice_cfg.tag_weight = kTagSdWeight;
    slice_cfg.tag_bias = kTagSdAux;
    slice_cfg.tag_residual = kTagSdScratch;

    const auto sp = plan_conv2d_scratch(slice_cfg);
    if (sp.OH == 0 || sp.OW == 0 || sp.oc_pad != oc_pad || sp.k_pad != k_pad) return false;

    const uint32_t ic_nhwc = sp.skip_im2col ? sp.k_pad : IC;
    const size_t nhwc_in_frame_bytes = static_cast<size_t>(IH) * IW * ic_nhwc * sizeof(uint16_t);
    const size_t nhwc_out_frame_bytes = static_cast<size_t>(sp.OH) * sp.OW * oc_pad * sizeof(uint16_t);
    uint64_t soff = 0;
    const uint64_t off_nhwc_in = soff;
    soff += align_up_sz(static_cast<size_t>(ID) * nhwc_in_frame_bytes, 4096u);
    const uint64_t off_nhwc_out = soff;
    soff += align_up_sz(static_cast<size_t>(OD) * nhwc_out_frame_bytes, 4096u);
    const uint64_t off_im2col = soff;
    soff += sp.im2col_bytes;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(soff, 4096u)));

    const size_t out_elems = static_cast<size_t>(OC) * OD * sp.OH * sp.OW;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

    uint64_t bias_dev_addr = 0;
    if (seg.bias != nullptr) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, oc_pad, mmap, bias_dev_addr)) {
            pool.prepare_cpu_read(seg.bias);
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            b_f32.resize(oc_pad, 0.0f);
            const uint64_t aux_off = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_off, b_f32.data(), b_f32.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_off;
        }
    }

    uint64_t pk = hash_mix(0xC03D003FULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(ID) << 48) | (static_cast<uint64_t>(IC) << 32) |
                          (static_cast<uint64_t>(IH) << 16) | IW);
    pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(KD) << 16) |
                          (static_cast<uint64_t>(KH) << 8) | KW);
    pk = hash_mix(pk, (static_cast<uint64_t>(seg.sd) << 48) | (static_cast<uint64_t>(seg.sh) << 40) |
                          (static_cast<uint64_t>(seg.sw) << 32) | (static_cast<uint64_t>(seg.pd_l) << 24) |
                          (static_cast<uint64_t>(seg.pd_r) << 16) | (static_cast<uint64_t>(seg.pt) << 8) |
                          seg.pb);
    pk = hash_mix(pk, (static_cast<uint64_t>(seg.pl) << 24) | (static_cast<uint64_t>(seg.pr) << 16) |
                          (seg.bias ? 16ULL : 0ULL) | static_cast<uint64_t>(seg.act) | (in_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg_seq = 0;
        auto next_msg = [&]() -> uint16_t { return static_cast<uint16_t>(0x18u + (msg_seq++ % 20u)); };

        // 1. NCHW-3D [IC, ID*IH*IW] -> NHWC-3D [ID, IH, IW, ic_nhwc]
        {
            LayoutTransform2dConfig lt;
            lt.N = 1u;
            lt.C = IC;
            lt.C_padded = ic_nhwc;
            lt.H = ID;
            lt.W = IH * IW;
            lt.nchw_to_nhwc = true;
            lt.tag_in = kTagSdIn;
            lt.tag_out = kTagSdScratch;
            lt.offset_in = in_rem;
            lt.offset_out = off_nhwc_in;
            lt.emit_end_barrier = true;
            lt.barrier_msg_id = next_msg();
            emit_layout_transform_2d_4core(cmd, lt);
        }

        // 2. Per output frame od: sum valid temporal slices kd via 4-core Conv2D + in-LMEM residual accumulation
        for (uint32_t od = 0; od < OD; ++od) {
            const uint64_t od_out_off = off_nhwc_out + static_cast<uint64_t>(od) * nhwc_out_frame_bytes;
            const auto& taps = frame_taps[od];
            for (size_t ti = 0; ti < taps.size(); ++ti) {
                const uint32_t kd = taps[ti].first;
                const uint32_t id = taps[ti].second;
                const bool is_first = (ti == 0u);
                const bool is_last = (ti + 1u == taps.size());

                Conv2dConfig sc = slice_cfg;
                sc.offset_in = off_nhwc_in + static_cast<uint64_t>(id) * nhwc_in_frame_bytes;
                sc.offset_out = od_out_off;
                sc.offset_im2col = off_im2col;
                sc.offset_weight = static_cast<uint64_t>(kd) * w_slice_bytes;
                sc.has_bias = (is_last && seg.bias != nullptr);
                sc.offset_bias = 0;
                sc.fuse_residual = !is_first;
                sc.offset_residual = od_out_off;
                sc.emit_end_barrier = true;
                sc.barrier_msg_id = next_msg();
                emit_conv2d_4core(cmd, sc);
            }
        }

        // 3. Optional fused post-activation on NHWC-3D [OD*OH*OW, oc_pad] (oc_pad % 16 == 0)
        if (seg.act != DiffusionActKind::None) {
            UnaryActConfig ua;
            ua.M = OD * sp.OH * sp.OW;
            ua.N = oc_pad;
            ua.kind = (seg.act == DiffusionActKind::Silu) ? UnaryActKind::Silu
                    : (seg.act == DiffusionActKind::GeluTanh) ? UnaryActKind::GeluTanh
                    : (seg.act == DiffusionActKind::GeluErf) ? UnaryActKind::GeluErf
                    : UnaryActKind::Relu;
            ua.tag_input = kTagSdScratch;
            ua.tag_output = kTagSdScratch;
            ua.offset_input = off_nhwc_out;
            ua.offset_output = off_nhwc_out;
            ua.emit_end_barrier = true;
            ua.barrier_msg_id = next_msg();
            emit_unary_act_4core(cmd, ua);
        }

        // 4. NHWC-3D [OD, OH, OW, oc_pad] -> NCHW-3D [OC, OD*OH*OW]
        {
            LayoutTransform2dConfig lt;
            lt.N = 1u;
            lt.C = OC;
            lt.C_padded = oc_pad;
            lt.H = OD;
            lt.W = sp.OH * sp.OW;
            lt.nchw_to_nhwc = false;
            lt.tag_in = kTagSdScratch;
            lt.tag_out = kTagSdOut;
            lt.offset_in = off_nhwc_out;
            lt.offset_out = 0;
            lt.emit_end_barrier = true;
            lt.barrier_msg_id = next_msg();
            emit_layout_transform_2d_4core(cmd, lt);
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base_off, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_cw.device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
    if (seg.bias != nullptr) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_conv2d_calls++;
    return true;
}

bool SegmentRun::conv1d_gemm() {
    const uint32_t K = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t OL = seg.lt_w;
    const uint32_t N = seg.lt_n;
    const uint32_t OC = seg.lt_c;
    const uint32_t M = N * OL;
    if (M == 0 || K < 16u || (K % 16u) != 0 || OC < 16u || (OC % 16u) != 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    auto wb = st.bind_or_pack_linear_bf16(*rt, seg.weight, OC, K, mmap);
    if (!wb.valid() || wb.k_pad != K || wb.n_pad != OC) return false;

    const size_t out_elems = static_cast<size_t>(M) * OC;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);
    auto& scratch = pool.scratch_ion(align_up_sz(out_elems * sizeof(uint16_t), 256u));

    uint64_t bias_dev_addr = 0;
    if (seg.bias) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, OC, mmap, bias_dev_addr)) {
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            b_f32.resize(OC, 0.0f);
            const uint64_t aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    uint64_t pk = hash_mix(0xC01D0029ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(OL) << 16) | OC);
    pk = hash_mix(pk, (static_cast<uint64_t>(K) << 16) | (seg.bias ? 1ULL : 0ULL) |
                          (in_rem << 2) | (wb.rem_bytes << 10));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        Bf16MatMulConfig mm;
        mm.M = M; mm.K = K; mm.N = OC;
        mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
        mm.tag_weight = kTagSdWeight; mm.offset_weight = wb.rem_bytes;
        mm.tag_output = kTagSdScratch; mm.offset_output = 0;
        mm.has_bias = (seg.bias != nullptr);
        mm.tag_bias = kTagSdAux; mm.offset_bias = 0;
        mm.emit_barriers = true;
        emit_bf16_matmul_4core(cmd, mm);

        LayoutTransform2dConfig lt;
        lt.N = N; lt.C = OC; lt.H = 1u; lt.W = OL;
        lt.nchw_to_nhwc = false;
        lt.tag_in = kTagSdScratch; lt.offset_in = 0;
        lt.tag_out = kTagSdOut; lt.offset_out = 0;
        lt.emit_end_barrier = true;
        lt.barrier_msg_id = 0x16;
        emit_layout_transform_2d_4core(cmd, lt);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({wb.base_addr, make_tagged_addr(kTagSdWeight, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (seg.bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_conv2d_calls++;
    return true;
}

bool SegmentRun::audio_conv1d() {
    const bool pre_snake = seg.conv1d_pre_snake && seg.snake_alpha && seg.snake_beta && !seg.conv1d_input_nlc;
    const bool has_strided_in = seg.copy_src_4d.valid && !seg.conv1d_input_nlc;
    const bool has_res = (seg.conv1d_residual != nullptr) && !seg.conv1d_output_nlc;
    const bool has_res_strided = has_res && seg.conv1d_res_4d.valid;
    const bool has_post_elem = seg.conv1d_has_post_elem && !seg.conv1d_output_nlc && !has_res;
    const uint32_t L_in = has_strided_in
                              ? seg.copy_src_4d.ne[0]
                              : static_cast<uint32_t>(seg.conv1d_input_nlc ? seg.input->ne[1] : seg.input->ne[0]);
    const uint32_t IC = has_strided_in
                            ? seg.copy_src_4d.ne[1]
                            : static_cast<uint32_t>(seg.conv1d_input_nlc ? seg.input->ne[0] : seg.input->ne[1]);
    const uint32_t N = has_strided_in ? seg.copy_src_4d.ne[2] : static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t OC = static_cast<uint32_t>(seg.weight->ne[2]);
    if (N == 0 || IC == 0 || OC == 0 || K == 0 || L_in == 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    uint64_t res_off = 0;
    size_t res_el = 0;
    if (has_res) {
        const ggml_tensor* res_base_t = has_res_strided ? seg.conv1d_res_4d.base : seg.conv1d_residual;
        if (!pool.ensure_input_bf16(res_base_t, res_off, res_el)) return false;
        // Re-resolve in_off in case ensuring residual grew resident_ion
        if (!pool.lookup_resident_bf16(seg.input, in_off, in_el)) return false;
    }

    AudioConv1dConfig cfg;
    cfg.N = N; cfg.IC = IC; cfg.L_in = L_in; cfg.OC = OC; cfg.K = K;
    cfg.stride = seg.sw;
    cfg.pad_left = seg.pw;
    cfg.pad_right = seg.conv1d_has_pad_right ? seg.conv1d_pad_right : seg.pw;
    cfg.dil = seg.dw;
    cfg.has_bias = (seg.bias != nullptr);
    cfg.clamp_output = seg.conv1d_clamp;
    cfg.clamp_min = seg.conv1d_clamp_min;
    cfg.clamp_max = seg.conv1d_clamp_max;
    cfg.tag_in = (seg.conv1d_input_nlc || has_strided_in || pre_snake) ? kTagSdScratch : kTagSdIn;
    cfg.tag_out = (seg.conv1d_output_nlc || has_res || has_post_elem) ? kTagSdScratch : kTagSdOut;
    cfg.tag_scratch = kTagSdScratch;
    cfg.tag_weight = kTagSdWeight;
    cfg.tag_bias = kTagSdAux;
    cfg.emit_end_barrier = true;

    auto sp = plan_audio_conv1d_scratch(cfg);
    if (sp.L_out == 0) return false;

    uint32_t oc_pad = 0, k_pad = 0;
    if (!is_static_weight_tensor(seg.weight)) {
        pool.prepare_cpu_read(seg.weight);
    }
    auto w_cw = st.get_or_pack_conv_weight(*rt, seg.weight, IC, OC, /*KH=*/1u, /*KW=*/K, mmap, oc_pad, k_pad);

    const size_t out_elems = static_cast<size_t>(N) * OC * sp.L_out;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);
    // Re-resolve resident offsets in case alloc_output_bf16 grew resident_ion
    if (!pool.lookup_resident_bf16(seg.input, in_off, in_el)) return false;
    if (has_res) {
        const ggml_tensor* res_base_t = has_res_strided ? seg.conv1d_res_4d.base : seg.conv1d_residual;
        if (!pool.lookup_resident_bf16(res_base_t, res_off, res_el)) return false;
    }
    const uint64_t in_eff = in_off + (has_strided_in ? (seg.copy_src_4d.elem_off * sizeof(uint16_t)) : 0ULL);
    const uint64_t in_base = in_eff & ~255ULL, in_rem = in_eff & 255ULL;
    const uint64_t res_eff = has_res ? (res_off + (has_res_strided ? (seg.conv1d_res_4d.elem_off * sizeof(uint16_t)) : 0ULL)) : 0ULL;
    const uint64_t res_base = res_eff & ~255ULL, res_rem = res_eff & 255ULL;

    uint64_t s_cur = 0;
    cfg.offset_nlc_in = s_cur; s_cur += sp.nlc_in_bytes;
    cfg.offset_im2col = s_cur; s_cur += sp.im2col_bytes;
    cfg.offset_nlc_out = s_cur; s_cur += sp.nlc_out_bytes;
    const size_t in_plane_bytes = align_up_sz(static_cast<size_t>(N) * IC * L_in * sizeof(uint16_t), 256u);
    const size_t out_plane_bytes = align_up_sz(out_elems * sizeof(uint16_t), 256u);
    uint64_t ncl_in_tmp_off = 0;
    uint64_t snake_in_tmp_off = 0;
    if (seg.conv1d_input_nlc || has_strided_in || pre_snake) {
        s_cur = align_up_sz(static_cast<size_t>(s_cur), 256u);
        ncl_in_tmp_off = s_cur;
        s_cur += in_plane_bytes;
    }
    if (pre_snake && has_strided_in) {
        s_cur = align_up_sz(static_cast<size_t>(s_cur), 256u);
        snake_in_tmp_off = s_cur;
        s_cur += in_plane_bytes;
    }
    uint64_t ncl_out_tmp_off = 0;
    if (seg.conv1d_output_nlc || has_res || has_post_elem) {
        s_cur = align_up_sz(static_cast<size_t>(s_cur), 256u);
        ncl_out_tmp_off = s_cur;
        s_cur += out_plane_bytes;
    }
    uint64_t res_tmp_off = 0;
    if (has_res_strided) {
        s_cur = align_up_sz(static_cast<size_t>(s_cur), 256u);
        res_tmp_off = s_cur;
        s_cur += out_plane_bytes;
    }
    cfg.offset_in = (seg.conv1d_input_nlc || has_strided_in || pre_snake) ? ncl_in_tmp_off : in_rem;
    cfg.offset_out = (seg.conv1d_output_nlc || has_res || has_post_elem) ? ncl_out_tmp_off : 0ULL;
    cfg.offset_weight = 0;
    cfg.offset_bias = 0;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(s_cur, 4096u)));

    uint64_t aux_dev_addr = 0;
    uint64_t snake_ib_rel = 0;
    uint64_t conv_bias_rel = 0;
    if (pre_snake) {
        snake_ib_rel = align_up_sz(IC * sizeof(float), 256u);
        conv_bias_rel = align_up_sz(snake_ib_rel + IC * sizeof(float), 256u);
        const size_t total_floats = static_cast<size_t>(conv_bias_rel / sizeof(float)) + (cfg.has_bias ? sp.oc_pad : 0u);
        uint32_t eps_bits = 0;
        std::memcpy(&eps_bits, &seg.snake_eps, 4);
        uint64_t ak = hash_mix(
            hash_mix(reinterpret_cast<uintptr_t>(seg.snake_alpha->data),
                     reinterpret_cast<uintptr_t>(seg.snake_beta->data)),
            (static_cast<uint64_t>(IC) << 34) | (static_cast<uint64_t>(eps_bits) << 2) |
                (seg.snake_inv_beta ? 2ULL : 0ULL) | (seg.snake_exp_params ? 1ULL : 0ULL));
        if (cfg.has_bias) {
            ak = hash_mix(ak, reinterpret_cast<uintptr_t>(seg.bias->data) ^ (static_cast<uint64_t>(sp.oc_pad) << 40));
        }
        auto build_slab = [&]() -> std::vector<float> {
            auto al = fetch_tensor_as_f32_flat(seg.snake_alpha);
            auto bt = fetch_tensor_as_f32_flat(seg.snake_beta);
            std::vector<float> slab(total_floats, 0.0f);
            const double eps_d = static_cast<double>(seg.snake_eps);
            for (uint32_t c = 0; c < IC; ++c) {
                if (seg.snake_inv_beta) {
                    slab[c] = al[c];
                    slab[snake_ib_rel / sizeof(float) + c] = bt[c];
                } else {
                    const double a = seg.snake_exp_params ? std::exp(static_cast<double>(al[c])) : static_cast<double>(al[c]);
                    const double b = seg.snake_exp_params ? std::exp(static_cast<double>(bt[c])) : static_cast<double>(bt[c]);
                    slab[c] = static_cast<float>(a);
                    slab[snake_ib_rel / sizeof(float) + c] = static_cast<float>(1.0 / (b + eps_d));
                }
            }
            if (cfg.has_bias) {
                auto bf = fetch_tensor_as_f32_flat(seg.bias);
                for (size_t i = 0; i < bf.size() && i < sp.oc_pad; ++i) {
                    slab[conv_bias_rel / sizeof(float) + i] = bf[i];
                }
            }
            return slab;
        };
        const std::vector<const ggml_tensor*> snake_ts = {
            seg.snake_alpha, seg.snake_beta, cfg.has_bias ? seg.bias : nullptr,
        };
        if (!st.get_or_stage_static_f32_slab(*rt, ak, snake_ts, build_slab, mmap, aux_dev_addr)) {
            auto slab = build_slab();
            const uint64_t aux_off = pool.alloc_aux(slab.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_off, slab.data(), slab.size(), mmap);
            aux_dev_addr = pool.aux_ion().device_addr() + aux_off;
        }
        cfg.offset_bias = conv_bias_rel;
    } else if (cfg.has_bias) {
        if (!st.get_or_stage_static_f32(*rt, seg.bias, sp.oc_pad, mmap, aux_dev_addr)) {
            auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
            b_f32.resize(sp.oc_pad, 0.0f);
            const uint64_t aux_off = pool.alloc_aux(b_f32.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_off, b_f32.data(), b_f32.size(), mmap);
            aux_dev_addr = pool.aux_ion().device_addr() + aux_off;
        }
    }

    uint32_t cmin_b = 0, cmax_b = 0, pe_b = 0;
    std::memcpy(&cmin_b, &cfg.clamp_min, 4);
    std::memcpy(&cmax_b, &cfg.clamp_max, 4);
    std::memcpy(&pe_b, &seg.conv1d_post_elem_param, 4);
    uint64_t pk = hash_mix(0xA0C1003BULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(IC) << 32) | L_in);
    pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(K) << 16) |
                          (static_cast<uint64_t>(cfg.stride) << 8) | cfg.dil);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.pad_left) << 24) |
                          (static_cast<uint64_t>(cfg.pad_right) << 40) |
                          (cfg.has_bias ? 1ULL : 0ULL) |
                          (cfg.clamp_output ? 2ULL : 0ULL) |
                          (seg.conv1d_input_nlc ? 4ULL : 0ULL) |
                          (seg.conv1d_output_nlc ? 8ULL : 0ULL) |
                          (has_strided_in ? 16ULL : 0ULL) |
                          (pre_snake ? 32ULL : 0ULL) |
                          (has_res ? 64ULL : 0ULL) |
                          (has_res_strided ? 128ULL : 0ULL) | (in_rem << 8));
    if (cfg.clamp_output) pk = hash_mix(pk, (static_cast<uint64_t>(cmin_b) << 32) | cmax_b);
    if (has_post_elem) {
        pk = hash_mix(pk, 0x9057E1E0ULL ^ (static_cast<uint64_t>(seg.conv1d_post_elem) << 32) ^ pe_b);
    }
    if (has_strided_in) {
        const auto& vs = seg.copy_src_4d;
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.ne[3]) << 48) | (static_cast<uint64_t>(vs.ne[2]) << 32) |
                              (static_cast<uint64_t>(vs.ne[1]) << 16) | vs.ne[0]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[1]) << 32) | vs.stride[2]);
        pk = hash_mix(pk, vs.stride[3]);
    }
    if (has_res) {
        pk = hash_mix(pk, 0x2E5ADD01ULL ^ res_rem);
        if (has_res_strided) {
            const auto& vr = seg.conv1d_res_4d;
            pk = hash_mix(pk, (static_cast<uint64_t>(vr.ne[3]) << 48) | (static_cast<uint64_t>(vr.ne[2]) << 32) |
                                  (static_cast<uint64_t>(vr.ne[1]) << 16) | vr.ne[0]);
            pk = hash_mix(pk, (static_cast<uint64_t>(vr.stride[1]) << 32) | vr.stride[2]);
            pk = hash_mix(pk, vr.stride[3]);
        }
    }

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
            sc.tag_out = kTagSdScratch; sc.offset_out = pre_snake ? snake_in_tmp_off : ncl_in_tmp_off;
            sc.emit_end_barrier = true;
            sc.barrier_msg_id = 0x19;
            emit_strided_copy_4d_4core(cmd, sc);
        }
        if (pre_snake) {
            Snake1dConfig sn;
            sn.N = N; sn.C = IC; sn.L = L_in;
            sn.tag_in = has_strided_in ? kTagSdScratch : kTagSdIn;
            sn.offset_in = has_strided_in ? snake_in_tmp_off : in_rem;
            sn.tag_out = kTagSdScratch; sn.offset_out = ncl_in_tmp_off;
            sn.tag_aux = kTagSdAux; sn.offset_alpha = 0; sn.offset_inv_beta = snake_ib_rel;
            sn.emit_end_barrier = true;
            sn.barrier_msg_id = 0x1B;
            emit_snake_1d_4core(cmd, sn);
        }
        if (seg.conv1d_input_nlc) {
            const uint64_t batch_bytes = static_cast<uint64_t>(L_in) * IC * sizeof(uint16_t);
            for (uint32_t b = 0; b < N; ++b) {
                Transpose2dBf16Config tc;
                tc.rows = L_in;
                tc.cols = IC;
                tc.tag_input = kTagSdIn;
                tc.offset_input = in_rem + static_cast<uint64_t>(b) * batch_bytes;
                tc.tag_output = kTagSdScratch;
                tc.offset_output = ncl_in_tmp_off + static_cast<uint64_t>(b) * batch_bytes;
                tc.emit_end_barrier = (b + 1u == N);
                tc.barrier_msg_id = 0x1A;
                emit_transpose_2d_4core(cmd, tc);
            }
        }
        emit_audio_conv1d_4core(cmd, cfg);
        if (has_res) {
            if (has_res_strided) {
                const auto& vr = seg.conv1d_res_4d;
                StridedCopy4dConfig sc;
                sc.N = vr.ne[3]; sc.C = vr.ne[2]; sc.H = vr.ne[1]; sc.W = vr.ne[0];
                sc.src_nstride = vr.stride[3]; sc.src_cstride = vr.stride[2]; sc.src_hstride = vr.stride[1];
                sc.dst_hstride = vr.ne[0];
                sc.dst_cstride = vr.ne[0] * vr.ne[1];
                sc.dst_nstride = vr.ne[0] * vr.ne[1] * vr.ne[2];
                sc.fmt = DmaFormat::Bf16;
                sc.tag_in = kTagSdIn2; sc.offset_in = res_rem;
                sc.tag_out = kTagSdScratch; sc.offset_out = res_tmp_off;
                sc.emit_end_barrier = true;
                sc.barrier_msg_id = 0x1C;
                emit_strided_copy_4d_4core(cmd, sc);
            }
            ElemwiseBin2dConfig eb;
            eb.M = N * OC; eb.N = sp.L_out;
            eb.op = DiffusionBinOp::Add;
            eb.tag_a = kTagSdScratch; eb.offset_a = ncl_out_tmp_off;
            eb.tag_b = has_res_strided ? kTagSdScratch : kTagSdIn2;
            eb.offset_b = has_res_strided ? res_tmp_off : res_rem;
            eb.tag_out = kTagSdOut; eb.offset_out = 0ULL;
            eb.emit_end_barrier = true;
            eb.barrier_msg_id = 0x1D;
            emit_elemwise_bin_4core(cmd, eb);
        } else if (has_post_elem) {
            emit_sd_ext_unary_4core(cmd, N * OC, sp.L_out,
                                    kTagSdScratch, ncl_out_tmp_off,
                                    kTagSdOut, 0ULL,
                                    seg.conv1d_post_elem, seg.conv1d_post_elem_param);
        } else if (seg.conv1d_output_nlc) {
            const uint64_t batch_bytes = static_cast<uint64_t>(OC) * sp.L_out * sizeof(uint16_t);
            for (uint32_t b = 0; b < N; ++b) {
                Transpose2dBf16Config tc;
                tc.rows = OC;
                tc.cols = sp.L_out;
                tc.tag_input = kTagSdScratch;
                tc.offset_input = ncl_out_tmp_off + static_cast<uint64_t>(b) * batch_bytes;
                tc.tag_output = kTagSdOut;
                tc.offset_output = static_cast<uint64_t>(b) * batch_bytes;
                tc.emit_end_barrier = (b + 1u == N);
                tc.barrier_msg_id = 0x1A;
                emit_transpose_2d_4core(cmd, tc);
            }
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (has_res) {
        req.inputs.push_back({pool.resident_ion().device_addr() + res_base, make_tagged_addr(kTagSdIn2, 0), 0});
    }
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_cw.device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
    if (pre_snake || cfg.has_bias) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_conv2d_calls++;
    return true;
}

bool SegmentRun::conv_transpose_1d() {
    const uint32_t L_in = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t IC = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t N = static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t K = seg.ct1d_weight_ic_koc ? seg.ct1d_kernel : static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t OC = seg.ct1d_weight_ic_koc ? seg.ct1d_oc : static_cast<uint32_t>(seg.weight->ne[1]);
    if (N != 1u || IC == 0 || OC == 0 || K == 0 || L_in == 0 || seg.ct1d_stride == 0) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;

    ConvTranspose1dConfig cfg;
    cfg.N = N; cfg.IC = IC; cfg.L_in = L_in; cfg.OC = OC; cfg.K = K;
    cfg.stride = seg.ct1d_stride;
    cfg.crop_left = seg.ct1d_crop_left;
    cfg.crop_right = seg.ct1d_crop_right;
    cfg.has_bias = (seg.bias != nullptr);
    cfg.tag_in = kTagSdIn;
    cfg.tag_out = kTagSdOut;
    cfg.tag_scratch = kTagSdScratch;
    cfg.tag_weight = kTagSdWeight;
    cfg.tag_bias = kTagSdAux;
    cfg.emit_end_barrier = true;

    auto sp = plan_conv_transpose_1d_scratch(cfg);
    if (sp.L_out == 0) return false;

    uint32_t oc_total_pad = 0, k_pad = 0;
    if (!is_static_weight_tensor(seg.weight)) {
        pool.prepare_cpu_read(seg.weight);
    }
    auto w_cw = st.get_or_pack_conv_transpose_1d_weight(*rt, seg.weight, K, OC, IC, cfg.stride, mmap,
                                                        oc_total_pad, k_pad, seg.ct1d_weight_ic_koc);

    const size_t out_elems = static_cast<size_t>(N) * OC * sp.L_out;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

    cfg.offset_in = in_rem;
    cfg.offset_out = 0;
    cfg.offset_nlc_in = 0;
    cfg.offset_poly_in = sp.nlc_in_bytes;
    cfg.offset_poly_out = sp.nlc_in_bytes + sp.poly_in_bytes;
    cfg.offset_weight = 0;
    cfg.offset_bias = 0;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(sp.total_scratch_bytes, 4096u)));

    uint64_t bias_dev_addr = 0;
    if (cfg.has_bias) {
        const uint64_t bk = hash_mix(0xC7B10001ULL, (static_cast<uint64_t>(oc_total_pad) << 16) | (cfg.stride << 4));
        auto build_poly_bias = [&]() -> std::vector<float> {
            auto b_raw = fetch_tensor_as_f32_flat(seg.bias);
            std::vector<float> bp(oc_total_pad, 0.0f);
            for (uint32_t co = 0; co < OC && co < b_raw.size(); ++co) {
                for (uint32_t r = 0; r < cfg.stride; ++r) bp[co * cfg.stride + r] = b_raw[co];
            }
            return bp;
        };
        const std::vector<const ggml_tensor*> bias_ts = {seg.bias};
        if (!st.get_or_stage_static_f32_slab(*rt, bk, bias_ts, build_poly_bias, mmap, bias_dev_addr)) {
            auto bp = build_poly_bias();
            const uint64_t aux_off = pool.alloc_aux(bp.size() * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_off, bp.data(), bp.size(), mmap);
            bias_dev_addr = pool.aux_ion().device_addr() + aux_off;
        }
    }

    uint64_t pk = hash_mix(0xC71D003CULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(IC) << 32) | L_in);
    pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(K) << 16) | cfg.stride);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.crop_left) << 24) | (static_cast<uint64_t>(cfg.crop_right) << 12) |
                          (cfg.has_bias ? 1ULL : 0ULL) | (in_rem << 2));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_conv_transpose_1d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_cw.device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
    if (cfg.has_bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_conv2d_calls++;
    return true;
}

bool SegmentRun::snake_1d() {
    const bool has_strided_in = seg.copy_src_4d.valid;
    const uint32_t L = static_cast<uint32_t>(seg.output->ne[0]);
    const uint32_t C = static_cast<uint32_t>(seg.output->ne[1]);
    const uint32_t N = static_cast<uint32_t>(seg.output->ne[2]);
    if (N == 0 || C == 0 || L == 0 || !seg.snake_alpha || !seg.snake_beta) return false;

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_eff = in_off + (has_strided_in ? (seg.copy_src_4d.elem_off * sizeof(uint16_t)) : 0ULL);
    const uint64_t in_base = in_eff & ~255ULL, in_rem = in_eff & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(N) * C * L);
    IonBuffer* scratch_p = has_strided_in
        ? &pool.scratch_ion(align_up_sz(static_cast<size_t>(N) * C * L * sizeof(uint16_t), 4096u))
        : nullptr;

    const uint64_t ib_rel = align_up_sz(C * sizeof(float), 256u);
    const size_t slab_floats = static_cast<size_t>(ib_rel / sizeof(float)) + C;
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.snake_eps, 4);
    const uint64_t ak = hash_mix(
        hash_mix(reinterpret_cast<uintptr_t>(seg.snake_alpha->data),
                 reinterpret_cast<uintptr_t>(seg.snake_beta->data)),
        (static_cast<uint64_t>(C) << 34) | (static_cast<uint64_t>(eps_bits) << 2) |
            (seg.snake_inv_beta ? 2ULL : 0ULL) | (seg.snake_exp_params ? 1ULL : 0ULL));
    auto build_slab = [&]() -> std::vector<float> {
        auto al = fetch_tensor_as_f32_flat(seg.snake_alpha);
        auto bt = fetch_tensor_as_f32_flat(seg.snake_beta);
        std::vector<float> slab(slab_floats, 0.0f);
        const double eps_d = static_cast<double>(seg.snake_eps);
        for (uint32_t c = 0; c < C; ++c) {
            if (seg.snake_inv_beta) {
                slab[c] = al[c];
                slab[ib_rel / sizeof(float) + c] = bt[c];
            } else {
                const double a = seg.snake_exp_params ? std::exp(static_cast<double>(al[c])) : static_cast<double>(al[c]);
                const double b = seg.snake_exp_params ? std::exp(static_cast<double>(bt[c])) : static_cast<double>(bt[c]);
                slab[c] = static_cast<float>(a);
                slab[ib_rel / sizeof(float) + c] = static_cast<float>(1.0 / (b + eps_d));
            }
        }
        return slab;
    };
    uint64_t aux_dev_addr = 0;
    const std::vector<const ggml_tensor*> snake_ts = {seg.snake_alpha, seg.snake_beta};
    if (!st.get_or_stage_static_f32_slab(*rt, ak, snake_ts, build_slab, mmap, aux_dev_addr)) {
        auto slab = build_slab();
        const uint64_t aux_off = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), aux_off, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + aux_off;
    }

    Snake1dConfig cfg;
    cfg.N = N; cfg.C = C; cfg.L = L;
    cfg.tag_in = has_strided_in ? kTagSdScratch : kTagSdIn;
    cfg.offset_in = has_strided_in ? 0ULL : in_rem;
    cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
    cfg.tag_aux = kTagSdAux; cfg.offset_alpha = 0; cfg.offset_inv_beta = ib_rel;
    cfg.emit_end_barrier = true;

    uint64_t pk = hash_mix(0x52A4003DULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) | L);
    pk = hash_mix(pk, in_rem | (has_strided_in ? (1ULL << 16) : 0ULL));
    if (has_strided_in) {
        const auto& vs = seg.copy_src_4d;
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.ne[3]) << 48) | (static_cast<uint64_t>(vs.ne[2]) << 32) |
                              (static_cast<uint64_t>(vs.ne[1]) << 16) | vs.ne[0]);
        pk = hash_mix(pk, (static_cast<uint64_t>(vs.stride[1]) << 32) | vs.stride[2]);
        pk = hash_mix(pk, vs.stride[3]);
    }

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
        emit_snake_1d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (scratch_p) req.inputs.push_back({scratch_p->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::activation_1d() {
    const uint32_t L = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t C = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t N = static_cast<uint32_t>(seg.input->ne[2]);
    if (N == 0 || C == 0 || L == 0 || !seg.snake_alpha || !seg.snake_beta ||
        !seg.act1d_up_filter || !seg.act1d_down_filter) {
        return false;
    }

    uint64_t in_off = 0;
    size_t in_el = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_el)) return false;
    const uint64_t in_base = in_off & ~255ULL, in_rem = in_off & 255ULL;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(N) * C * L);

    const uint64_t ib_rel = align_up_sz(C * sizeof(float), 256u);
    const uint64_t fl_rel = ib_rel + align_up_sz(C * sizeof(float), 256u);
    const size_t slab_floats = static_cast<size_t>(fl_rel / sizeof(float)) + 24u;
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &seg.snake_eps, 4);
    uint64_t ak = hash_mix(reinterpret_cast<uintptr_t>(seg.snake_alpha->data),
                           reinterpret_cast<uintptr_t>(seg.snake_beta->data));
    ak = hash_mix(ak, hash_mix(reinterpret_cast<uintptr_t>(seg.act1d_up_filter->data),
                               reinterpret_cast<uintptr_t>(seg.act1d_down_filter->data)));
    ak = hash_mix(ak, (static_cast<uint64_t>(C) << 35) | (static_cast<uint64_t>(eps_bits) << 3) |
                          (seg.act1d_up_filter_reversed ? 4ULL : 0ULL) |
                          (seg.snake_inv_beta ? 2ULL : 0ULL) |
                          (seg.snake_exp_params ? 1ULL : 0ULL));

    // Validate shared 12-tap filters across channels if stored as channel-expanded [12, 1, 1, C]
    bool filter_ok = true;
    auto build_slab = [&]() -> std::vector<float> {
        auto al = fetch_tensor_as_f32_flat(seg.snake_alpha);
        auto bt = fetch_tensor_as_f32_flat(seg.snake_beta);
        auto uf_raw = fetch_tensor_as_f32_flat(seg.act1d_up_filter);
        auto df_raw = fetch_tensor_as_f32_flat(seg.act1d_down_filter);
        if (uf_raw.size() < 12u || df_raw.size() < 12u) {
            filter_ok = false;
            return {};
        }
        if (uf_raw.size() >= 12u * C) {
            for (uint32_t c = 1; c < C; ++c) {
                for (uint32_t k = 0; k < 12u; ++k) {
                    if (std::fabs(uf_raw[c * 12u + k] - uf_raw[k]) > 1e-6f) {
                        filter_ok = false;
                        return {};
                    }
                }
            }
        }
        if (df_raw.size() >= 12u * C) {
            for (uint32_t c = 1; c < C; ++c) {
                for (uint32_t k = 0; k < 12u; ++k) {
                    if (std::fabs(df_raw[c * 12u + k] - df_raw[k]) > 1e-6f) {
                        filter_ok = false;
                        return {};
                    }
                }
            }
        }
        float uf12[12], df12[12];
        for (uint32_t k = 0; k < 12u; ++k) {
            uf12[k] = seg.act1d_up_filter_reversed ? uf_raw[11u - k] : uf_raw[k];
            df12[k] = df_raw[k];
        }
        std::vector<float> f24;
        pack_activation_1d_filters_f32(uf12, df12, f24);
        std::vector<float> slab(slab_floats, 0.0f);
        const double eps_d = static_cast<double>(seg.snake_eps);
        for (uint32_t c = 0; c < C; ++c) {
            if (seg.snake_inv_beta) {
                slab[c] = al[c];
                slab[ib_rel / sizeof(float) + c] = bt[c];
            } else {
                const double a = seg.snake_exp_params ? std::exp(static_cast<double>(al[c]))
                                                      : static_cast<double>(al[c]);
                const double b = seg.snake_exp_params ? std::exp(static_cast<double>(bt[c]))
                                                      : static_cast<double>(bt[c]);
                slab[c] = static_cast<float>(a);
                slab[ib_rel / sizeof(float) + c] = static_cast<float>(1.0 / (b + eps_d));
            }
        }
        std::memcpy(slab.data() + fl_rel / sizeof(float), f24.data(), 24u * sizeof(float));
        return slab;
    };

    uint64_t aux_dev_addr = 0;
    const std::vector<const ggml_tensor*> act_ts = {
        seg.snake_alpha, seg.snake_beta, seg.act1d_up_filter, seg.act1d_down_filter,
    };
    if (!st.get_or_stage_static_f32_slab(*rt, ak, act_ts, build_slab, mmap, aux_dev_addr)) {
        auto slab = build_slab();
        if (!filter_ok || slab.empty()) return false;
        const uint64_t aux_off = pool.alloc_aux(slab.size() * sizeof(float));
        upload_f32_to_ion(pool.aux_ion(), aux_off, slab.data(), slab.size(), mmap);
        aux_dev_addr = pool.aux_ion().device_addr() + aux_off;
    } else if (!filter_ok) {
        return false;
    }

    Activation1dConfig cfg;
    cfg.N = N; cfg.C = C; cfg.L = L;
    cfg.tag_in = kTagSdIn; cfg.offset_in = in_rem;
    cfg.tag_out = kTagSdOut; cfg.offset_out = 0;
    cfg.tag_aux = kTagSdAux;
    cfg.offset_alpha = 0; cfg.offset_inv_beta = ib_rel; cfg.offset_filters = fl_rel;
    cfg.emit_end_barrier = true;

    uint64_t pk = hash_mix(0xAC71003EULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) | L);
    pk = hash_mix(pk, in_rem);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_activation_1d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_fused_block_calls++;
    return true;
}

bool SegmentRun::group_norm() {
    const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t C = static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
    if (N == 0 || C == 0 || (C % seg.num_groups) != 0) return false;

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base_off = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    const size_t elems = static_cast<size_t>(N) * C * H * W;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);

    const bool has_affine = (seg.gn_gamma != nullptr || seg.gn_beta != nullptr);
    GroupNorm2dConfig cfg;
    cfg.N = N; cfg.C = C; cfg.H = H; cfg.W = W;
    cfg.num_groups = seg.num_groups;
    cfg.eps = seg.eps;
    cfg.has_affine = has_affine;
    cfg.post_act = seg.act;
    cfg.tag_input = kTagSdIn;
    cfg.tag_output = kTagSdOut;
    cfg.tag_weight = kTagSdAux;
    cfg.tag_bias = kTagSdAux;
    cfg.weight_role = PatchRole::None;
    cfg.bias_role = PatchRole::None;
    cfg.offset_input = in_rem;
    cfg.offset_output = 0;
    cfg.emit_end_barrier = true;

    uint64_t aux_dev_addr = 0;
    if (has_affine) {
        cfg.offset_weight = 0;
        if (!st.get_or_stage_static_f32_pair(*rt, seg.gn_gamma, seg.gn_beta, C, C, 1.0f, 0.0f,
                                             mmap, aux_dev_addr, cfg.offset_bias)) {
            if (seg.gn_gamma) pool.prepare_cpu_read(seg.gn_gamma);
            if (seg.gn_beta) pool.prepare_cpu_read(seg.gn_beta);
            cfg.offset_bias = align_up_sz(C * sizeof(float), 256u);
            const size_t need = cfg.offset_bias + align_up_sz(C * sizeof(float), 256u);
            const uint64_t aux_base = pool.alloc_aux(need);
            std::vector<float> gw = seg.gn_gamma ? fetch_tensor_as_f32_flat(seg.gn_gamma) : std::vector<float>(C, 1.0f);
            std::vector<float> gb = seg.gn_beta ? fetch_tensor_as_f32_flat(seg.gn_beta) : std::vector<float>(C, 0.0f);
            stage_f32_to_ion(pool.aux_ion(), aux_base + cfg.offset_weight, gw.data(), C, mmap);
            stage_f32_to_ion(pool.aux_ion(), aux_base + cfg.offset_bias, gb.data(), C, mmap);
            if (mmap && pool.aux_ion().is_mapped()) {
                pool.aux_ion().flush(static_cast<size_t>(aux_base), need);
            }
            aux_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
    }

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
    uint64_t pk = hash_mix(0x62020012ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) |
                          (static_cast<uint64_t>(H) << 16) | W);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.num_groups) << 32) | eps_bits);
    pk = hash_mix(pk, (has_affine ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act) | (in_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_groupnorm_2d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base_off, make_tagged_addr(kTagSdIn, 0), 0});
    if (has_affine) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_groupnorm_calls++;
    return true;
}

bool SegmentRun::resnet() {
    const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
    const uint32_t IC = static_cast<uint32_t>(seg.input->ne[2]);
    const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
    const uint32_t OC = static_cast<uint32_t>(seg.rn_c2_w->ne[3]);
    if (N == 0 || IC == 0 || OC == 0 || H == 0 || W == 0) return false;

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base_off = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    // Fetch optional temb before allocating output (if temb was produced by NPU, materialize first)
    std::vector<float> temb_f32;
    if (seg.rn_temb) {
        uint64_t t_off = 0;
        size_t t_el = 0;
        if (pool.lookup_resident_bf16(seg.rn_temb, t_off, t_el)) {
            pool.sync_npu();
            temb_f32.resize(t_el);
            download_bf16_from_ion(pool.resident_ion(), t_off, temb_f32.data(), t_el, mmap);
        } else {
            pool.prepare_cpu_read(seg.rn_temb);
            temb_f32 = fetch_tensor_as_f32_flat(seg.rn_temb);
        }
        if (temb_f32.size() == OC && N > 1u) {
            std::vector<float> tiled(static_cast<size_t>(N) * OC);
            for (uint32_t n = 0; n < N; ++n) {
                std::memcpy(tiled.data() + static_cast<size_t>(n) * OC, temb_f32.data(), OC * sizeof(float));
            }
            temb_f32 = std::move(tiled);
        } else if (temb_f32.size() != static_cast<size_t>(N) * OC) {
            return false;
        }
    }

    if (!is_static_weight_tensor(seg.rn_c1_w)) pool.prepare_cpu_read(seg.rn_c1_w);
    if (!is_static_weight_tensor(seg.rn_c2_w)) pool.prepare_cpu_read(seg.rn_c2_w);
    if (seg.rn_sc_w && !is_static_weight_tensor(seg.rn_sc_w)) pool.prepare_cpu_read(seg.rn_sc_w);
    const bool rn_cacheable = is_static_weight_tensor(seg.rn_c1_w) &&
                              is_static_weight_tensor(seg.rn_c2_w) &&
                              (!seg.rn_sc_w || is_static_weight_tensor(seg.rn_sc_w));
    auto root_buf_of = [](const ggml_tensor* t) -> ggml_backend_buffer_t {
        while (t && t->view_src) t = t->view_src;
        return t ? t->buffer : nullptr;
    };
    ggml_backend_buffer_t c1_buf = root_buf_of(seg.rn_c1_w);
    ggml_backend_buffer_t c2_buf = root_buf_of(seg.rn_c2_w);
    ggml_backend_buffer_t sc_buf = seg.rn_sc_w ? root_buf_of(seg.rn_sc_w) : nullptr;
    uint64_t wk = hash_mix(
        hash_mix(sd_tensor_static_key(seg.rn_c1_w),
                 sd_tensor_static_key(seg.rn_c2_w)),
        seg.rn_sc_w ? sd_tensor_static_key(seg.rn_sc_w) : 0x5151ULL);

    const uint32_t c1_oc_pad = align_up_u32(OC, 16u), c1_k_pad = align_up_u32(9u * IC, 16u);
    const uint32_t c2_oc_pad = align_up_u32(OC, 16u), c2_k_pad = align_up_u32(9u * OC, 16u);
    const uint32_t sc_oc_pad = align_up_u32(OC, 16u), sc_k_pad = align_up_u32(IC, 16u);
    const uint64_t off_c1_w = 0;
    const uint64_t off_c2_w = align_up_sz(static_cast<size_t>(c1_oc_pad) * c1_k_pad * 2u, 256u);
    uint64_t w_total = off_c2_w + align_up_sz(static_cast<size_t>(c2_oc_pad) * c2_k_pad * 2u, 256u);
    uint64_t off_sc_w = 0;
    if (seg.rn_sc_w) {
        off_sc_w = w_total;
        w_total += align_up_sz(static_cast<size_t>(sc_oc_pad) * sc_k_pad * 2u, 256u);
    }

    std::shared_ptr<IonBuffer> w_ion = rn_cacheable ? st.find_cached_weight(wk).ion : nullptr;
    if (!w_ion) {
        st.stats.weight_cache_misses++;
        std::vector<uint16_t> c1_w, c2_w, sc_w;
        repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c1_w).data(),
                                         3, 3, IC, OC, c1_k_pad, c1_oc_pad, c1_w);
        repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c2_w).data(),
                                         3, 3, OC, OC, c2_k_pad, c2_oc_pad, c2_w);
        w_ion = rn_cacheable
                    ? std::make_shared<IonBuffer>(rt->alloc_ion(align_up_sz(w_total, 4096u)))
                    : st.alloc_transient_weight(*rt, align_up_sz(w_total, 4096u), mmap);
        w_ion->upload(c1_w.data(), c1_w.size() * 2u, off_c1_w);
        w_ion->upload(c2_w.data(), c2_w.size() * 2u, off_c2_w);
        if (seg.rn_sc_w) {
            repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_sc_w).data(),
                                             1, 1, IC, OC, sc_k_pad, sc_oc_pad, sc_w);
            w_ion->upload(sc_w.data(), sc_w.size() * 2u, off_sc_w);
        }
        if (rn_cacheable) {
            std::vector<ggml_backend_buffer_t> extra_owners;
            if (c2_buf && c2_buf != c1_buf) extra_owners.push_back(c2_buf);
            if (sc_buf && sc_buf != c1_buf && sc_buf != c2_buf) extra_owners.push_back(sc_buf);
            st.insert_cached_weight(wk, w_ion, 0ULL, c1_buf, OC, IC, align_up_sz(w_total, 4096u),
                                    kMaxSdWeightBytes, std::move(extra_owners));
        }
    } else {
        st.stats.weight_cache_hits++;
    }

    ResNetBlock2dConfig cfg;
    cfg.N = N; cfg.H = H; cfg.W = W; cfg.IC = IC; cfg.OC = OC;
    cfg.num_groups = seg.rn_gn1_groups;
    cfg.eps = seg.rn_gn1_eps;
    cfg.has_temb = (seg.rn_temb != nullptr);
    cfg.has_shortcut = (seg.rn_sc_w != nullptr);
    cfg.tag_act = kTagSdScratch;
    cfg.tag_in = kTagSdIn;
    cfg.tag_out = kTagSdOut;
    cfg.tag_temb = kTagSdAux;
    cfg.emit_end_barrier = true;

    cfg.conv1.N = N; cfg.conv1.IC = IC; cfg.conv1.IH = H; cfg.conv1.IW = W;
    cfg.conv1.OC = OC; cfg.conv1.KH = 3; cfg.conv1.KW = 3;
    cfg.conv1.stride_h = 1; cfg.conv1.stride_w = 1;
    cfg.conv1.pad_top = cfg.conv1.pad_bottom = cfg.conv1.pad_left = cfg.conv1.pad_right = 1;
    cfg.conv1.has_bias = (seg.rn_c1_b != nullptr);
    cfg.conv1.tag_in = kTagSdScratch; cfg.conv1.tag_out = kTagSdScratch; cfg.conv1.tag_scratch = kTagSdScratch;
    cfg.conv1.tag_weight = kTagSdWeight; cfg.conv1.tag_bias = kTagSdAux;
    cfg.conv1.offset_weight = off_c1_w;

    cfg.conv2 = cfg.conv1;
    cfg.conv2.IC = OC;
    cfg.conv2.has_bias = (seg.rn_c2_b != nullptr);
    cfg.conv2.offset_weight = off_c2_w;

    auto sp1 = plan_conv2d_scratch(cfg.conv1);
    auto sp2 = plan_conv2d_scratch(cfg.conv2);

    const size_t out_elems = static_cast<size_t>(N) * OC * H * W;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

    uint64_t soff = 0;
    cfg.offset_in = in_rem;
    cfg.offset_out = 0;
    const size_t h1_sz = align_up_sz(static_cast<size_t>(N) * IC * H * W * 2u, 256u);
    const size_t out_sz = align_up_sz(out_elems * 2u, 256u);
    cfg.offset_h1 = soff; soff += h1_sz;
    cfg.offset_h2 = soff; soff += out_sz;
    // h1 is dead once Conv1 produces h2; reuse h1's slot for h3 when h1 >= out_sz!
    if (h1_sz >= out_sz) {
        cfg.offset_h3 = cfg.offset_h1;
    } else {
        cfg.offset_h3 = soff; soff += out_sz;
    }
    if (cfg.has_shortcut) {
        cfg.offset_skip = soff; soff += out_sz;
    } else {
        cfg.offset_skip = 0;
    }
    const uint64_t off_nhwc_in = soff; soff += std::max(sp1.nhwc_in_bytes, sp2.nhwc_in_bytes);
    const uint64_t off_im2col = soff; soff += std::max(sp1.im2col_bytes, sp2.im2col_bytes);
    const uint64_t off_nhwc_out = soff; soff += std::max(sp1.nhwc_out_bytes, sp2.nhwc_out_bytes);

    cfg.conv1.offset_nhwc_in = off_nhwc_in;
    cfg.conv1.offset_im2col = off_im2col;
    cfg.conv1.offset_nhwc_out = off_nhwc_out;
    cfg.conv2.offset_nhwc_in = off_nhwc_in;
    cfg.conv2.offset_im2col = off_im2col;
    cfg.conv2.offset_nhwc_out = off_nhwc_out;

    const bool gn1_aff = (seg.rn_gn1_w != nullptr || seg.rn_gn1_b != nullptr);
    const bool gn2_aff = (seg.rn_gn2_w != nullptr || seg.rn_gn2_b != nullptr);
    cfg.norm1.N = N; cfg.norm1.C = IC; cfg.norm1.H = H; cfg.norm1.W = W;
    cfg.norm1.num_groups = seg.rn_gn1_groups; cfg.norm1.eps = seg.rn_gn1_eps;
    cfg.norm1.has_affine = gn1_aff; cfg.norm1.post_act = DiffusionActKind::Silu;
    cfg.norm1.tag_input = kTagSdIn; cfg.norm1.tag_output = kTagSdScratch;
    cfg.norm1.tag_weight = kTagSdAux; cfg.norm1.tag_bias = kTagSdAux;
    cfg.norm1.weight_role = PatchRole::None; cfg.norm1.bias_role = PatchRole::None;

    cfg.norm2 = cfg.norm1;
    cfg.norm2.C = OC;
    cfg.norm2.num_groups = seg.rn_gn2_groups; cfg.norm2.eps = seg.rn_gn2_eps;
    cfg.norm2.has_affine = gn2_aff;
    cfg.norm2.tag_input = kTagSdScratch;

    if (cfg.has_shortcut) {
        cfg.shortcut.N = N; cfg.shortcut.IC = IC; cfg.shortcut.IH = H; cfg.shortcut.IW = W;
        cfg.shortcut.OC = OC; cfg.shortcut.KH = 1; cfg.shortcut.KW = 1;
        cfg.shortcut.stride_h = 1; cfg.shortcut.stride_w = 1;
        cfg.shortcut.pad_top = cfg.shortcut.pad_bottom = cfg.shortcut.pad_left = cfg.shortcut.pad_right = 0;
        cfg.shortcut.has_bias = (seg.rn_sc_b != nullptr);
        cfg.shortcut.tag_in = kTagSdIn; cfg.shortcut.tag_out = kTagSdScratch; cfg.shortcut.tag_scratch = kTagSdScratch;
        cfg.shortcut.tag_weight = kTagSdWeight; cfg.shortcut.tag_bias = kTagSdAux;
        cfg.shortcut.offset_weight = off_sc_w;
        cfg.shortcut.offset_nhwc_in = off_nhwc_in;
        cfg.shortcut.offset_nhwc_out = off_nhwc_out;
    }

    uint64_t aoff = 0;
    auto reserve_f32 = [&](bool en, uint32_t cnt, uint64_t& dst_off) {
        if (en) { dst_off = aoff; aoff += align_up_sz(cnt * sizeof(float), 256u); }
    };
    reserve_f32(gn1_aff, IC, cfg.norm1.offset_weight);
    reserve_f32(gn1_aff, IC, cfg.norm1.offset_bias);
    reserve_f32(cfg.conv1.has_bias, c1_oc_pad, cfg.conv1.offset_bias);
    reserve_f32(cfg.has_temb, N * OC, cfg.offset_temb);
    reserve_f32(gn2_aff, OC, cfg.norm2.offset_weight);
    reserve_f32(gn2_aff, OC, cfg.norm2.offset_bias);
    reserve_f32(cfg.conv2.has_bias, c2_oc_pad, cfg.conv2.offset_bias);
    reserve_f32(cfg.has_shortcut && cfg.shortcut.has_bias, sc_oc_pad, cfg.shortcut.offset_bias);

    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(soff, 4096u)));
    const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(std::max<uint64_t>(aoff, 256u)));
    auto& aux_ion = pool.aux_ion();
    if (gn1_aff) {
        if (seg.rn_gn1_w && !is_static_weight_tensor(seg.rn_gn1_w)) pool.prepare_cpu_read(seg.rn_gn1_w);
        if (seg.rn_gn1_b && !is_static_weight_tensor(seg.rn_gn1_b)) pool.prepare_cpu_read(seg.rn_gn1_b);
        auto w1 = seg.rn_gn1_w ? fetch_tensor_as_f32_flat(seg.rn_gn1_w) : std::vector<float>(IC, 1.0f);
        auto b1 = seg.rn_gn1_b ? fetch_tensor_as_f32_flat(seg.rn_gn1_b) : std::vector<float>(IC, 0.0f);
        stage_f32_to_ion(aux_ion, aux_base + cfg.norm1.offset_weight, w1.data(), IC, mmap);
        stage_f32_to_ion(aux_ion, aux_base + cfg.norm1.offset_bias, b1.data(), IC, mmap);
    }
    if (cfg.conv1.has_bias) {
        if (!is_static_weight_tensor(seg.rn_c1_b)) pool.prepare_cpu_read(seg.rn_c1_b);
        auto b = fetch_tensor_as_f32_flat(seg.rn_c1_b);
        b.resize(c1_oc_pad, 0.0f);
        stage_f32_to_ion(aux_ion, aux_base + cfg.conv1.offset_bias, b.data(), c1_oc_pad, mmap);
    }
    if (cfg.has_temb) stage_f32_to_ion(aux_ion, aux_base + cfg.offset_temb, temb_f32.data(), temb_f32.size(), mmap);
    if (gn2_aff) {
        if (seg.rn_gn2_w && !is_static_weight_tensor(seg.rn_gn2_w)) pool.prepare_cpu_read(seg.rn_gn2_w);
        if (seg.rn_gn2_b && !is_static_weight_tensor(seg.rn_gn2_b)) pool.prepare_cpu_read(seg.rn_gn2_b);
        auto w2 = seg.rn_gn2_w ? fetch_tensor_as_f32_flat(seg.rn_gn2_w) : std::vector<float>(OC, 1.0f);
        auto b2 = seg.rn_gn2_b ? fetch_tensor_as_f32_flat(seg.rn_gn2_b) : std::vector<float>(OC, 0.0f);
        stage_f32_to_ion(aux_ion, aux_base + cfg.norm2.offset_weight, w2.data(), OC, mmap);
        stage_f32_to_ion(aux_ion, aux_base + cfg.norm2.offset_bias, b2.data(), OC, mmap);
    }
    if (cfg.conv2.has_bias) {
        if (!is_static_weight_tensor(seg.rn_c2_b)) pool.prepare_cpu_read(seg.rn_c2_b);
        auto b = fetch_tensor_as_f32_flat(seg.rn_c2_b);
        b.resize(c2_oc_pad, 0.0f);
        stage_f32_to_ion(aux_ion, aux_base + cfg.conv2.offset_bias, b.data(), c2_oc_pad, mmap);
    }
    if (cfg.has_shortcut && cfg.shortcut.has_bias) {
        if (!is_static_weight_tensor(seg.rn_sc_b)) pool.prepare_cpu_read(seg.rn_sc_b);
        auto b = fetch_tensor_as_f32_flat(seg.rn_sc_b);
        b.resize(sc_oc_pad, 0.0f);
        stage_f32_to_ion(aux_ion, aux_base + cfg.shortcut.offset_bias, b.data(), sc_oc_pad, mmap);
    }
    if (mmap && aoff > 0 && aux_ion.is_mapped()) {
        aux_ion.flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
    }

    uint32_t eps1_bits = 0, eps2_bits = 0;
    std::memcpy(&eps1_bits, &cfg.norm1.eps, sizeof(eps1_bits));
    std::memcpy(&eps2_bits, &cfg.norm2.eps, sizeof(eps2_bits));
    uint64_t pk = hash_mix(0x9E52E713ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(IC) << 48) | (static_cast<uint64_t>(OC) << 32) |
                          (static_cast<uint64_t>(H) << 16) | W);
    pk = hash_mix(pk, (static_cast<uint64_t>(N) << 32) |
                          (static_cast<uint64_t>(cfg.norm1.num_groups) << 16) | cfg.norm2.num_groups);
    pk = hash_mix(pk, (static_cast<uint64_t>(eps1_bits) << 32) | eps2_bits);
    const uint64_t flags = (cfg.has_temb ? 1ULL : 0ULL) | (cfg.has_shortcut ? 2ULL : 0ULL) |
                           (gn1_aff ? 4ULL : 0ULL) | (gn2_aff ? 8ULL : 0ULL) |
                           (cfg.conv1.has_bias ? 16ULL : 0ULL) | (cfg.conv2.has_bias ? 32ULL : 0ULL) |
                           ((cfg.has_shortcut && cfg.shortcut.has_bias) ? 64ULL : 0ULL) | (in_rem << 8);
    pk = hash_mix(pk, flags);

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_resnet_block_2d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base_off, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
    req.inputs.push_back({aux_ion.device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_resnet_calls++;
    return true;
}

bool SegmentRun::upsample() {
    Upsample2dConfig cfg;
    if (seg.up_1d_rate > 1u) {
        cfg.N = seg.lt_n;
        cfg.C = seg.lt_c;
        cfg.IH = 1u;
        cfg.IW = seg.lt_w;
        cfg.OH = 1u;
        cfg.OW = seg.lt_w * seg.up_1d_rate;
    } else {
        cfg.N = static_cast<uint32_t>(seg.input->ne[3]);
        cfg.C = static_cast<uint32_t>(seg.input->ne[2]);
        cfg.IH = static_cast<uint32_t>(seg.input->ne[1]);
        cfg.IW = static_cast<uint32_t>(seg.input->ne[0]);
        cfg.OH = static_cast<uint32_t>(seg.output->ne[1]);
        cfg.OW = static_cast<uint32_t>(seg.output->ne[0]);
    }
    cfg.mode = seg.up_mode;
    cfg.align_corners = seg.up_align_corners;
    cfg.tag_in = kTagSdIn;
    cfg.tag_out = kTagSdOut;
    cfg.tag_scratch = kTagSdScratch;
    cfg.tag_weights = kTagSdAux;
    cfg.emit_end_barrier = true;

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base_off = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    const size_t out_elems = static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.OW;
    const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);
    cfg.offset_in = in_rem;
    cfg.offset_out = 0;
    cfg.offset_scratch = 0;

    IonBuffer* scratch_ptr = nullptr;
    uint64_t aux_base = 0;
    if (cfg.mode == UpsampleMode2d::Bilinear) {
        const size_t scr_bytes = align_up_sz(static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.IW * 2u, 256u);
        scratch_ptr = &pool.scratch_ion(scr_bytes);
        std::vector<uint16_t> bh, bw;
        fill_upsample_2d_bilinear_weights(cfg.IH, cfg.IW, cfg.OH, cfg.OW, cfg.align_corners, bh, bw);
        cfg.offset_bh = 0;
        cfg.offset_bw = align_up_sz(bh.size() * 2u, 256u);
        const size_t need = cfg.offset_bw + align_up_sz(bw.size() * 2u, 256u);
        aux_base = pool.alloc_aux(need);
        pool.aux_ion().upload(bh.data(), bh.size() * 2u, static_cast<size_t>(aux_base + cfg.offset_bh));
        pool.aux_ion().upload(bw.data(), bw.size() * 2u, static_cast<size_t>(aux_base + cfg.offset_bw));
    }

    uint64_t pk = hash_mix(0x095A0014ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.N) << 48) | (static_cast<uint64_t>(cfg.C) << 32) |
                          (static_cast<uint64_t>(cfg.IH) << 16) | cfg.IW);
    pk = hash_mix(pk, (static_cast<uint64_t>(cfg.OH) << 32) | (static_cast<uint64_t>(cfg.OW) << 16) |
                          (static_cast<uint64_t>(cfg.mode) << 1) | (cfg.align_corners ? 1ULL : 0ULL) | (in_rem << 8));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_upsample_2d_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base_off, make_tagged_addr(kTagSdIn, 0), 0});
    if (scratch_ptr) req.inputs.push_back({scratch_ptr->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
    if (cfg.mode == UpsampleMode2d::Bilinear) {
        req.inputs.push_back({pool.aux_ion().device_addr() + aux_base, make_tagged_addr(kTagSdAux, 0), 0});
    }
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_upsample_calls++;
    return true;
}

} // namespace cv84x6::backend::sd_exec
