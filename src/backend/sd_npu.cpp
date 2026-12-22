#include "sd_state.hpp"

#include <cmath>
#include <stdexcept>

namespace cv84x6::backend::sd_exec {

namespace {

inline uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline void upload_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        f32_to_bf16_vec(src, reinterpret_cast<uint16_t*>(p + off), n);
        ion.flush(off, n * sizeof(uint16_t));
    } else {
        std::vector<uint16_t> tmp(n);
        f32_to_bf16_vec(src, tmp.data(), n);
        ion.upload(tmp.data(), n * sizeof(uint16_t), off);
    }
}

inline void upload_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(float);
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        std::memcpy(p + off, src, bytes);
        ion.flush(off, bytes);
    } else {
        ion.upload(src, bytes, off);
    }
}

inline void download_bf16_from_ion(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap) {
    if (n == 0) return;
    const uint8_t* p = mmap ? static_cast<const uint8_t*>(ion.map()) : nullptr;
    if (p) {
        ion.invalidate(off, n * sizeof(uint16_t));
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(p + off), dst, n);
    } else {
        std::vector<uint16_t> tmp(n);
        ion.download(tmp.data(), n * sizeof(uint16_t), off);
        bf16_to_f32_vec(tmp.data(), dst, n);
    }
}

inline void upload_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src)) {
        const ggml_tensor* base = src->view_src ? src->view_src : src;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = find_buffer(base->buffer)) {
                const uint64_t src_off = bctx->offset_of(base) + (src->view_src ? src->view_offs : 0u);
                bool has_shadow = false;
                {
                    std::lock_guard<std::mutex> lk(bctx->mu);
                    has_shadow = (bctx->host_shadows.find(bctx->offset_of(base)) != bctx->host_shadows.end());
                }
                if (!has_shadow && bctx->ion.valid()) {
                    const uint8_t* sp = static_cast<const uint8_t*>(bctx->ion.map());
                    uint8_t* dp = static_cast<uint8_t*>(ion.map());
                    if (sp && dp) {
                        bctx->ion.invalidate(src_off, n * sizeof(float));
                        f32_to_bf16_vec(reinterpret_cast<const float*>(sp + src_off),
                                        reinterpret_cast<uint16_t*>(dp + off), n);
                        ion.flush(off, n * sizeof(uint16_t));
                        return;
                    }
                }
            }
        }
    }
    auto v = fetch_tensor_as_f32_flat(src);
    upload_bf16_to_ion(ion, off, v.data(), n, mmap);
}

inline void download_bf16_to_tensor(IonBuffer& ion, uint64_t off, const ggml_tensor* dst, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && dst && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst)) {
        const ggml_tensor* base = dst->view_src ? dst->view_src : dst;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = find_buffer(base->buffer)) {
                const uint64_t dst_off = bctx->offset_of(base) + (dst->view_src ? dst->view_offs : 0u);
                if (bctx->ion.valid()) {
                    const uint8_t* sp = static_cast<const uint8_t*>(ion.map());
                    uint8_t* dp = static_cast<uint8_t*>(bctx->ion.map());
                    if (sp && dp) {
                        ion.invalidate(off, n * sizeof(uint16_t));
                        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(sp + off),
                                        reinterpret_cast<float*>(dp + dst_off), n);
                        bctx->ion.flush(dst_off, n * sizeof(float));
                        std::lock_guard<std::mutex> lk(bctx->mu);
                        bctx->host_shadows.erase(bctx->offset_of(base));
                        return;
                    }
                }
            }
        }
    }
    std::vector<float> out_f32(n);
    download_bf16_from_ion(ion, off, out_f32.data(), n, mmap);
    store_f32_to_tensor(dst, out_f32);
}

} // namespace

bool execute_sd_segment_npu(BackendContext& ctx, SdRuntimeState& st,
                                   const SdGraphSegment& seg) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;
    const bool mmap = ctx.opt_mmap_ion;
    const uint64_t topo_hash =
        (static_cast<uint64_t>(rt->topology().core_start) << 8) | rt->topology().num_cores;

    switch (seg.kind) {
        case SdGraphSegment::Kind::FusedConv2D: {
            const uint32_t IW = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
            const uint32_t KW = static_cast<uint32_t>(seg.weight->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(seg.weight->ne[1]);
            const uint32_t OC = static_cast<uint32_t>(seg.weight->ne[3]);
            if (N == 0 || IC == 0 || OC == 0 || (seg.dh != 1u || seg.dw != 1u)) return false;

            Conv2dConfig cfg;
            cfg.N = N;
            cfg.IC = IC;
            cfg.IH = IH;
            cfg.IW = IW;
            cfg.OC = OC;
            cfg.KH = KH;
            cfg.KW = KW;
            cfg.stride_h = seg.sh;
            cfg.stride_w = seg.sw;
            cfg.pad_top = seg.ph;
            cfg.pad_bottom = seg.ph;
            cfg.pad_left = seg.pw;
            cfg.pad_right = seg.pw;
            cfg.dil_h = seg.dh;
            cfg.dil_w = seg.dw;
            cfg.input_is_nchw = true;
            cfg.output_is_nchw = true;
            cfg.is_quantized = false;
            cfg.has_bias = (seg.bias != nullptr);
            cfg.post_act = seg.act;
            cfg.tag_in = kTagSdAct;
            cfg.tag_out = kTagSdAct;
            cfg.tag_scratch = kTagSdAct;
            cfg.tag_weight = kTagSdWeight;
            cfg.tag_bias = kTagSdAux;
            cfg.emit_end_barrier = true;

            auto sp = plan_conv2d_scratch(cfg);
            if (sp.OH == 0 || sp.OW == 0) return false;

            uint32_t oc_pad = 0, k_pad = 0;
            auto w_ion = st.get_or_pack_conv_weight(*rt, seg.weight, IC, OC, KH, KW, mmap, oc_pad, k_pad);

            uint64_t off = 0;
            const size_t in_elems = static_cast<size_t>(N) * IC * IH * IW;
            const size_t out_elems = static_cast<size_t>(N) * OC * sp.OH * sp.OW;
            cfg.offset_in = off;
            off += align_up_sz(in_elems * sizeof(uint16_t), 256u);
            cfg.offset_out = off;
            off += align_up_sz(out_elems * sizeof(uint16_t), 256u);
            cfg.offset_nhwc_in = off;
            off += sp.nhwc_in_bytes;
            cfg.offset_im2col = off;
            off += sp.im2col_bytes;
            cfg.offset_nhwc_out = off;
            off += sp.nhwc_out_bytes;
            cfg.offset_weight = 0;
            cfg.offset_bias = 0;

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (cfg.has_bias) {
                auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
                b_f32.resize(sp.oc_pad, 0.0f);
                aux_ptr = &st.ensure_aux_ion(*rt, b_f32.size() * sizeof(float), mmap);
                upload_f32_to_ion(*aux_ptr, 0, b_f32.data(), b_f32.size(), mmap);
            }

            uint64_t pk = hash_mix(0xC02D0001ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(IC) << 32) |
                                  (static_cast<uint64_t>(IH) << 16) | IW);
            pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(KH) << 16) | KW);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.stride_h) << 24) | (static_cast<uint64_t>(cfg.stride_w) << 16) |
                                  (static_cast<uint64_t>(cfg.pad_top) << 8) | cfg.pad_left);
            pk = hash_mix(pk, (cfg.has_bias ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_conv2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_conv2d_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::FusedGroupNorm2D: {
            const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t C = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
            if (N == 0 || C == 0 || (C % seg.num_groups) != 0) return false;

            const bool has_affine = (seg.gn_gamma != nullptr || seg.gn_beta != nullptr);
            GroupNorm2dConfig cfg;
            cfg.N = N;
            cfg.C = C;
            cfg.H = H;
            cfg.W = W;
            cfg.num_groups = seg.num_groups;
            cfg.eps = seg.eps;
            cfg.has_affine = has_affine;
            cfg.post_act = seg.act;
            cfg.tag_input = kTagSdAct;
            cfg.tag_output = kTagSdAct;
            cfg.tag_weight = kTagSdAux;
            cfg.tag_bias = kTagSdAux;
            cfg.weight_role = PatchRole::None;
            cfg.bias_role = PatchRole::None;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(N) * C * H * W;
            cfg.offset_input = 0;
            cfg.offset_output = align_up_sz(elems * sizeof(uint16_t), 256u);
            const size_t act_need = cfg.offset_output + align_up_sz(elems * sizeof(uint16_t), 256u);

            auto& act_ion = st.ensure_act_ion(*rt, act_need, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_input, seg.input, elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (has_affine) {
                cfg.offset_weight = 0;
                cfg.offset_bias = align_up_sz(C * sizeof(float), 256u);
                const size_t need = cfg.offset_bias + align_up_sz(C * sizeof(float), 256u);
                aux_ptr = &st.ensure_aux_ion(*rt, need, mmap);
                std::vector<float> gw = seg.gn_gamma ? fetch_tensor_as_f32_flat(seg.gn_gamma) : std::vector<float>(C, 1.0f);
                std::vector<float> gb = seg.gn_beta ? fetch_tensor_as_f32_flat(seg.gn_beta) : std::vector<float>(C, 0.0f);
                upload_f32_to_ion(*aux_ptr, cfg.offset_weight, gw.data(), C, mmap);
                upload_f32_to_ion(*aux_ptr, cfg.offset_bias, gb.data(), C, mmap);
            }

            uint32_t eps_bits = 0;
            std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
            uint64_t pk = hash_mix(0x62020002ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) |
                                  (static_cast<uint64_t>(H) << 16) | W);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.num_groups) << 32) | eps_bits);
            pk = hash_mix(pk, (has_affine ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_groupnorm_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_groupnorm_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::FusedResNet2D: {
            const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t OC = static_cast<uint32_t>(seg.rn_c2_w->ne[3]);

            const uint64_t wk = hash_mix(
                hash_mix(reinterpret_cast<uintptr_t>(seg.rn_c1_w->data),
                         reinterpret_cast<uintptr_t>(seg.rn_c2_w->data)),
                seg.rn_sc_w ? reinterpret_cast<uintptr_t>(seg.rn_sc_w->data) : 0x5151ULL);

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

            std::shared_ptr<IonBuffer> w_ion;
            auto wit = st.weight_cache.find(wk);
            if (wit != st.weight_cache.end()) {
                w_ion = wit->second.ion;
            } else {
                std::vector<uint16_t> c1_w, c2_w, sc_w;
                repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c1_w).data(),
                                                 3, 3, IC, OC, c1_k_pad, c1_oc_pad, c1_w);
                repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c2_w).data(),
                                                 3, 3, OC, OC, c2_k_pad, c2_oc_pad, c2_w);
                w_ion = std::make_shared<IonBuffer>(rt->alloc_ion(align_up_sz(w_total, 4096u)));
                w_ion->upload(c1_w.data(), c1_w.size() * 2u, off_c1_w);
                w_ion->upload(c2_w.data(), c2_w.size() * 2u, off_c2_w);
                if (seg.rn_sc_w) {
                    repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_sc_w).data(),
                                                     1, 1, IC, OC, sc_k_pad, sc_oc_pad, sc_w);
                    w_ion->upload(sc_w.data(), sc_w.size() * 2u, off_sc_w);
                }
                st.insert_cached_weight(wk, w_ion, seg.rn_c1_w->buffer, OC, IC, align_up_sz(w_total, 4096u));
            }

            ResNetBlock2dConfig cfg;
            cfg.N = 1;
            cfg.H = H;
            cfg.W = W;
            cfg.IC = IC;
            cfg.OC = OC;
            cfg.num_groups = seg.rn_gn1_groups;
            cfg.eps = seg.rn_gn1_eps;
            cfg.has_temb = (seg.rn_temb != nullptr);
            cfg.has_shortcut = (seg.rn_sc_w != nullptr);
            cfg.tag_act = kTagSdAct;
            cfg.tag_temb = kTagSdAux;
            cfg.emit_end_barrier = true;

            cfg.conv1.N = 1; cfg.conv1.IC = IC; cfg.conv1.IH = H; cfg.conv1.IW = W;
            cfg.conv1.OC = OC; cfg.conv1.KH = 3; cfg.conv1.KW = 3;
            cfg.conv1.stride_h = 1; cfg.conv1.stride_w = 1;
            cfg.conv1.pad_top = cfg.conv1.pad_bottom = cfg.conv1.pad_left = cfg.conv1.pad_right = 1;
            cfg.conv1.has_bias = (seg.rn_c1_b != nullptr);
            cfg.conv1.tag_in = kTagSdAct; cfg.conv1.tag_out = kTagSdAct; cfg.conv1.tag_scratch = kTagSdAct;
            cfg.conv1.tag_weight = kTagSdWeight; cfg.conv1.tag_bias = kTagSdAux;
            cfg.conv1.offset_weight = off_c1_w;

            cfg.conv2 = cfg.conv1;
            cfg.conv2.IC = OC;
            cfg.conv2.has_bias = (seg.rn_c2_b != nullptr);
            cfg.conv2.offset_weight = off_c2_w;

            auto sp1 = plan_conv2d_scratch(cfg.conv1);
            auto sp2 = plan_conv2d_scratch(cfg.conv2);

            uint64_t off = 0;
            const size_t in_elems = static_cast<size_t>(IC) * H * W;
            const size_t out_elems = static_cast<size_t>(OC) * H * W;
            cfg.offset_in = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_h1 = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_h2 = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_h3 = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_skip = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_out = off; off += align_up_sz(out_elems * 2u, 256u);
            const uint64_t off_nhwc_in = off; off += std::max(sp1.nhwc_in_bytes, sp2.nhwc_in_bytes);
            const uint64_t off_im2col = off; off += std::max(sp1.im2col_bytes, sp2.im2col_bytes);
            const uint64_t off_nhwc_out = off; off += std::max(sp1.nhwc_out_bytes, sp2.nhwc_out_bytes);

            cfg.conv1.offset_nhwc_in = off_nhwc_in;
            cfg.conv1.offset_im2col = off_im2col;
            cfg.conv1.offset_nhwc_out = off_nhwc_out;
            cfg.conv2.offset_nhwc_in = off_nhwc_in;
            cfg.conv2.offset_im2col = off_im2col;
            cfg.conv2.offset_nhwc_out = off_nhwc_out;

            const bool gn1_aff = (seg.rn_gn1_w != nullptr || seg.rn_gn1_b != nullptr);
            const bool gn2_aff = (seg.rn_gn2_w != nullptr || seg.rn_gn2_b != nullptr);
            cfg.norm1.N = 1; cfg.norm1.C = IC; cfg.norm1.H = H; cfg.norm1.W = W;
            cfg.norm1.num_groups = seg.rn_gn1_groups; cfg.norm1.eps = seg.rn_gn1_eps;
            cfg.norm1.has_affine = gn1_aff; cfg.norm1.post_act = DiffusionActKind::Silu;
            cfg.norm1.tag_input = kTagSdAct; cfg.norm1.tag_output = kTagSdAct;
            cfg.norm1.tag_weight = kTagSdAux; cfg.norm1.tag_bias = kTagSdAux;
            cfg.norm1.weight_role = PatchRole::None; cfg.norm1.bias_role = PatchRole::None;

            cfg.norm2 = cfg.norm1;
            cfg.norm2.C = OC;
            cfg.norm2.num_groups = seg.rn_gn2_groups; cfg.norm2.eps = seg.rn_gn2_eps;
            cfg.norm2.has_affine = gn2_aff;

            if (cfg.has_shortcut) {
                cfg.shortcut.N = 1; cfg.shortcut.IC = IC; cfg.shortcut.IH = H; cfg.shortcut.IW = W;
                cfg.shortcut.OC = OC; cfg.shortcut.KH = 1; cfg.shortcut.KW = 1;
                cfg.shortcut.stride_h = 1; cfg.shortcut.stride_w = 1;
                cfg.shortcut.pad_top = cfg.shortcut.pad_bottom = cfg.shortcut.pad_left = cfg.shortcut.pad_right = 0;
                cfg.shortcut.has_bias = (seg.rn_sc_b != nullptr);
                cfg.shortcut.tag_in = kTagSdAct; cfg.shortcut.tag_out = kTagSdAct; cfg.shortcut.tag_scratch = kTagSdAct;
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
            reserve_f32(cfg.conv1.has_bias, OC, cfg.conv1.offset_bias);
            reserve_f32(cfg.has_temb, OC, cfg.offset_temb);
            reserve_f32(gn2_aff, OC, cfg.norm2.offset_weight);
            reserve_f32(gn2_aff, OC, cfg.norm2.offset_bias);
            reserve_f32(cfg.conv2.has_bias, OC, cfg.conv2.offset_bias);
            reserve_f32(cfg.has_shortcut && cfg.shortcut.has_bias, OC, cfg.shortcut.offset_bias);

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            auto& aux_ion = st.ensure_aux_ion(*rt, std::max<uint64_t>(aoff, 256u), mmap);
            if (gn1_aff) {
                auto w1 = seg.rn_gn1_w ? fetch_tensor_as_f32_flat(seg.rn_gn1_w) : std::vector<float>(IC, 1.0f);
                auto b1 = seg.rn_gn1_b ? fetch_tensor_as_f32_flat(seg.rn_gn1_b) : std::vector<float>(IC, 0.0f);
                upload_f32_to_ion(aux_ion, cfg.norm1.offset_weight, w1.data(), IC, mmap);
                upload_f32_to_ion(aux_ion, cfg.norm1.offset_bias, b1.data(), IC, mmap);
            }
            if (cfg.conv1.has_bias) upload_f32_to_ion(aux_ion, cfg.conv1.offset_bias, fetch_tensor_as_f32_flat(seg.rn_c1_b).data(), OC, mmap);
            if (cfg.has_temb) upload_f32_to_ion(aux_ion, cfg.offset_temb, fetch_tensor_as_f32_flat(seg.rn_temb).data(), OC, mmap);
            if (gn2_aff) {
                auto w2 = seg.rn_gn2_w ? fetch_tensor_as_f32_flat(seg.rn_gn2_w) : std::vector<float>(OC, 1.0f);
                auto b2 = seg.rn_gn2_b ? fetch_tensor_as_f32_flat(seg.rn_gn2_b) : std::vector<float>(OC, 0.0f);
                upload_f32_to_ion(aux_ion, cfg.norm2.offset_weight, w2.data(), OC, mmap);
                upload_f32_to_ion(aux_ion, cfg.norm2.offset_bias, b2.data(), OC, mmap);
            }
            if (cfg.conv2.has_bias) upload_f32_to_ion(aux_ion, cfg.conv2.offset_bias, fetch_tensor_as_f32_flat(seg.rn_c2_b).data(), OC, mmap);
            if (cfg.has_shortcut && cfg.shortcut.has_bias) {
                upload_f32_to_ion(aux_ion, cfg.shortcut.offset_bias, fetch_tensor_as_f32_flat(seg.rn_sc_b).data(), OC, mmap);
            }

            uint64_t pk = hash_mix(0x9E52E703ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(IC) << 48) | (static_cast<uint64_t>(OC) << 32) |
                                  (static_cast<uint64_t>(H) << 16) | W);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.norm1.num_groups) << 16) | cfg.norm2.num_groups);
            const uint64_t flags = (cfg.has_temb ? 1ULL : 0ULL) | (cfg.has_shortcut ? 2ULL : 0ULL) |
                                   (gn1_aff ? 4ULL : 0ULL) | (gn2_aff ? 8ULL : 0ULL) |
                                   (cfg.conv1.has_bias ? 16ULL : 0ULL) | (cfg.conv2.has_bias ? 32ULL : 0ULL) |
                                   ((cfg.has_shortcut && cfg.shortcut.has_bias) ? 64ULL : 0ULL);
            pk = hash_mix(pk, flags);

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_resnet_block_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_resnet_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::Upsample2D: {
            Upsample2dConfig cfg;
            cfg.N = static_cast<uint32_t>(seg.input->ne[3]);
            cfg.C = static_cast<uint32_t>(seg.input->ne[2]);
            cfg.IH = static_cast<uint32_t>(seg.input->ne[1]);
            cfg.IW = static_cast<uint32_t>(seg.input->ne[0]);
            cfg.OH = static_cast<uint32_t>(seg.output->ne[1]);
            cfg.OW = static_cast<uint32_t>(seg.output->ne[0]);
            cfg.mode = seg.up_mode;
            cfg.align_corners = seg.up_align_corners;
            cfg.tag_in = kTagSdAct;
            cfg.tag_out = kTagSdAct;
            cfg.tag_scratch = kTagSdAct;
            cfg.tag_weights = kTagSdAux;
            cfg.emit_end_barrier = true;

            const size_t in_elems = static_cast<size_t>(cfg.N) * cfg.C * cfg.IH * cfg.IW;
            const size_t out_elems = static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.OW;
            uint64_t off = 0;
            cfg.offset_in = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_out = off; off += align_up_sz(out_elems * 2u, 256u);
            if (cfg.mode == UpsampleMode2d::Bilinear) {
                cfg.offset_scratch = off;
                off += align_up_sz(static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.IW * 2u, 256u);
            }

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (cfg.mode == UpsampleMode2d::Bilinear) {
                std::vector<uint16_t> bh, bw;
                fill_upsample_2d_bilinear_weights(cfg.IH, cfg.IW, cfg.OH, cfg.OW, cfg.align_corners, bh, bw);
                cfg.offset_bh = 0;
                cfg.offset_bw = align_up_sz(bh.size() * 2u, 256u);
                const size_t need = cfg.offset_bw + align_up_sz(bw.size() * 2u, 256u);
                aux_ptr = &st.ensure_aux_ion(*rt, need, mmap);
                aux_ptr->upload(bh.data(), bh.size() * 2u, cfg.offset_bh);
                aux_ptr->upload(bw.data(), bw.size() * 2u, cfg.offset_bw);
            }

            uint64_t pk = hash_mix(0x095A0004ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.N) << 48) | (static_cast<uint64_t>(cfg.C) << 32) |
                                  (static_cast<uint64_t>(cfg.IH) << 16) | cfg.IW);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.OH) << 32) | (static_cast<uint64_t>(cfg.OW) << 16) |
                                  (static_cast<uint64_t>(cfg.mode) << 1) | (cfg.align_corners ? 1ULL : 0ULL));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_upsample_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_upsample_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::AdaLNZero: {
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            AdaLnZeroConfig cfg;
            cfg.M = M;
            cfg.hidden = H;
            cfg.eps = seg.eps;
            cfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
            cfg.has_weight = (seg.adaln_norm_w != nullptr);
            cfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
            cfg.has_scale = true;
            cfg.has_shift = (seg.adaln_shift != nullptr);
            cfg.per_token_mod = (ggml_nrows(seg.adaln_scale) == M && M > 1u);
            cfg.mod_is_fp32 = true;
            cfg.tag_input = kTagSdAct;
            cfg.tag_output = kTagSdAct;
            cfg.tag_weight = kTagSdAux;
            cfg.tag_bias = kTagSdAux;
            cfg.tag_mod = kTagSdAux;
            cfg.weight_role = PatchRole::None;
            cfg.bias_role = PatchRole::None;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(M) * H;
            cfg.offset_input = 0;
            cfg.offset_output = align_up_sz(elems * 2u, 256u);
            auto& act_ion = st.ensure_act_ion(*rt, cfg.offset_output + align_up_sz(elems * 2u, 256u), mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_input, seg.input, elems, mmap);

            uint64_t aoff = 0;
            const size_t mod_elems = cfg.per_token_mod ? elems : static_cast<size_t>(H);
            cfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
            if (cfg.has_shift) { cfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u); }
            if (cfg.has_weight) { cfg.offset_weight = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
            if (cfg.has_bias) { cfg.offset_bias = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }

            auto& aux_ion = st.ensure_aux_ion(*rt, aoff, mmap);
            upload_f32_to_ion(aux_ion, cfg.offset_scale, fetch_tensor_as_f32_flat(seg.adaln_scale).data(), mod_elems, mmap);
            if (cfg.has_shift) upload_f32_to_ion(aux_ion, cfg.offset_shift, fetch_tensor_as_f32_flat(seg.adaln_shift).data(), mod_elems, mmap);
            if (cfg.has_weight) upload_f32_to_ion(aux_ion, cfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), H, mmap);
            if (cfg.has_bias) upload_f32_to_ion(aux_ion, cfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), H, mmap);

            uint32_t eps_bits = 0;
            std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
            uint64_t pk = hash_mix(0xADA10005ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
            pk = hash_mix(pk, eps_bits);
            const uint64_t fl = (seg.adaln_rms ? 1ULL : 0ULL) | (cfg.has_weight ? 2ULL : 0ULL) |
                                (cfg.has_bias ? 4ULL : 0ULL) | (cfg.has_shift ? 8ULL : 0ULL) |
                                (cfg.per_token_mod ? 16ULL : 0ULL);
            pk = hash_mix(pk, fl);

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_adaln_zero_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_adaln_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::GatedResidual: {
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            GatedResidualConfig cfg;
            cfg.M = M;
            cfg.hidden = H;
            cfg.per_token_gate = (ggml_nrows(seg.gres_gate) == M && M > 1u);
            cfg.gate_is_fp32 = true;
            cfg.apply_tanh = seg.gres_tanh;
            cfg.tag_residual = kTagSdAct;
            cfg.tag_x = kTagSdAct;
            cfg.tag_gate = kTagSdAux;
            cfg.tag_output = kTagSdAct;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(M) * H;
            uint64_t off = 0;
            cfg.offset_residual = off; off += align_up_sz(elems * 2u, 256u);
            cfg.offset_x = off; off += align_up_sz(elems * 2u, 256u);
            cfg.offset_output = off; off += align_up_sz(elems * 2u, 256u);

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_residual, seg.gres_residual, elems, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_x, seg.input, elems, mmap);

            const size_t g_elems = cfg.per_token_gate ? elems : static_cast<size_t>(H);
            auto& aux_ion = st.ensure_aux_ion(*rt, g_elems * sizeof(float), mmap);
            upload_f32_to_ion(aux_ion, 0, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);

            uint64_t pk = hash_mix(0x6A7E0006ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
            pk = hash_mix(pk, (cfg.per_token_gate ? 1ULL : 0ULL) | (cfg.apply_tanh ? 2ULL : 0ULL));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_gated_residual_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_gated_res_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::JointAttention: {
            // GGML FLASH_ATTN_EXT: Q [D, S_q, H_q, B], K [D, S_kv, H_kv, B], V [D, S_kv, H_kv, B]
            // GGML output: [D, H_q, S_q, B] (already token-major!)
            const uint32_t D = static_cast<uint32_t>(seg.attn_q->ne[0]);
            const uint32_t S_q = static_cast<uint32_t>(seg.attn_q->ne[1]);
            const uint32_t H_q = static_cast<uint32_t>(seg.attn_q->ne[2]);
            const uint32_t B = static_cast<uint32_t>(seg.attn_q->ne[3]);
            const uint32_t S_kv = static_cast<uint32_t>(seg.attn_k->ne[1]);
            const uint32_t H_kv = static_cast<uint32_t>(seg.attn_k->ne[2]);
            if (D == 0 || S_q == 0 || S_kv == 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0) return false;
            if (seg.attn_mask != nullptr && (seg.attn_mask->ne[2] != 1 || seg.attn_mask->ne[3] != 1)) return false;

            // Bound per-launch FlashAttention tile count per core so 1/2/4-core launches stay
            // well under hardware cmd_id limits (< ~150K BDC cmds, < 20 MiB/core, < 1s/launch).
            const uint32_t num_cores = rt->topology().num_cores;
            const uint32_t heads_per_core = std::max<uint32_t>(1u, (H_q + num_cores - 1u) / num_cores);
            const uint32_t kv_tiles = std::max<uint32_t>(1u, (S_kv + 63u) / 64u);
            const uint32_t max_q_tiles = std::max<uint32_t>(1u, 3072u / (heads_per_core * kv_tiles));
            const uint32_t q_chunk_cap = std::min<uint32_t>(S_q, max_q_tiles * 64u);

            auto sp_max = plan_joint_attention_scratch(q_chunk_cap, S_kv, H_kv, D, seg.attn_mask != nullptr);
            const size_t q_chunk_max_elems = static_cast<size_t>(q_chunk_cap) * H_q * D;
            const size_t kv_b_elems = static_cast<size_t>(S_kv) * H_kv * D;
            const size_t out_b_elems = static_cast<size_t>(S_q) * H_q * D;

            uint64_t off = 0;
            const uint64_t off_q = off; off += align_up_sz(q_chunk_max_elems * 2u, 256u);
            const uint64_t off_k = off; off += align_up_sz(kv_b_elems * 2u, 256u);
            const uint64_t off_v = off; off += align_up_sz(kv_b_elems * 2u, 256u);
            const uint64_t off_out = off; off += align_up_sz(q_chunk_max_elems * 2u, 256u);
            const uint64_t off_k_scratch = off; off += sp_max.k_scratch_bytes;
            const uint64_t off_v_scratch = off; off += sp_max.v_scratch_bytes;
            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);

            uint64_t aoff = 0;
            const uint64_t off_tail_mask = aoff; aoff += sp_max.tail_mask_bytes;
            const uint64_t off_attn_mask = aoff;
            if (seg.attn_mask != nullptr) {
                aoff += sp_max.attn_mask_bytes;
            }
            auto& aux_ion = st.ensure_aux_ion(*rt, aoff, mmap);
            const uint32_t tail_valid = ((S_kv % sp_max.b_kv) == 0u) ? sp_max.b_kv : (S_kv % sp_max.b_kv);
            std::vector<float> tail_mask(sp_max.b_kv, 0.0f);
            for (uint32_t c = tail_valid; c < sp_max.b_kv; ++c) tail_mask[c] = -1e9f;
            upload_f32_to_ion(aux_ion, off_tail_mask, tail_mask.data(), sp_max.b_kv, mmap);

            std::vector<float> full_mask_all;
            if (seg.attn_mask != nullptr) {
                auto m_f32 = fetch_tensor_as_f32_flat(seg.attn_mask);
                const size_t m_cols = static_cast<size_t>(seg.attn_mask->ne[0]);
                const size_t m_rows = static_cast<size_t>(seg.attn_mask->ne[1]);
                full_mask_all.assign(static_cast<size_t>(S_q) * sp_max.s_kv_pad, -1e9f);
                for (uint32_t iq = 0; iq < S_q; ++iq) {
                    const float* mr = m_f32.data() + (iq % m_rows) * m_cols;
                    float* dst = full_mask_all.data() + static_cast<size_t>(iq) * sp_max.s_kv_pad;
                    for (uint32_t ik = 0; ik < S_kv; ++ik) {
                        const float mv = (ik < m_cols) ? mr[ik] : -1e9f;
                        dst[ik] = (!std::isfinite(mv) || mv < -1e8f) ? -1e9f : mv;
                    }
                }
            }

            uint32_t sc_bits = 0;
            std::memcpy(&sc_bits, &seg.attn_scale, sizeof(sc_bits));

            auto q_all = fetch_tensor_as_f32_flat(seg.attn_q);
            auto k_all = fetch_tensor_as_f32_flat(seg.attn_k);
            auto v_all = fetch_tensor_as_f32_flat(seg.attn_v);
            std::vector<float> q_tok(static_cast<size_t>(S_q) * H_q * D);
            std::vector<float> k_tok(kv_b_elems), v_tok(kv_b_elems);
            std::vector<float> out_all(static_cast<size_t>(B) * out_b_elems);

            for (uint32_t b = 0; b < B; ++b) {
                // Transpose head-major [H, S, D] -> token-major [S, H, D]
                const float* qb = q_all.data() + b * static_cast<size_t>(S_q) * H_q * D;
                for (uint32_t h = 0; h < H_q; ++h) {
                    for (uint32_t s = 0; s < S_q; ++s) {
                        std::memcpy(q_tok.data() + (static_cast<size_t>(s) * H_q + h) * D,
                                    qb + (static_cast<size_t>(h) * S_q + s) * D, D * sizeof(float));
                    }
                }
                const float* kb = k_all.data() + b * kv_b_elems;
                const float* vb = v_all.data() + b * kv_b_elems;
                for (uint32_t h = 0; h < H_kv; ++h) {
                    for (uint32_t s = 0; s < S_kv; ++s) {
                        std::memcpy(k_tok.data() + (static_cast<size_t>(s) * H_kv + h) * D,
                                    kb + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                        std::memcpy(v_tok.data() + (static_cast<size_t>(s) * H_kv + h) * D,
                                    vb + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                    }
                }
                upload_bf16_to_ion(act_ion, off_k, k_tok.data(), kv_b_elems, mmap);
                upload_bf16_to_ion(act_ion, off_v, v_tok.data(), kv_b_elems, mmap);

                for (uint32_t q0 = 0; q0 < S_q; q0 += q_chunk_cap) {
                    const uint32_t cur_sq = std::min(q_chunk_cap, S_q - q0);
                    const size_t cur_q_elems = static_cast<size_t>(cur_sq) * H_q * D;

                    JointAttentionConfig cfg;
                    cfg.S_q = cur_sq;
                    cfg.S_kv = S_kv;
                    cfg.n_heads = H_q;
                    cfg.n_kv_heads = H_kv;
                    cfg.head_dim = D;
                    cfg.attn_scale = seg.attn_scale;
                    cfg.has_attn_mask = (seg.attn_mask != nullptr);
                    cfg.tag_act = kTagSdAct;
                    cfg.tag_dynamic = kTagSdAux;
                    cfg.offset_q = off_q;
                    cfg.offset_k = off_k;
                    cfg.offset_v = off_v;
                    cfg.offset_out = off_out;
                    cfg.offset_k_scratch = off_k_scratch;
                    cfg.offset_v_scratch = off_v_scratch;
                    cfg.offset_tail_mask = off_tail_mask;
                    cfg.offset_attn_mask = off_attn_mask;
                    cfg.emit_end_barrier = true;

                    uint64_t pk = hash_mix(0xA77E0007ULL, topo_hash);
                    pk = hash_mix(pk, (static_cast<uint64_t>(cur_sq) << 32) | S_kv);
                    pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | (static_cast<uint64_t>(H_kv) << 16) | D);
                    pk = hash_mix(pk, (static_cast<uint64_t>(sc_bits) << 1) | (cfg.has_attn_mask ? 1ULL : 0ULL));
                    pk = hash_mix(pk, off_out ^ (off_k_scratch << 1));

                    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                        emit_joint_attention_4core(cmd, cfg);
                    });

                    upload_bf16_to_ion(act_ion, off_q, q_tok.data() + static_cast<size_t>(q0) * H_q * D, cur_q_elems, mmap);
                    if (cfg.has_attn_mask) {
                        upload_f32_to_ion(aux_ion, off_attn_mask,
                                          full_mask_all.data() + static_cast<size_t>(q0) * sp_max.s_kv_pad,
                                          static_cast<size_t>(cur_sq) * sp_max.s_kv_pad, mmap);
                    }

                    MultiFullnetRequest req;
                    req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                    req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                    req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                    prog.fill_request(req);
                    rt->launch_sync(req);
                    ctx.stats.multi_fullnet_launches++;
                    st.stats.npu_attn_calls++;

                    download_bf16_from_ion(act_ion, off_out,
                                           out_all.data() + b * out_b_elems + static_cast<size_t>(q0) * H_q * D,
                                           cur_q_elems, mmap);
                }
            }
            store_f32_to_tensor(seg.output, out_all);
            return true;
        }

        case SdGraphSegment::Kind::Linear2D: {
            const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
            const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            if (M == 0 || K == 0 || N_out == 0) return false;

            BufferContext* wbuf = find_buffer(seg.weight->buffer);
            if (!wbuf) return false;

            const bool is_dq2 = is_repackable_weight(seg.weight);
            RepackedTensorInfo rmeta;
            bool has_repacked = false;
            if (is_dq2) {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto rit = wbuf->repacked_map.find(wbuf->offset_of(seg.weight));
                if (rit != wbuf->repacked_map.end()) {
                    rmeta = rit->second;
                    has_repacked = true;
                }
            }

            if (is_dq2 && has_repacked) {
                const uint32_t n_pad = align_up_u32(N_out, 16u);
                const size_t in_elems = static_cast<size_t>(M) * K;
                const size_t out_elems = static_cast<size_t>(M) * N_out;
                const uint64_t off_in = 0;
                const uint64_t off_out = align_up_sz(in_elems * 2u, 256u);
                const size_t act_need = off_out + align_up_sz(static_cast<size_t>(M) * n_pad * 2u, 256u);
                auto& act_ion = st.ensure_act_ion(*rt, act_need, mmap);
                upload_tensor_as_bf16(act_ion, off_in, seg.input, in_elems, mmap);

                const bool fuse_bias_npu = (seg.bias != nullptr && (N_out % 16u) == 0);
                IonBuffer* aux_ptr = nullptr;
                std::vector<float> b_host;
                if (seg.bias) {
                    b_host = fetch_tensor_as_f32_flat(seg.bias);
                    if (fuse_bias_npu) {
                        aux_ptr = &st.ensure_aux_ion(*rt, b_host.size() * sizeof(float), mmap);
                        upload_f32_to_ion(*aux_ptr, 0, b_host.data(), b_host.size(), mmap);
                    }
                }

                uint64_t pk = hash_mix(0xD0210008ULL, topo_hash);
                pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
                pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | (rmeta.weight_bits << 16) |
                                      (rmeta.group_size << 4) | (fuse_bias_npu ? 1ULL : 0ULL));
                pk = hash_mix(pk, rmeta.w_offset);
                pk = hash_mix(pk, rmeta.q_offset ^ (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 40));

                auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                    Dq2MatMulConfig mm;
                    mm.M = M;
                    mm.K = K;
                    mm.N = N_out;
                    mm.weight_bits = rmeta.weight_bits;
                    mm.group_size = rmeta.group_size;
                    mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
                    mm.tag_input = kTagSdAct;
                    mm.offset_input = off_in;
                    mm.tag_output = kTagSdAct;
                    mm.offset_output = off_out;
                    mm.tag_weight = kTagLayerWeights;
                    mm.offset_weight = rmeta.w_offset;
                    mm.tag_scale_zp = kTagLayerWeights;
                    mm.offset_scale_zp = rmeta.q_offset;
                    mm.emit_barriers = true;
                    emit_dq2_matmul_4core(cmd, mm);

                    if (fuse_bias_npu) {
                        BiasAddConfig ba;
                        ba.M = M;
                        ba.N = N_out;
                        ba.tag_input = kTagSdAct;
                        ba.offset_input = off_out;
                        ba.tag_bias = kTagSdAux;
                        ba.offset_bias = 0;
                        ba.tag_output = kTagSdAct;
                        ba.offset_output = off_out;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = true;
                        emit_bias_add_4core(cmd, ba);
                    }
                });

                MultiFullnetRequest req;
                req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                prog.fill_request(req);
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
                st.stats.npu_linear_dq2_calls++;

                if (!seg.bias || fuse_bias_npu) {
                    download_bf16_to_tensor(act_ion, off_out, seg.output, out_elems, mmap);
                } else {
                    std::vector<float> out_f32(out_elems);
                    download_bf16_from_ion(act_ion, off_out, out_f32.data(), out_elems, mmap);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t n = 0; n < N_out; ++n) {
                            out_f32[static_cast<size_t>(m) * N_out + n] += b_host[n];
                        }
                    }
                    store_f32_to_tensor(seg.output, out_f32);
                }
                return true;
            }

            if (seg.weight->type == GGML_TYPE_BF16 || seg.weight->type == GGML_TYPE_F16 ||
                seg.weight->type == GGML_TYPE_F32) {
                uint32_t n_pad = 0, k_pad = 0;
                auto w_ion = st.get_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap, n_pad, k_pad);

                const size_t in_pad_elems = static_cast<size_t>(M) * k_pad;
                const size_t out_pad_elems = static_cast<size_t>(M) * n_pad;
                const uint64_t off_in = 0;
                const uint64_t off_out = align_up_sz(in_pad_elems * 2u, 256u);
                auto& act_ion = st.ensure_act_ion(*rt, off_out + align_up_sz(out_pad_elems * 2u, 256u), mmap);

                if (k_pad == K) {
                    upload_tensor_as_bf16(act_ion, off_in, seg.input, in_pad_elems, mmap);
                } else {
                    auto x_f32 = fetch_tensor_as_f32_flat(seg.input);
                    std::vector<float> xp(in_pad_elems, 0.0f);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy(xp.data() + static_cast<size_t>(m) * k_pad,
                                    x_f32.data() + static_cast<size_t>(m) * K, K * sizeof(float));
                    }
                    upload_bf16_to_ion(act_ion, off_in, xp.data(), in_pad_elems, mmap);
                }

                IonBuffer* aux_ptr = nullptr;
                if (seg.bias) {
                    auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
                    b_f32.resize(n_pad, 0.0f);
                    aux_ptr = &st.ensure_aux_ion(*rt, b_f32.size() * sizeof(float), mmap);
                    upload_f32_to_ion(*aux_ptr, 0, b_f32.data(), b_f32.size(), mmap);
                }

                uint64_t pk = hash_mix(0xBF160009ULL, topo_hash);
                pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | k_pad);
                pk = hash_mix(pk, (static_cast<uint64_t>(n_pad) << 1) | (seg.bias ? 1ULL : 0ULL));

                auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                    Bf16MatMulConfig mm;
                    mm.M = M;
                    mm.K = k_pad;
                    mm.N = n_pad;
                    mm.tag_input = kTagSdAct;
                    mm.offset_input = off_in;
                    mm.tag_output = kTagSdAct;
                    mm.offset_output = off_out;
                    mm.tag_weight = kTagSdWeight;
                    mm.offset_weight = 0;
                    mm.emit_barriers = true;
                    emit_bf16_matmul_4core(cmd, mm);

                    if (seg.bias) {
                        BiasAddConfig ba;
                        ba.M = M;
                        ba.N = n_pad;
                        ba.tag_input = kTagSdAct;
                        ba.offset_input = off_out;
                        ba.tag_bias = kTagSdAux;
                        ba.offset_bias = 0;
                        ba.tag_output = kTagSdAct;
                        ba.offset_output = off_out;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = true;
                        emit_bias_add_4core(cmd, ba);
                    }
                });

                MultiFullnetRequest req;
                req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
                if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                prog.fill_request(req);
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
                st.stats.npu_linear_bf16_calls++;

                if (n_pad == N_out) {
                    download_bf16_to_tensor(act_ion, off_out, seg.output, out_pad_elems, mmap);
                } else {
                    std::vector<float> out_pad(out_pad_elems);
                    download_bf16_from_ion(act_ion, off_out, out_pad.data(), out_pad_elems, mmap);
                    std::vector<float> out_crop(static_cast<size_t>(M) * N_out);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy(out_crop.data() + static_cast<size_t>(m) * N_out,
                                    out_pad.data() + static_cast<size_t>(m) * n_pad, N_out * sizeof(float));
                    }
                    store_f32_to_tensor(seg.output, out_crop);
                }
                return true;
            }
            return false;
        }
    }
    return false;
}

} // namespace cv84x6::backend::sd_exec
