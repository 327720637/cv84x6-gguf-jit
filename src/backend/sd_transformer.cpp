#include "sd_npu.hpp"
#include "conversion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend::sd_exec {

bool SegmentRun::adaln() {
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t T = std::max<uint32_t>(1u, seg.adaln_mod_frames);
    if (M == 0 || H == 0 || (H % 16u) != 0 || (M % T) != 0) return false;
    const uint32_t M_frame = M / T;
    const size_t elems = static_cast<size_t>(M) * H;
    const bool dual_mask = (T == 1u && seg.adaln_mask != nullptr && seg.adaln_scale1 != nullptr &&
                            (!seg.adaln_shift || seg.adaln_shift1 != nullptr));

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    // Check if scale (and optional shift, plus branch-1 pair for dual_mask) are already resident BF16!
    uint64_t sc_res_off = 0, sc1_res_off = 0, sh_res_off = 0, sh1_res_off = 0;
    size_t sc_res_el = 0, sc1_res_el = 0, sh_res_el = 0, sh1_res_el = 0;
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

    AdaLnZeroConfig cfg;
    cfg.M = M_frame;
    cfg.hidden = H;
    cfg.eps = seg.eps;
    cfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
    cfg.has_weight = (seg.adaln_norm_w != nullptr);
    cfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
    cfg.has_scale = true;
    cfg.has_shift = (seg.adaln_shift != nullptr);
    cfg.per_token_mod = !dual_mask && (strided_mod || (T == 1u && ggml_nrows(seg.adaln_scale) == M && M > 1u));
    cfg.dual_mask_mod = dual_mask;
    cfg.mod_is_fp32 = !mod_resident;
    cfg.mod_row_stride = strided_mod ? seg.adaln_mod_row_stride : 0u;
    cfg.tag_input = kTagSdIn;
    cfg.tag_output = kTagSdOut;
    cfg.tag_weight = kTagSdAux;
    cfg.tag_bias = kTagSdAux;
    cfg.tag_mod = mod_resident ? kTagSdIn3 : kTagSdAux;
    cfg.tag_shift = (mod_resident && cfg.has_shift) ? kTagSdIn4 : 0u;
    cfg.weight_role = PatchRole::None;
    cfg.bias_role = PatchRole::None;
    cfg.offset_input = in_rem;
    cfg.offset_output = 0;
    cfg.emit_end_barrier = true;

    uint64_t mod_base = 0, mod_rem = 0, sc1_rel = 0, sh_base = 0, sh_rem = 0, sh1_rel = 0;
    if (mod_resident) {
        const uint64_t sc_eff = sc_res_off + seg.adaln_scale_elem_off * sizeof(uint16_t);
        mod_base = dual_mask ? (std::min(sc_eff, sc1_res_off) & ~255ULL) : (sc_eff & ~255ULL);
        mod_rem = sc_eff - mod_base;
        cfg.offset_scale = mod_rem;
        if (dual_mask) {
            sc1_rel = sc1_res_off - mod_base;
            cfg.offset_scale1 = sc1_rel;
        }
        if (cfg.has_shift) {
            const uint64_t sh_eff = sh_res_off + seg.adaln_shift_elem_off * sizeof(uint16_t);
            sh_base = dual_mask ? (std::min(sh_eff, sh1_res_off) & ~255ULL) : (sh_eff & ~255ULL);
            sh_rem = sh_eff - sh_base;
            cfg.offset_shift = sh_rem;
            if (dual_mask) {
                sh1_rel = sh1_res_off - sh_base;
                cfg.offset_shift1 = sh1_rel;
            }
        }
    }

    uint64_t aoff = 0;
    const size_t mod_elems = cfg.per_token_mod ? elems : (static_cast<size_t>(T) * H);
    if (!mod_resident) {
        cfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
        if (dual_mask) { cfg.offset_scale1 = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
        if (cfg.has_shift) {
            cfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
            if (dual_mask) { cfg.offset_shift1 = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
        }
    }
    if (cfg.has_weight) { cfg.offset_weight = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
    if (cfg.has_bias) { cfg.offset_bias = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }

    uint64_t aux_dev_addr = 0;
    uint64_t mask_dev_addr = 0;
    bool aux_uses_pool = false;
    if (aoff > 0) {
        bool cached = false;
        if (mod_resident) {
            uint64_t rel2 = 0, rel3 = 0;
            cached = st.get_or_stage_static_f32_triple(
                *rt, cfg.has_weight ? seg.adaln_norm_w : nullptr,
                cfg.has_bias ? seg.adaln_norm_b : nullptr,
                nullptr,
                cfg.has_weight ? H : 0u,
                cfg.has_bias ? H : 0u,
                0u, mmap, aux_dev_addr, rel2, rel3);
            if (cached) {
                if (cfg.has_weight) cfg.offset_weight = 0;
                if (cfg.has_bias) cfg.offset_bias = rel2;
            }
        }
        if (!cached) {
            aux_uses_pool = true;
            if (dual_mask) {
                cfg.tag_mask = kTagSdAux;
                cfg.offset_mask = aoff;
                aoff += align_up_sz(static_cast<size_t>(M) * sizeof(float), 256u);
            }
            const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
            auto& aux_ion = pool.aux_ion();
            auto fetch_mod = [&](const ggml_tensor* t, bool is_res, uint64_t res_off, size_t n_el) {
                std::vector<float> v;
                if (is_res) {
                    pool.sync_npu();
                    v.resize(n_el);
                    download_bf16_from_ion(pool.resident_ion(), res_off, v.data(), n_el, mmap);
                } else {
                    pool.prepare_cpu_read(t);
                    v = fetch_tensor_as_f32_flat(t);
                }
                return v;
            };
            if (!mod_resident) {
                auto sc_f = fetch_mod(seg.adaln_scale, sc_is_res, sc_res_off, mod_elems);
                stage_f32_to_ion(aux_ion, aux_base + cfg.offset_scale, sc_f.data(), mod_elems, mmap);
                if (dual_mask) {
                    auto sc1_f = fetch_mod(seg.adaln_scale1, sc1_is_res, sc1_res_off, H);
                    stage_f32_to_ion(aux_ion, aux_base + cfg.offset_scale1, sc1_f.data(), H, mmap);
                }
                if (cfg.has_shift) {
                    auto sh_f = fetch_mod(seg.adaln_shift, sh_is_res, sh_res_off, mod_elems);
                    stage_f32_to_ion(aux_ion, aux_base + cfg.offset_shift, sh_f.data(), mod_elems, mmap);
                    if (dual_mask) {
                        auto sh1_f = fetch_mod(seg.adaln_shift1, sh1_is_res, sh1_res_off, H);
                        stage_f32_to_ion(aux_ion, aux_base + cfg.offset_shift1, sh1_f.data(), H, mmap);
                    }
                }
            }
            if (cfg.has_weight) stage_f32_to_ion(aux_ion, aux_base + cfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), H, mmap);
            if (cfg.has_bias) stage_f32_to_ion(aux_ion, aux_base + cfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), H, mmap);
            if (dual_mask) {
                pool.prepare_cpu_read(seg.adaln_mask);
                auto mf = fetch_tensor_as_f32_flat(seg.adaln_mask);
                if (mf.size() < M) return false;
                stage_f32_to_ion(aux_ion, aux_base + cfg.offset_mask, mf.data(), M, mmap);
            }
            if (mmap && aux_ion.is_mapped()) aux_ion.flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
            aux_dev_addr = aux_ion.device_addr() + aux_base;
        }
    }
    if (dual_mask && !aux_uses_pool) {
        if (!pool.get_or_stage_f32_aux(seg.adaln_mask, M, mask_dev_addr)) return false;
        cfg.tag_mask = kTagSdIn2;
        cfg.offset_mask = 0;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
    uint64_t pk = hash_mix(0xADA10015ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(T) << 32) | eps_bits);
    const uint64_t fl = (seg.adaln_rms ? 1ULL : 0ULL) | (cfg.has_weight ? 2ULL : 0ULL) |
                        (cfg.has_bias ? 4ULL : 0ULL) | (cfg.has_shift ? 8ULL : 0ULL) |
                        (cfg.per_token_mod ? 16ULL : 0ULL) | (mod_resident ? 32ULL : 0ULL) |
                        (dual_mask ? 64ULL : 0ULL) | (in_rem << 8) |
                        ((mod_rem & 0xFFULL) << 16) | ((sh_rem & 0xFFULL) << 24);
    pk = hash_mix(pk, fl);
    if (cfg.mod_row_stride > 0u) pk = hash_mix(pk, cfg.mod_row_stride);
    if (dual_mask) {
        pk = hash_mix(pk, cfg.offset_scale ^ (cfg.offset_scale1 << 1));
        pk = hash_mix(pk, cfg.offset_shift ^ (cfg.offset_shift1 << 1));
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.tag_mask) << 48) ^ cfg.offset_mask);
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (T == 1u) {
            emit_adaln_zero_4core(cmd, cfg);
        } else {
            const uint64_t frame_bytes = static_cast<uint64_t>(M_frame) * H * sizeof(uint16_t);
            const uint64_t mod_stride = static_cast<uint64_t>(H) * (mod_resident ? sizeof(uint16_t) : sizeof(float));
            for (uint32_t t = 0; t < T; ++t) {
                AdaLnZeroConfig fc = cfg;
                fc.offset_input = cfg.offset_input + static_cast<uint64_t>(t) * frame_bytes;
                fc.offset_output = cfg.offset_output + static_cast<uint64_t>(t) * frame_bytes;
                fc.offset_scale = cfg.offset_scale + static_cast<uint64_t>(t) * mod_stride;
                if (fc.has_shift) fc.offset_shift = cfg.offset_shift + static_cast<uint64_t>(t) * mod_stride;
                fc.emit_end_barrier = (t + 1u == T);
                fc.barrier_msg_id = static_cast<uint16_t>(0x18u + (t % 20u));
                emit_adaln_zero_4core(cmd, fc);
            }
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
    if (mask_dev_addr != 0) req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn2, 0), 0});
    if (mod_resident) req.inputs.push_back({pool.resident_ion().device_addr() + mod_base, make_tagged_addr(kTagSdIn3, 0), 0});
    if (mod_resident && cfg.has_shift) req.inputs.push_back({pool.resident_ion().device_addr() + sh_base, make_tagged_addr(kTagSdIn4, 0), 0});
    if (aux_dev_addr != 0) req.inputs.push_back({aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_adaln_calls++;
    return true;
}

bool SegmentRun::gated_residual() {
    const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    const uint32_t T = std::max<uint32_t>(1u, seg.gres_mod_frames);
    if (M == 0 || H == 0 || (H % 16u) != 0 || (M % T) != 0) return false;
    const uint32_t M_frame = M / T;
    const size_t elems = static_cast<size_t>(M) * H;
    const bool dual_mask = (T == 1u && seg.gres_mask != nullptr && seg.gres_gate1 != nullptr);

    uint64_t x_off = 0, r_off = 0;
    size_t x_el = 0, r_el = 0;
    if (!pool.ensure_input_bf16(seg.input, x_off, x_el)) return false;
    if (!pool.ensure_input_bf16(seg.gres_residual, r_off, r_el)) return false;
    const uint64_t x_base = x_off & ~255ULL, x_rem = x_off & 255ULL;
    const uint64_t r_base = r_off & ~255ULL, r_rem = r_off & 255ULL;

    uint64_t g_res_off = 0, g1_res_off = 0;
    size_t g_res_el = 0, g1_res_el = 0;
    const bool strided_gate = (!dual_mask && seg.gres_gate_row_stride > 0u);
    const bool g0_is_res = strided_gate ? pool.ensure_input_bf16(seg.gres_gate, g_res_off, g_res_el)
                                        : pool.lookup_resident_bf16(seg.gres_gate, g_res_off, g_res_el);
    const bool g1_is_res = (!dual_mask) || pool.lookup_resident_bf16(seg.gres_gate1, g1_res_off, g1_res_el);
    if (strided_gate && !g0_is_res) return false;
    const bool gate_resident = g0_is_res && g1_is_res;

    GatedResidualConfig cfg;
    cfg.M = M_frame;
    cfg.hidden = H;
    cfg.per_token_gate = !dual_mask && (strided_gate || (T == 1u && ggml_nrows(seg.gres_gate) == M && M > 1u));
    cfg.dual_mask_gate = dual_mask;
    cfg.gate_is_fp32 = !gate_resident;
    cfg.gate_row_stride = strided_gate ? seg.gres_gate_row_stride : 0u;
    cfg.apply_tanh = seg.gres_tanh;
    cfg.tag_residual = kTagSdIn2;
    cfg.tag_x = kTagSdIn;
    cfg.tag_gate = gate_resident ? kTagSdIn3 : kTagSdAux;
    cfg.tag_output = kTagSdOut;
    cfg.offset_residual = r_rem;
    cfg.offset_x = x_rem;
    cfg.offset_output = 0;
    cfg.emit_end_barrier = true;

    uint64_t g_base = 0, g_rem = 0, gate_aux_dev_addr = 0, mask_dev_addr = 0;
    if (gate_resident) {
        const uint64_t g_eff = g_res_off + seg.gres_gate_elem_off * sizeof(uint16_t);
        g_base = dual_mask ? (std::min(g_eff, g1_res_off) & ~255ULL) : (g_eff & ~255ULL);
        g_rem = g_eff - g_base;
        cfg.offset_gate = g_rem;
        if (dual_mask) {
            cfg.offset_gate1 = g1_res_off - g_base;
            if (!pool.get_or_stage_f32_aux(seg.gres_mask, M, mask_dev_addr)) return false;
            cfg.tag_mask = kTagSdIn4;
            cfg.offset_mask = 0;
        }
    } else if (dual_mask) {
        uint64_t aoff = 0;
        cfg.offset_gate = aoff; aoff += align_up_sz(H * sizeof(float), 256u);
        cfg.offset_gate1 = aoff; aoff += align_up_sz(H * sizeof(float), 256u);
        cfg.tag_mask = kTagSdAux;
        cfg.offset_mask = aoff; aoff += align_up_sz(static_cast<size_t>(M) * sizeof(float), 256u);
        const uint64_t aux_base = pool.alloc_aux(static_cast<size_t>(aoff));
        auto fetch_g = [&](const ggml_tensor* t, bool is_res, uint64_t res_off) {
            std::vector<float> v;
            if (is_res) {
                pool.sync_npu();
                v.resize(H);
                download_bf16_from_ion(pool.resident_ion(), res_off, v.data(), H, mmap);
            } else {
                pool.prepare_cpu_read(t);
                v = fetch_tensor_as_f32_flat(t);
            }
            return v;
        };
        auto g0_f = fetch_g(seg.gres_gate, g0_is_res, g_res_off);
        auto g1_f = fetch_g(seg.gres_gate1, g1_is_res, g1_res_off);
        pool.prepare_cpu_read(seg.gres_mask);
        auto mf = fetch_tensor_as_f32_flat(seg.gres_mask);
        if (mf.size() < M) return false;
        stage_f32_to_ion(pool.aux_ion(), aux_base + cfg.offset_gate, g0_f.data(), H, mmap);
        stage_f32_to_ion(pool.aux_ion(), aux_base + cfg.offset_gate1, g1_f.data(), H, mmap);
        stage_f32_to_ion(pool.aux_ion(), aux_base + cfg.offset_mask, mf.data(), M, mmap);
        if (mmap && pool.aux_ion().is_mapped()) {
            pool.aux_ion().flush(static_cast<size_t>(aux_base), static_cast<size_t>(aoff));
        }
        gate_aux_dev_addr = pool.aux_ion().device_addr() + aux_base;
    } else {
        const size_t g_elems = cfg.per_token_gate ? elems : (static_cast<size_t>(T) * H);
        if (!st.get_or_stage_static_f32(*rt, seg.gres_gate, g_elems, mmap, gate_aux_dev_addr)) {
            pool.prepare_cpu_read(seg.gres_gate);
            const uint64_t aux_base = pool.alloc_aux(g_elems * sizeof(float));
            upload_f32_to_ion(pool.aux_ion(), aux_base, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);
            gate_aux_dev_addr = pool.aux_ion().device_addr() + aux_base;
        }
        cfg.offset_gate = 0;
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, elems);

    uint64_t pk = hash_mix(0x6A7E0016ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (static_cast<uint64_t>(T) << 32) |
                          (cfg.per_token_gate ? 1ULL : 0ULL) | (cfg.apply_tanh ? 2ULL : 0ULL) |
                          (gate_resident ? 4ULL : 0ULL) | (dual_mask ? 8ULL : 0ULL) |
                          (x_rem << 8) | (r_rem << 16) | ((g_rem & 0xFFULL) << 24));
    if (cfg.gate_row_stride > 0u) pk = hash_mix(pk, cfg.gate_row_stride);
    if (dual_mask) {
        pk = hash_mix(pk, cfg.offset_gate ^ (cfg.offset_gate1 << 1));
        pk = hash_mix(pk, (static_cast<uint64_t>(cfg.tag_mask) << 48) ^ cfg.offset_mask);
    }

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        if (T == 1u) {
            emit_gated_residual_4core(cmd, cfg);
        } else {
            const uint64_t frame_bytes = static_cast<uint64_t>(M_frame) * H * sizeof(uint16_t);
            const uint64_t g_stride = static_cast<uint64_t>(H) * (gate_resident ? sizeof(uint16_t) : sizeof(float));
            for (uint32_t t = 0; t < T; ++t) {
                GatedResidualConfig fc = cfg;
                fc.offset_x = cfg.offset_x + static_cast<uint64_t>(t) * frame_bytes;
                fc.offset_residual = cfg.offset_residual + static_cast<uint64_t>(t) * frame_bytes;
                fc.offset_output = cfg.offset_output + static_cast<uint64_t>(t) * frame_bytes;
                fc.offset_gate = cfg.offset_gate + static_cast<uint64_t>(t) * g_stride;
                fc.emit_end_barrier = (t + 1u == T);
                fc.barrier_msg_id = static_cast<uint16_t>(0x18u + (t % 20u));
                emit_gated_residual_4core(cmd, fc);
            }
        }
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({pool.resident_ion().device_addr() + x_base, make_tagged_addr(kTagSdIn, 0), 0});
    req.inputs.push_back({pool.resident_ion().device_addr() + r_base, make_tagged_addr(kTagSdIn2, 0), 0});
    if (gate_resident) {
        req.inputs.push_back({pool.resident_ion().device_addr() + g_base, make_tagged_addr(kTagSdIn3, 0), 0});
    } else {
        req.inputs.push_back({gate_aux_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
    }
    if (mask_dev_addr != 0) req.inputs.push_back({mask_dev_addr, make_tagged_addr(kTagSdIn4, 0), 0});
    req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    ctx.stats.multi_fullnet_launches++;
    st.stats.npu_gated_res_calls++;
    return true;
}

bool SegmentRun::attention() {
    const uint32_t D = seg.attn_head_dim ? seg.attn_head_dim : static_cast<uint32_t>(seg.attn_q->ne[0]);
    const uint32_t S_q = seg.attn_s_q ? seg.attn_s_q : static_cast<uint32_t>(seg.attn_q->ne[1]);
    const uint32_t H_q = seg.attn_n_heads ? seg.attn_n_heads : static_cast<uint32_t>(seg.attn_q->ne[2]);
    const uint32_t B = seg.attn_batch ? seg.attn_batch : static_cast<uint32_t>(seg.attn_q->ne[3]);
    const uint32_t S_kv = seg.attn_s_kv ? seg.attn_s_kv : static_cast<uint32_t>(seg.attn_k->ne[1]);
    const uint32_t H_kv = seg.attn_n_kv_heads ? seg.attn_n_kv_heads : static_cast<uint32_t>(seg.attn_k->ne[2]);
    if (D == 0 || (D % 8u) != 0 || S_q == 0 || S_kv == 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0) return false;
    const bool has_rel_bias = (seg.attn_rel_bias_table != nullptr && seg.attn_rel_bias_buckets != nullptr);
    const bool has_any_mask = (seg.attn_mask != nullptr || has_rel_bias);
    const bool mask_per_batch = seg.attn_mask_per_batch && seg.attn_mask != nullptr && B > 1u &&
                                ((seg.attn_mask->ne[2] == static_cast<int64_t>(B) && seg.attn_mask->ne[3] == 1) ||
                                 (seg.attn_mask->ne[2] == 1 && seg.attn_mask->ne[3] == static_cast<int64_t>(B)));
    if (seg.attn_mask != nullptr && !mask_per_batch &&
        ((seg.attn_mask->ne[2] != 1 && seg.attn_mask->ne[2] != static_cast<int64_t>(H_q)) ||
         seg.attn_mask->ne[3] != 1)) {
        return false;
    }
    const bool is_per_head_mask =
        has_rel_bias ||
        (seg.attn_mask != nullptr && !mask_per_batch && seg.attn_mask->ne[2] == static_cast<int64_t>(H_q) && H_q > 1u);

    uint64_t q_off = 0, k_off = 0, v_off = 0;
    size_t q_el = 0, k_el = 0, v_el = 0;
    if (!pool.ensure_input_bf16(seg.attn_q, q_off, q_el)) return false;
    if (!pool.ensure_input_bf16(seg.attn_k, k_off, k_el)) return false;
    if (!pool.ensure_input_bf16(seg.attn_v, v_off, v_el)) return false;

    // Fast path: Persistent BF16 KV-cache mirror for streaming F16 encoder self-attention
    // (appends Kcur/Vcur into token-major [max_T, H] BF16 mirror and runs 4-core JointAttention in 1 launch!)
    if (seg.attn_kv_k_cache != nullptr && seg.attn_kv_v_cache != nullptr) {
        if (B != 1u || H_kv != H_q || has_any_mask || seg.attn_has_qk_norm || seg.attn_apply_rope) return false;
        const uint32_t H_dim = H_q * D;
        const uint32_t max_t = seg.attn_kv_max_tokens;
        const uint32_t t_write = seg.attn_kv_write_pos;
        if (max_t == 0 || t_write + S_q > max_t || S_kv > max_t) return false;
        const size_t mir_bytes = static_cast<size_t>(max_t) * H_dim * sizeof(uint16_t);
        bool k_created = false, v_created = false;
        auto k_mir = st.get_or_alloc_kv_mirror(*rt, seg.attn_kv_k_cache, mir_bytes, mmap, k_created);
        auto v_mir = st.get_or_alloc_kv_mirror(*rt, seg.attn_kv_v_cache, mir_bytes, mmap, v_created);
        if (!k_mir || !v_mir) return false;
        // If a caller pre-populated [0..t_write) externally before the first graph run, seed mirror once.
        if (k_created && t_write > 0) {
            auto kf = fetch_tensor_as_f32_flat(seg.attn_kv_k_cache);
            const size_t n_seed = std::min(kf.size(), static_cast<size_t>(t_write) * H_dim);
            if (n_seed > 0) upload_bf16_to_ion(*k_mir, 0, kf.data(), n_seed, mmap);
        }
        if (v_created && t_write > 0) {
            auto vf = fetch_tensor_as_f32_flat(seg.attn_kv_v_cache);
            std::vector<float> v_tok(static_cast<size_t>(t_write) * H_dim, 0.0f);
            for (uint32_t c = 0; c < H_dim; ++c) {
                for (uint32_t t = 0; t < t_write; ++t) {
                    const size_t sidx = static_cast<size_t>(c) * max_t + t;
                    if (sidx < vf.size()) v_tok[static_cast<size_t>(t) * H_dim + c] = vf[sidx];
                }
            }
            upload_bf16_to_ion(*v_mir, 0, v_tok.data(), v_tok.size(), mmap);
        }

        const auto sp_kv = plan_joint_attention_scratch(S_q, S_kv, H_kv, D, /*has_attn_mask=*/false);
        const uint32_t tail_valid = ((S_kv % sp_kv.b_kv) == 0u) ? sp_kv.b_kv : (S_kv % sp_kv.b_kv);
        const uint64_t tmask_dev = st.get_or_stage_tail_mask(*rt, sp_kv.b_kv, tail_valid, mmap);
        auto& scratch = pool.scratch_ion(static_cast<size_t>(
            std::max<uint64_t>(sp_kv.k_scratch_bytes + sp_kv.v_scratch_bytes, 4096u)));
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(S_q) * H_dim);

        const uint64_t q_base = q_off & ~255ULL, q_rem = q_off & 255ULL;
        const uint64_t k_base = k_off & ~255ULL, k_rem = k_off & 255ULL;
        const uint64_t v_base = v_off & ~255ULL, v_rem = v_off & 255ULL;
        const uint64_t w_byte_off = static_cast<uint64_t>(t_write) * H_dim * sizeof(uint16_t);
        const uint64_t kw_dev = k_mir->device_addr() + w_byte_off;
        const uint64_t vw_dev = v_mir->device_addr() + w_byte_off;
        const uint64_t kw_base = kw_dev & ~255ULL, kw_rem = kw_dev & 255ULL;
        const uint64_t vw_base = vw_dev & ~255ULL, vw_rem = vw_dev & 255ULL;

        uint32_t sc_bits = 0;
        std::memcpy(&sc_bits, &seg.attn_scale, sizeof(sc_bits));
        uint64_t pk = hash_mix(0xA77E9F16ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | D);
        pk = hash_mix(pk, (static_cast<uint64_t>(S_q) << 32) | S_kv);
        pk = hash_mix(pk, sc_bits);
        pk = hash_mix(pk, q_rem | (k_rem << 8) | (v_rem << 16) | (kw_rem << 24) | (vw_rem << 32));

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            StridedCopy4dConfig cp;
            cp.N = 1u; cp.C = 1u; cp.H = S_q; cp.W = H_dim;
            cp.src_nstride = S_q * H_dim; cp.src_cstride = S_q * H_dim; cp.src_hstride = H_dim;
            cp.dst_nstride = S_q * H_dim; cp.dst_cstride = S_q * H_dim; cp.dst_hstride = H_dim;
            cp.fmt = DmaFormat::Bf16;
            cp.tag_in = kTagSdIn2; cp.offset_in = k_rem;
            cp.tag_out = kTagSdWeight; cp.offset_out = kw_rem;
            cp.emit_end_barrier = false;
            emit_strided_copy_4d_4core(cmd, cp);

            cp.tag_in = kTagSdIn3; cp.offset_in = v_rem;
            cp.tag_out = kTagSdScale; cp.offset_out = vw_rem;
            cp.emit_end_barrier = true; cp.barrier_msg_id = 0x18;
            emit_strided_copy_4d_4core(cmd, cp);

            JointAttentionConfig ac;
            ac.S_q = S_q; ac.S_kv = S_kv;
            ac.n_heads = H_q; ac.n_kv_heads = H_kv;
            ac.head_dim = D; ac.rot_dim = D;
            ac.attn_scale = seg.attn_scale;
            ac.has_qk_norm = false; ac.apply_rope = false; ac.has_attn_mask = false;
            ac.q_row_stride = H_dim; ac.k_row_stride = H_dim; ac.v_row_stride = H_dim;
            ac.q_head_stride = D; ac.k_head_stride = D; ac.v_head_stride = D;
            ac.out_row_stride = H_dim;
            ac.tag_act = kTagSdScratch;
            ac.tag_q = kTagSdIn; ac.offset_q = q_rem;
            ac.tag_k = kTagSdWeight2; ac.offset_k = 0ULL;
            ac.tag_v = kTagSdScale2; ac.offset_v = 0ULL;
            ac.tag_out = kTagSdOut; ac.offset_out = 0ULL;
            ac.offset_k_scratch = 0ULL; ac.offset_v_scratch = sp_kv.k_scratch_bytes;
            ac.tag_dynamic = kTagSdAux; ac.offset_tail_mask = 0ULL;
            ac.emit_end_barrier = true; ac.barrier_msg_id = 0x1A;
            emit_joint_attention_4core(cmd, ac);
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + q_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + k_base, make_tagged_addr(kTagSdIn2, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + v_base, make_tagged_addr(kTagSdIn3, 0), 0});
        req.inputs.push_back({k_mir->device_addr(), make_tagged_addr(kTagSdWeight2, 0), 0});
        req.inputs.push_back({v_mir->device_addr(), make_tagged_addr(kTagSdScale2, 0), 0});
        req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
        req.inputs.push_back({tmask_dev, make_tagged_addr(kTagSdAux, 0), 0});
        req.outputs.push_back({kw_base, make_tagged_addr(kTagSdWeight, 0), 0});
        req.outputs.push_back({vw_base, make_tagged_addr(kTagSdScale, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_attn_calls++;
        return true;
    }

    const size_t out_b_elems = static_cast<size_t>(S_q) * H_q * D;

    // Bound per-launch FlashAttention tile count per core (< ~150K BDC cmds, < 20 MiB/core)
    // and cap per-chunk 3D per-head mask slab to <= 64 MiB.
    const uint32_t num_cores = rt->topology().num_cores;
    const uint32_t heads_per_core = std::max<uint32_t>(1u, (H_q + num_cores - 1u) / num_cores);
    const uint32_t kv_tiles = std::max<uint32_t>(1u, (S_kv + 63u) / 64u);
    const uint32_t max_q_tiles = std::max<uint32_t>(1u, 3072u / (heads_per_core * kv_tiles));
    uint32_t q_chunk_cap = std::min<uint32_t>(S_q, max_q_tiles * 64u);
    auto sp_max = plan_joint_attention_scratch(q_chunk_cap, S_kv, H_kv, D, has_any_mask);
    if (is_per_head_mask) {
        const size_t row_bytes = static_cast<size_t>(H_q) * sp_max.s_kv_pad * sizeof(float);
        const uint32_t mem_cap_q = static_cast<uint32_t>(std::max<size_t>(64u, (64ULL << 20) / std::max<size_t>(1u, row_bytes)));
        q_chunk_cap = std::min<uint32_t>(q_chunk_cap, std::max<uint32_t>(64u, (mem_cap_q / 64u) * 64u));
        sp_max = plan_joint_attention_scratch(q_chunk_cap, S_kv, H_kv, D, has_any_mask);
    }

    // Scratch layout: [optional Q/K/V NPU-transposed buffers (when !direct_token_major)] + k_scratch + v_scratch
    uint64_t soff = 0;
    uint64_t off_q_shd = 0, off_k_shd = 0, off_v_shd = 0;
    const size_t q_b_elems = static_cast<size_t>(S_q) * H_q * D;
    const size_t kv_b_elems = static_cast<size_t>(S_kv) * H_kv * D;
    const bool v_in_res = seg.attn_direct_token_major || seg.attn_v_is_token_major;
    if (!seg.attn_direct_token_major) {
        off_q_shd = soff; soff += align_up_sz(static_cast<size_t>(B) * q_b_elems * 2u, 256u);
        off_k_shd = soff; soff += align_up_sz(static_cast<size_t>(B) * kv_b_elems * 2u, 256u);
        if (!v_in_res) {
            off_v_shd = soff; soff += align_up_sz(static_cast<size_t>(B) * kv_b_elems * 2u, 256u);
        }
    }
    const uint64_t off_k_scratch = soff; soff += sp_max.k_scratch_bytes;
    const uint64_t off_v_scratch = soff; soff += sp_max.v_scratch_bytes;
    auto& scratch = pool.scratch_ion(static_cast<size_t>(std::max<uint64_t>(soff, 4096u)));

    // Stage optional QK-Norm weights on kTagSdWeight (persistent static_f32_ion cache!)
    const bool qk_norm_weighted = seg.attn_has_qk_norm && seg.attn_has_qk_norm_weight &&
                                  seg.attn_q_norm_w != nullptr && seg.attn_k_norm_w != nullptr;
    uint64_t qkn_dev_addr = 0;
    const uint64_t off_qnw = 0;
    uint64_t off_knw = align_up_sz(D * sizeof(float), 256u);
    if (qk_norm_weighted) {
        if (!st.get_or_stage_static_f32_pair(*rt, seg.attn_q_norm_w, seg.attn_k_norm_w, D, D, 1.0f, 1.0f,
                                             mmap, qkn_dev_addr, off_knw)) {
            const size_t need = static_cast<size_t>(off_knw) + align_up_sz(D * sizeof(float), 256u);
            const uint64_t qkn_aux_base = pool.alloc_aux(need);
            auto qw = fetch_tensor_as_f32_flat(seg.attn_q_norm_w);
            auto kw = fetch_tensor_as_f32_flat(seg.attn_k_norm_w);
            stage_f32_to_ion(pool.aux_ion(), qkn_aux_base + off_qnw, qw.data(), D, mmap);
            stage_f32_to_ion(pool.aux_ion(), qkn_aux_base + off_knw, kw.data(), D, mmap);
            if (mmap && pool.aux_ion().is_mapped()) pool.aux_ion().flush(static_cast<size_t>(qkn_aux_base), need);
            qkn_dev_addr = pool.aux_ion().device_addr() + qkn_aux_base;
        }
    }

    // Stage optional 2D/3D PE RoPE cos/sin (cached persistently across layers/steps/tiles!)
    // Must happen BEFORE alloc_output_bf16(seg.output, ...) because ggml_gallocr may legally
    // reuse a dying input (such as PE on the last transformer block) for seg.output's buffer.
    const uint32_t R = (seg.attn_rot_dim > 0u) ? seg.attn_rot_dim : D;
    const uint32_t half_R = R / 2u;
    uint64_t pe_cos_dev_addr = 0;
    if (seg.attn_apply_rope) {
        if (!pool.get_or_stage_pe_cos_sin(seg.attn_pe, seg.attn_pe_tok_offset, S_q, half_R, pe_cos_dev_addr)) {
            return false;
        }
    }

    // Persistent cached tail_mask (zero alloc/flush when no full attention mask is used!)
    const uint32_t tail_valid = ((S_kv % sp_max.b_kv) == 0u) ? sp_max.b_kv : (S_kv % sp_max.b_kv);
    const uint64_t cached_tmask_dev_addr =
        has_any_mask ? 0ULL : st.get_or_stage_tail_mask(*rt, sp_max.b_kv, tail_valid, mmap);
    std::vector<float> tail_mask;
    std::vector<float> full_mask_all; // [mask_batches * mask_heads, S_q, s_kv_pad]
    const uint32_t mask_heads = is_per_head_mask ? H_q : 1u;
    const uint32_t mask_batches = mask_per_batch ? B : 1u;
    if (has_any_mask) {
        tail_mask.assign(sp_max.b_kv, 0.0f);
        for (uint32_t c = tail_valid; c < sp_max.b_kv; ++c) tail_mask[c] = -1e9f;
        full_mask_all.assign(static_cast<size_t>(mask_batches) * mask_heads * S_q * sp_max.s_kv_pad, -1e9f);

        std::vector<float> m_f32;
        size_t m_cols = 0, m_rows = 0, m_planes = 0;
        if (seg.attn_mask != nullptr) {
            pool.prepare_cpu_read(seg.attn_mask);
            m_f32 = fetch_tensor_as_f32_flat(seg.attn_mask);
            m_cols = static_cast<size_t>(seg.attn_mask->ne[0]);
            m_rows = static_cast<size_t>(seg.attn_mask->ne[1]);
            m_planes = static_cast<size_t>(seg.attn_mask->ne[2]);
        }

        std::vector<float> rel_tbl_f32;
        std::vector<int32_t> rel_bkt_i32;
        int64_t rel_n_buckets = 0;
        if (has_rel_bias) {
            pool.prepare_cpu_read(seg.attn_rel_bias_table);
            pool.prepare_cpu_read(seg.attn_rel_bias_buckets);
            rel_tbl_f32 = fetch_tensor_as_f32_flat(seg.attn_rel_bias_table);
            rel_n_buckets = seg.attn_rel_bias_table->ne[1];
            rel_bkt_i32.resize(static_cast<size_t>(S_q) * S_kv);
            if (!read_tensor_to_host(seg.attn_rel_bias_buckets, rel_bkt_i32.data(),
                                     rel_bkt_i32.size() * sizeof(int32_t))) {
                return false;
            }
        }

        for (uint32_t mb = 0; mb < mask_batches; ++mb) {
            for (uint32_t mh = 0; mh < mask_heads; ++mh) {
                const size_t src_plane = mask_per_batch ? static_cast<size_t>(mb)
                                                        : ((m_planes > 1u) ? static_cast<size_t>(mh) : 0u);
                const size_t dst_plane = static_cast<size_t>(mb) * mask_heads + mh;
                for (uint32_t iq = 0; iq < S_q; ++iq) {
                    float* dst = full_mask_all.data() + (dst_plane * S_q + iq) * sp_max.s_kv_pad;
                    const float* mr = (seg.attn_mask != nullptr)
                                          ? (m_f32.data() + (src_plane * m_rows + (iq % m_rows)) * m_cols)
                                          : nullptr;
                    const int32_t* br = has_rel_bias ? (rel_bkt_i32.data() + static_cast<size_t>(iq) * S_kv) : nullptr;
                    for (uint32_t ik = 0; ik < S_kv; ++ik) {
                        float mv = 0.0f;
                        if (mr != nullptr) {
                            mv = (ik < m_cols) ? mr[ik] : -1e9f;
                        }
                        if (br != nullptr) {
                            int32_t bkt = br[ik];
                            if (bkt < 0) bkt = 0;
                            if (bkt >= rel_n_buckets) bkt = static_cast<int32_t>(rel_n_buckets - 1);
                            mv += rel_tbl_f32[static_cast<size_t>(bkt) * H_q + mh];
                        }
                        dst[ik] = (!std::isfinite(mv) || mv < -1e8f) ? -1e9f : mv;
                    }
                }
            }
        }
    }

    const uint64_t out_off = pool.alloc_output_bf16(seg.output, static_cast<size_t>(B) * out_b_elems);

    // If raw head-major (!direct_token_major), run 4-core NPU GDMA transpose [B,H,S,D]->[B,S,H,D]
    // into scratch_ion FIRST (zero CPU transpose!).
    if (!seg.attn_direct_token_major) {
        const uint64_t qb = q_off & ~255ULL, qr = q_off & 255ULL;
        const uint64_t kb = k_off & ~255ULL, kr = k_off & 255ULL;
        const uint64_t vb = v_off & ~255ULL, vr = v_off & 255ULL;
        uint64_t tpk = hash_mix(0xA77E7001ULL, topo_hash);
        tpk = hash_mix(tpk, (static_cast<uint64_t>(B) << 48) | (static_cast<uint64_t>(H_q) << 32) |
                                (static_cast<uint64_t>(H_kv) << 16) | D);
        tpk = hash_mix(tpk, (static_cast<uint64_t>(S_q) << 32) | S_kv);
        tpk = hash_mix(tpk, qr | (kr << 8) | ((v_in_res ? 0ULL : vr) << 16) | (v_in_res ? (1ULL << 24) : 0ULL));
        auto& tprog = st.get_or_build_program(*rt, tpk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            TransposeHsdConfig t;
            t.B = B; t.H = H_q; t.S = S_q; t.D = D; t.hsd_to_shd = true;
            t.tag_in = kTagSdIn; t.offset_in = qr; t.tag_out = kTagSdScratch; t.offset_out = off_q_shd;
            t.emit_end_barrier = false;
            emit_transpose_hsd_4core(cmd, t);
            t.H = H_kv; t.S = S_kv;
            t.tag_in = kTagSdIn2; t.offset_in = kr; t.offset_out = off_k_shd;
            t.emit_end_barrier = v_in_res;
            emit_transpose_hsd_4core(cmd, t);
            if (!v_in_res) {
                t.tag_in = kTagSdIn3; t.offset_in = vr; t.offset_out = off_v_shd;
                t.emit_end_barrier = true;
                emit_transpose_hsd_4core(cmd, t);
            }
        });
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + qb, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({pool.resident_ion().device_addr() + kb, make_tagged_addr(kTagSdIn2, 0), 0});
        if (!v_in_res) {
            req.inputs.push_back({pool.resident_ion().device_addr() + vb, make_tagged_addr(kTagSdIn3, 0), 0});
        }
        req.outputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
        tprog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
    }

    const uint32_t q_h_stride = seg.attn_direct_token_major && seg.attn_q_head_stride ? seg.attn_q_head_stride : D;
    const uint32_t k_h_stride = seg.attn_direct_token_major && seg.attn_k_head_stride ? seg.attn_k_head_stride : D;
    const uint32_t v_h_stride = seg.attn_direct_token_major && seg.attn_v_head_stride ? seg.attn_v_head_stride : D;
    const uint32_t q_stride = seg.attn_direct_token_major && seg.attn_q_row_stride ? seg.attn_q_row_stride : (H_q * q_h_stride);
    const uint32_t k_stride = seg.attn_direct_token_major && seg.attn_k_row_stride ? seg.attn_k_row_stride : (H_kv * k_h_stride);
    const uint32_t v_stride = seg.attn_direct_token_major && seg.attn_v_row_stride ? seg.attn_v_row_stride : (H_kv * v_h_stride);
    const uint64_t q_col_b = seg.attn_direct_token_major ? (static_cast<uint64_t>(seg.attn_q_col_offset) * 2ULL) : 0ULL;
    const uint64_t k_col_b = seg.attn_direct_token_major ? (static_cast<uint64_t>(seg.attn_k_col_offset) * 2ULL) : 0ULL;
    const uint64_t v_col_b = seg.attn_direct_token_major ? (static_cast<uint64_t>(seg.attn_v_col_offset) * 2ULL) : 0ULL;

    uint32_t sc_bits = 0, eps_bits = 0;
    std::memcpy(&sc_bits, &seg.attn_scale, sizeof(sc_bits));
    std::memcpy(&eps_bits, &seg.attn_qk_norm_eps, sizeof(eps_bits));

    // Dynamic per-chunk aux slab (tail_mask + optional attn_mask) on kTagSdAux;
    // Q/K/V/Out use dedicated Tag slots for address-independent template reuse across layers.
    for (uint32_t b = 0; b < B; ++b) {
        const uint64_t kb_abs = seg.attn_direct_token_major
                                    ? (k_off + static_cast<uint64_t>(b) * S_kv * k_stride * 2ULL + k_col_b)
                                    : (off_k_shd + static_cast<uint64_t>(b) * kv_b_elems * 2ULL);
        const uint64_t vb_abs = v_in_res
                                    ? (v_off + static_cast<uint64_t>(b) * S_kv * v_stride * 2ULL + v_col_b)
                                    : (off_v_shd + static_cast<uint64_t>(b) * kv_b_elems * 2ULL);
        const uint64_t kb_base = kb_abs & ~255ULL, kb_rem = kb_abs & 255ULL;
        const uint64_t vb_base = vb_abs & ~255ULL, vb_rem = vb_abs & 255ULL;

        for (uint32_t q0 = 0; q0 < S_q; q0 += q_chunk_cap) {
            const uint32_t cur_sq = std::min(q_chunk_cap, S_q - q0);
            const uint64_t qb_abs = seg.attn_direct_token_major
                                        ? (q_off + (static_cast<uint64_t>(b) * S_q + q0) * q_stride * 2ULL + q_col_b)
                                        : (off_q_shd + (static_cast<uint64_t>(b) * S_q + q0) * H_q * D * 2ULL);
            const uint64_t ob_abs = out_off + (static_cast<uint64_t>(b) * S_q + q0) * H_q * D * 2ULL;
            const uint64_t qb_base = qb_abs & ~255ULL, qb_rem = qb_abs & 255ULL;
            const uint64_t ob_base = ob_abs & ~255ULL, ob_rem = ob_abs & 255ULL;

            uint64_t dyn_dev_addr = cached_tmask_dev_addr;
            uint64_t rel_tmask = 0, rel_amask = 0, rel_qcos = 0, rel_qsin = 0, rel_kcos = 0, rel_ksin = 0;
            const uint64_t head_mask_stride =
                is_per_head_mask ? (static_cast<uint64_t>(cur_sq) * sp_max.s_kv_pad * sizeof(float)) : 0ULL;
            if (has_any_mask) {
                const size_t tmask_sz = align_up_sz(sp_max.b_kv * sizeof(float), 256u);
                const size_t amask_elems = static_cast<size_t>(mask_heads) * cur_sq * sp_max.s_kv_pad;
                const size_t amask_sz = align_up_sz(amask_elems * sizeof(float), 256u);
                const uint64_t dyn_base = pool.alloc_aux(tmask_sz + amask_sz);
                rel_tmask = 0;
                rel_amask = tmask_sz;
                stage_f32_to_ion(pool.aux_ion(), dyn_base + rel_tmask, tail_mask.data(), sp_max.b_kv, mmap);
                const uint32_t cur_mb = mask_per_batch ? b : 0u;
                for (uint32_t mh = 0; mh < mask_heads; ++mh) {
                    const size_t src_off =
                        ((static_cast<size_t>(cur_mb) * mask_heads + mh) * S_q + q0) * sp_max.s_kv_pad;
                    const uint64_t dst_off = dyn_base + rel_amask + static_cast<uint64_t>(mh) * head_mask_stride;
                    stage_f32_to_ion(pool.aux_ion(), dst_off, full_mask_all.data() + src_off,
                                     static_cast<size_t>(cur_sq) * sp_max.s_kv_pad, mmap);
                }
                if (mmap && pool.aux_ion().is_mapped()) {
                    pool.aux_ion().flush(static_cast<size_t>(dyn_base), tmask_sz + amask_sz);
                }
                dyn_dev_addr = pool.aux_ion().device_addr() + dyn_base;
            }

            const uint64_t cs_stride_bytes = align_up_sz(static_cast<size_t>(S_q) * half_R * sizeof(float), 256u);
            if (seg.attn_apply_rope) {
                rel_qcos = static_cast<uint64_t>(q0) * half_R * sizeof(float);
                rel_qsin = cs_stride_bytes + rel_qcos;
                rel_kcos = 0;
                rel_ksin = cs_stride_bytes;
            }

            JointAttentionConfig cfg;
            cfg.S_q = cur_sq;
            cfg.S_kv = S_kv;
            cfg.n_heads = H_q;
            cfg.n_kv_heads = H_kv;
            cfg.head_dim = D;
            cfg.rot_dim = R;
            cfg.attn_scale = seg.attn_scale;
            cfg.has_qk_norm = seg.attn_has_qk_norm;
            cfg.has_qk_norm_weight = qk_norm_weighted;
            cfg.qk_norm_eps = seg.attn_qk_norm_eps;
            cfg.apply_rope = seg.attn_apply_rope;
            cfg.rope_interleaved = seg.attn_rope_interleaved;
            cfg.has_attn_mask = has_any_mask;
            cfg.q_row_stride = q_stride;
            cfg.k_row_stride = k_stride;
            cfg.v_row_stride = v_stride;
            cfg.q_head_stride = q_h_stride;
            cfg.k_head_stride = k_h_stride;
            cfg.v_head_stride = v_h_stride;
            cfg.out_row_stride = H_q * D;
            cfg.tag_act = kTagSdScratch;
            cfg.tag_q = kTagSdIn;
            cfg.tag_k = kTagSdIn2;
            cfg.tag_v = kTagSdIn3;
            cfg.tag_out = kTagSdOut;
            cfg.offset_q = qb_rem;
            cfg.offset_k = kb_rem;
            cfg.offset_v = vb_rem;
            cfg.offset_out = ob_rem;
            cfg.offset_k_scratch = off_k_scratch;
            cfg.offset_v_scratch = off_v_scratch;
            cfg.tag_weights = kTagSdWeight;
            cfg.offset_q_norm_w = off_qnw;
            cfg.offset_k_norm_w = off_knw;
            cfg.tag_dynamic = kTagSdAux;
            cfg.tag_rope = kTagSdIn4;
            cfg.offset_q_cos = rel_qcos;
            cfg.offset_q_sin = rel_qsin;
            cfg.offset_k_cos = rel_kcos;
            cfg.offset_k_sin = rel_ksin;
            cfg.offset_tail_mask = rel_tmask;
            cfg.offset_attn_mask = rel_amask;
            cfg.attn_mask_head_stride = head_mask_stride;
            cfg.emit_end_barrier = true;

            uint64_t pk = hash_mix(0xA77E0017ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(cur_sq) << 32) | S_kv);
            pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | (static_cast<uint64_t>(H_kv) << 16) | D);
            pk = hash_mix(pk, (static_cast<uint64_t>(q_stride) << 32) | k_stride);
            pk = hash_mix(pk, (static_cast<uint64_t>(v_stride) << 32) | sc_bits);
            pk = hash_mix(pk, (static_cast<uint64_t>(q_h_stride) << 40) |
                                  (static_cast<uint64_t>(k_h_stride) << 24) |
                                  (static_cast<uint64_t>(v_h_stride) << 8) | R);
            pk = hash_mix(pk, (static_cast<uint64_t>(eps_bits) << 8) |
                                  (cfg.has_qk_norm ? 1ULL : 0ULL) |
                                  (cfg.apply_rope ? 2ULL : 0ULL) |
                                  (cfg.rope_interleaved ? 4ULL : 0ULL) |
                                  (cfg.has_attn_mask ? 8ULL : 0ULL) |
                                  (cfg.has_qk_norm_weight ? 16ULL : 0ULL) |
                                  (is_per_head_mask ? 32ULL : 0ULL));
            pk = hash_mix(pk, qb_rem | (kb_rem << 8) | (vb_rem << 16) | (ob_rem << 24) |
                                  (cfg.apply_rope ? (static_cast<uint64_t>(q0) << 32) : 0ULL));
            pk = hash_mix(pk, off_k_scratch ^ (off_v_scratch << 1));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_joint_attention_4core(cmd, cfg);
            });

            const uint64_t q_dev = (seg.attn_direct_token_major ? pool.resident_ion().device_addr() : scratch.device_addr()) + qb_base;
            const uint64_t k_dev = (seg.attn_direct_token_major ? pool.resident_ion().device_addr() : scratch.device_addr()) + kb_base;
            const uint64_t v_dev = (v_in_res ? pool.resident_ion().device_addr() : scratch.device_addr()) + vb_base;

            MultiFullnetRequest& req = ctx.launch_req;
            req.reset_keep_capacity();
            req.inputs.push_back({q_dev, make_tagged_addr(kTagSdIn, 0), 0});
            req.inputs.push_back({k_dev, make_tagged_addr(kTagSdIn2, 0), 0});
            req.inputs.push_back({v_dev, make_tagged_addr(kTagSdIn3, 0), 0});
            req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
            req.inputs.push_back({dyn_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
            if (qk_norm_weighted) {
                req.inputs.push_back({qkn_dev_addr, make_tagged_addr(kTagSdWeight, 0), 0});
            }
            if (cfg.apply_rope) {
                req.inputs.push_back({pe_cos_dev_addr, make_tagged_addr(kTagSdIn4, 0), 0});
            }
            req.outputs.push_back({pool.resident_ion().device_addr() + ob_base, make_tagged_addr(kTagSdOut, 0), 0});
            prog.fill_request(req);
            rt->launch_async(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_attn_calls++;
        }
    }
    return true;
}

bool SegmentRun::linear() {
    const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
    const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
    const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
    if (M == 0 || K == 0 || N_out == 0) return false;

    const ggml_tensor* w_root = seg.weight;
    while (w_root && w_root->view_src) w_root = w_root->view_src;
    BufferContext* wbuf = find_buffer((w_root && w_root->buffer) ? w_root->buffer : seg.weight->buffer);
    if (!wbuf) return false;

    uint64_t in_off = 0;
    size_t in_elems = 0;
    if (!pool.ensure_input_bf16(seg.input, in_off, in_elems)) return false;
    const uint64_t in_base = in_off & ~255ULL;
    const uint64_t in_rem = in_off & 255ULL;

    const bool is_dq2 = is_repackable_weight(seg.weight);
    SdRuntimeState::LinearDq2Binding dq2;
    if (is_dq2) {
        dq2 = st.bind_or_pack_linear_dq2(*rt, seg.weight, mmap);
    }

    if (is_dq2 && dq2.valid()) {
        if ((K % dq2.group_size) != 0) return false;
        if ((dq2.weight_bits == 5u || dq2.weight_bits == 6u) && (K % 256u) != 0) return false;
        const size_t out_elems = static_cast<size_t>(M) * N_out;
        const bool fuse_bias_npu = (seg.bias != nullptr && (N_out % 16u) == 0);
        if (seg.bias && !fuse_bias_npu) return false; // Rare non-16-aligned bias falls back cleanly

        const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);
        uint64_t bias_dev_addr = 0;
        if (fuse_bias_npu) {
            if (!st.get_or_stage_static_f32(*rt, seg.bias, N_out, mmap, bias_dev_addr)) {
                pool.prepare_cpu_read(seg.bias);
                auto b_host = fetch_tensor_as_f32_flat(seg.bias);
                const uint64_t aux_base = pool.alloc_aux(b_host.size() * sizeof(float));
                upload_f32_to_ion(pool.aux_ion(), aux_base, b_host.data(), b_host.size(), mmap);
                bias_dev_addr = pool.aux_ion().device_addr() + aux_base;
            }
        }

        const uint64_t w_base = dq2.w_base;
        const uint64_t w_rem = dq2.w_rem;
        const uint64_t q_base = dq2.q_base;
        const uint64_t q_rem = dq2.q_rem;

        uint64_t pk = hash_mix(0xD0210018ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
        pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | (dq2.weight_bits << 16) |
                              (dq2.group_size << 4) | (fuse_bias_npu ? 1ULL : 0ULL));
        pk = hash_mix(pk, (static_cast<uint64_t>(dq2.sym_zp_bf16) << 32) | (w_rem << 16) | q_rem | (in_rem << 24));

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            Dq2MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N_out;
            mm.weight_bits = dq2.weight_bits;
            mm.group_size = dq2.group_size;
            mm.sym_zp_bf16 = dq2.sym_zp_bf16;
            mm.tag_input = kTagSdIn; mm.offset_input = in_rem;
            mm.tag_output = kTagSdOut; mm.offset_output = 0;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale; mm.offset_scale_zp = q_rem;
            mm.emit_barriers = true;
            emit_dq2_matmul_4core(cmd, mm);

            if (fuse_bias_npu) {
                BiasAddConfig ba;
                ba.M = M; ba.N = N_out;
                ba.tag_input = kTagSdOut; ba.offset_input = 0;
                ba.tag_bias = kTagSdAux; ba.offset_bias = 0;
                ba.tag_output = kTagSdOut; ba.offset_output = 0;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = true;
                emit_bias_add_4core(cmd, ba);
            }
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
        req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
        req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
        if (fuse_bias_npu) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
        req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_linear_dq2_calls++;
        return true;
    }

    if (seg.weight->type == GGML_TYPE_BF16 || seg.weight->type == GGML_TYPE_F16 ||
        seg.weight->type == GGML_TYPE_F32) {
        auto wb = st.bind_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap);
        if (!wb.valid()) return false;
        const bool need_pad_k = (wb.k_pad != K);
        const bool need_unpad_n = (wb.n_pad != N_out);
        if ((need_pad_k || need_unpad_n) && (wb.k_pad > 65535u || wb.n_pad > 65535u)) return false;

        // Large-K BF16 matmul (e.g. multi-layer concatenated projections with K > 8192)
        // cannot fit single-K in 256 KiB LMEM; emit_bf16_matmul_4core only enables K-outer
        // tiling outside its decode_path (M > 16, or M > 1 with bias). Pad M <= 16 -> 32
        // in scratch_ion with zeroed padding rows so K-outer runs cleanly on 1/2/4 cores.
        const bool pad_large_k_m = (wb.k_pad > 8192u) &&
                                   (M == 1u || (M <= 16u && seg.bias == nullptr));
        if (pad_large_k_m && (need_pad_k || need_unpad_n)) return false;
        const uint32_t M_run = pad_large_k_m ? 32u : M;
        const uint64_t eff_in_rem = pad_large_k_m ? 0ULL : in_rem;

        const size_t out_elems = static_cast<size_t>(M) * N_out;
        const uint64_t out_off = pool.alloc_output_bf16(seg.output, out_elems);

        uint64_t sc_in_off = 0, sc_out_off = 0;
        IonBuffer* sc_pad = nullptr;
        if (need_pad_k || need_unpad_n) {
            const size_t in_sc_sz = need_pad_k ? align_up_sz(static_cast<size_t>(M) * wb.k_pad * 2u, 256u) : 0u;
            const size_t out_sc_sz = need_unpad_n ? align_up_sz(static_cast<size_t>(M) * wb.n_pad * 2u, 256u) : 0u;
            sc_in_off = 0;
            sc_out_off = in_sc_sz;
            sc_pad = &pool.scratch_ion(std::max<size_t>(in_sc_sz + out_sc_sz, 4096u));
        }

        uint64_t bias_dev_addr = 0;
        if (seg.bias) {
            if (!st.get_or_stage_static_f32(*rt, seg.bias, wb.n_pad, mmap, bias_dev_addr)) {
                pool.prepare_cpu_read(seg.bias);
                auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
                b_f32.resize(wb.n_pad, 0.0f);
                const uint64_t aux_base = pool.alloc_aux(b_f32.size() * sizeof(float));
                upload_f32_to_ion(pool.aux_ion(), aux_base, b_f32.data(), b_f32.size(), mmap);
                bias_dev_addr = pool.aux_ion().device_addr() + aux_base;
            }
        }

        uint64_t pk = hash_mix(0xBF160019ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M_run) << 32) | wb.k_pad);
        pk = hash_mix(pk, (static_cast<uint64_t>(wb.n_pad) << 1) | (seg.bias ? 1ULL : 0ULL) |
                              (eff_in_rem << 24) | (wb.rem_bytes << 32));
        if (need_pad_k || need_unpad_n) {
            pk = hash_mix(pk, (static_cast<uint64_t>(K) << 32) | N_out);
            pk = hash_mix(pk, sc_out_off);
        }

        auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            if (need_pad_k) {
                StridedCopy4dConfig cp;
                cp.N = 1u; cp.C = 1u; cp.H = M; cp.W = K;
                cp.src_nstride = M * K; cp.src_cstride = M * K; cp.src_hstride = K;
                cp.dst_nstride = M * wb.k_pad; cp.dst_cstride = M * wb.k_pad; cp.dst_hstride = wb.k_pad;
                cp.fmt = DmaFormat::Bf16;
                cp.tag_in = kTagSdIn; cp.offset_in = eff_in_rem;
                cp.tag_out = kTagSdScratch; cp.offset_out = sc_in_off;
                cp.emit_end_barrier = false;
                emit_strided_copy_4d_4core(cmd, cp);

                DdrZeroRectConfig zc;
                zc.rows = M; zc.cols = wb.k_pad - K; zc.dst_row_stride = wb.k_pad;
                zc.fmt = DmaFormat::Bf16;
                zc.tag_out = kTagSdScratch; zc.offset_out = sc_in_off + static_cast<uint64_t>(K) * 2ULL;
                zc.emit_end_barrier = true; zc.barrier_msg_id = 0x18;
                emit_ddr_zero_rect_4core(cmd, zc);
            }

            Bf16MatMulConfig mm;
            mm.M = M_run; mm.K = wb.k_pad; mm.N = wb.n_pad;
            mm.tag_input = need_pad_k ? kTagSdScratch : kTagSdIn;
            mm.offset_input = need_pad_k ? sc_in_off : eff_in_rem;
            mm.tag_output = need_unpad_n ? kTagSdScratch : kTagSdOut;
            mm.offset_output = need_unpad_n ? sc_out_off : 0ULL;
            mm.tag_weight = kTagSdWeight; mm.offset_weight = wb.rem_bytes;
            mm.has_bias = (seg.bias != nullptr);
            mm.tag_bias = kTagSdAux; mm.offset_bias = 0;
            mm.emit_barriers = !need_unpad_n;
            emit_bf16_matmul_4core(cmd, mm);

            if (need_unpad_n) {
                cmd.emit_all_cores_barrier(0x19);
                StridedCopy4dConfig cp;
                cp.N = 1u; cp.C = 1u; cp.H = M; cp.W = N_out;
                cp.src_nstride = M * wb.n_pad; cp.src_cstride = M * wb.n_pad; cp.src_hstride = wb.n_pad;
                cp.dst_nstride = M * N_out; cp.dst_cstride = M * N_out; cp.dst_hstride = N_out;
                cp.fmt = DmaFormat::Bf16;
                cp.tag_in = kTagSdScratch; cp.offset_in = sc_out_off;
                cp.tag_out = kTagSdOut; cp.offset_out = 0ULL;
                cp.emit_end_barrier = true; cp.barrier_msg_id = 0x1A;
                emit_strided_copy_4d_4core(cmd, cp);
            }
        });

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        if (pad_large_k_m) {
            pool.sync_npu();
            const size_t valid_in_bytes = static_cast<size_t>(M) * wb.k_pad * 2u;
            const size_t total_in_bytes = static_cast<size_t>(M_run) * wb.k_pad * 2u;
            const size_t out_sc_off = (total_in_bytes + 255u) & ~255ULL;
            const size_t total_out_bytes = static_cast<size_t>(M_run) * wb.n_pad * 2u;
            IonBuffer& sc = pool.scratch_ion(out_sc_off + total_out_bytes);
            sc.copy_from(pool.resident_ion(), 0, in_off, valid_in_bytes);
            sc.zero_range(valid_in_bytes, total_in_bytes - valid_in_bytes);
            req.inputs.push_back({sc.device_addr(), make_tagged_addr(kTagSdIn, 0), 0});
            req.inputs.push_back({wb.base_addr, make_tagged_addr(kTagSdWeight, 0), 0});
            if (seg.bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({sc.device_addr() + out_sc_off, make_tagged_addr(kTagSdOut, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            pool.resident_ion().copy_from(sc, out_off, out_sc_off, out_elems * 2u);
        } else {
            req.inputs.push_back({pool.resident_ion().device_addr() + in_base, make_tagged_addr(kTagSdIn, 0), 0});
            if (sc_pad) req.inputs.push_back({sc_pad->device_addr(), make_tagged_addr(kTagSdScratch, 0), 0});
            req.inputs.push_back({wb.base_addr, make_tagged_addr(kTagSdWeight, 0), 0});
            if (seg.bias) req.inputs.push_back({bias_dev_addr, make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({pool.resident_ion().device_addr() + out_off, make_tagged_addr(kTagSdOut, 0), 0});
            prog.fill_request(req);
            rt->launch_async(req);
        }
        ctx.stats.multi_fullnet_launches++;
        st.stats.npu_linear_bf16_calls++;
        return true;
    }
    return false;
}

} // namespace cv84x6::backend::sd_exec
