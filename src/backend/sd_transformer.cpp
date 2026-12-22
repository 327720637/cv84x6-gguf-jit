#include "sd_npu.hpp"
#include "conversion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend::sd_exec {

bool SegmentRun::adaln() {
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
    stage_f32_to_ion(aux_ion, cfg.offset_scale, fetch_tensor_as_f32_flat(seg.adaln_scale).data(), mod_elems, mmap);
    if (cfg.has_shift) stage_f32_to_ion(aux_ion, cfg.offset_shift, fetch_tensor_as_f32_flat(seg.adaln_shift).data(), mod_elems, mmap);
    if (cfg.has_weight) stage_f32_to_ion(aux_ion, cfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), H, mmap);
    if (cfg.has_bias) stage_f32_to_ion(aux_ion, cfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), H, mmap);
    if (mmap && aoff > 0 && aux_ion.is_mapped()) {
        aux_ion.flush(0, static_cast<size_t>(aoff));
    }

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

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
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

bool SegmentRun::gated_residual() {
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
    stage_tensor_as_bf16(act_ion, cfg.offset_residual, seg.gres_residual, elems, mmap);
    stage_tensor_as_bf16(act_ion, cfg.offset_x, seg.input, elems, mmap);
    if (mmap && elems > 0 && act_ion.is_mapped()) {
        const size_t span = static_cast<size_t>(cfg.offset_x - cfg.offset_residual) + elems * sizeof(uint16_t);
        act_ion.flush(static_cast<size_t>(cfg.offset_residual), span);
    }

    const size_t g_elems = cfg.per_token_gate ? elems : static_cast<size_t>(H);
    auto& aux_ion = st.ensure_aux_ion(*rt, g_elems * sizeof(float), mmap);
    upload_f32_to_ion(aux_ion, 0, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);

    uint64_t pk = hash_mix(0x6A7E0006ULL, topo_hash);
    pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
    pk = hash_mix(pk, (cfg.per_token_gate ? 1ULL : 0ULL) | (cfg.apply_tanh ? 2ULL : 0ULL));

    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        emit_gated_residual_4core(cmd, cfg);
    });

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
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

bool SegmentRun::attention() {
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
        stage_bf16_to_ion(act_ion, off_k, k_tok.data(), kv_b_elems, mmap);
        stage_bf16_to_ion(act_ion, off_v, v_tok.data(), kv_b_elems, mmap);
        if (mmap && kv_b_elems > 0 && act_ion.is_mapped()) {
            const size_t span = static_cast<size_t>(off_v - off_k) + kv_b_elems * sizeof(uint16_t);
            act_ion.flush(static_cast<size_t>(off_k), span);
        }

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

            MultiFullnetRequest& req = ctx.launch_req;
            req.reset_keep_capacity();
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

bool SegmentRun::linear() {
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

        // Relocate weight & scale/zp addresses at runtime via 256B-aligned hardware Tags
        // so all layers sharing (M, K, N, quant, alignment remainder) share ONE template!
        const uint64_t w_base = wbuf->base_addr + (rmeta.w_offset & ~255ULL);
        const uint64_t w_rem = rmeta.w_offset & 255ULL;
        const uint64_t q_base = wbuf->base_addr + (rmeta.q_offset & ~255ULL);
        const uint64_t q_rem = rmeta.q_offset & 255ULL;

        uint64_t pk = hash_mix(0xD0210008ULL, topo_hash);
        pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
        pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | (rmeta.weight_bits << 16) |
                              (rmeta.group_size << 4) | (fuse_bias_npu ? 1ULL : 0ULL));
        pk = hash_mix(pk, (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 32) | (w_rem << 16) | q_rem);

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
            mm.tag_weight = kTagSdWeight;
            mm.offset_weight = w_rem;
            mm.tag_scale_zp = kTagSdScale;
            mm.offset_scale_zp = q_rem;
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

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
        req.inputs.push_back({w_base, make_tagged_addr(kTagSdWeight, 0), 0});
        req.inputs.push_back({q_base, make_tagged_addr(kTagSdScale, 0), 0});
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

        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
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

} // namespace cv84x6::backend::sd_exec
