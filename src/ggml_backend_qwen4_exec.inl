// ============================================================================
// Qwen4 (qwen4exp) / Generic Hyper-Connections + QSA + PLE Full-Stack Executor
// Included inside anonymous namespace in src/ggml_backend_cv84x6.cpp to keep
// core backend edits minimal and merge-friendly.
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB

struct Qwen4ScratchLayout {
    uint64_t hc_res = 0;      // [M, hc * hidden] BF16
    uint64_t hc_xn = 0;       // [M, hc * hidden] BF16
    uint64_t hc_gate = 0;     // [M, hc * hidden] BF16 (aliases ple_key before attn_mix)
    uint64_t hc_lo = 0;       // [M, hc_lr] BF16
    uint64_t hc_inj = 0;      // [M, hc] BF16
    uint64_t ple_emb = 0;     // [M, ple_emb_dim] BF16
    uint64_t ple_cbuf = 0;    // [n_seqs, hist + n_seq_tokens, hc * hidden] BF16 (M > n_seqs)
    uint64_t qsa_qidx = 0;    // [M, idx_n_heads * idx_head_dim] BF16
    uint64_t qsa_kraw = 0;    // [M, idx_head_dim] BF16
    uint64_t total_bytes = 0;
};

Qwen4ScratchLayout plan_qwen4_scratch_layout(uint32_t M,
                                             uint32_t hidden,
                                             uint32_t hc,
                                             uint32_t hc_lr,
                                             uint32_t ple_emb_dim,
                                             uint32_t ple_hist,
                                             uint32_t n_seqs,
                                             uint32_t idx_n_heads,
                                             uint32_t idx_head_dim) {
    Qwen4ScratchLayout s;
    uint64_t cur = 0;
    auto alloc = [&](size_t bytes) -> uint64_t {
        uint64_t off = cur;
        cur += align_up_sz(std::max<size_t>(bytes, 256u), 4096u);
        return off;
    };
    const size_t hc_dim = static_cast<size_t>(hc) * hidden;
    s.hc_res   = alloc(static_cast<size_t>(M) * hc_dim * 2u);
    s.hc_xn    = alloc(static_cast<size_t>(M) * hc_dim * 2u);
    s.hc_gate  = alloc(static_cast<size_t>(M) * hc_dim * 2u);
    s.hc_lo    = alloc(static_cast<size_t>(M) * hc_lr * 2u);
    s.hc_inj   = alloc(static_cast<size_t>(M) * hc * 2u);
    s.ple_emb  = ple_emb_dim ? alloc(static_cast<size_t>(M) * ple_emb_dim * 2u) : 0ULL;
    if (ple_hist > 0 && M > n_seqs && n_seqs > 0) {
        uint32_t n_seq_tokens = M / n_seqs;
        s.ple_cbuf = alloc(static_cast<size_t>(n_seqs) * (ple_hist + n_seq_tokens) * hc_dim * 2u);
    }
    if (idx_n_heads > 0 && idx_head_dim > 0) {
        s.qsa_qidx = alloc(static_cast<size_t>(M) * idx_n_heads * idx_head_dim * 2u);
        s.qsa_kraw = alloc(static_cast<size_t>(M) * idx_head_dim * 2u);
    }
    s.total_bytes = cur;
    return s;
}

// Helper: bind HcMixConfig weights from MatchedHcMix
void bind_hc_mix_weights(const MatchedHcMix& hm,
                         Cv84x6BufferContext* wbuf0,
                         HcMixConfig& cfg) {
    cfg.hidden_size = static_cast<uint32_t>(hm.w_norm->ne[0]);
    cfg.hc_mult = hm.hc_mult;
    cfg.group_streams = !env_flag("CV84X6_NO_HC_GROUP");
    cfg.hc_low_rank = hm.hc_low_rank;
    cfg.rms_eps = hm.rms_eps;
    cfg.tag_weights = kTagLayerWeights;
    cfg.offset_w_norm = wbuf0->offset_of(hm.w_norm);

    Cv84x6BufferContext* tb = nullptr;
    RepackedTensorInfo mi;
    if (!resolve_weight_meta(hm.w_up, tb, mi)) {
        throw std::runtime_error("cv84x6-qwen4: missing hc_up repacked meta");
    }
    cfg.up_bits = mi.weight_bits;
    cfg.up_sym_zp = mi.sym_zp_bf16;
    cfg.group_size = mi.group_size;
    cfg.offset_w_up = mi.w_offset;
    cfg.offset_q_up = mi.q_offset;

    if (hm.w_down_inject != nullptr) {
        if (!resolve_weight_meta(hm.w_down_inject, tb, mi)) {
            throw std::runtime_error("cv84x6-qwen4: missing hc_down_inject repacked meta");
        }
        const uint64_t K = mi.K;
        const uint64_t row_w_bytes = (mi.weight_bits == 8u) ? K : (K / 2u);
        const uint64_t row_w_hi = (mi.weight_bits == 5u) ? (K / 8u) : ((mi.weight_bits == 6u) ? (K / 4u) : 0ULL);
        const uint64_t plane1_base = row_w_hi ? (mi.w_offset + static_cast<uint64_t>(mi.N) * row_w_bytes) : 0ULL;
        const uint64_t row_q_bytes = (K / mi.group_size) * (mi.sym_zp_bf16 ? 2u : 4u);
        cfg.down_bits = mi.weight_bits;
        cfg.down_sym_zp = mi.sym_zp_bf16;
        cfg.inject_bits = mi.weight_bits;
        cfg.inject_sym_zp = mi.sym_zp_bf16;
        cfg.offset_w_down = mi.w_offset;
        cfg.offset_w_down_hi = plane1_base;
        cfg.offset_q_down = mi.q_offset;
        cfg.offset_w_inject = mi.w_offset + static_cast<uint64_t>(hm.hc_low_rank) * row_w_bytes;
        cfg.offset_w_inject_hi = row_w_hi ? (plane1_base + static_cast<uint64_t>(hm.hc_low_rank) * row_w_hi) : 0ULL;
        cfg.offset_q_inject = mi.q_offset + static_cast<uint64_t>(hm.hc_low_rank) * row_q_bytes;
    } else {
        if (!resolve_weight_meta(hm.w_down, tb, mi)) {
            throw std::runtime_error("cv84x6-qwen4: missing hc_down repacked meta");
        }
        cfg.down_bits = mi.weight_bits;
        cfg.down_sym_zp = mi.sym_zp_bf16;
        cfg.offset_w_down = mi.w_offset;
        cfg.offset_w_down_hi = 0ULL;
        cfg.offset_q_down = mi.q_offset;
        if (cfg.has_inject) {
            if (!resolve_weight_meta(hm.w_inject, tb, mi)) {
                throw std::runtime_error("cv84x6-qwen4: missing hc_inject repacked meta");
            }
            cfg.inject_bits = mi.weight_bits;
            cfg.inject_sym_zp = mi.sym_zp_bf16;
            cfg.offset_w_inject = mi.w_offset;
            cfg.offset_w_inject_hi = 0ULL;
            cfg.offset_q_inject = mi.q_offset;
        }
    }
}

// Helper: emit GDN attention (supports merged wqkv_z & ssm_beta_alpha_cat + sigmoid output gate!)
// Input: norm_x [M, hidden] at nlayout.norm; Output: attn_out [M, hidden] at nlayout.hidden
void emit_qwen4_gdn_attn_4core(MultiCoreCmdBuffer& cmd,
                               const MatchedLlmLayer& l,
                               uint32_t M,
                               uint32_t hidden_size,
                               const NeuronLayout& nlayout,
                               Cv84x6BufferContext* wbuf0,
                               Cv84x6BufferContext* rec_buf,
                               const MoeAuxLayerOffsets& ao,
                               uint64_t gdn_conv4_layer_off,
                               uint32_t gdn_n_seqs,
                               uint64_t gdn_conv_slot_stride,
                               uint64_t gdn_rec_slot_stride,
                               uint16_t& msg) {
    const uint32_t D = l.gdn_head_dim;
    const uint32_t key_dim = l.gdn_num_k_heads * D;
    const uint32_t val_dim = l.gdn_num_v_heads * D;
    const uint32_t conv_dim = 2u * key_dim + val_dim;

    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };

    Cv84x6BufferContext* tb = nullptr;
    RepackedTensorInfo mi;

    // 1. Shared-input multi-projection: qkv + z + beta + alpha
    {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = hidden_size;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = nlayout.norm;
        mm.emit_barriers = false;

        if (l.gdn_wqkv_z != nullptr) {
            if (!resolve_weight_meta(l.gdn_wqkv_z, tb, mi)) {
                throw std::runtime_error("cv84x6-qwen4: missing gdn_wqkv_z meta");
            }
            const uint64_t row_w = (mi.weight_bits == 8u) ? mi.K : (mi.K / 2u);
            const uint64_t row_w_hi = (mi.weight_bits == 5u) ? (mi.K / 8u) : ((mi.weight_bits == 6u) ? (mi.K / 4u) : 0ULL);
            const uint64_t plane1_base = row_w_hi ? (mi.w_offset + static_cast<uint64_t>(mi.N) * row_w) : 0ULL;
            const uint64_t row_q = (mi.K / mi.group_size) * (mi.sym_zp_bf16 ? 2u : 4u);
            Dq2MultiProjSpec pqkv;
            pqkv.N = conv_dim;
            pqkv.group_size = mi.group_size;
            pqkv.weight_bits = mi.weight_bits;
            pqkv.sym_zp_bf16 = mi.sym_zp_bf16;
            pqkv.tag_output = kTagActNeuron;
            pqkv.offset_output = nlayout.gdn_qkv;
            pqkv.tag_weight = kTagLayerWeights;
            pqkv.tag_scale_zp = kTagLayerWeights;
            pqkv.offset_weight = mi.w_offset;
            pqkv.offset_weight_hi = plane1_base;
            pqkv.offset_scale_zp = mi.q_offset;
            mm.projs.push_back(pqkv);

            Dq2MultiProjSpec pz = pqkv;
            pz.N = val_dim;
            pz.offset_output = nlayout.gdn_z;
            pz.offset_weight = mi.w_offset + static_cast<uint64_t>(conv_dim) * row_w;
            pz.offset_weight_hi = row_w_hi ? (plane1_base + static_cast<uint64_t>(conv_dim) * row_w_hi) : 0ULL;
            pz.offset_scale_zp = mi.q_offset + static_cast<uint64_t>(conv_dim) * row_q;
            mm.projs.push_back(pz);
        } else {
            if (!resolve_weight_meta(l.gdn_wqkv, tb, mi)) {
                throw std::runtime_error("cv84x6-qwen4: missing gdn_wqkv meta");
            }
            Dq2MultiProjSpec pqkv;
            pqkv.N = conv_dim;
            pqkv.group_size = mi.group_size;
            pqkv.weight_bits = mi.weight_bits;
            pqkv.sym_zp_bf16 = mi.sym_zp_bf16;
            pqkv.tag_output = kTagActNeuron;
            pqkv.offset_output = nlayout.gdn_qkv;
            pqkv.tag_weight = kTagLayerWeights;
            pqkv.tag_scale_zp = kTagLayerWeights;
            pqkv.offset_weight = mi.w_offset;
            pqkv.offset_scale_zp = mi.q_offset;
            mm.projs.push_back(pqkv);

            if (!resolve_weight_meta(l.gdn_wz, tb, mi)) {
                throw std::runtime_error("cv84x6-qwen4: missing gdn_wz meta");
            }
            Dq2MultiProjSpec pz;
            pz.N = val_dim;
            pz.group_size = mi.group_size;
            pz.weight_bits = mi.weight_bits;
            pz.sym_zp_bf16 = mi.sym_zp_bf16;
            pz.tag_output = kTagActNeuron;
            pz.offset_output = nlayout.gdn_z;
            pz.tag_weight = kTagLayerWeights;
            pz.tag_scale_zp = kTagLayerWeights;
            pz.offset_weight = mi.w_offset;
            pz.offset_scale_zp = mi.q_offset;
            mm.projs.push_back(pz);
        }

        if (l.gdn_wbeta_alpha != nullptr) {
            if (!resolve_weight_meta(l.gdn_wbeta_alpha, tb, mi)) {
                throw std::runtime_error("cv84x6-qwen4: missing gdn_wbeta_alpha meta");
            }
            const uint64_t row_w = (mi.weight_bits == 8u) ? mi.K : (mi.K / 2u);
            const uint64_t row_w_hi = (mi.weight_bits == 5u) ? (mi.K / 8u) : ((mi.weight_bits == 6u) ? (mi.K / 4u) : 0ULL);
            const uint64_t plane1_base = row_w_hi ? (mi.w_offset + static_cast<uint64_t>(mi.N) * row_w) : 0ULL;
            const uint64_t row_q = (mi.K / mi.group_size) * (mi.sym_zp_bf16 ? 2u : 4u);
            Dq2MultiProjSpec pb;
            pb.N = l.gdn_num_v_heads;
            pb.group_size = mi.group_size;
            pb.weight_bits = mi.weight_bits;
            pb.sym_zp_bf16 = mi.sym_zp_bf16;
            pb.tag_output = kTagActNeuron;
            pb.offset_output = nlayout.gdn_beta;
            pb.tag_weight = kTagLayerWeights;
            pb.tag_scale_zp = kTagLayerWeights;
            pb.offset_weight = mi.w_offset;
            pb.offset_weight_hi = plane1_base;
            pb.offset_scale_zp = mi.q_offset;
            mm.projs.push_back(pb);

            Dq2MultiProjSpec pa = pb;
            pa.offset_output = nlayout.gdn_alpha;
            pa.offset_weight = mi.w_offset + static_cast<uint64_t>(l.gdn_num_v_heads) * row_w;
            pa.offset_weight_hi = row_w_hi ? (plane1_base + static_cast<uint64_t>(l.gdn_num_v_heads) * row_w_hi) : 0ULL;
            pa.offset_scale_zp = mi.q_offset + static_cast<uint64_t>(l.gdn_num_v_heads) * row_q;
            mm.projs.push_back(pa);
        } else {
            if (!ao.gdn_beta_is_bf16) {
                resolve_weight_meta(l.gdn_wbeta, tb, mi);
                Dq2MultiProjSpec pb;
                pb.N = l.gdn_num_v_heads;
                pb.group_size = mi.group_size;
                pb.weight_bits = mi.weight_bits;
                pb.sym_zp_bf16 = mi.sym_zp_bf16;
                pb.tag_output = kTagActNeuron;
                pb.offset_output = nlayout.gdn_beta;
                pb.tag_weight = kTagLayerWeights;
                pb.tag_scale_zp = kTagLayerWeights;
                pb.offset_weight = mi.w_offset;
                pb.offset_scale_zp = mi.q_offset;
                mm.projs.push_back(pb);
            }
            if (!ao.gdn_alpha_is_bf16) {
                resolve_weight_meta(l.gdn_walpha, tb, mi);
                Dq2MultiProjSpec pa;
                pa.N = l.gdn_num_v_heads;
                pa.group_size = mi.group_size;
                pa.weight_bits = mi.weight_bits;
                pa.sym_zp_bf16 = mi.sym_zp_bf16;
                pa.tag_output = kTagActNeuron;
                pa.offset_output = nlayout.gdn_alpha;
                pa.tag_weight = kTagLayerWeights;
                pa.tag_scale_zp = kTagLayerWeights;
                pa.offset_weight = mi.w_offset;
                pa.offset_scale_zp = mi.q_offset;
                mm.projs.push_back(pa);
            }
        }
        emit_dq2_multi_matmul_4core(cmd, mm);

        if (l.gdn_wbeta_alpha == nullptr) {
            if (ao.gdn_beta_is_bf16) {
                Bf16MatMulConfig mb;
                mb.M = M; mb.K = hidden_size; mb.N = l.gdn_num_v_heads;
                mb.tag_input = kTagActNeuron; mb.offset_input = nlayout.norm;
                mb.tag_output = kTagActNeuron; mb.offset_output = nlayout.gdn_beta;
                mb.tag_weight = 13u; mb.offset_weight = ao.gdn_beta_bf16_off;
                emit_bf16_matmul_4core(cmd, mb);
            }
            if (ao.gdn_alpha_is_bf16) {
                Bf16MatMulConfig ma;
                ma.M = M; ma.K = hidden_size; ma.N = l.gdn_num_v_heads;
                ma.tag_input = kTagActNeuron; ma.offset_input = nlayout.norm;
                ma.tag_output = kTagActNeuron; ma.offset_output = nlayout.gdn_alpha;
                ma.tag_weight = 13u; ma.offset_weight = ao.gdn_alpha_bf16_off;
                emit_bf16_matmul_4core(cmd, ma);
            }
        }
        cmd.emit_all_cores_barrier(next_m());
    }

    // 2. GDN Core (Conv1d + SiLU + Delta Rule + Gated RMSNorm with sigmoid(z) or silu(z))
    {
        GdnCoreConfig gc;
        gc.M = M;
        gc.num_k_heads = l.gdn_num_k_heads;
        gc.num_v_heads = l.gdn_num_v_heads;
        gc.head_dim = l.gdn_head_dim;
        gc.conv_kernel = l.gdn_conv_kernel;
        gc.rms_eps = l.gdn_norm_eps;
        gc.tag_act = kTagActNeuron;
        gc.offset_qkv = nlayout.gdn_qkv;
        gc.offset_z = nlayout.gdn_z;
        gc.offset_alpha = nlayout.gdn_alpha;
        gc.offset_beta = nlayout.gdn_beta;
        gc.offset_conv_buf = nlayout.gdn_conv_buf;
        gc.offset_qkv_act = nlayout.gdn_qkv_act;
        gc.offset_gb_buf = nlayout.gdn_gb_buf;
        gc.offset_o_buf = nlayout.gdn_o_buf;
        gc.offset_out = nlayout.attn_out;
        gc.tag_weights = kTagLayerWeights;
        gc.tag_conv_w = 13u;
        gc.offset_conv_w = ao.gdn_conv_w_off;
        gc.offset_neg_a = wbuf0->offset_of(l.gdn_ssm_a);
        gc.offset_dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
        gc.offset_ssm_norm = wbuf0->offset_of(l.gdn_ssm_norm);
        gc.slot_conv_w = kSlotGdnConvW;
        gc.tag_conv_state = kTagGdnConvState;
        gc.tag_rec_state = kTagGdnRecState;
        gc.offset_conv_state = gdn_conv4_layer_off;
        gc.offset_rec_state = rec_buf->offset_of(l.gdn_ssm_states_all);
        gc.offset_wy_const = nlayout.gdn_wy_const;
        gc.use_chunkwise_wy = true;
        gc.n_seqs = gdn_n_seqs;
        gc.conv_state_slot_stride = gdn_conv_slot_stride;
        gc.rec_state_slot_stride = gdn_rec_slot_stride;
        gc.rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
        gc.output_gate_sigmoid = l.gdn_output_gate_sigmoid;
        gc.emit_end_barrier = true;
        gc.barrier_msg_id = next_m();
        emit_gdn_core_4core(cmd, gc);
    }

    // 3. ssm_out projection -> nlayout.hidden
    {
        if (!resolve_weight_meta(l.gdn_wout, tb, mi)) {
            throw std::runtime_error("cv84x6-qwen4: missing gdn_wout meta");
        }
        Dq2MatMulConfig mo;
        mo.M = M;
        mo.K = val_dim;
        mo.N = hidden_size;
        mo.group_size = mi.group_size;
        mo.weight_bits = mi.weight_bits;
        mo.sym_zp_bf16 = mi.sym_zp_bf16;
        mo.tag_input = kTagActNeuron;
        mo.offset_input = nlayout.attn_out;
        mo.tag_output = kTagActNeuron;
        mo.offset_output = nlayout.hidden;
        mo.tag_weight = kTagLayerWeights;
        mo.tag_scale_zp = kTagLayerWeights;
        mo.offset_weight = mi.w_offset;
        mo.offset_scale_zp = mi.q_offset;
        mo.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mo);
        cmd.emit_all_cores_barrier(next_m());
    }
}

// Helper: emit Q/K/V projections for a Qwen4 Full/QSA Attention layer
void emit_qwen4_fa_qkv_proj_4core(MultiCoreCmdBuffer& cmd,
                                  const MatchedLlmLayer& l,
                                  uint32_t M,
                                  uint32_t hidden_size,
                                  const NeuronLayout& nlayout,
                                  uint16_t& msg) {
    Cv84x6BufferContext* tb = nullptr;
    RepackedTensorInfo mq, mk, mv;
    if (!resolve_weight_meta(l.wq, tb, mq) ||
        !resolve_weight_meta(l.wk, tb, mk) ||
        !resolve_weight_meta(l.wv, tb, mv)) {
        throw std::runtime_error("cv84x6-qwen4: missing FA Q/K/V meta");
    }
    Dq2MultiMatMulConfig mm;
    mm.M = M;
    mm.K = hidden_size;
    mm.tag_input = kTagActNeuron;
    mm.offset_input = nlayout.norm;
    mm.emit_barriers = false;

    auto add_p = [&](const RepackedTensorInfo& m, uint64_t out_off) {
        Dq2MultiProjSpec p;
        p.N = m.N;
        p.group_size = m.group_size;
        p.weight_bits = m.weight_bits;
        p.sym_zp_bf16 = m.sym_zp_bf16;
        p.tag_output = kTagActNeuron;
        p.offset_output = out_off;
        p.tag_weight = kTagLayerWeights;
        p.tag_scale_zp = kTagLayerWeights;
        p.offset_weight = m.w_offset;
        p.offset_scale_zp = m.q_offset;
        mm.projs.push_back(p);
    };
    add_p(mq, nlayout.q);
    add_p(mk, nlayout.k);
    add_p(mv, nlayout.v);
    emit_dq2_multi_matmul_4core(cmd, mm);
    cmd.emit_all_cores_barrier(msg);
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
}

// Helper: emit O-proj + HcCombine_attn (fused with next ffn_mix RMSNorm!) + HcMix_ffn + Router
void emit_qwen4_post_attn_to_router_4core(MultiCoreCmdBuffer& cmd,
                                          const MatchedLlmGraph& g,
                                          size_t i,
                                          uint32_t M,
                                          const NeuronLayout& nlayout,
                                          const Qwen4ScratchLayout& q4,
                                          uint64_t q4_base,
                                          Cv84x6BufferContext* wbuf0,
                                          const MoeAuxPack& aux,
                                          bool emit_wo,
                                          uint16_t& msg,
                                          const MoeRouterTopKConfig* route = nullptr) {
    const auto& l = g.layers[i];
    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };

    if (emit_wo) {
        Cv84x6BufferContext* tb = nullptr;
        RepackedTensorInfo mo;
        if (!resolve_weight_meta(l.wo, tb, mo)) {
            throw std::runtime_error("cv84x6-qwen4: missing FA wo meta");
        }
        Dq2MatMulConfig oc;
        oc.M = M;
        oc.K = l.n_heads * l.head_dim;
        oc.N = g.hidden_size;
        oc.group_size = mo.group_size;
        oc.weight_bits = mo.weight_bits;
        oc.sym_zp_bf16 = mo.sym_zp_bf16;
        oc.tag_input = kTagActNeuron;
        oc.offset_input = nlayout.attn_out;
        oc.tag_output = kTagActNeuron;
        oc.offset_output = nlayout.hidden;
        oc.tag_weight = kTagLayerWeights;
        oc.tag_scale_zp = kTagLayerWeights;
        oc.offset_weight = mo.w_offset;
        oc.offset_scale_zp = mo.q_offset;
        oc.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, oc);
        cmd.emit_all_cores_barrier(next_m());
    }

    // HcCombine_attn (res_hc += block_out * 2*sigmoid(inj/hc)) fused with next HcMix_ffn Grouped RMSNorm!
    {
        HcCombineConfig cc;
        cc.M = M;
        cc.hidden_size = g.hidden_size;
        cc.hc_mult = g.hc_mult;
        cc.tag_act = kTagActNeuron;
        cc.offset_res_hc = q4_base + q4.hc_res;
        cc.offset_block_out = nlayout.hidden;
        cc.offset_inject = q4_base + q4.hc_inj;
        cc.offset_res_out = q4_base + q4.hc_res;
        cc.fuse_next_rmsnorm = true;
        cc.next_rms_eps = l.hc_ffn.rms_eps;
        cc.tag_next_norm_w = kTagLayerWeights;
        cc.offset_next_norm_w = wbuf0->offset_of(l.hc_ffn.w_norm);
        cc.offset_next_xn = q4_base + q4.hc_xn;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = next_m();
        emit_hc_combine_4core(cmd, cc);
    }

    // HcMix_ffn (skip_grouped_rmsnorm = true!) -> mixed at nlayout.norm, ffn_inj at q4.hc_inj
    {
        HcMixConfig mc;
        mc.M = M;
        mc.has_inject = true;
        mc.skip_grouped_rmsnorm = true;
        mc.tag_act = kTagActNeuron;
        mc.offset_res_hc = q4_base + q4.hc_res;
        mc.offset_xn = q4_base + q4.hc_xn;
        mc.offset_lo = q4_base + q4.hc_lo;
        mc.offset_gate = q4_base + q4.hc_gate;
        mc.offset_mixed = nlayout.norm;
        mc.offset_inject = q4_base + q4.hc_inj;
        mc.emit_end_barrier = true;
        mc.base_msg_id = next_m();
        bind_hc_mix_weights(l.hc_ffn, wbuf0, mc);
        emit_hc_mix_4core(cmd, mc);
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
    }

    if (route) {
        emit_moe_router_topk_4core(cmd, *route, msg);
    } else {
        emit_moe_layer_router_step(cmd, g, i, M, nlayout, aux, msg);
    }
}

// Helper: update host QSA idx_cache mirror for a QSA layer from k_raw [M, idx_dim] BF16
void update_qsa_idx_cache_layer(Cv84x6BackendContext& ctx,
                                const MatchedLlmLayer& l,
                                uint32_t M,
                                uint32_t max_seq,
                                uint32_t n_kv_streams,
                                const uint16_t* k_raw_bf16,
                                const int64_t* idx_k_idxs,
                                const int32_t* new_pool_idxs,
                                const int64_t* new_pool_rep,
                                const int32_t* new_pool_pos,
                                uint32_t n_new,
                                const RopeFreqTable& rope_table) {
    const uint32_t D = l.qsa.idx_head_dim;
    const uint32_t kpool = l.qsa.kpool;
    const size_t total_cells = static_cast<size_t>(max_seq) * n_kv_streams;
    auto& st = ctx.qsa_idx_mirrors[l.qsa.idx_cache];
    if (st.raw_k_bf16.size() != total_cells * D) {
        st.raw_k_bf16.assign(total_cells * D, 0);
        st.pooled_k_bf16.assign(total_cells * D, 0);
        st.last_pool_cells.clear();
        st.k_norm_f32 = fetch_tensor_as_f32_flat(l.qsa.index_k_norm);
    }

    // 1. Write new raw keys
    for (uint32_t m = 0; m < M; ++m) {
        int64_t cell = idx_k_idxs[m];
        if (cell >= 0 && static_cast<size_t>(cell) < total_cells) {
            std::memcpy(st.raw_k_bf16.data() + static_cast<size_t>(cell) * D,
                        k_raw_bf16 + static_cast<size_t>(m) * D,
                        static_cast<size_t>(D) * sizeof(uint16_t));
        }
    }

    // 2. Pool newly completed/regrouped blocks: mean -> RMSNorm -> IMRoPE -> store in pooled_k_bf16[rep]
    if (n_new > 0 && new_pool_idxs && new_pool_rep && new_pool_pos) {
        const uint32_t half_R = rope_table.out_pairs;
        const uint32_t R = half_R * 2u;
        const bool interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
        std::vector<float> pcos(static_cast<size_t>(n_new) * half_R);
        std::vector<float> psin(static_cast<size_t>(n_new) * half_R);
        compute_ggml_rope_cos_sin_fast(rope_table, new_pool_pos, n_new, pcos.data(), psin.data());

        const float inv_kp = 1.0f / static_cast<float>(kpool);
        auto pool_range = [&](size_t pb, size_t pe) {
            std::vector<float> buf(D, 0.0f);
            std::vector<float> rot(D, 0.0f);
            for (size_t p = pb; p < pe; ++p) {
                int64_t rep = new_pool_rep[p];
                if (rep < 0 || static_cast<size_t>(rep) >= total_cells) continue;
                std::fill(buf.begin(), buf.end(), 0.0f);
                for (uint32_t k = 0; k < kpool; ++k) {
                    int32_t c = new_pool_idxs[p * kpool + k];
                    if (c < 0 || static_cast<size_t>(c) >= total_cells) continue;
                    const uint16_t* row = st.raw_k_bf16.data() + static_cast<size_t>(c) * D;
                    for (uint32_t d = 0; d < D; ++d) buf[d] += bf16_to_f32(row[d]);
                }
                double ss = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    buf[d] *= inv_kp;
                    ss += static_cast<double>(buf[d]) * buf[d];
                }
                float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / D) + l.qsa.qk_norm_eps);
                for (uint32_t d = 0; d < D; ++d) {
                    buf[d] = buf[d] * inv_rms * st.k_norm_f32[d];
                }
                rot = buf;
                const float* cs = pcos.data() + p * half_R;
                const float* sn = psin.data() + p * half_R;
                if (interleaved) {
                    for (uint32_t j = 0; j < half_R; ++j) {
                        float x0 = buf[2 * j], x1 = buf[2 * j + 1];
                        rot[2 * j]     = x0 * cs[j] - x1 * sn[j];
                        rot[2 * j + 1] = x0 * sn[j] + x1 * cs[j];
                    }
                } else {
                    for (uint32_t j = 0; j < half_R; ++j) {
                        float x0 = buf[j], x1 = buf[j + half_R];
                        rot[j]          = x0 * cs[j] - x1 * sn[j];
                        rot[j + half_R] = x1 * cs[j] + x0 * sn[j];
                    }
                }
                (void)R;
                uint16_t* dst = st.pooled_k_bf16.data() + static_cast<size_t>(rep) * D;
                for (uint32_t d = 0; d < D; ++d) dst[d] = f32_to_bf16(rot[d]);
            }
        };
        if (n_new < 16u) {
            pool_range(0u, n_new);
        } else {
            g_thread_pool().parallel_for(n_new, 16u, pool_range, detail::WorkerPool::host_workers());
        }
    }
}

enum ggml_status execute_matched_qwen4_llm_graph(Cv84x6BackendContext& ctx,
                                                 const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    if (!g.has_hc || !g.has_moe || g.layers.empty()) return GGML_STATUS_FAILED;
    Cv84x6BufferContext* wbuf0 = g_buf_reg().find(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    Cv84x6BufferContext* kv_buf = nullptr;
    Cv84x6BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    const MatchedLlmLayer* first_ple = nullptr;
    size_t n_gdn_layers = 0;
    size_t n_qsa_layers = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t max_ffn_exp = 0, max_ffn_shexp = 0, max_top_k = 0, max_experts = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    uint32_t idx_n_heads = 0, idx_head_dim = 0, qsa_kpool = 0, qsa_top_k = 0;
    uint32_t ple_hist = 0;
    bool any_attn_gate = false;
    bool all_fast_tag_shift = true;

    std::vector<ResolvedMoeWeights> moe_w(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (!l.is_hc || !l.is_moe) return GGML_STATUS_FAILED;
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (!resolve_moe_layer_weights(l, wbuf0, moe_w[i])) return GGML_STATUS_FAILED;
        max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
        max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
        max_top_k = std::max(max_top_k, l.moe.top_k);
        max_experts = std::max(max_experts, l.moe.n_experts);
        if (l.moe.top_k > 8u || moe_w[i].stride_gate != moe_w[i].stride_up) {
            all_fast_tag_shift = false;
        }
        if (l.ple.active) {
            if (!first_ple) first_ple = &l;
            ple_hist = (l.ple.conv_kernel - 1u) * l.ple.conv_dilation;
        }
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = g_buf_reg().find(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = g_buf_reg().find(l.k_cache->buffer);
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            if (rotary_dim == 0) {
                rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            }
            if (l.qsa.active) {
                ++n_qsa_layers;
                idx_n_heads = l.qsa.idx_n_heads;
                idx_head_dim = l.qsa.idx_head_dim;
                qsa_kpool = l.qsa.kpool;
                qsa_top_k = l.qsa.top_k_tokens;
            }
        }
    }
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return GGML_STATUS_FAILED;

    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once for --cache-ram save/restore
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_tensor_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const auto& l : g.layers) {
                if (l.is_gdn) continue;
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_tensor_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = max_seq;
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = n_kv_streams;
                    kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read k_idxs [M] I64 & positions
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
        build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
    }
    if (n_qsa_layers > 0 && !ctx.qsa_rope_table.matches(first_fa->qsa.rope, idx_head_dim, freq_factors_ptr)) {
        build_rope_freq_table(first_fa->qsa.rope, freq_factors_ptr, idx_head_dim, ctx.qsa_rope_table);
    }

    // Read shared QSA kpool inputs once for this ubatch!
    uint32_t n_pool = 0;
    uint32_t n_new_pools = 0;
    std::vector<int64_t> host_idx_k_idxs;
    std::vector<int32_t> host_pool_cells;
    std::vector<int32_t> host_pool_idxs;
    std::vector<uint16_t> host_pool_mask_f16;
    std::vector<int32_t> host_tail_idxs;
    std::vector<int32_t> host_new_pool_idxs;
    std::vector<int64_t> host_new_pool_rep;
    std::vector<int32_t> host_new_pool_pos;
    if (n_qsa_layers > 0) {
        const auto& qs = first_fa->qsa;
        n_pool = static_cast<uint32_t>(qs.pool_cells->ne[0]);
        n_new_pools = static_cast<uint32_t>(qs.new_pool_rep->ne[0]);
        host_idx_k_idxs.resize(g.M);
        host_pool_cells.resize(n_pool);
        host_pool_idxs.resize(static_cast<size_t>(qsa_kpool) * n_pool);
        host_pool_mask_f16.resize(static_cast<size_t>(n_pool) * g.M);
        host_tail_idxs.resize(static_cast<size_t>(qsa_kpool - 1u) * g.M);
        host_new_pool_idxs.resize(static_cast<size_t>(qsa_kpool) * n_new_pools);
        host_new_pool_rep.resize(n_new_pools);
        host_new_pool_pos.resize(static_cast<size_t>(4u) * n_new_pools);
        if (!read_tensor_to_host(qs.idx_k_idxs, host_idx_k_idxs.data(), host_idx_k_idxs.size() * sizeof(int64_t)) ||
            !read_tensor_to_host(qs.pool_cells, host_pool_cells.data(), host_pool_cells.size() * sizeof(int32_t)) ||
            !read_tensor_to_host(qs.pool_idxs, host_pool_idxs.data(), host_pool_idxs.size() * sizeof(int32_t)) ||
            !read_tensor_to_host(qs.pool_mask, host_pool_mask_f16.data(), host_pool_mask_f16.size() * sizeof(uint16_t)) ||
            !read_tensor_to_host(qs.tail_idxs, host_tail_idxs.data(), host_tail_idxs.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (n_new_pools > 0u) {
            if (!read_tensor_to_host(qs.new_pool_idxs, host_new_pool_idxs.data(), host_new_pool_idxs.size() * sizeof(int32_t)) ||
                !read_tensor_to_host(qs.new_pool_rep, host_new_pool_rep.data(), host_new_pool_rep.size() * sizeof(int64_t)) ||
                (qs.new_pool_pos != nullptr &&
                 !read_tensor_to_host(qs.new_pool_pos, host_new_pool_pos.data(), host_new_pool_pos.size() * sizeof(int32_t)))) {
                return GGML_STATUS_FAILED;
            }
        }
    }

    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) ctx.gdn_wy_ion_addr = 0;
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    const MoeAuxPack& aux = ensure_moe_aux_pack(wbuf0, *rt, g);
    const uint64_t aux_base = aux.aux_ion.device_addr();

    // Prepare GDN conv4 shadow + PLE conv shadow + atomic multi-slot state sync
    std::vector<uint64_t> gdn_conv4_layer_offs(g.layers.size(), 0);
    uint64_t gdn_conv4_base = 0;
    uint64_t ple_conv_base = 0;
    uint32_t gdn_n_seqs = 1;
    uint32_t gdn_rs_head = 0;
    uint64_t gdn_conv4_slot_bytes = 0;
    uint64_t gdn_rec_slot_bytes = 0;
    uint64_t ple_conv_slot_bytes = 0;
    if (n_gdn_layers > 0) {
        gdn_n_seqs = first_gdn->gdn_n_seqs;
        gdn_rs_head = first_gdn->gdn_rs_head;
        const uint32_t gdn_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_gdn->gdn_ssm_states_all->ne[1]));
        gdn_rec_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_ssm_states_all->nb[1]);
        gdn_conv4_slot_bytes = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
        const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * gdn_conv4_slot_bytes;
        const size_t total_conv4 = n_gdn_layers * per_layer_conv4;
        if (gdn_rs_head + gdn_n_seqs > gdn_n_rows) return GGML_STATUS_FAILED;

        {
            std::lock_guard<std::mutex> lk(rec_buf->mu);
            if (!rec_buf->gdn_conv4_shadow.valid() || rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
                if (ctx.opt_mmap_ion) rec_buf->gdn_conv4_shadow.map();
                rec_buf->gdn_conv4_shadow.zero();
            }
            gdn_conv4_base = rec_buf->gdn_conv4_shadow.device_addr();
            size_t gi = 0;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                if (!g.layers[i].is_gdn) continue;
                const auto& l = g.layers[i];
                uint64_t off = gi * per_layer_conv4;
                gdn_conv4_layer_offs[i] = off;
                const uint64_t r_boff = rec_buf->offset_of(l.gdn_conv_states_all);
                rec_buf->gdn_conv4_offsets[r_boff] = off;
                if (rec_buf->gdn_conv_layouts.find(r_boff) == rec_buf->gdn_conv_layouts.end()) {
                    GdnConvTensorLayout gcl;
                    gcl.base_off = r_boff;
                    gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                    gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                    gcl.shadow_base_off = off;
                    gcl.shadow_slot_bytes = gdn_conv4_slot_bytes;
                    gcl.conv_dim = gdn_conv_dim;
                    gcl.n_rows = gdn_n_rows;
                    rec_buf->gdn_conv_layouts[r_boff] = gcl;
                }
                if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                    const uint64_t s_boff = rec_buf->offset_of(l.gdn_ssm_states_all);
                    if (rec_buf->gdn_rec_layouts.find(s_boff) == rec_buf->gdn_rec_layouts.end()) {
                        GdnRecTensorLayout grl;
                        grl.base_off = s_boff;
                        grl.r_row_bytes = gdn_rec_slot_bytes;
                        grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * gdn_rec_slot_bytes;
                        grl.n_rows = gdn_n_rows;
                        rec_buf->gdn_rec_layouts[s_boff] = grl;
                    }
                }
                ++gi;
            }
            if (first_ple != nullptr) {
                ple_conv_slot_bytes = align_up_sz(
                    static_cast<size_t>(ple_hist) * g.hc_mult * g.hidden_size * sizeof(float), 4096u);
                const size_t total_ple = static_cast<size_t>(gdn_n_rows) * ple_conv_slot_bytes;
                if (!rec_buf->ple_conv_shadow.valid() || rec_buf->ple_conv_shadow.size() < total_ple) {
                    rec_buf->ple_conv_shadow = rt->alloc_ion(total_ple);
                    if (ctx.opt_mmap_ion) rec_buf->ple_conv_shadow.map();
                    rec_buf->ple_conv_shadow.zero();
                }
                ple_conv_base = rec_buf->ple_conv_shadow.device_addr();
                const uint64_t p_boff = rec_buf->offset_of(first_ple->ple.ple_conv_states_all);
                if (rec_buf->ple_conv_layouts.find(p_boff) == rec_buf->ple_conv_layouts.end()) {
                    GdnConvTensorLayout pcl;
                    pcl.base_off = p_boff;
                    pcl.r_row_bytes = static_cast<uint64_t>(first_ple->ple.ple_conv_states_all->nb[1]);
                    pcl.end_off = p_boff + static_cast<uint64_t>(gdn_n_rows) * pcl.r_row_bytes;
                    pcl.shadow_base_off = 0;
                    pcl.shadow_slot_bytes = ple_conv_slot_bytes;
                    pcl.conv_dim = g.hc_mult * g.hidden_size;
                    pcl.n_rows = gdn_n_rows;
                    rec_buf->ple_conv_layouts[p_boff] = pcl;
                }
            }
        }

        if (!sync_recurrent_states(ctx, *rt, *rec_buf, g, *first_gdn, gdn_n_rows,
                                   gdn_conv4_slot_bytes, false, ple_conv_slot_bytes)) return GGML_STATUS_FAILED;
    }

    const uint64_t gdn_conv4_run_base = gdn_conv4_base + static_cast<uint64_t>(gdn_rs_head) * gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (rec_buf ? rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(gdn_rs_head) * gdn_rec_slot_bytes;
    const uint64_t ple_conv_run_base = ple_conv_base + static_cast<uint64_t>(gdn_rs_head) * ple_conv_slot_bytes;

    // 1. Input token embedding lookup (direct-to-BF16 on host tok_embd)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
    if (use_fused_get_rows) {
        const int32_t* tok_ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                  g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    // 2. Host-side TENSOR_READ_LAZY PLE sparse lookup (0 B NPU ION!)
    const uint32_t ple_emb_dim = g.has_ple ? (g.ple_n_heads * g.ple_head_dim) : 0u;
    std::vector<uint16_t> host_ple_bf16;
    if (g.has_ple && g.ple_table_w != nullptr && g.ple_rows_ids != nullptr) {
        GgmlType ple_gt{};
        if (!map_ggml_embd_type(g.ple_table_w->type, ple_gt) || g.ple_table_w->data == nullptr) {
            return GGML_STATUS_FAILED;
        }
        std::vector<int32_t> ple_rows(static_cast<size_t>(g.M) * g.ple_n_heads);
        if (!read_tensor_to_host(g.ple_rows_ids, ple_rows.data(), ple_rows.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        host_ple_bf16.resize(static_cast<size_t>(g.M) * ple_emb_dim);
        const auto* table = g.ple_table_w;
        if (ple_rows.size() > UINT32_MAX || table->ne[0] != g.ple_head_dim) return GGML_STATUS_FAILED;
        if (ctx.lookup_warmup_bytes && ggml_is_contiguous(table)) {
            const auto start = std::chrono::steady_clock::now();
            const auto issued = ctx.lookup_warmup.prefetch(table->data, ggml_nbytes(table), ctx.lookup_warmup_bytes);
            if (issued && ctx.profile) {
                const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                std::fprintf(stderr, "[cv84x6-lookup] advised=%zu time_s=%.4f\n", issued, elapsed.count());
            }
        }
        detail::gather_embedding_rows(g_thread_pool(), static_cast<const uint8_t*>(table->data),
                                      table->ne[1], table->nb[1], ple_gt, ple_rows.data(),
                                      uint32_t(ple_rows.size()), g.ple_head_dim, g.ple_table_scale,
                                      host_ple_bf16.data(), !env_flag("CV84X6_NO_ROW_REUSE"));
    }

    // Read inp_out_ids if present
    ctx.host_outids_buf.clear();
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    // Determine active KV span, stream topology, & whether QSA sparse selection is triggered (context > top_k)
    // llama_memory_hybrid_idx writes stream-local cells in [0, n_kv) into pool_idxs/tail_idxs
    // and marks padded/absent slots with sentinel == n_kv (k_cache_view->ne[1]).
    const uint32_t qsa_n_kv =
        (first_fa->k_cache_view != nullptr && first_fa->k_cache_view->ne[1] > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(first_fa->k_cache_view->ne[1]), max_seq)
            : max_seq;
    const uint32_t strm0 = static_cast<uint32_t>(static_cast<uint64_t>(ctx.host_kidxs_buf[0]) / max_seq);
    const uint64_t kv_stream_off0 = static_cast<uint64_t>(strm0) * kv_stream_bytes;
    bool all_same_stream = true;
    uint32_t max_active_col = 0;
    for (uint32_t m = 0; m < g.M; ++m) {
        const uint64_t cell = static_cast<uint64_t>(ctx.host_kidxs_buf[m]);
        if (static_cast<uint32_t>(cell / max_seq) != strm0) {
            all_same_stream = false;
        }
        max_active_col = std::max(max_active_col, static_cast<uint32_t>(cell % max_seq));
    }
    uint32_t max_visible_pools = 0;
    if (n_qsa_layers > 0) {
        // Every query sees the same physical rows for a given pool. Count
        // visibility per query but visit each pool's members only once.
        std::vector<uint8_t> visited(g.M > 1u ? n_pool : 0u, 0u);
        for (uint32_t m = 0; m < g.M; ++m) {
            uint32_t vis = 0;
            const uint16_t* pmrow = host_pool_mask_f16.data() + static_cast<size_t>(m) * n_pool;
            for (uint32_t p = 0; p < n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    ++vis;
                    if (!visited.empty()) {
                        if (visited[p]) continue;
                        visited[p] = 1;
                    }
                    for (uint32_t j = 0; j < qsa_kpool; ++j) {
                        int32_t c = host_pool_idxs[static_cast<size_t>(p) * qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                            max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                        }
                    }
                }
            }
            max_visible_pools = std::max(max_visible_pools, vis);
            const int32_t* trow = host_tail_idxs.data() + static_cast<size_t>(m) * (qsa_kpool - 1u);
            for (uint32_t j = 0; j < qsa_kpool - 1u; ++j) {
                int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                    max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                }
            }
        }
    }
    const uint32_t top_k_pools = (qsa_kpool > 0) ? (qsa_top_k / qsa_kpool) : 0u;
    const bool use_qsa_sparse = (n_qsa_layers > 0) && (max_visible_pools > top_k_pools);
    if (!all_same_stream && use_qsa_sparse) {
        return GGML_STATUS_FAILED;
    }
    uint32_t kv_bucket_full = choose_kv_bucket(max_active_col + 1u, max_seq);
    if (g.M >= 64u && use_qsa_sparse && kv_bucket_full > 4096u) {
        kv_bucket_full = std::min(align_up(kv_bucket_full, 2048u), align_up(max_seq, 64u));
    }

    // Build exact dense mask [M, kv_bucket_full] F32 from QSA pool_mask + pool_idxs + tail_idxs
    // (100% exact for both single-seq and multi-seq CB when !use_qsa_sparse!)
    auto build_exact_qsa_dense_mask = [&](uint32_t m_start, uint32_t cur_m, uint32_t kv_b, float* dst) {
        std::fill(dst, dst + static_cast<size_t>(cur_m) * kv_b, -1e9f);
        if (n_qsa_layers > 0) {
            const uint32_t col_limit = std::min(qsa_n_kv, kv_b);
            for (uint32_t i = 0; i < cur_m; ++i) {
                const uint32_t m = m_start + i;
                float* row = dst + static_cast<size_t>(i) * kv_b;
                const uint16_t* pmrow = host_pool_mask_f16.data() + static_cast<size_t>(m) * n_pool;
                for (uint32_t p = 0; p < n_pool; ++p) {
                    if (f16_to_f32(pmrow[p]) > -1e4f) {
                        for (uint32_t j = 0; j < qsa_kpool; ++j) {
                            int32_t c = host_pool_idxs[static_cast<size_t>(p) * qsa_kpool + j];
                            if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                                row[static_cast<uint32_t>(c)] = 0.0f;
                            }
                        }
                    }
                }
                const int32_t* trow = host_tail_idxs.data() + static_cast<size_t>(m) * (qsa_kpool - 1u);
                for (uint32_t j = 0; j < qsa_kpool - 1u; ++j) {
                    int32_t c = trow[j];
                    if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                        row[static_cast<uint32_t>(c)] = 0.0f;
                    }
                }
            }
        } else {
            for (uint32_t i = 0; i < cur_m; ++i) {
                uint32_t pos = static_cast<uint32_t>(ctx.host_kidxs_buf[m_start + i] % max_seq);
                float* row = dst + static_cast<size_t>(i) * kv_b;
                for (uint32_t c = 0; c <= pos && c < kv_b; ++c) row[c] = 0.0f;
            }
        }
    };

    // Allocate unified neuron + MoE + HC/PLE/QSA scratch ION buffers
    const uint32_t M = g.M;
    NeuronLayout nlayout = plan_neuron_layout(
        M, g.hidden_size, max_ffn_exp,
        n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 2u, head_dim ? head_dim : 256u,
        any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/false);
    MoeScratchLayout mscratch = plan_moe_scratch_layout(
        M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp, /*reuse_input_rows=*/M >= 8u);
    Qwen4ScratchLayout q4 = plan_qwen4_scratch_layout(
        M, g.hidden_size, g.hc_mult, g.hc_low_rank,
        ple_emb_dim, ple_hist, gdn_n_seqs, idx_n_heads, idx_head_dim);
    const uint64_t moe_base = nlayout.total_bytes;
    const uint64_t q4_base = moe_base + mscratch.total_bytes;

    bool identity_out_ids = (g.n_outputs == M);
    if (identity_out_ids && !ctx.host_outids_buf.empty()) {
        if (ctx.host_outids_buf.size() != M) {
            identity_out_ids = false;
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                if (ctx.host_outids_buf[m] != static_cast<int32_t>(m)) {
                    identity_out_ids = false;
                    break;
                }
            }
        }
    }
    const bool fast_decode_m1 = M == 1u && g.hc_head.active && g.has_lm_head && g.n_outputs == 1u && all_fast_tag_shift;
    const bool batched_cb_decode =
        M >= 2u && M <= GqaAttentionConfig::kMaxTagStreams &&
        !use_qsa_sparse && gdn_n_seqs == M &&
        g.hc_head.active && g.has_lm_head && identity_out_ids &&
        all_fast_tag_shift && !env_flag("CV84X6_NO_BATCHED_1LAUNCH");

    // Retain the input layout for fallback and prefill. The scaled gather
    // view changes only address generation in the 1-launch decode program.
    bool gather = (fast_decode_m1 || batched_cb_decode) && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                  !env_flag("CV84X6_NO_HC_GATHER") && g.layers.front().is_gdn &&
                  g.layers.size() <= 64 && parse_moe_decode_mode() == MoeDecodeMode::ZeroBubble;
    std::vector<detail::ExpertGatherView> views;
    if (gather) {
        views.resize(g.layers.size());
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& w = moe_w[i];
            const auto& m = g.layers[i].moe;
            const uint32_t h = g.hidden_size, n = m.ffn_exp_size;
            if (w.gate_sliced.enabled() || w.up_sliced.enabled() || w.down_sliced.enabled() ||
                aux.layers[i].has_exp_probs_b || m.gating_func != MoeGatingFunc::Softmax ||
                m.norm_eps != 0 || m.clamp_min * m.n_experts > 0.5f ||
                !detail::ExpertGatherView::plan({{
                    {n, h, w.gate_bits, w.gate_sym_zp, w.gate_w, w.gate_q, w.stride_gate},
                    {n, h, w.up_bits, w.up_sym_zp, w.up_w, w.up_q, w.stride_up},
                    {h, n, w.down_bits, w.down_sym_zp, w.down_w, w.down_q, w.stride_down}}},
                    m.n_experts, w.group_size, views[i])) {
                gather = false;
                break;
            }
        }
    }
    const bool fast_decode = fast_decode_m1 || (batched_cb_decode && gather);
    // Before sparse selection begins, all layers can run at once. Keep
    // each index key alive until the final fence. Sparse steps must wait
    // for the selected IDs after each index projection.
    const bool one_launch = gather && !use_qsa_sparse;
    const size_t raw_base = align_up_sz(q4_base + q4.total_bytes, 64u);
    const size_t raw_stride = one_launch ? align_up_sz(static_cast<size_t>(M) * idx_head_dim * 2u, 64u) : 0;
    auto raw_offset = [&](size_t i) {
        return one_launch ? raw_base + i * raw_stride : q4_base + q4.qsa_kraw;
    };
    const size_t guard_base = raw_base + g.layers.size() * raw_stride;
    const size_t route_score_bytes = align_up_sz(static_cast<size_t>(M) * max_experts * sizeof(float), 64u);
    const size_t route_w_bytes = align_up_sz(static_cast<size_t>(M) * max_top_k * kEuBytes, 64u);
    const size_t guard_stride = route_score_bytes + route_w_bytes;
    const size_t guard_bytes = gather ? guard_stride * g.layers.size() : 0;
    const uint32_t half_R = rotary_dim / 2u;
    const uint32_t qsa_sparse_kv_b = (n_qsa_layers > 0)
                                         ? align_up(qsa_top_k + qsa_kpool - 1u, 64u)
                                         : 0u;
    const uint32_t n_pool_aligned = (n_qsa_layers > 0)
                                        ? align_up(std::max<uint32_t>(n_pool, 64u), 64u)
                                        : 0u;
    // The pool mask has its own binding. Sparse decode only needs the
    // gathered window; a growing archive must not move the route weights
    // and force the entire decode plan to be rebuilt.
    const uint32_t mask_span = fast_decode && use_qsa_sparse ? qsa_sparse_kv_b : kv_bucket_full;
    const uint32_t max_mask_cols = std::max({64u, half_R, mask_span, qsa_sparse_kv_b});
    RopeMaskLayout rlayout = plan_rope_mask_layout(M, rotary_dim, max_mask_cols);
    const uint64_t routing_w_off = rlayout.total_bytes;
    const size_t rw_bytes = align_up_sz(static_cast<size_t>(max_top_k) * kEuBytes, 256u);

    ensure_ion(ctx.neuron_ion, guard_base + guard_bytes);
    ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(routing_w_off + rw_bytes));
    ensure_ion(ctx.router_ion, static_cast<size_t>(M) * max_experts * sizeof(float));
    if (g.has_lm_head) {
        ensure_ion(ctx.logits_ion, static_cast<size_t>(std::max<uint32_t>(1u, g.n_outputs)) * g.vocab_size * sizeof(uint16_t));
    }

    // Upload GDN WY constants once for prefill (n_seq_tokens > 8)
    if (n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, gdn_n_seqs)) > 8u) {
        if (ctx.cached_gdn_wy_bytes.empty()) {
            fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
        }
        if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() || ctx.gdn_wy_offset != nlayout.gdn_wy_const) {
            ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                  static_cast<size_t>(nlayout.gdn_wy_const));
            ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
            ctx.gdn_wy_offset = nlayout.gdn_wy_const;
        }
    }

    // Upload input embeddings [M, hidden] BF16 -> nlayout.hidden, and PLE emb [M, ple_emb_dim] BF16 -> q4.ple_emb
    {
        const size_t in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
        if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
            uint8_t* np = static_cast<uint8_t*>(ctx.neuron_ion.map());
            std::memcpy(np + nlayout.hidden, ctx.host_bf16_in.data(), in_bytes);
            ctx.neuron_ion.flush(static_cast<size_t>(nlayout.hidden), in_bytes);
            if (!host_ple_bf16.empty()) {
                const size_t pb = host_ple_bf16.size() * sizeof(uint16_t);
                std::memcpy(np + q4_base + q4.ple_emb, host_ple_bf16.data(), pb);
                ctx.neuron_ion.flush(static_cast<size_t>(q4_base + q4.ple_emb), pb);
            }
        } else {
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(nlayout.hidden));
            if (!host_ple_bf16.empty()) {
                ctx.neuron_ion.upload(host_ple_bf16.data(), host_ple_bf16.size() * sizeof(uint16_t),
                                      static_cast<size_t>(q4_base + q4.ple_emb));
            }
        }
    }

    // Upload RoPE cos/sin [M, half_R] F32 (and dense mask when !use_qsa_sparse)
    {
        std::vector<float> hcos(static_cast<size_t>(M) * half_R);
        std::vector<float> hsin(static_cast<size_t>(M) * half_R);
        compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), M, hcos.data(), hsin.data());
        const size_t cs_bytes = static_cast<size_t>(M) * half_R * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
            uint8_t* rp = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
            std::memcpy(rp + rlayout.cos_off, hcos.data(), cs_bytes);
            std::memcpy(rp + rlayout.sin_off, hsin.data(), cs_bytes);
            ctx.rope_mask_ion.flush(static_cast<size_t>(rlayout.cos_off), cs_bytes);
            ctx.rope_mask_ion.flush(static_cast<size_t>(rlayout.sin_off), cs_bytes);
        } else {
            ctx.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(rlayout.cos_off));
            ctx.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(rlayout.sin_off));
        }
    }

    // Build KV write runs for FA layers (works for M=1 decode, M>1 prefill, and multi-seq CB!)
    std::vector<KvWriteRun> fa_kv_write_runs;
    for (uint32_t m = 0; m < M;) {
        uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[m]);
        uint32_t len = 1u;
        while (m + len < M &&
               static_cast<uint64_t>(ctx.host_kidxs_buf[m + len]) == cell0 + len &&
               ((cell0 % max_seq) + len) < max_seq) {
            ++len;
        }
        fa_kv_write_runs.push_back(KvWriteRun{m, len, cell0 % max_seq});
        m += len;
    }

    // Helper: zero-copy assemble & launch a MultiCoreCmdBuffer using mapped ION cmd pool slot
    auto launch_ephemeral_cmd = [&](MultiCoreCmdBuffer& cmd,
                                    const std::vector<TensorBinding>& inputs,
                                    int pool_slot = 0) {
        cmd.finalize();
        const uint32_t nc = rt->num_cores();
        MultiFullnetRequest req;
        req.num_cores = nc;
        req.inputs = inputs;
        auto& bdc_pool = ctx.moe_prefill_bdc[pool_slot];
        auto& gdma_pool = ctx.moe_prefill_gdma[pool_slot];
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd.core(c).bdc_size();
            const size_t g_sz = cmd.core(c).gdma_size();
            ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
            ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
            if (ctx.opt_mmap_ion && bdc_pool[c].is_mapped() && gdma_pool[c].is_mapped()) {
                std::memcpy(bdc_pool[c].map(), cmd.core(c).bdc_data(), b_sz);
                std::memcpy(gdma_pool[c].map(), cmd.core(c).gdma_data(), g_sz);
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            } else {
                bdc_pool[c].upload(cmd.core(c).bdc_data(), b_sz, 0);
                gdma_pool[c].upload(cmd.core(c).gdma_data(), g_sz, 0);
            }
            req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
        }
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    };

    auto make_base_inputs = [&](bool with_kv, bool with_gdn, bool with_ple,
                                bool with_router, bool with_logits,
                                uint64_t kv_w_shift_bytes = 0ULL) {
        std::vector<TensorBinding> in;
        in.reserve(12);
        in.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        in.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        in.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        in.push_back({aux_base, make_tagged_addr(13u, 0), 0});
        if (with_kv) {
            in.push_back({kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvKRead, 0), 0});
            in.push_back({kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvVRead, 0), 0});
            in.push_back({kv_buf->base_addr + kv_stream_off0 + kv_w_shift_bytes, make_tagged_addr(kTagKvKWrite, 0), 0});
            in.push_back({kv_buf->base_addr + kv_stream_off0 + kv_w_shift_bytes, make_tagged_addr(kTagKvVWrite, 0), 0});
        }
        if (with_ple) {
            in.push_back({ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        } else if (with_gdn) {
            in.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            in.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
        }
        if (with_router) {
            in.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        }
        if (with_logits) {
            in.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        return in;
    };

    const size_t n_layers = g.layers.size();
    const uint32_t nc = rt->num_cores();

    auto upload_program = [&](const MultiCoreCmdBuffer& cmd) {
        return detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
    };
    auto cache_program = [&](auto& cache, const auto& key, const MultiCoreCmdBuffer& cmd) {
        auto uploaded = std::make_shared<detail::StaticProgram>(upload_program(cmd));
        const size_t bytes = uploaded->storage.size();
        return cache.insert(key, std::move(uploaded), bytes);
    };

    // Dynamic inputs and buffer bases are rebound on every cache hit.
    using Pending = std::vector<std::pair<ProgramPtr, MultiFullnetRequest>>;
    auto run_sparse_plan = [&](auto& cache, const auto& key,
                               const std::vector<TensorBinding>& inputs, auto&& emit,
                               Pending* enqueue = nullptr) {
        auto plan = cache.find(key);
        if (!plan) {
            MultiCoreCmdBuffer cmd(rt->topology());
            emit(cmd);
            cmd.finalize();
            plan = cache_program(cache, key, cmd);
        }
        auto req = plan->request;
        req.inputs = inputs;
        if (enqueue) {
            enqueue->emplace_back(std::move(plan), std::move(req));
        } else {
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
        }
    };

    // The pool mask is identical for every layer in an ubatch. Bind it separately
    // from the per-layer attention mask, which is rewritten after each selection.
    // The dummy pool address changes on nearly every token. Refresh its
    // mapping before launch if none of the addressed keys is being rewritten.
    // A new completed pool must wait for the projection of this token.
    const bool join_scores = gather && use_qsa_sparse && !env_flag("CV84X6_NO_QSA_JOIN");
    const bool settled = join_scores && detail::qsa_pool_settled(host_pool_cells, host_new_pool_rep);
    // Coarse buckets avoid rebuilding the full decode program every 64 pools.
    // Only one row is scored on this path. Invisible padding is initialized
    // to zero and has its own negative mask.
    const uint32_t score_width = join_scores ? align_up(n_pool_aligned, 2048u) :
                                 fast_decode ? n_pool_aligned : n_pool;
    const size_t score_bytes = static_cast<size_t>(M) * score_width * sizeof(float);
    if (use_qsa_sparse) {
        std::vector<float> mask(static_cast<size_t>(M) * score_width, -1e9f);
        for (size_t j = 0; j < host_pool_mask_f16.size(); ++j) {
            float v = f16_to_f32(host_pool_mask_f16[j]);
            if (std::isfinite(v)) mask[j] = std::max(v, -1e9f);
        }
        ensure_ion(ctx.qsa_scores_ion, score_bytes);
        ensure_ion(ctx.qsa_mask_ion, score_bytes);
        if (ctx.opt_mmap_ion && ctx.qsa_mask_ion.is_mapped()) {
            std::memcpy(ctx.qsa_mask_ion.map(), mask.data(), score_bytes);
            ctx.qsa_mask_ion.flush(0, score_bytes);
        } else {
            ctx.qsa_mask_ion.upload(mask.data(), score_bytes, 0);
        }
    }
    constexpr uint8_t pool_tag = 18, pool_mask_tag = 19, scores_tag = 20;
    auto emit_score = [&](MultiCoreCmdBuffer& cmd) {
        QsaIndexerScoreConfig sc;
        sc.M = M;
        sc.n_pool = score_width;
        sc.group_heads = !env_flag("CV84X6_NO_IDX_GROUP");
        sc.idx_n_heads = idx_n_heads;
        sc.idx_head_dim = idx_head_dim;
        sc.tag_q_idx = kTagActNeuron;
        sc.offset_q_idx = q4_base + q4.qsa_qidx;
        sc.tag_k_pool = pool_tag;
        sc.offset_k_pool = 0;
        sc.tag_mask = pool_mask_tag;
        sc.offset_pool_mask = 0;
        sc.tag_scores = scores_tag;
        sc.offset_scores = 0;
        sc.emit_end_barrier = true;
        sc.barrier_msg_id = 0x18;
        emit_qsa_indexer_score_4core(cmd, sc);
    };
    auto bind_score = [&](std::vector<TensorBinding>& in, const IonBuffer& keys) {
        in.push_back({keys.device_addr(), make_tagged_addr(pool_tag, 0), 0});
        in.push_back({ctx.qsa_mask_ion.device_addr(), make_tagged_addr(pool_mask_tag, 0), 0});
        in.push_back({ctx.qsa_scores_ion.device_addr(), make_tagged_addr(scores_tag, 0), 0});
    };
    std::vector<float> score_copy;
    auto score_pool = [&](const IonBuffer& keys, bool joined = false) -> const float* {
        if (!joined) {
            const Cv84x6BackendContext::ScoreKey key{
                M, score_width, idx_n_heads, idx_head_dim, q4_base + q4.qsa_qidx};
            std::vector<TensorBinding> in = {
                {ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
            bind_score(in, keys);
            run_sparse_plan(ctx.qsa_score_cmd_cache, key, in, emit_score);
        }
        // Scores are consumed before the next submission touches this buffer.
        const size_t count = static_cast<size_t>(M) * n_pool;
        const size_t bytes = count * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.qsa_scores_ion.is_mapped()) {
            ctx.qsa_scores_ion.invalidate(0, bytes);
            return static_cast<const float*>(ctx.qsa_scores_ion.map());
        }
        score_copy.resize(count);
        ctx.qsa_scores_ion.download(score_copy.data(), bytes, 0);
        return score_copy.data();
    };

    // The command stream depends only on the shape. Refresh physical indices
    // (including invalid padding) after every selection, even on cache hits.
    // Fetch selected cells directly into the attention tile. The same
    // strided ID vector is reused for all GQA heads. No DDR copy of K/V.
    const bool direct_archive = !env_flag("CV84X6_NO_QSA_DIRECT");
    std::vector<uint32_t> indices;
    auto upload_indices = [&](size_t offset) {
        auto& buf = ctx.qsa_sparse_kv_ion;
        const size_t bytes = indices.size() * sizeof(uint32_t);
        ensure_ion(buf, offset + bytes);
        if (ctx.opt_mmap_ion && buf.is_mapped()) {
            std::memcpy(static_cast<uint8_t*>(buf.map()) + offset, indices.data(), bytes);
            buf.flush(offset, bytes);
        } else {
            buf.upload(indices.data(), bytes, offset);
        }
    };
    auto stage_indices = [&](const QsaGroupSelection& gs, uint32_t rows, size_t offset) {
        if (gs.cells.size() > rows) throw std::logic_error("QSA selection exceeds gather capacity");
        indices.resize(rows);
        if (direct_archive) {
            // Selection is bounded by max_seq, so the cells are already
            // relative to this stream. Pad with the hardware fill sentinel.
            offset = 0;
            detail::stripe_kv_rows(gs.cells.data(), uint32_t(gs.cells.size()), rows, max_seq, indices.data());
        } else {
            std::fill(indices.begin(), indices.end(), max_seq);
            std::copy(gs.cells.begin(), gs.cells.end(), indices.begin());
        }
        upload_indices(offset);
    };

    // ========================================================================
    // Decode uses a layer-shifted plan. Sparse layers also submit indexer
    // scoring and one combined gather/attention program per step.
    // ========================================================================
    if (fast_decode) {
        const bool is_batched = (M > 1u);
        const uint32_t kv_pos0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const uint32_t kv_bucket = use_qsa_sparse ? 0u : kv_bucket_full;
        const MoeDecodeMode dec_mode = parse_moe_decode_mode();
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        const bool eu_pad_rw = (dec_mode != MoeDecodeMode::Legacy);
        // For M>1 multi-stream CB (!use_qsa_sparse), kMoeMultiKvReadTags uses {5..8, 16..19},
        // so bind PLE conv state on tag 20 (unused when !use_qsa_sparse).
        const uint8_t ple_conv_tag = is_batched ? 20u : (gather ? 16u : 12u);

        if (!use_qsa_sparse) {
            // Upload dense mask [M, kv_bucket] F32
            std::vector<float> hmask(static_cast<size_t>(M) * kv_bucket);
            build_exact_qsa_dense_mask(0u, M, kv_bucket, hmask.data());
            const size_t mbytes = hmask.size() * sizeof(float);
            if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                uint8_t* rp = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
                std::memcpy(rp + rlayout.mask_off, hmask.data(), mbytes);
                ctx.rope_mask_ion.flush(static_cast<size_t>(rlayout.mask_off), mbytes);
            } else {
                ctx.rope_mask_ion.upload(hmask.data(), mbytes, static_cast<size_t>(rlayout.mask_off));
            }
        }

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(M) * 0x2545f4914f6cdd1dULL) ^
                            (static_cast<uint64_t>(gdn_n_seqs) << 36) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (routing_w_off * 0x517cc1b727220a95ULL) ^
                            (static_cast<uint64_t>(dec_mode) << 40) ^
                            (static_cast<uint64_t>(p2_tn) << 44) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                            (static_cast<uint64_t>(use_qsa_sparse ? 1u : 0u) << 58) ^
                            (static_cast<uint64_t>(max_seq) * 0x94d049bb133111ebULL) ^
                            (static_cast<uint64_t>(gather) << 59) ^ (uint64_t(direct_archive) << 60) ^
                            (static_cast<uint64_t>(is_batched ? 1u : 0u) << 61) ^ 0x51573444ULL;

        if (join_scores) plan_key ^= uint64_t(score_width) * 0xb4c2839be125e89bULL;
        const uint8_t sparse_tag = gather ? 17u : 12u;
        auto boundary = [&](size_t step) {
            return !gather || step == n_layers || (!one_launch && !g.layers[step].is_gdn);
        };
        CachedMoeDecodePlan* plan = nullptr;
        auto it = ctx.moe_decode_plans.find(plan_key);
        if (it != ctx.moe_decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            constexpr size_t kDecodePlanBudget = 512u * 1024u * 1024u;
            auto plan_bytes = [](const CachedMoeDecodePlan& p) {
                size_t tot = 0;
                for (const auto& s : p.q4_stages) tot += s.storage.size();
                for (const auto& s : p.qsa_post_cmds) tot += s.storage.size();
                return tot;
            };
            size_t total_decode_bytes = 0;
            for (const auto& kv : ctx.moe_decode_plans) total_decode_bytes += plan_bytes(kv.second);
            while ((ctx.moe_decode_plans.size() >= Cv84x6BackendContext::kMaxDecodePlans ||
                    total_decode_bytes > kDecodePlanBudget) &&
                   !ctx.moe_decode_lru.empty()) {
                uint64_t ev = ctx.moe_decode_lru.front();
                ctx.moe_decode_lru.pop_front();
                auto e_it = ctx.moe_decode_plans.find(ev);
                if (e_it != ctx.moe_decode_plans.end()) {
                    total_decode_bytes -= plan_bytes(e_it->second);
                    ctx.moe_decode_plans.erase(e_it);
                }
            }

            CachedMoeDecodePlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.routing_w_off = routing_w_off;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            built.use_fast_tag_shift = !gather;
            std::vector<MoeRouterTopKConfig> routes;
            if (gather) {
                routes.reserve(n_layers);
                for (size_t i = 0; i < n_layers; ++i) {
                    auto r = make_router_topk(g, aux, i, nlayout);
                    r.M = M;
                    r.index_scale = views[i].scale;
                    r.compensated_norm = true;
                    r.tag_scratch = kTagActNeuron;
                    r.offset_router_scores = guard_base + i * guard_stride;
                    r.offset_top_idx_eu = is_batched ? (moe_base + mscratch.packed_in)
                                                     : (moe_base + mscratch.top_idx_eu);
                    r.offset_top_w_eu = r.offset_router_scores + route_score_bytes;
                    routes.push_back(r);
                }
            }
            built.routing_w_eu_padded = eu_pad_rw;
            built.decode_mode = dec_mode;
            built.q4_stages.resize(n_layers + 1u);
            built.gu_tags.resize(n_layers + 1u);
            built.down_tags.resize(n_layers + 1u);
            if (use_qsa_sparse) {
                built.qsa_post_cmds.resize(n_layers);
                built.qsa_sparse_kv_bucket = qsa_sparse_kv_b;
            }

            auto emit_layer_attn_stage = [&](MultiCoreCmdBuffer& cmd, size_t idx, bool skip_attn_norm, uint16_t& msg) {
                const auto& l = g.layers[idx];
                auto next_m = [&]() {
                    uint16_t c = msg;
                    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
                    return c;
                };
                // 1. HcMix_attn -> nlayout.norm, q4.hc_inj
                {
                    HcMixConfig mc;
                    mc.M = M;
                    mc.has_inject = true;
                    mc.skip_grouped_rmsnorm = skip_attn_norm;
                    mc.tag_act = kTagActNeuron;
                    mc.offset_res_hc = q4_base + q4.hc_res;
                    mc.offset_xn = q4_base + q4.hc_xn;
                    mc.offset_lo = q4_base + q4.hc_lo;
                    mc.offset_gate = q4_base + q4.hc_gate;
                    mc.offset_mixed = nlayout.norm;
                    mc.offset_inject = q4_base + q4.hc_inj;
                    mc.emit_end_barrier = true;
                    mc.base_msg_id = next_m();
                    bind_hc_mix_weights(l.hc_attn, wbuf0, mc);
                    emit_hc_mix_4core(cmd, mc);
                    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
                }
                // 2. Attention (GDN or FA + QSA k_raw)
                if (l.is_gdn) {
                    emit_qwen4_gdn_attn_4core(cmd, l, M, g.hidden_size, nlayout, wbuf0, rec_buf,
                                              aux.layers[idx], gdn_conv4_layer_offs[idx],
                                              gdn_n_seqs, gdn_conv4_slot_bytes, gdn_rec_slot_bytes, msg);
                    emit_qwen4_post_attn_to_router_4core(cmd, g, idx, M, nlayout, q4, q4_base,
                                                         wbuf0, aux, /*emit_wo=*/false, msg, gather ? &routes[idx] : nullptr);
                } else {
                    if (l.qsa.active) {
                        if (use_qsa_sparse) {
                            QsaIndexerPrepConfig qc;
                            qc.M = M;
                            qc.hidden_size = g.hidden_size;
                            qc.idx_n_heads = l.qsa.idx_n_heads;
                            qc.idx_head_dim = l.qsa.idx_head_dim;
                            qc.rotary_dim = rotary_dim;
                            qc.rope_interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
                            qc.rms_eps = l.qsa.qk_norm_eps;
                            qc.weights_are_bf16 = (l.qsa.index_q_proj->type == GGML_TYPE_BF16 &&
                                                   l.qsa.index_k_proj->type == GGML_TYPE_BF16);
                            qc.tag_act = kTagActNeuron;
                            qc.offset_input = nlayout.norm;
                            qc.offset_q_idx = q4_base + q4.qsa_qidx;
                            qc.offset_k_raw = q4_base + q4.qsa_kraw;
                            qc.tag_weights = kTagLayerWeights;
                            if (qc.weights_are_bf16) {
                                qc.offset_q_proj_w = wbuf0->offset_of(l.qsa.index_q_proj);
                                qc.offset_k_proj_w = wbuf0->offset_of(l.qsa.index_k_proj);
                            } else {
                                Cv84x6BufferContext* tb = nullptr;
                                RepackedTensorInfo mq, mk;
                                if (!resolve_weight_meta(l.qsa.index_q_proj, tb, mq) ||
                                    !resolve_weight_meta(l.qsa.index_k_proj, tb, mk)) {
                                    throw std::runtime_error("cv84x6-qwen4: missing indexer q/k proj meta");
                                }
                                qc.q_bits = mq.weight_bits;
                                qc.q_sym_zp = mq.sym_zp_bf16;
                                qc.k_bits = mk.weight_bits;
                                qc.k_sym_zp = mk.sym_zp_bf16;
                                qc.group_size = mq.group_size;
                                qc.offset_q_proj_w = mq.w_offset;
                                qc.offset_q_proj_q = mq.q_offset;
                                qc.offset_k_proj_w = mk.w_offset;
                                qc.offset_k_proj_q = mk.q_offset;
                            }
                            qc.offset_q_norm_w = wbuf0->offset_of(l.qsa.index_q_norm);
                            qc.tag_rope = kTagRopeMask;
                            qc.offset_rope_cos = rlayout.cos_off;
                            qc.offset_rope_sin = rlayout.sin_off;
                            qc.emit_end_barrier = true;
                            qc.base_msg_id = next_m();
                            emit_qsa_indexer_prep_4core(cmd, qc);
                            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 3u) & 0x3Fu));
                        } else if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                            Bf16MatMulConfig mk;
                            mk.M = M;
                            mk.K = g.hidden_size;
                            mk.N = l.qsa.idx_head_dim;
                            mk.tag_input = kTagActNeuron;
                            mk.offset_input = nlayout.norm;
                            mk.tag_output = kTagActNeuron;
                            mk.offset_output = raw_offset(idx);
                            mk.tag_weight = kTagLayerWeights;
                            mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                            mk.emit_barriers = false;
                            emit_bf16_matmul_4core(cmd, mk);
                        } else {
                            Cv84x6BufferContext* tb = nullptr;
                            RepackedTensorInfo mk_m;
                            if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                throw std::runtime_error("cv84x6-qwen4: missing indexer k_proj meta");
                            }
                            Dq2MatMulConfig mk;
                            mk.M = M;
                            mk.K = g.hidden_size;
                            mk.N = l.qsa.idx_head_dim;
                            mk.group_size = mk_m.group_size;
                            mk.weight_bits = mk_m.weight_bits;
                            mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                            mk.tag_input = kTagActNeuron;
                            mk.offset_input = nlayout.norm;
                            mk.tag_output = kTagActNeuron;
                            mk.offset_output = raw_offset(idx);
                            mk.tag_weight = kTagLayerWeights;
                            mk.tag_scale_zp = kTagLayerWeights;
                            mk.offset_weight = mk_m.w_offset;
                            mk.offset_scale_zp = mk_m.q_offset;
                            mk.emit_barriers = false;
                            emit_dq2_matmul_4core(cmd, mk);
                        }
                    }
                    emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, nlayout, msg);
                    GqaAttentionConfig ac;
                    ac.M = M;
                    ac.kv_bucket = use_qsa_sparse ? 64u : kv_bucket;
                    ac.max_seq = max_seq;
                    ac.n_heads = l.n_heads;
                    ac.n_kv_heads = l.n_kv_heads;
                    ac.head_dim = l.head_dim;
                    ac.rotary_dim = rotary_dim;
                    ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = l.attn_scale;
                    ac.has_qk_norm = (l.q_norm_w != nullptr);
                    ac.attn_output_gate = l.attn_output_gate;
                    ac.rms_eps = l.qk_norm_eps;
                    ac.kv_write_only = (use_qsa_sparse && l.qsa.active);
                    ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                    if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = kv_buf->offset_of(l.v_cache);
                    ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = kv_buf->offset_of(l.v_cache);
                    if (is_batched) {
                        ac.n_streams = M;
                        ac.per_stream_kv_read = true;
                        ac.per_token_kv_write = true;
                        for (uint32_t s = 0; s < M; ++s) {
                            ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                            ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                        }
                    }
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = rlayout.cos_off;
                    ac.offset_rope_sin = rlayout.sin_off;
                    ac.offset_attn_mask = rlayout.mask_off;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = next_m();
                    emit_gqa_attention_4core(cmd, ac);
                    if (!(use_qsa_sparse && l.qsa.active)) {
                        emit_qwen4_post_attn_to_router_4core(cmd, g, idx, M, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, msg, gather ? &routes[idx] : nullptr);
                    }
                }
            };

            MultiCoreCmdBuffer first_stage(rt->topology());
            {
                auto& cmd = first_stage;
                uint16_t msg = 0x18;
                HcInitConfig ic;
                ic.M = M;
                ic.hidden_size = g.hidden_size;
                ic.hc_mult = g.hc_mult;
                ic.tag_input = kTagActNeuron;
                ic.offset_input = nlayout.hidden;
                ic.tag_output = kTagActNeuron;
                ic.offset_output = q4_base + q4.hc_res;
                ic.emit_end_barrier = true;
                ic.barrier_msg_id = msg++;
                emit_hc_init_4core(cmd, ic);
                emit_layer_attn_stage(cmd, 0u, /*skip_attn_norm=*/false, msg);
                cmd.finalize();
                if (!gather) built.q4_stages[0] = upload_program(cmd);
            }

            // Generate layer programs in parallel. Keep ION allocation and uploads on
            // the caller thread, in layer order. Workers own disjoint command slots.
            std::vector<MultiCoreCmdBuffer> stages, posts;
            stages.reserve(n_layers);
            posts.reserve(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                stages.emplace_back(rt->topology());
                posts.emplace_back(rt->topology());
            }
            auto build_step = [&](size_t step) {
                const size_t prev_l = step - 1u;
                const bool has_next = (step < n_layers);
                const bool next_is_gdn = has_next && g.layers[step].is_gdn;
                const bool next_has_ple = has_next && g.layers[step].ple.active;

                auto& merged = stages[prev_l];
                const auto& pl = g.layers[prev_l];
                const auto& mw = moe_w[prev_l];
                uint16_t msg = 0x20;
                if (gather) {
                    if (!is_batched) {
                        // HcCombine owns the residual on this path.
                        auto ffn = make_gather_ffn(g, prev_l, mw, nlayout, mscratch, routes[prev_l], p2_tn, false);
                        const auto& proj = views[prev_l].projections;
                        ffn.gate_sliced = proj[0];
                        ffn.up_sliced = proj[1];
                        ffn.down_sliced = proj[2];
                        emit_moe_ffn_decode_onchip_4core(merged, ffn, msg);
                    } else {
                        // Batched decode (M=2..8): compute SharedExp ONCE across all M rows
                        // (single weight read!) with gate applied, then fuse shexp_out[row]
                        // into each routed row's DownProj accumulator via fuse_residual_add.
                        if (mw.has_shared) {
                            auto sc = shared_expert_config(g, prev_l, mw, M, nlayout, mscratch);
                            sc.apply_shared_gate_to_out = mw.has_shared_gate;
                            sc.emit_start_barrier = false;
                            sc.emit_end_barrier = true;
                            sc.base_msg_id = msg;
                            emit_moe_shared_expert_prefill_4core(merged, sc);
                            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
                        }
                        auto base_ffn = make_gather_ffn(g, prev_l, mw, nlayout, mscratch, routes[prev_l], p2_tn, mw.has_shared);
                        const auto& proj = views[prev_l].projections;
                        base_ffn.gate_sliced = proj[0];
                        base_ffn.up_sliced = proj[1];
                        base_ffn.down_sliced = proj[2];
                        base_ffn.has_shared_expert = false;
                        base_ffn.has_shared_gate = false;
                        for (uint32_t row = 0; row < M; ++row) {
                            auto row_ffn = base_ffn;
                            const uint64_t act_off = static_cast<uint64_t>(row) * g.hidden_size * sizeof(uint16_t);
                            const uint64_t route_off = static_cast<uint64_t>(row) * pl.moe.top_k * kEuBytes;
                            row_ffn.offset_top_idx_eu = routes[prev_l].offset_top_idx_eu + route_off;
                            row_ffn.offset_top_w_eu = routes[prev_l].offset_top_w_eu + route_off;
                            row_ffn.offset_norm_x = nlayout.norm + act_off;
                            row_ffn.offset_hidden = mw.has_shared
                                                        ? (moe_base + mscratch.shexp_out + act_off)
                                                        : (nlayout.hidden + act_off);
                            row_ffn.offset_out = nlayout.hidden + act_off;
                            emit_moe_ffn_decode_onchip_4core(merged, row_ffn, msg);
                        }
                    }
                } else {
                    std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
                    std::array<uint8_t, 8> dn_t = next_is_gdn
                                                      ? std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 5, 6}
                                                      : std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 14, 15};
                    built.gu_tags[step] = gu_t;
                    built.down_tags[step] = dn_t;

                    MoeFfnDecodeConfig mc;
                    mc.hidden_size = g.hidden_size;
                    mc.ffn_exp_size = pl.moe.ffn_exp_size;
                    mc.group_size = mw.group_size;
                    mc.gate_bits = mw.gate_bits;
                    mc.gate_sym_zp = mw.gate_sym_zp;
                    mc.up_bits = mw.up_bits;
                    mc.up_sym_zp = mw.up_sym_zp;
                    mc.down_bits = mw.down_bits;
                    mc.down_sym_zp = mw.down_sym_zp;
                    mc.slots.resize(pl.moe.top_k);
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        auto& sl = mc.slots[s];
                        sl.tag_gate_w = gu_t[s]; sl.tag_gate_q = gu_t[s];
                        sl.tag_up_w   = gu_t[s]; sl.tag_up_q   = gu_t[s];
                        sl.tag_down_w = dn_t[s]; sl.tag_down_q = dn_t[s];
                        sl.offset_gate_w = mw.gate_w; sl.offset_gate_q = mw.gate_q;
                        sl.offset_up_w   = mw.up_w;   sl.offset_up_q   = mw.up_q;
                        sl.offset_down_w = mw.down_w; sl.offset_down_q = mw.down_q;
                    }
                    mc.tag_routing_w = kTagRopeMask;
                    mc.offset_routing_w = routing_w_off;
                    mc.routing_w_eu_padded = eu_pad_rw;
                    mc.has_shared_expert = mw.has_shared;
                    mc.has_shared_gate = mw.has_shared_gate;
                    mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                    mc.shexp_gate_bits = mw.sh_gate_bits;
                    mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
                    mc.shexp_up_bits = mw.sh_up_bits;
                    mc.shexp_up_sym_zp = mw.sh_up_sym_zp;
                    mc.shexp_down_bits = mw.sh_down_bits;
                    mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                    mc.tag_shexp_weights = kTagLayerWeights;
                    mc.offset_shexp_gate_w = mw.sh_gate_w; mc.offset_shexp_gate_q = mw.sh_gate_q;
                    mc.offset_shexp_up_w   = mw.sh_up_w;   mc.offset_shexp_up_q   = mw.sh_up_q;
                    mc.offset_shexp_down_w = mw.sh_down_w; mc.offset_shexp_down_q = mw.sh_down_q;
                    mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                    mc.shared_gate_bf16 = mw.sh_gate_bf16;
                    mc.tag_act = kTagActNeuron;
                    mc.offset_norm_x = nlayout.norm;
                    mc.offset_hidden = nlayout.hidden;
                    mc.offset_out = nlayout.hidden; // Pure FFN output (no plain residual add — HcCombine does it!)
                    mc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
                    mc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
                    mc.offset_ep_partial = moe_base + mscratch.ep_partial;
                    mc.fuse_residual_add = false;
                    mc.decode_mode = dec_mode;
                    mc.max_phase2_tn = p2_tn;
                    mc.emit_start_barrier = false;
                    mc.emit_end_barrier = true;
                    mc.base_msg_id = 0x18;

                    emit_moe_ffn_decode_4core(merged, mc);
                }

                // HcCombine_ffn_{prev_l}: fuse next Grouped RMSNorm unless next_has_ple!
                {
                    HcCombineConfig cc;
                    cc.M = M;
                    cc.hidden_size = g.hidden_size;
                    cc.hc_mult = g.hc_mult;
                    cc.tag_act = kTagActNeuron;
                    cc.offset_res_hc = q4_base + q4.hc_res;
                    cc.offset_block_out = nlayout.hidden;
                    cc.offset_inject = q4_base + q4.hc_inj;
                    cc.offset_res_out = q4_base + q4.hc_res;
                    if (!next_has_ple) {
                        cc.fuse_next_rmsnorm = true;
                        cc.next_rms_eps = has_next ? g.layers[step].hc_attn.rms_eps : g.hc_head.rms_eps;
                        cc.tag_next_norm_w = kTagLayerWeights;
                        cc.offset_next_norm_w = wbuf0->offset_of(
                            has_next ? g.layers[step].hc_attn.w_norm : g.hc_head.w_norm);
                        cc.offset_next_xn = q4_base + q4.hc_xn;
                    }
                    cc.emit_end_barrier = true;
                    cc.barrier_msg_id = msg++;
                    emit_hc_combine_4core(merged, cc);
                }

                if (has_next) {
                    if (next_has_ple) {
                        const auto& ple = g.layers[step].ple;
                        PleLayerConfig pc;
                        pc.M = M;
                        pc.hidden_size = g.hidden_size;
                        pc.hc_mult = g.hc_mult;
                        pc.ple_emb_dim = ple_emb_dim;
                        pc.conv_kernel = ple.conv_kernel;
                        pc.conv_dilation = ple.conv_dilation;
                        pc.rms_eps = ple.rms_eps;
                        pc.n_seqs = gdn_n_seqs;
                        pc.conv_state_slot_stride = ple_conv_slot_bytes;
                        pc.kv_weights_are_bf16 = (ple.ple_key->type == GGML_TYPE_BF16);
                        pc.tag_act = kTagActNeuron;
                        pc.offset_ple_emb = q4_base + q4.ple_emb;
                        pc.offset_res_hc = q4_base + q4.hc_res;
                        pc.offset_key = q4_base + q4.hc_gate;
                        pc.offset_value = nlayout.norm;
                        pc.offset_conv_buf = q4_base + q4.ple_cbuf;
                        pc.tag_weights = kTagLayerWeights;
                        if (pc.kv_weights_are_bf16) {
                            pc.offset_w_key = wbuf0->offset_of(ple.ple_key);
                            pc.offset_w_value = wbuf0->offset_of(ple.ple_value);
                        } else {
                            Cv84x6BufferContext* tb = nullptr;
                            RepackedTensorInfo mk, mv;
                            if (!resolve_weight_meta(ple.ple_key, tb, mk) ||
                                !resolve_weight_meta(ple.ple_value, tb, mv)) {
                                throw std::runtime_error("cv84x6-qwen4: missing ple_key/ple_value meta");
                            }
                            pc.key_bits = mk.weight_bits;
                            pc.key_sym_zp = mk.sym_zp_bf16;
                            pc.val_bits = mv.weight_bits;
                            pc.val_sym_zp = mv.sym_zp_bf16;
                            pc.group_size = mk.group_size;
                            pc.offset_w_key = mk.w_offset;
                            pc.offset_q_key = mk.q_offset;
                            pc.offset_w_value = mv.w_offset;
                            pc.offset_q_value = mv.q_offset;
                        }
                        pc.offset_norm_key = wbuf0->offset_of(ple.ple_norm_key);
                        pc.offset_norm_query = wbuf0->offset_of(ple.ple_norm_query);
                        pc.offset_norm_conv = wbuf0->offset_of(ple.ple_norm_conv);
                        pc.tag_conv_w = 13u;
                        pc.offset_conv_w = aux.layers[step].ple_conv_w_off;
                        pc.tag_conv_state = ple_conv_tag;
                        pc.offset_conv_state = 0;
                        pc.emit_end_barrier = true;
                        pc.base_msg_id = msg;
                        emit_ple_layer_4core(merged, pc);
                        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
                    }
                    emit_layer_attn_stage(merged, step, /*skip_attn_norm=*/!next_has_ple, msg);
                    merged.finalize();

                    // Precompile the indexed gather and attention together.
                    if (use_qsa_sparse && !next_is_gdn && g.layers[step].qsa.active) {
                        const auto& ql = g.layers[step];
                        const uint64_t sp_one = align_up_sz(
                            static_cast<size_t>(ql.n_kv_heads) * qsa_sparse_kv_b * ql.head_dim * 2u, 4096u);
                        auto& pcmd = posts[step];
                        uint16_t pmsg = 0x18;
                        if (!direct_archive) {
                            QsaSparseGatherKvConfig gc;
                            gc.n_kv_heads = ql.n_kv_heads;
                            gc.head_dim = ql.head_dim;
                            gc.src_max_seq = max_seq;
                            gc.dst_max_seq = qsa_sparse_kv_b;
                            gc.tag_src_k = kTagKvKRead; gc.offset_src_k = kv_buf->offset_of(ql.k_cache);
                            gc.tag_src_v = kTagKvVRead; gc.offset_src_v = kv_buf->offset_of(ql.v_cache);
                            gc.tag_dst_k = gc.tag_dst_v = sparse_tag;
                            gc.offset_dst_v = sp_one;
                            gc.emit_end_barrier = true;
                            gc.barrier_msg_id = pmsg++;
                            emit_qsa_indexed_gather_kv(pcmd, gc, sparse_tag, 2u * sp_one);
                        }
                        GqaAttentionConfig ac;
                        ac.M = 1u;
                        ac.kv_bucket = qsa_sparse_kv_b;
                        ac.max_seq = direct_archive ? max_seq : qsa_sparse_kv_b;
                        ac.n_heads = ql.n_heads;
                        ac.n_kv_heads = ql.n_kv_heads;
                        ac.head_dim = ql.head_dim;
                        ac.rotary_dim = rotary_dim;
                        ac.rope_interleaved = (ql.rope.mode == GGML_ROPE_TYPE_NORMAL);
                        ac.attn_scale = ql.attn_scale;
                        ac.has_qk_norm = (ql.q_norm_w != nullptr);
                        ac.attn_output_gate = ql.attn_output_gate;
                        ac.rms_eps = ql.qk_norm_eps;
                        ac.skip_kv_write = true;
                        ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        if (ql.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(ql.q_norm_w);
                        if (ql.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(ql.k_norm_w);
                        ac.tag_kv_k_read = direct_archive ? kTagKvKRead : sparse_tag;
                        ac.tag_kv_v_read = direct_archive ? kTagKvVRead : sparse_tag;
                        ac.offset_kv_k_read = direct_archive ? kv_buf->offset_of(ql.k_cache) : 0;
                        ac.offset_kv_v_read = direct_archive ? kv_buf->offset_of(ql.v_cache) : sp_one;
                        ac.tag_kv_rows = direct_archive ? sparse_tag : 0;
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = rlayout.cos_off;
                        ac.offset_rope_sin = rlayout.sin_off;
                        ac.offset_attn_mask = rlayout.mask_off;
                        ac.emit_end_barrier = true;
                        ac.barrier_msg_id = pmsg++;
                        emit_gqa_attention_4core(pcmd, ac);
                        emit_qwen4_post_attn_to_router_4core(pcmd, g, step, 1u, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, pmsg, gather ? &routes[step] : nullptr);
                        pcmd.finalize();
                    }
                } else {
                    // Final HC head mixer (skip_grouped_rmsnorm = true!) + LM Head
                    HcMixConfig hmc;
                    hmc.M = M;
                    hmc.has_inject = false;
                    hmc.skip_grouped_rmsnorm = true;
                    hmc.tag_act = kTagActNeuron;
                    hmc.offset_res_hc = q4_base + q4.hc_res;
                    hmc.offset_xn = q4_base + q4.hc_xn;
                    hmc.offset_lo = q4_base + q4.hc_lo;
                    hmc.offset_gate = q4_base + q4.hc_gate;
                    hmc.offset_mixed = nlayout.norm;
                    hmc.emit_end_barrier = true;
                    hmc.base_msg_id = msg;
                    bind_hc_mix_weights(g.hc_head, wbuf0, hmc);
                    emit_hc_mix_4core(merged, hmc);

                    Cv84x6BufferContext* hb = nullptr;
                    RepackedTensorInfo hmeta;
                    if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                        throw std::runtime_error("cv84x6-qwen4: missing lm_head meta");
                    }
                    Dq2MatMulConfig lm;
                    lm.M = M;
                    lm.K = g.hidden_size;
                    lm.N = g.vocab_size;
                    lm.group_size = hmeta.group_size;
                    lm.weight_bits = hmeta.weight_bits;
                    lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                    lm.tag_input = kTagActNeuron;
                    lm.offset_input = nlayout.norm;
                    lm.tag_output = kTagLogitsOut;
                    lm.offset_output = 0;
                    lm.tag_weight = kTagLayerWeights;
                    lm.tag_scale_zp = kTagLayerWeights;
                    lm.offset_weight = hmeta.w_offset;
                    lm.offset_scale_zp = hmeta.q_offset;
                    lm.emit_barriers = true;
                    lm.start_msg_id = 0x18;
                    lm.end_msg_id = 0x19;
                    emit_dq2_matmul_4core(merged, lm);
                    merged.finalize();
                }
            };
            g_thread_pool().parallel_for(n_layers, 1u, [&](size_t first, size_t last) {
                for (size_t i = first; i < last; ++i) build_step(i + 1u);
            }, detail::WorkerPool::host_workers());
            // Sparse post-attention consumes the rows selected at the
            // preceding boundary. Join it to the next group rather than
            // synchronizing after the router.
            std::vector<const MultiCoreCmdBuffer*> span;
            MultiCoreCmdBuffer scoring(rt->topology());
            if (join_scores) {
                emit_score(scoring);
                scoring.finalize();
            }
            if (gather) span.push_back(&first_stage);
            for (size_t step = 1; step <= n_layers; ++step) {
                const bool post = use_qsa_sparse && step < n_layers &&
                                  !g.layers[step].is_gdn && g.layers[step].qsa.active;
                if (!gather) {
                    built.q4_stages[step] = upload_program(stages[step - 1]);
                    if (post) built.qsa_post_cmds[step] = upload_program(posts[step]);
                    continue;
                }
                span.push_back(&stages[step - 1]);
                if (!boundary(step)) continue;
                if (post && join_scores) span.push_back(&scoring);
                built.q4_stages[step] = detail::StaticProgram::upload_groups(
                    *rt, span, ctx.opt_mmap_ion, g_thread_pool(),
                    [](size_t, const CoreCmdStream&, uint8_t*) {});
                span.clear();
                if (post) span.push_back(&posts[step]);
            }

            auto ins = ctx.moe_decode_plans.emplace(plan_key, std::move(built));
            ctx.moe_decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        // Run the cached stages, rebinding dynamic inputs at each boundary.
        const uint64_t kv_w_shift = static_cast<uint64_t>(kv_pos0) * head_dim * 2ULL;
        std::vector<float> host_router_scores(max_experts, 0.0f);
        std::vector<float> eu_rw(static_cast<size_t>(max_top_k) * 8u, 0.0f);

        auto prepare_pool = [&](Cv84x6BackendContext::QsaIdxMirror& st) {
            const uint32_t n_pool_b = score_width;
            const size_t row_bytes = static_cast<size_t>(idx_head_dim) * sizeof(uint16_t);
            const size_t total_cells = static_cast<size_t>(max_seq) * n_kv_streams;

            if (!st.kpool_packed_ion.valid() || st.kpool_packed_cap < n_pool_b) {
                const uint32_t alloc_cap = align_up(std::max<uint32_t>(n_pool_b, n_pool_b * 2u), 256u);
                st.kpool_packed_ion = rt->alloc_ion(static_cast<size_t>(alloc_cap) * row_bytes);
                st.last_pool_cells.clear();
                if (ctx.opt_mmap_ion) st.kpool_packed_ion.map();
                st.kpool_packed_cap = alloc_cap;
            }
            // The padded suffix of pool_cells can change every token. Preserve the
            // stable prefix and write the exact changed span (including padding).
            const auto dirty = detail::qsa_pool_update(st.last_pool_cells, host_pool_cells,
                                                       host_new_pool_rep, n_pool_b);
            if (dirty.begin < dirty.end) {
                const size_t offset = dirty.begin * row_bytes;
                const size_t bytes = (dirty.end - dirty.begin) * row_bytes;
                auto& packed = st.kpool_packed_ion;
                const bool mapped = ctx.opt_mmap_ion && packed.is_mapped();
                std::vector<uint16_t> tmp;
                if (!mapped) tmp.resize(bytes / sizeof(uint16_t));
                auto* dst = mapped ? static_cast<uint16_t*>(packed.map()) + dirty.begin * idx_head_dim
                                   : tmp.data();
                st.last_pool_cells.clear(); // Any failure forces a complete refresh.
                for (size_t p = dirty.begin; p < dirty.end; ++p, dst += idx_head_dim) {
                    const int32_t c = p < n_pool ? host_pool_cells[p] : -1;
                    if (c >= 0 && static_cast<size_t>(c) < total_cells) {
                        std::memcpy(dst, st.pooled_k_bf16.data() + static_cast<size_t>(c) * idx_head_dim,
                                    row_bytes);
                    } else {
                        std::memset(dst, 0, row_bytes);
                    }
                }
                if (mapped) packed.flush(offset, bytes);
                else packed.upload(tmp.data(), bytes, offset);
                st.last_pool_cells = host_pool_cells;
            }
        };
        std::vector<uint16_t> raw_key(static_cast<size_t>(M) * idx_head_dim);
        std::vector<uint64_t> qsel_order;
        std::vector<uint32_t> qsel_cells;
        bool pending_sparse = false;
        for (size_t step = 0; step <= n_layers; ++step) {
            const bool has_next = step < n_layers;
            const bool next_is_gdn = has_next && g.layers[step].is_gdn;
            const bool next_has_ple = has_next && g.layers[step].ple.active;

            bool joined = false;
            if (gather) {
                if (one_launch ? step == 0 : boundary(step)) {
                    const size_t end = one_launch ? n_layers : step;
                    auto req = plan->q4_stages[end].request;
                    req.inputs = make_base_inputs(!is_batched, true, false, false, end == n_layers, kv_w_shift);
                    if (is_batched) {
                        for (uint32_t s = 0; s < M; ++s) {
                            const uint64_t cell_s = static_cast<uint64_t>(ctx.host_kidxs_buf[s]);
                            const uint64_t s_off = (cell_s / max_seq) * kv_stream_bytes;
                            const uint64_t local_c = cell_s % max_seq;
                            req.inputs.push_back({kv_buf->base_addr + s_off,
                                                  make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                            req.inputs.push_back({kv_buf->base_addr + s_off + local_c * head_dim * 2ULL,
                                                  make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                        }
                    }
                    if (g.has_ple)
                        req.inputs.push_back({ple_conv_run_base, make_tagged_addr(ple_conv_tag, 0), 0});
                    if (pending_sparse)
                        req.inputs.push_back({ctx.qsa_sparse_kv_ion.device_addr(), make_tagged_addr(sparse_tag, 0), 0});
                    if (join_scores && has_next && g.layers[step].qsa.active) {
                        auto& st = ctx.qsa_idx_mirrors[g.layers[step].qsa.idx_cache];
                        const auto count = size_t(max_seq) * n_kv_streams * idx_head_dim;
                        if (settled && st.pooled_k_bf16.size() == count && st.raw_k_bf16.size() == count) {
                            prepare_pool(st);
                            bind_score(req.inputs, st.kpool_packed_ion);
                            joined = true;
                        } else {
                            // Run the exact same prefix, stopping at the projection
                            // barrier. No scoring while a required key is stale.
                            for (uint32_t c = 0; c < nc; ++c) req.cmd_groups[c].pop_back();
                        }
                    }
                    rt->launch_sync(req);
                    ctx.stats.multi_fullnet_launches++;
                    pending_sparse = false;
                }
            } else {
                auto req = plan->q4_stages[step].request;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (has_next) {
                    req.inputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                    if (next_is_gdn) {
                        req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                        if (next_has_ple) {
                            req.inputs.push_back({ple_conv_run_base, make_tagged_addr(12u, 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvVRead, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr + kv_stream_off0 + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr + kv_stream_off0 + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                } else {
                    req.inputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                }

                if (step > 0u) {
                    // Route prev_l from router_ion scores
                    const size_t prev_l = step - 1u;
                    const auto& pl = g.layers[prev_l];
                    const auto& mw = moe_w[prev_l];
                    const size_t r_bytes = static_cast<size_t>(pl.moe.n_experts) * sizeof(float);
                    if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
                        ctx.router_ion.invalidate(0, r_bytes);
                        std::memcpy(host_router_scores.data(), ctx.router_ion.map(), r_bytes);
                    } else {
                        ctx.router_ion.download(host_router_scores.data(), r_bytes, 0);
                    }
                    MoeRoutingParams rp;
                    rp.n_experts = pl.moe.n_experts;
                    rp.top_k = pl.moe.top_k;
                    rp.gating_func = pl.moe.gating_func;
                    rp.normalize_weights = pl.moe.normalize_weights;
                    rp.norm_eps = pl.moe.norm_eps;
                    rp.clamp_min = pl.moe.clamp_min;
                    rp.weights_scale = pl.moe.weights_scale;
                    const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                               rp.gating_func == MoeGatingFunc::Sigmoid);
                    const float* bias_p = aux.layers[prev_l].exp_probs_b_host.empty()
                                              ? nullptr
                                              : aux.layers[prev_l].exp_probs_b_host.data();
                    MoeRouteResult route = moe_route_tokens(host_router_scores.data(), 1u, rp, probs_on_npu, bias_p);

                    // Upload routing weights
                    if (eu_pad_rw) {
                        for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                            for (uint32_t lane = 0; lane < 8u; ++lane) {
                                eu_rw[s * 8u + lane] = route.expert_weights[s];
                            }
                        }
                        const size_t wb = static_cast<size_t>(pl.moe.top_k) * kEuBytes;
                        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                            uint8_t* p = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
                            std::memcpy(p + routing_w_off, eu_rw.data(), wb);
                            ctx.rope_mask_ion.flush(static_cast<size_t>(routing_w_off), wb);
                        } else {
                            ctx.rope_mask_ion.upload(eu_rw.data(), wb, static_cast<size_t>(routing_w_off));
                        }
                    } else {
                        const size_t wb = static_cast<size_t>(pl.moe.top_k) * sizeof(float);
                        ctx.rope_mask_ion.upload(route.expert_weights.data(), wb, static_cast<size_t>(routing_w_off));
                    }

                    // Bind active expert Tag shifts!
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        const uint32_t eid = route.expert_ids[s];
                        req.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(eid) * mw.stride_gate,
                                              make_tagged_addr(plan->gu_tags[step][s], 0), 0});
                        req.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(eid) * mw.stride_down,
                                              make_tagged_addr(plan->down_tags[step][s], 0), 0});
                    }
                }
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
            }

            if (has_next && !next_is_gdn && g.layers[step].qsa.active) {
                const auto& ql = g.layers[step];
                uint16_t* k_raw_h = raw_key.data();
                const size_t kb = static_cast<size_t>(M) * idx_head_dim * sizeof(uint16_t);
                if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                    ctx.neuron_ion.invalidate(static_cast<size_t>(raw_offset(step)), kb);
                    std::memcpy(k_raw_h, static_cast<const uint8_t*>(ctx.neuron_ion.map()) + raw_offset(step), kb);
                } else {
                    ctx.neuron_ion.download(k_raw_h, kb, static_cast<size_t>(raw_offset(step)));
                }
                update_qsa_idx_cache_layer(ctx, ql, M, max_seq, n_kv_streams,
                                           k_raw_h, host_idx_k_idxs.data(),
                                           host_new_pool_idxs.data(), host_new_pool_rep.data(),
                                           host_new_pool_pos.data(), n_new_pools, ctx.qsa_rope_table);

                if (!use_qsa_sparse) ctx.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();

                // Score the current pool and stage the selected rows for the cached post-attention program.
                if (use_qsa_sparse) {
                    auto& st = ctx.qsa_idx_mirrors[ql.qsa.idx_cache];
                    if (!joined) prepare_pool(st);
                    auto scores_h = score_pool(st.kpool_packed_ion, joined);
                    detail::select_qsa_single_row(
                        scores_h, host_pool_idxs.data(), host_tail_idxs.data(),
                        n_pool, qsa_kpool, qsa_top_k, qsa_n_kv, qsel_order, qsel_cells);
                    const uint32_t fixed_kv_b = plan->qsa_sparse_kv_bucket;
                    if (qsel_cells.size() > fixed_kv_b) {
                        throw std::logic_error("QSA selection exceeds gather capacity");
                    }
                    const size_t n_sel = qsel_cells.size();
                    const size_t gmask_bytes = static_cast<size_t>(fixed_kv_b) * sizeof(float);
                    ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(rlayout.mask_off + gmask_bytes));
                    if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                        auto* mp = reinterpret_cast<float*>(
                            static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + rlayout.mask_off);
                        std::fill_n(mp, n_sel, 0.0f);
                        std::fill_n(mp + n_sel, fixed_kv_b - n_sel, -1e9f);
                        ctx.rope_mask_ion.flush(static_cast<size_t>(rlayout.mask_off), gmask_bytes);
                    } else {
                        std::vector<float> gmask_pad(fixed_kv_b, -1e9f);
                        std::fill_n(gmask_pad.data(), n_sel, 0.0f);
                        ctx.rope_mask_ion.upload(gmask_pad.data(), gmask_bytes, static_cast<size_t>(rlayout.mask_off));
                    }

                    const size_t sp_one = align_up_sz(
                        static_cast<size_t>(ql.n_kv_heads) * fixed_kv_b * ql.head_dim * 2u, 4096u);
                    indices.resize(fixed_kv_b);
                    if (direct_archive) {
                        detail::stripe_kv_rows(qsel_cells.data(), static_cast<uint32_t>(n_sel),
                                               fixed_kv_b, max_seq, indices.data());
                        upload_indices(0u);
                    } else {
                        std::fill(indices.begin(), indices.end(), max_seq);
                        std::copy(qsel_cells.begin(), qsel_cells.end(), indices.begin());
                        upload_indices(2u * sp_one);
                    }
                    if (gather) {
                        pending_sparse = true;
                    } else {
                        auto preq = plan->qsa_post_cmds[step].request;
                        preq.inputs = make_base_inputs(true, false, false, true, false);
                        preq.inputs.push_back({ctx.qsa_sparse_kv_ion.device_addr(), make_tagged_addr(12u, 0), 0});
                        rt->launch_sync(preq);
                        ctx.stats.multi_fullnet_launches++;
                    }
                }
            }
        }

        // Deliver logits / sampling tail

        if (gather) {
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                ctx.neuron_ion.invalidate(guard_base, guard_bytes);
                const auto* ptr = static_cast<const uint8_t*>(ctx.neuron_ion.map()) + guard_base;
                check_route_guard(g, reinterpret_cast<const float*>(ptr), route_score_bytes, guard_stride);
            } else {
                host_router_scores.resize(guard_bytes / sizeof(float));
                ctx.neuron_ion.download(host_router_scores.data(), guard_bytes, guard_base);
                check_route_guard(g, host_router_scores.data(), route_score_bytes, guard_stride);
            }
        }
        const size_t total_elems = static_cast<size_t>(M) * g.vocab_size;
        const size_t logits_bytes = total_elems * sizeof(uint16_t);
        if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), M - 1u);
            const size_t roff = static_cast<size_t>(r) * g.vocab_size;
            const size_t rbytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            if (mapped) {
                ctx.logits_ion.invalidate(roff * sizeof(uint16_t), rbytes);
                execute_bf16_sampling_chain(ctx, g, mapped + roff, g.vocab_size);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), rbytes, roff * sizeof(uint16_t));
                execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
            }
        } else if (!g.sampled_rows.empty()) {
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            const uint16_t* base_p = mapped;
            if (mapped) {
                ctx.logits_ion.invalidate(0, logits_bytes);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), logits_bytes, 0);
                base_p = ctx.host_bf16_out.data();
            }
            for (const auto& sr : g.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, M - 1u);
                const uint16_t* row_p = base_p + static_cast<size_t>(r) * g.vocab_size;
                uint32_t best = argmax_bf16_neon(row_p, g.vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                float max_l = bf16_to_f32(row_p[best]);
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
        } else {
            ctx.host_f32_out.resize(total_elems);
            if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
                ctx.logits_ion.invalidate(0, logits_bytes);
                bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), ctx.host_f32_out.data(), total_elems);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), logits_bytes, 0);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
            }
            write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), true);
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // GENERAL PATH 2: Prefill / Long-Context QSA (>2K Decode & Prefill) / Continuous Batching!
    //   Supports arbitrary M >= 1, full QSA Lightning Indexer + indexed sparse KV gather,
    //   PLE N-gram + Dilated Conv1d, GDN WY chunkwise prefill, and bucketed Sparse MoE!
    // ========================================================================
    if (!use_qsa_sparse) {
        std::vector<float> hmask(static_cast<size_t>(M) * kv_bucket_full);
        build_exact_qsa_dense_mask(0u, M, kv_bucket_full, hmask.data());
        const size_t mb = hmask.size() * sizeof(float);
        ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(rlayout.mask_off + mb));
        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
            std::memcpy(static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + rlayout.mask_off, hmask.data(), mb);
            ctx.rope_mask_ion.flush(static_cast<size_t>(rlayout.mask_off), mb);
        } else {
            ctx.rope_mask_ion.upload(hmask.data(), mb, static_cast<size_t>(rlayout.mask_off));
        }
    }

    // Helper: direct-to-mapped-ION 4-thread parallel MoE wave assembly (matches Stage 4 PR #23!)
    const bool use_direct_mmap_moe = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const bool static_shexp_en = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
    const bool vec_s4 = (M >= 8u) && !env_flag("CV84X6_MOE_NO_VEC_SCATTER") && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZB");
    MultiCoreCmdBuffer moe_cmd(rt->topology());

    auto assemble_moe_wave = [&](int buf_slot,
                                 const MoeFfnPrefillConfig& wpc,
                                 const MoeRouteResult& route,
                                 MultiFullnetRequest& out_req) {
        auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
        auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];
        out_req = MultiFullnetRequest{};
        out_req.num_cores = nc;
        out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        if (use_direct_mmap_moe) {
            std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
            estimate_moe_ffn_prefill_bytes(wpc, route, bdc_cap, gdma_cap, nc);
            for (uint32_t c = 0; c < nc; ++c) {
                ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                moe_cmd.core(c).bind_external_buffers(
                    static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                    static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
            }
            emit_moe_ffn_prefill_4core(
                moe_cmd, wpc, route, /*finalize_in_workers=*/true,
                [&](uint32_t c, size_t b_sz, size_t g_sz) {
                    bdc_pool[c].flush(0, b_sz);
                    gdma_pool[c].flush(0, g_sz);
                });
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = moe_cmd.core(c).bdc_size();
                const size_t g_sz = moe_cmd.core(c).gdma_size();
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(moe_cmd.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(moe_cmd.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
                moe_cmd.core(c).unbind_external_buffers();
            }
        } else {
            for (uint32_t c = 0; c < nc; ++c) moe_cmd.core(c).unbind_external_buffers();
            moe_cmd.reset();
            emit_moe_ffn_prefill_4core(moe_cmd, wpc, route, /*finalize_in_workers=*/true);
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = moe_cmd.core(c).bdc_size();
                const size_t g_sz = moe_cmd.core(c).gdma_size();
                ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
                ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
                bdc_pool[c].upload(moe_cmd.core(c).bdc_data(), b_sz, 0);
                gdma_pool[c].upload(moe_cmd.core(c).gdma_data(), g_sz, 0);
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(moe_cmd.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(moe_cmd.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
            }
        }
    };

    // HC and recurrent layers do not depend on attention visibility. Share
    // their exact command stream across dense buckets and sparse prefill.
    const bool gdn_fp32_p = env_flag("CV84X6_GDN_FP32_STATE");
    auto gdn_key = [&](size_t i) {
        return Cv84x6BackendContext::SparseKey{
            g.structural_hash, i, M, gdn_n_seqs, gdn_conv4_slot_bytes, gdn_rec_slot_bytes,
            gdn_conv4_layer_offs[i], gdn_fp32_p, q4_base};
    };
    auto emit_hc_prefix = [&](MultiCoreCmdBuffer& cmd, size_t i) {
        const auto& l = g.layers[i];
        uint16_t msg = 0x18;
        const bool fuse_prev = (i > 0u && !l.ple.active);
        if (fuse_prev) {
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = g.hidden_size;
            cc.hc_mult = g.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = q4_base + q4.hc_res;
            cc.offset_block_out = nlayout.hidden;
            cc.offset_inject = q4_base + q4.hc_inj;
            cc.offset_res_out = q4_base + q4.hc_res;
            cc.fuse_next_rmsnorm = true;
            cc.next_rms_eps = l.hc_attn.rms_eps;
            cc.tag_next_norm_w = kTagLayerWeights;
            cc.offset_next_norm_w = wbuf0->offset_of(l.hc_attn.w_norm);
            cc.offset_next_xn = q4_base + q4.hc_xn;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = msg++;
            emit_hc_combine_4core(cmd, cc);
        }
        HcMixConfig mc;
        mc.M = M;
        mc.has_inject = true;
        mc.skip_grouped_rmsnorm = fuse_prev;
        mc.tag_act = kTagActNeuron;
        mc.offset_res_hc = q4_base + q4.hc_res;
        mc.offset_xn = q4_base + q4.hc_xn;
        mc.offset_lo = q4_base + q4.hc_lo;
        mc.offset_gate = q4_base + q4.hc_gate;
        mc.offset_mixed = nlayout.norm;
        mc.offset_inject = q4_base + q4.hc_inj;
        mc.emit_end_barrier = true;
        mc.base_msg_id = msg;
        bind_hc_mix_weights(l.hc_attn, wbuf0, mc);
        emit_hc_mix_4core(cmd, mc);
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));

        return msg;
    };
    auto emit_gdn = [&](MultiCoreCmdBuffer& cmd, size_t i) {
        const auto& l = g.layers[i];
        uint16_t msg = emit_hc_prefix(cmd, i);
        emit_qwen4_gdn_attn_4core(cmd, l, M, g.hidden_size, nlayout, wbuf0, rec_buf,
                                  aux.layers[i], gdn_conv4_layer_offs[i],
                                  gdn_n_seqs, gdn_conv4_slot_bytes, gdn_rec_slot_bytes, msg);
        emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, nlayout, q4, q4_base,
                                             wbuf0, aux, /*emit_wo=*/false, msg);
    };
    // Cached Prefill Fast Path: caches all 40 Attn+HC+GDN/FA+Router & Static SharedExp cmds
    // (built in 4 parallel ARM threads on first miss -> 0 ms Attn JIT on repeats!) and chains
    // SharedExp -> Wave 0 -> Wave 1 -> Next Attn directly on the TPU coprocessor FIFO ring!
    const bool linear_write = all_same_stream && fa_kv_write_runs.size() == 1u &&
        fa_kv_write_runs[0].tok_start == 0u && fa_kv_write_runs[0].tok_len == M;
    bool equal_multistream_write = false;
    if (!all_same_stream && gdn_n_seqs >= 2u && gdn_n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
        (M % gdn_n_seqs) == 0u) {
        const uint32_t n_tps = M / gdn_n_seqs;
        equal_multistream_write = true;
        for (uint32_t s = 0; s < gdn_n_seqs && equal_multistream_write; ++s) {
            const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps]);
            if ((cell0 % max_seq) + n_tps > max_seq) {
                equal_multistream_write = false;
                break;
            }
            for (uint32_t t = 1u; t < n_tps; ++t) {
                if (static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps + t]) != cell0 + t) {
                    equal_multistream_write = false;
                    break;
                }
            }
        }
    }
    auto shexp_key = [&](size_t i) {
        return Cv84x6BackendContext::SparseKey{
            g.structural_hash, i, M, nlayout.norm, moe_base + mscratch.shexp_swiglu,
            moe_base + mscratch.shexp_out, moe_base + mscratch.shexp_gate_f, 0x53484558ULL};
    };
    const bool can_cache_prefill = (linear_write || equal_multistream_write) && !use_qsa_sparse;
    if (can_cache_prefill) {
        const uint64_t pkey = g.structural_hash ^
                              (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                              (static_cast<uint64_t>(kv_bucket_full) * 0x517cc1b727220a95ULL) ^
                              (static_cast<uint64_t>(gdn_n_seqs) << 42) ^
                              (static_cast<uint64_t>(rlayout.mask_off) << 20) ^
                              (static_cast<uint64_t>(gdn_fp32_p ? 1u : 0u) << 57) ^
                              (static_cast<uint64_t>(static_shexp_en ? 1u : 0u) << 58) ^
                              (static_cast<uint64_t>(equal_multistream_write ? 1u : 0u) << 59) ^
                              0x51573450ULL;
        CachedMoePrefillAttnPlan* pplan = nullptr;
        auto pit = ctx.moe_prefill_plans.find(pkey);
        if (pit != ctx.moe_prefill_plans.end()) {
            pplan = &pit->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_prefill_plans.size() >= Cv84x6BackendContext::kMaxPrefillPlans &&
                !ctx.moe_prefill_lru.empty()) {
                uint64_t ev = ctx.moe_prefill_lru.front();
                ctx.moe_prefill_lru.pop_front();
                ctx.moe_prefill_plans.erase(ev);
            }
            CachedMoePrefillAttnPlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.chunk_M = M;
            built.kv_bucket = kv_bucket_full;
            built.max_experts = max_experts;
            built.attn_router_cmds.resize(n_layers);
            built.shexp_cmds.resize(n_layers);

            // 1. HcInit cmd
            {
                MultiCoreCmdBuffer cmd(rt->topology());
                HcInitConfig ic;
                ic.M = M;
                ic.hidden_size = g.hidden_size;
                ic.hc_mult = g.hc_mult;
                ic.tag_input = kTagActNeuron;
                ic.offset_input = nlayout.hidden;
                ic.tag_output = kTagActNeuron;
                ic.offset_output = q4_base + q4.hc_res;
                ic.emit_end_barrier = true;
                ic.barrier_msg_id = 0x18;
                emit_hc_init_4core(cmd, ic);
                cmd.finalize();
                built.q4_hc_init_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
            }
            // 2. Last HcCombine_ffn cmd
            {
                MultiCoreCmdBuffer cmd(rt->topology());
                HcCombineConfig cc;
                cc.M = M;
                cc.hidden_size = g.hidden_size;
                cc.hc_mult = g.hc_mult;
                cc.tag_act = kTagActNeuron;
                cc.offset_res_hc = q4_base + q4.hc_res;
                cc.offset_block_out = nlayout.hidden;
                cc.offset_inject = q4_base + q4.hc_inj;
                cc.offset_res_out = q4_base + q4.hc_res;
                cc.fuse_next_rmsnorm = false;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = 0x18;
                emit_hc_combine_4core(cmd, cc);
                cmd.finalize();
                built.q4_last_combine_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
            }
            // 3. Optional PLE cmd (with preceding HcCombine_ffn if ple_idx > 0)
            for (size_t i = 0; i < n_layers; ++i) {
                if (!g.layers[i].ple.active) continue;
                const auto& l = g.layers[i];
                MultiCoreCmdBuffer cmd(rt->topology());
                uint16_t pmsg = 0x18;
                if (i > 0u) {
                    HcCombineConfig cc;
                    cc.M = M;
                    cc.hidden_size = g.hidden_size;
                    cc.hc_mult = g.hc_mult;
                    cc.tag_act = kTagActNeuron;
                    cc.offset_res_hc = q4_base + q4.hc_res;
                    cc.offset_block_out = nlayout.hidden;
                    cc.offset_inject = q4_base + q4.hc_inj;
                    cc.offset_res_out = q4_base + q4.hc_res;
                    cc.fuse_next_rmsnorm = false;
                    cc.emit_end_barrier = true;
                    cc.barrier_msg_id = pmsg++;
                    emit_hc_combine_4core(cmd, cc);
                }
                PleLayerConfig pc;
                pc.M = M;
                pc.hidden_size = g.hidden_size;
                pc.hc_mult = g.hc_mult;
                pc.ple_emb_dim = ple_emb_dim;
                pc.conv_kernel = l.ple.conv_kernel;
                pc.conv_dilation = l.ple.conv_dilation;
                pc.rms_eps = l.ple.rms_eps;
                pc.n_seqs = gdn_n_seqs;
                pc.conv_state_slot_stride = ple_conv_slot_bytes;
                pc.kv_weights_are_bf16 = (l.ple.ple_key->type == GGML_TYPE_BF16);
                pc.tag_act = kTagActNeuron;
                pc.offset_ple_emb = q4_base + q4.ple_emb;
                pc.offset_res_hc = q4_base + q4.hc_res;
                pc.offset_key = q4_base + q4.hc_gate;
                pc.offset_value = nlayout.norm;
                pc.offset_conv_buf = q4_base + q4.ple_cbuf;
                pc.tag_weights = kTagLayerWeights;
                if (pc.kv_weights_are_bf16) {
                    pc.offset_w_key = wbuf0->offset_of(l.ple.ple_key);
                    pc.offset_w_value = wbuf0->offset_of(l.ple.ple_value);
                } else {
                    Cv84x6BufferContext* tb = nullptr;
                    RepackedTensorInfo mk, mv;
                    if (!resolve_weight_meta(l.ple.ple_key, tb, mk) ||
                        !resolve_weight_meta(l.ple.ple_value, tb, mv)) {
                        throw std::runtime_error("cv84x6-qwen4: missing ple_key/ple_value meta");
                    }
                    pc.key_bits = mk.weight_bits;
                    pc.key_sym_zp = mk.sym_zp_bf16;
                    pc.val_bits = mv.weight_bits;
                    pc.val_sym_zp = mv.sym_zp_bf16;
                    pc.group_size = mk.group_size;
                    pc.offset_w_key = mk.w_offset;
                    pc.offset_q_key = mk.q_offset;
                    pc.offset_w_value = mv.w_offset;
                    pc.offset_q_value = mv.q_offset;
                }
                pc.offset_norm_key = wbuf0->offset_of(l.ple.ple_norm_key);
                pc.offset_norm_query = wbuf0->offset_of(l.ple.ple_norm_query);
                pc.offset_norm_conv = wbuf0->offset_of(l.ple.ple_norm_conv);
                pc.tag_conv_w = 13u;
                pc.offset_conv_w = aux.layers[i].ple_conv_w_off;
                pc.tag_conv_state = kTagGdnConvState;
                pc.offset_conv_state = 0;
                pc.emit_end_barrier = true;
                pc.base_msg_id = pmsg;
                emit_ple_layer_4core(cmd, pc);
                cmd.finalize();
                built.q4_ple_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
                break;
            }

            // Pin shared programs for the lifetime of this plan, including after LRU eviction.
            built.q4_gdn_cmds.resize(n_layers);
            std::vector<MultiCoreCmdBuffer> attn_bufs;
            std::vector<MultiCoreCmdBuffer> sh_bufs;
            attn_bufs.reserve(n_layers);
            sh_bufs.reserve(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                if (g.layers[i].is_gdn) built.q4_gdn_cmds[i] = ctx.sparse_gdn_plans.find(gdn_key(i));
                if (static_shexp_en && moe_w[i].has_shared) {
                    built.shexp_cmds[i] = ctx.sparse_shexp_plans.find(shexp_key(i));
                }
                attn_bufs.emplace_back(rt->topology());
                sh_bufs.emplace_back(rt->topology());
            }
            // Contiguous ranges spread periodic FA layers across workers.
            g_thread_pool().parallel_for(n_layers, 1u, [&](size_t first, size_t last) {
                for (size_t i = first; i < last; ++i) {
                    const auto& l = g.layers[i];
                    const auto& mw = moe_w[i];
                    auto& cmd = attn_bufs[i];
                    if (l.is_gdn) {
                        if (!built.q4_gdn_cmds[i]) {
                            emit_gdn(cmd, i);
                            cmd.finalize();
                        }
                    } else {
                        uint16_t msg = emit_hc_prefix(cmd, i);
                        if (l.qsa.active) {
                            if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                                Bf16MatMulConfig mk;
                                mk.M = M; mk.K = g.hidden_size; mk.N = l.qsa.idx_head_dim;
                                mk.tag_input = kTagActNeuron; mk.offset_input = nlayout.norm;
                                mk.tag_output = kTagActNeuron; mk.offset_output = q4_base + q4.qsa_kraw;
                                mk.tag_weight = kTagLayerWeights; mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                                mk.emit_barriers = false;
                                emit_bf16_matmul_4core(cmd, mk);
                            } else {
                                Cv84x6BufferContext* tb = nullptr;
                                RepackedTensorInfo mk_m;
                                if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                    throw std::runtime_error("cv84x6-qwen4: missing indexer k_proj meta");
                                }
                                Dq2MatMulConfig mk;
                                mk.M = M; mk.K = g.hidden_size; mk.N = l.qsa.idx_head_dim;
                                mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                                mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                                mk.tag_input = kTagActNeuron; mk.offset_input = nlayout.norm;
                                mk.tag_output = kTagActNeuron; mk.offset_output = q4_base + q4.qsa_kraw;
                                mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                                mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                                mk.emit_barriers = false;
                                emit_dq2_matmul_4core(cmd, mk);
                            }
                        }
                        emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, nlayout, msg);
                        GqaAttentionConfig ac;
                        ac.M = M;
                        ac.kv_bucket = kv_bucket_full;
                        ac.max_seq = max_seq;
                        ac.n_heads = l.n_heads;
                        ac.n_kv_heads = l.n_kv_heads;
                        ac.head_dim = l.head_dim;
                        ac.rotary_dim = rotary_dim;
                        ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                        ac.attn_scale = l.attn_scale;
                        ac.has_qk_norm = (l.q_norm_w != nullptr);
                        ac.attn_output_gate = l.attn_output_gate;
                        ac.rms_eps = l.qk_norm_eps;
                        if (equal_multistream_write) {
                            ac.n_streams = gdn_n_seqs;
                            ac.per_stream_kv_read = true;
                            ac.per_token_kv_write = true;
                            for (uint32_t s = 0; s < gdn_n_seqs; ++s) {
                                ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                                ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                            }
                        } else {
                            // Tag-shifted write: kTagKvKWrite/kTagKvVWrite shifted by kv_pos_start * head_dim * 2!
                            ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
                        }
                        ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                        if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                        ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = kv_buf->offset_of(l.v_cache);
                        ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = kv_buf->offset_of(l.v_cache);
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = rlayout.cos_off;
                        ac.offset_rope_sin = rlayout.sin_off;
                        ac.offset_attn_mask = rlayout.mask_off;
                        ac.emit_end_barrier = true;
                        if (ac.can_shard_queries(cmd.num_cores())) ac.kv_ready_msg_id = msg++;
                        ac.barrier_msg_id = msg++;
                        emit_gqa_attention_4core(cmd, ac);
                        emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, msg);
                        cmd.finalize();
                    }

                    if (static_shexp_en && mw.has_shared && !built.shexp_cmds[i]) {
                        const auto sc = shared_expert_config(g, i, mw, M, nlayout, mscratch);
                        emit_moe_shared_expert_prefill_4core(sh_bufs[i], sc);
                        sh_bufs[i].finalize();
                    }
                }
            }, detail::WorkerPool::host_workers());
            for (size_t i = 0; i < n_layers; ++i) {
                if (g.layers[i].is_gdn) {
                    if (!built.q4_gdn_cmds[i]) {
                        built.q4_gdn_cmds[i] = cache_program(ctx.sparse_gdn_plans, gdn_key(i), attn_bufs[i]);
                    }
                } else {
                    built.attn_router_cmds[i] = detail::StaticProgram::share(*rt, attn_bufs[i], ctx.opt_mmap_ion);
                }
                if (static_shexp_en && moe_w[i].has_shared && !built.shexp_cmds[i]) {
                    built.shexp_cmds[i] = cache_program(ctx.sparse_shexp_plans, shexp_key(i), sh_bufs[i]);
                }
            }
            auto ins = ctx.moe_prefill_plans.emplace(pkey, std::move(built));
            ctx.moe_prefill_lru.push_back(pkey);
            pplan = &ins.first->second;
        }

        const uint64_t kv_w_shift_p = linear_write ? (fa_kv_write_runs[0].cell_offset * head_dim * 2ULL) : 0ULL;
        const uint32_t ms_tps = equal_multistream_write ? (M / gdn_n_seqs) : 0u;
        auto make_cached_attn_req = [&](size_t idx) {
            MultiFullnetRequest req;
            req.num_cores = nc;
            const bool is_g = g.layers[idx].is_gdn;
            if (is_g) req = pplan->q4_gdn_cmds[idx]->request;
            else pplan->attn_router_cmds[idx]->fill_request(req);
            if (!is_g && equal_multistream_write) {
                req.inputs = make_base_inputs(false, false, false, true, false);
                for (uint32_t s = 0; s < gdn_n_seqs; ++s) {
                    const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * ms_tps]);
                    const uint64_t s_off = (cell0 / max_seq) * kv_stream_bytes;
                    const uint64_t local_c = cell0 % max_seq;
                    req.inputs.push_back({kv_buf->base_addr + s_off,
                                          make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    req.inputs.push_back({kv_buf->base_addr + s_off + local_c * head_dim * 2ULL,
                                          make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else {
                req.inputs = make_base_inputs(!is_g, is_g, false, true, false, kv_w_shift_p);
            }
            return req;
        };

        // Kick off HcInit (+ optional PLE if layer 0) + Layer 0 Attn+Router on TPU coprocessor FIFO!
        {
            MultiFullnetRequest hreq;
            hreq.num_cores = nc;
            pplan->q4_hc_init_cmd.fill_request(hreq);
            hreq.inputs = make_base_inputs(false, false, false, false, false);
            rt->launch_async(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (g.layers[0].ple.active && pplan->q4_ple_cmd.storage.valid()) {
                MultiFullnetRequest preq;
                preq.num_cores = nc;
                pplan->q4_ple_cmd.fill_request(preq);
                preq.inputs = make_base_inputs(false, false, true, false, false);
                rt->launch_async(preq);
                ctx.stats.multi_fullnet_launches++;
            }
            rt->launch_sync(make_cached_attn_req(0u));
            ctx.stats.multi_fullnet_launches++;
        }

        std::vector<float> rscores(static_cast<size_t>(M) * max_experts);
        std::vector<uint16_t> k_raw_h;
        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l = g.layers[i];
            const auto& mw = moe_w[i];

            // Update host QSA mirror right after FA layer i finishes!
            if (!l.is_gdn && l.qsa.active) {
                k_raw_h.resize(static_cast<size_t>(M) * idx_head_dim);
                const size_t kb = k_raw_h.size() * sizeof(uint16_t);
                if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                    ctx.neuron_ion.invalidate(static_cast<size_t>(q4_base + q4.qsa_kraw), kb);
                    std::memcpy(k_raw_h.data(),
                                static_cast<const uint8_t*>(ctx.neuron_ion.map()) + q4_base + q4.qsa_kraw, kb);
                } else {
                    ctx.neuron_ion.download(k_raw_h.data(), kb, static_cast<size_t>(q4_base + q4.qsa_kraw));
                }
                ctx.qsa_idx_mirrors[l.qsa.idx_cache].last_pool_cells.clear();
                update_qsa_idx_cache_layer(ctx, l, M, max_seq, n_kv_streams,
                                           k_raw_h.data(), host_idx_k_idxs.data(),
                                           host_new_pool_idxs.data(), host_new_pool_rep.data(),
                                           host_new_pool_pos.data(), n_new_pools, ctx.qsa_rope_table);
            }

            // 1. Launch static SharedExp_i IMMEDIATELY (overlaps NPU SharedExp with CPU routing + Wave 0 JIT!)
            const bool launched_sh = static_shexp_en && mw.has_shared && pplan->shexp_cmds[i];
            if (launched_sh) {
                MultiFullnetRequest sreq;
                sreq.num_cores = nc;
                pplan->shexp_cmds[i]->fill_request(sreq);
                sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                rt->launch_async(sreq);
                ctx.stats.multi_fullnet_launches++;
            }

            // 2. Host Top-K routing + bucketing
            const float* scores_ptr = nullptr;
            const size_t rb = static_cast<size_t>(M) * l.moe.n_experts * sizeof(float);
            if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
                ctx.router_ion.invalidate(0, rb);
                scores_ptr = static_cast<const float*>(ctx.router_ion.map());
            } else {
                ctx.router_ion.download(rscores.data(), rb, 0);
                scores_ptr = rscores.data();
            }
            MoeRoutingParams rp;
            rp.n_experts = l.moe.n_experts;
            rp.top_k = l.moe.top_k;
            rp.gating_func = l.moe.gating_func;
            rp.normalize_weights = l.moe.normalize_weights;
            rp.norm_eps = l.moe.norm_eps;
            rp.clamp_min = l.moe.clamp_min;
            rp.weights_scale = l.moe.weights_scale;
            const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                       rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_p = aux.layers[i].exp_probs_b_host.empty()
                                      ? nullptr
                                      : aux.layers[i].exp_probs_b_host.data();
            MoeRouteResult route = moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);

            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_bits = mw.up_bits;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_bits = mw.down_bits;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
            pc.base_up_w   = mw.up_w;   pc.base_up_q   = mw.up_q;   pc.stride_up   = mw.stride_up;
            pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w   = mw.sh_up_w;   pc.offset_shexp_up_q   = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = nlayout.norm;
            pc.offset_hidden = nlayout.hidden;
            pc.offset_packed_in = moe_base + mscratch.packed_in;
            pc.offset_packed_swiglu = moe_base + mscratch.packed_swiglu;
            pc.offset_packed_out = moe_base + mscratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + mscratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + mscratch.shexp_gate_f;
            if (vec_s4) upload_moe_routes(ctx, route, moe_base, mscratch, pc);
            pc.emit_shared_expert = !launched_sh;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = false;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            auto queue_next_stage = [&](const MultiFullnetRequest& final_moe_req) {
                rt->launch_async(final_moe_req);
                ctx.stats.multi_fullnet_launches++;
                if (i + 1u < n_layers) {
                    if (g.layers[i + 1u].ple.active && pplan->q4_ple_cmd.storage.valid()) {
                        MultiFullnetRequest preq;
                        preq.num_cores = nc;
                        pplan->q4_ple_cmd.fill_request(preq);
                        preq.inputs = make_base_inputs(false, false, true, false, false);
                        rt->launch_async(preq);
                        ctx.stats.multi_fullnet_launches++;
                    }
                    rt->launch_sync(make_cached_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches++;
                } else {
                    MultiFullnetRequest lreq;
                    lreq.num_cores = nc;
                    pplan->q4_last_combine_cmd.fill_request(lreq);
                    lreq.inputs = make_base_inputs(false, false, false, false, false);
                    rt->launch_sync(lreq);
                    ctx.stats.multi_fullnet_launches++;
                }
            };

            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            if (do_wave_split) {
                const uint32_t split_idx = static_cast<uint32_t>(
                    std::max<size_t>(4u, route.buckets.size() / 3u));
                MoeFfnPrefillConfig w0 = pc;
                w0.bucket_begin = 0u;
                w0.bucket_end = split_idx;
                w0.emit_stage1_gather = true;
                w0.emit_stage4_scatter = false;
                MultiFullnetRequest req0;
                assemble_moe_wave(0, w0, route, req0);
                rt->launch_async(req0);
                ctx.stats.multi_fullnet_launches++;

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = split_idx;
                w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                w1.emit_stage1_gather = false;
                w1.emit_shared_expert = false;
                w1.emit_stage4_scatter = true;
                MultiFullnetRequest req1;
                assemble_moe_wave(1, w1, route, req1);
                queue_next_stage(req1);
            } else {
                MultiFullnetRequest mreq;
                assemble_moe_wave(static_cast<int>(i & 1u), pc, route, mreq);
                queue_next_stage(mreq);
            }
        }
    } else {
    // Sparse prefill or scattered multi-sequence KV writes.
    // Cache HcInit, PLE, LastCombine, and SharedExp across chunks and chain on TPU coprocessor FIFO.
    auto get_cached_aux = [&](const Cv84x6BackendContext::SparseKey& key, auto&& emit) -> ProgramPtr {
        auto prog = ctx.sparse_shexp_plans.find(key);
        if (!prog) {
            MultiCoreCmdBuffer cmd(rt->topology());
            emit(cmd);
            cmd.finalize();
            prog = cache_program(ctx.sparse_shexp_plans, key, cmd);
        }
        return prog;
    };
    const Cv84x6BackendContext::SparseKey hc_init_key{
        g.structural_hash, 0x50000000ULL, M, nlayout.hidden, q4_base + q4.hc_res};
    auto hc_init_prog = get_cached_aux(hc_init_key, [&](MultiCoreCmdBuffer& cmd) {
        HcInitConfig ic;
        ic.M = M;
        ic.hidden_size = g.hidden_size;
        ic.hc_mult = g.hc_mult;
        ic.tag_input = kTagActNeuron;
        ic.offset_input = nlayout.hidden;
        ic.tag_output = kTagActNeuron;
        ic.offset_output = q4_base + q4.hc_res;
        ic.emit_end_barrier = true;
        ic.barrier_msg_id = 0x18;
        emit_hc_init_4core(cmd, ic);
    });
    {
        auto req = hc_init_prog->request;
        req.inputs = make_base_inputs(false, false, false, false, false);
        // Safe to chain async when layer 0 uses cached/static commands (not ephemeral pool_slot 0).
        if (g.layers[0].is_gdn || linear_write) {
            rt->launch_async(req);
        } else {
            rt->launch_sync(req);
        }
        ctx.stats.multi_fullnet_launches++;
    }

    enum class SparseStage : uint64_t { Projection, Attention, Output };
    auto make_stage_key = [&](size_t layer_idx, SparseStage phase, uint32_t bucket) {
        const auto& sl = g.layers[layer_idx];
        return Cv84x6BackendContext::SparseKey{
            g.structural_hash, layer_idx, M, gdn_n_seqs, q4_base, static_cast<uint64_t>(phase), bucket, max_seq,
            kv_buf->offset_of(sl.k_cache), kv_buf->offset_of(sl.v_cache), rlayout.mask_off};
    };

    // Precompile any missing dense QSA Stage::Attention plans across all FA layers in parallel
    // so a new >4K bucket costs ~20ms (8 threads) instead of ~160ms serialized across 10 layers.
    const uint32_t dense_kv_cap = (M >= 64u) ? 16384u : 4096u;
    const bool dense_qsa_prefill =
        use_qsa_sparse && kv_bucket_full <= dense_kv_cap && !env_flag("CV84X6_NO_QSA_DENSE_MASK");
    if (dense_qsa_prefill) {
        std::vector<size_t> missing_fa;
        for (size_t li = 0; li < n_layers; ++li) {
            if (!g.layers[li].is_gdn &&
                !ctx.sparse_stage_plans.find(make_stage_key(li, SparseStage::Attention, kv_bucket_full))) {
                missing_fa.push_back(li);
            }
        }
        if (missing_fa.size() > 1u) {
            std::vector<MultiCoreCmdBuffer> att_bufs;
            att_bufs.reserve(missing_fa.size());
            for (size_t k = 0; k < missing_fa.size(); ++k) att_bufs.emplace_back(rt->topology());
            g_thread_pool().parallel_for(missing_fa.size(), 1u, [&](size_t pb, size_t pe) {
                for (size_t k = pb; k < pe; ++k) {
                    const size_t li = missing_fa[k];
                    const auto& sl = g.layers[li];
                    auto& cmd = att_bufs[k];
                    uint16_t smsg = 0x18;
                    GqaAttentionConfig ac;
                    ac.M = M;
                    ac.kv_bucket = kv_bucket_full;
                    ac.max_seq = max_seq;
                    ac.n_heads = sl.n_heads;
                    ac.n_kv_heads = sl.n_kv_heads;
                    ac.head_dim = sl.head_dim;
                    ac.rotary_dim = rotary_dim;
                    ac.rope_interleaved = (sl.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = sl.attn_scale;
                    ac.has_qk_norm = (sl.q_norm_w != nullptr);
                    ac.attn_output_gate = sl.attn_output_gate;
                    ac.rms_eps = sl.qk_norm_eps;
                    ac.skip_kv_write = true;
                    ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (sl.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(sl.q_norm_w);
                    if (sl.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(sl.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = kv_buf->offset_of(sl.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = kv_buf->offset_of(sl.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = rlayout.cos_off;
                    ac.offset_rope_sin = rlayout.sin_off;
                    ac.offset_attn_mask = rlayout.mask_off;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = smsg++;
                    emit_gqa_attention_4core(cmd, ac);
                    emit_qwen4_post_attn_to_router_4core(cmd, g, li, M, nlayout, q4, q4_base,
                                                         wbuf0, aux, /*emit_wo=*/true, smsg);
                    cmd.finalize();
                }
            }, detail::WorkerPool::host_workers());
            for (size_t k = 0; k < missing_fa.size(); ++k) {
                cache_program(ctx.sparse_stage_plans,
                              make_stage_key(missing_fa[k], SparseStage::Attention, kv_bucket_full),
                              att_bufs[k]);
            }
        }
    }

    std::vector<float> rscores_fallback;
    // Main layer loop (0 .. n_layers - 1)
    // Note: HcCombine_ffn of layer (i-1) is fused at the start of layer i (fusing next_rmsnorm when !l.ple.active!)
    // so MoE prefill runs 100% through 4-thread parallel direct-mapped-ION Wave-Split + Static SharedExp overlap!
    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        const auto& mw = moe_w[i];

        // A. Optional PLE layer (cached in sparse_shexp_plans, launched async before layer i's Attn!)
        ProgramPtr ple_keepalive;
        if (l.ple.active) {
            const Cv84x6BackendContext::SparseKey ple_key{
                g.structural_hash, 0x50000001ULL + i, M, gdn_n_seqs, ple_conv_slot_bytes,
                q4_base + q4.ple_emb, q4_base + q4.hc_res, nlayout.norm};
            ple_keepalive = get_cached_aux(ple_key, [&](MultiCoreCmdBuffer& cmd) {
                uint16_t pmsg = 0x18;
                if (i > 0u) {
                    HcCombineConfig cc;
                    cc.M = M;
                    cc.hidden_size = g.hidden_size;
                    cc.hc_mult = g.hc_mult;
                    cc.tag_act = kTagActNeuron;
                    cc.offset_res_hc = q4_base + q4.hc_res;
                    cc.offset_block_out = nlayout.hidden;
                    cc.offset_inject = q4_base + q4.hc_inj;
                    cc.offset_res_out = q4_base + q4.hc_res;
                    cc.fuse_next_rmsnorm = false;
                    cc.emit_end_barrier = true;
                    cc.barrier_msg_id = pmsg++;
                    emit_hc_combine_4core(cmd, cc);
                }
                PleLayerConfig pc;
                pc.M = M;
                pc.hidden_size = g.hidden_size;
                pc.hc_mult = g.hc_mult;
                pc.ple_emb_dim = ple_emb_dim;
                pc.conv_kernel = l.ple.conv_kernel;
                pc.conv_dilation = l.ple.conv_dilation;
                pc.rms_eps = l.ple.rms_eps;
                pc.n_seqs = gdn_n_seqs;
                pc.conv_state_slot_stride = ple_conv_slot_bytes;
                pc.kv_weights_are_bf16 = (l.ple.ple_key->type == GGML_TYPE_BF16);
                pc.tag_act = kTagActNeuron;
                pc.offset_ple_emb = q4_base + q4.ple_emb;
                pc.offset_res_hc = q4_base + q4.hc_res;
                pc.offset_key = q4_base + q4.hc_gate;
                pc.offset_value = nlayout.norm;
                pc.offset_conv_buf = q4_base + q4.ple_cbuf;
                pc.tag_weights = kTagLayerWeights;
                if (pc.kv_weights_are_bf16) {
                    pc.offset_w_key = wbuf0->offset_of(l.ple.ple_key);
                    pc.offset_w_value = wbuf0->offset_of(l.ple.ple_value);
                } else {
                    Cv84x6BufferContext* tb = nullptr;
                    RepackedTensorInfo mk, mv;
                    if (!resolve_weight_meta(l.ple.ple_key, tb, mk) ||
                        !resolve_weight_meta(l.ple.ple_value, tb, mv)) {
                        throw std::runtime_error("cv84x6-qwen4: missing ple_key/ple_value meta");
                    }
                    pc.key_bits = mk.weight_bits;
                    pc.key_sym_zp = mk.sym_zp_bf16;
                    pc.val_bits = mv.weight_bits;
                    pc.val_sym_zp = mv.sym_zp_bf16;
                    pc.group_size = mk.group_size;
                    pc.offset_w_key = mk.w_offset;
                    pc.offset_q_key = mk.q_offset;
                    pc.offset_w_value = mv.w_offset;
                    pc.offset_q_value = mv.q_offset;
                }
                pc.offset_norm_key = wbuf0->offset_of(l.ple.ple_norm_key);
                pc.offset_norm_query = wbuf0->offset_of(l.ple.ple_norm_query);
                pc.offset_norm_conv = wbuf0->offset_of(l.ple.ple_norm_conv);
                pc.tag_conv_w = 13u;
                pc.offset_conv_w = aux.layers[i].ple_conv_w_off;
                pc.tag_conv_state = kTagGdnConvState;
                pc.offset_conv_state = 0;
                pc.emit_end_barrier = true;
                pc.base_msg_id = pmsg;
                emit_ple_layer_4core(cmd, pc);
            });
            auto preq = ple_keepalive->request;
            preq.inputs = make_base_inputs(false, false, true, false, false);
            if (l.is_gdn || linear_write) {
                rt->launch_async(preq);
            } else {
                rt->launch_sync(preq);
            }
            ctx.stats.multi_fullnet_launches++;
        }

        // B. [Fused HcCombine_ffn(i-1) + next_rmsnorm] + HcMix_attn + Attention + HcCombine_attn + HcMix_ffn + Router
        if (l.is_gdn) {
            run_sparse_plan(ctx.sparse_gdn_plans, gdn_key(i), make_base_inputs(false, true, false, true, false),
                            [&](MultiCoreCmdBuffer& cmd) { emit_gdn(cmd, i); });
        } else {
            // Step B1: bind linear KV writes by address; scattered writes retain
            // their explicit runs and bypass the cache.
            using Stage = SparseStage;
            auto stage_key = [&](Stage phase, uint32_t bucket) {
                return make_stage_key(i, phase, bucket);
            };
            {
                GqaAttentionConfig ac;
                std::vector<TensorBinding> fa_inputs;
                if (all_same_stream) {
                    ac.kv_write_runs = linear_write ? std::vector<KvWriteRun>{{0u, M, 0u}} : fa_kv_write_runs;
                    const uint64_t shift = linear_write ? fa_kv_write_runs[0].cell_offset * head_dim * 2ULL : 0;
                    fa_inputs = make_base_inputs(true, false, false, !use_qsa_sparse, false, shift);
                } else {
                    // Multi-stream Continuous Batching (B <= 8 equal-length streams, e.g. llama-server -np 4)
                    if (gdn_n_seqs == 0u || gdn_n_seqs > GqaAttentionConfig::kMaxTagStreams ||
                        (M % gdn_n_seqs) != 0u) {
                        return GGML_STATUS_FAILED;
                    }
                    const uint32_t n_tps = M / gdn_n_seqs;
                    fa_inputs = make_base_inputs(false, false, false, !use_qsa_sparse, false);
                    ac.n_streams = gdn_n_seqs;
                    ac.per_stream_kv_read = true;
                    ac.per_token_kv_write = true;
                    for (uint32_t s = 0; s < gdn_n_seqs; ++s) {
                        const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps]);
                        const uint32_t strm_s = static_cast<uint32_t>(cell0 / max_seq);
                        const uint32_t local_c = static_cast<uint32_t>(cell0 % max_seq);
                        for (uint32_t t = 1u; t < n_tps; ++t) {
                            if (static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps + t]) != cell0 + t) {
                                return GGML_STATUS_FAILED;
                            }
                        }
                        ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                        ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                        const uint64_t s_off = static_cast<uint64_t>(strm_s) * kv_stream_bytes;
                        fa_inputs.push_back({kv_buf->base_addr + s_off,
                                             make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        fa_inputs.push_back({kv_buf->base_addr + s_off + static_cast<uint64_t>(local_c) * l.head_dim * 2ULL,
                                             make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                }
                auto emit_projection = [&](MultiCoreCmdBuffer& cmd) {
                    uint16_t msg = emit_hc_prefix(cmd, i);

                    if (l.qsa.active) {
                        if (use_qsa_sparse) {
                            QsaIndexerPrepConfig qc;
                            qc.M = M;
                            qc.hidden_size = g.hidden_size;
                            qc.idx_n_heads = l.qsa.idx_n_heads;
                            qc.idx_head_dim = l.qsa.idx_head_dim;
                            qc.rotary_dim = rotary_dim;
                            qc.rope_interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
                            qc.rms_eps = l.qsa.qk_norm_eps;
                            qc.weights_are_bf16 = (l.qsa.index_q_proj->type == GGML_TYPE_BF16 &&
                                                   l.qsa.index_k_proj->type == GGML_TYPE_BF16);
                            qc.tag_act = kTagActNeuron;
                            qc.offset_input = nlayout.norm;
                            qc.offset_q_idx = q4_base + q4.qsa_qidx;
                            qc.offset_k_raw = q4_base + q4.qsa_kraw;
                            qc.tag_weights = kTagLayerWeights;
                            if (qc.weights_are_bf16) {
                                qc.offset_q_proj_w = wbuf0->offset_of(l.qsa.index_q_proj);
                                qc.offset_k_proj_w = wbuf0->offset_of(l.qsa.index_k_proj);
                            } else {
                                Cv84x6BufferContext* tb = nullptr;
                                RepackedTensorInfo mq, mk;
                                if (!resolve_weight_meta(l.qsa.index_q_proj, tb, mq) ||
                                    !resolve_weight_meta(l.qsa.index_k_proj, tb, mk)) {
                                    throw std::runtime_error("cv84x6-qwen4: missing indexer q/k proj meta");
                                }
                                qc.q_bits = mq.weight_bits;
                                qc.q_sym_zp = mq.sym_zp_bf16;
                                qc.k_bits = mk.weight_bits;
                                qc.k_sym_zp = mk.sym_zp_bf16;
                                qc.group_size = mq.group_size;
                                qc.offset_q_proj_w = mq.w_offset;
                                qc.offset_q_proj_q = mq.q_offset;
                                qc.offset_k_proj_w = mk.w_offset;
                                qc.offset_k_proj_q = mk.q_offset;
                            }
                            qc.offset_q_norm_w = wbuf0->offset_of(l.qsa.index_q_norm);
                            qc.tag_rope = kTagRopeMask;
                            qc.offset_rope_cos = rlayout.cos_off;
                            qc.offset_rope_sin = rlayout.sin_off;
                            qc.emit_end_barrier = true;
                            qc.base_msg_id = msg;
                            emit_qsa_indexer_prep_4core(cmd, qc);
                            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 3u) & 0x3Fu));
                        } else if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                            Bf16MatMulConfig mk;
                            mk.M = M;
                            mk.K = g.hidden_size;
                            mk.N = l.qsa.idx_head_dim;
                            mk.tag_input = kTagActNeuron;
                            mk.offset_input = nlayout.norm;
                            mk.tag_output = kTagActNeuron;
                            mk.offset_output = q4_base + q4.qsa_kraw;
                            mk.tag_weight = kTagLayerWeights;
                            mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                            mk.emit_barriers = false;
                            emit_bf16_matmul_4core(cmd, mk);
                        } else {
                            Cv84x6BufferContext* tb = nullptr;
                            RepackedTensorInfo mk_m;
                            if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                throw std::runtime_error("cv84x6-qwen4: missing indexer k_proj meta");
                            }
                            Dq2MatMulConfig mk;
                            mk.M = M;
                            mk.K = g.hidden_size;
                            mk.N = l.qsa.idx_head_dim;
                            mk.group_size = mk_m.group_size;
                            mk.weight_bits = mk_m.weight_bits;
                            mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                            mk.tag_input = kTagActNeuron;
                            mk.offset_input = nlayout.norm;
                            mk.tag_output = kTagActNeuron;
                            mk.offset_output = q4_base + q4.qsa_kraw;
                            mk.tag_weight = kTagLayerWeights;
                            mk.tag_scale_zp = kTagLayerWeights;
                            mk.offset_weight = mk_m.w_offset;
                            mk.offset_scale_zp = mk_m.q_offset;
                            mk.emit_barriers = false;
                            emit_dq2_matmul_4core(cmd, mk);
                        }
                    }

                    emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, nlayout, msg);
                    ac.M = M;
                    // KV-write-only programs never read the growing archive.
                    ac.kv_bucket = use_qsa_sparse ? 64u : kv_bucket_full;
                    ac.max_seq = max_seq;
                    ac.n_heads = l.n_heads;
                    ac.n_kv_heads = l.n_kv_heads;
                    ac.head_dim = l.head_dim;
                    ac.rotary_dim = rotary_dim;
                    ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = l.attn_scale;
                    ac.has_qk_norm = (l.q_norm_w != nullptr);
                    ac.attn_output_gate = l.attn_output_gate;
                    ac.rms_eps = l.qk_norm_eps;
                    ac.kv_write_only = use_qsa_sparse;
                    ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                    if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = kv_buf->offset_of(l.v_cache);
                    ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = kv_buf->offset_of(l.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = rlayout.cos_off;
                    ac.offset_rope_sin = rlayout.sin_off;
                    ac.offset_attn_mask = rlayout.mask_off;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = msg++;

                    emit_gqa_attention_4core(cmd, ac);

                    if (!use_qsa_sparse) {
                        emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, msg);
                    }
                };
                if (linear_write) {
                    run_sparse_plan(ctx.sparse_stage_plans, stage_key(Stage::Projection, 0), fa_inputs, emit_projection);
                } else {
                    MultiCoreCmdBuffer cmd(rt->topology());
                    emit_projection(cmd);
                    launch_ephemeral_cmd(cmd, fa_inputs, 0);
                }
            }

            // Step B2: Update host QSA idx_cache mirror with k_raw + new_pool_idxs
            if (l.qsa.active) {
                std::vector<uint16_t> k_raw_h(static_cast<size_t>(M) * idx_head_dim);
                const size_t kb = k_raw_h.size() * sizeof(uint16_t);
                if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                    ctx.neuron_ion.invalidate(static_cast<size_t>(q4_base + q4.qsa_kraw), kb);
                    std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(ctx.neuron_ion.map()) + q4_base + q4.qsa_kraw, kb);
                } else {
                    ctx.neuron_ion.download(k_raw_h.data(), kb, static_cast<size_t>(q4_base + q4.qsa_kraw));
                }
                ctx.qsa_idx_mirrors[l.qsa.idx_cache].last_pool_cells.clear();
                update_qsa_idx_cache_layer(ctx, l, M, max_seq, n_kv_streams,
                                           k_raw_h.data(), host_idx_k_idxs.data(),
                                           host_new_pool_idxs.data(), host_new_pool_rep.data(),
                                           host_new_pool_pos.data(), n_new_pools, ctx.qsa_rope_table);
            }

            // Step B3 (Long Context > 2K): 4-core NPU Lightning Indexer + O(1) Sparse KV Gather + FA!
            if (use_qsa_sparse) {
                const auto& st = ctx.qsa_idx_mirrors[l.qsa.idx_cache];
                // Pack k_pool [n_pool, idx_head_dim] BF16 directly into mapped qsa_kpool_ion in parallel
                const size_t kp_bytes = static_cast<size_t>(n_pool) * idx_head_dim * sizeof(uint16_t);
                ensure_ion(ctx.qsa_kpool_ion, kp_bytes);
                {
                    const size_t total_cells = static_cast<size_t>(max_seq) * n_kv_streams;
                    const size_t row_bytes = static_cast<size_t>(idx_head_dim) * sizeof(uint16_t);
                    const bool mapped_kp = ctx.opt_mmap_ion && ctx.qsa_kpool_ion.is_mapped();
                    std::vector<uint16_t> kp_h(mapped_kp ? 0u : static_cast<size_t>(n_pool) * idx_head_dim, 0);
                    uint16_t* dst_kp = mapped_kp ? static_cast<uint16_t*>(ctx.qsa_kpool_ion.map()) : kp_h.data();
                    auto copy_kp = [&](size_t pb, size_t pe) {
                        for (size_t p = pb; p < pe; ++p) {
                            const int32_t c = host_pool_cells[p];
                            uint16_t* out = dst_kp + p * idx_head_dim;
                            if (c >= 0 && static_cast<size_t>(c) < total_cells) {
                                std::memcpy(out, st.pooled_k_bf16.data() + static_cast<size_t>(c) * idx_head_dim, row_bytes);
                            } else {
                                std::memset(out, 0, row_bytes);
                            }
                        }
                    };
                    if (n_pool < 128u) copy_kp(0u, n_pool);
                    else g_thread_pool().parallel_for(n_pool, 64u, copy_kp, detail::WorkerPool::host_workers());
                    if (mapped_kp) ctx.qsa_kpool_ion.flush(0, kp_bytes);
                    else ctx.qsa_kpool_ion.upload(kp_h.data(), kp_bytes, 0);
                }
                auto scores_h = score_pool(ctx.qsa_kpool_ion);
                const uint32_t n_group = (M <= 8u) ? 1u : 8u;
                // A single dense FA pass tiles M in 64-row Q blocks (M/64 KV passes, 1 launch)
                // whereas grouped sparse gather splits M into M/n_group (64 at M=512) separate
                // groups that each re-read >= qsa_top_k KV rows and launch separately.
                // Prefer dense single-launch FA whenever its total KV traffic and launch count
                // beat grouped gather (up to 16K KV for M>=64 prefill, 4K for small batches).
                const bool dense = dense_qsa_prefill;
                std::vector<QsaGroupSelection> groups;
                if (!dense) {
                    groups = detail::select_qsa_groups(g_thread_pool(),
                        scores_h, host_pool_idxs.data(), host_tail_idxs.data(),
                        M, n_pool, qsa_kpool, qsa_top_k, qsa_n_kv, n_group);
                }
                // Execute FlashAttention over the exact top-K selected cells.
                const bool any_do_gather = !dense && kv_bucket_full > 4096u &&
                    std::any_of(groups.begin(), groups.end(), [&](const auto& gs) {
                        return gs.n_sel_aligned < (kv_bucket_full * 3u) / 4u;
                    });
                if (!any_do_gather) {
                    const size_t count = static_cast<size_t>(M) * kv_bucket_full;
                    const size_t bytes = count * sizeof(float);
                    auto& buf = ctx.rope_mask_ion;
                    if (rlayout.mask_off + bytes > routing_w_off) throw std::logic_error("QSA dense mask overflow");
                    const bool mapped = ctx.opt_mmap_ion && buf.is_mapped();
                    std::vector<float> copy(mapped ? 0u : count);
                    auto* dst = mapped ? reinterpret_cast<float*>(
                        static_cast<uint8_t*>(buf.map()) + rlayout.mask_off) : copy.data();
                    if (dense) {
                        detail::qsa_dense_mask(g_thread_pool(), scores_h, host_pool_idxs.data(),
                            host_tail_idxs.data(), M, n_pool, qsa_kpool, qsa_top_k, qsa_n_kv, kv_bucket_full, dst);
                    } else {
                        g_thread_pool().parallel_for(groups.size(), 4u, [&](size_t begin, size_t end) {
                            for (size_t j = begin; j < end; ++j)
                                detail::expand_qsa_mask(groups[j], kv_bucket_full,
                                    dst + size_t(groups[j].tok_begin) * kv_bucket_full);
                        }, detail::WorkerPool::host_workers());
                    }
                    if (mapped) buf.flush(rlayout.mask_off, bytes);
                    else buf.upload(dst, bytes, rlayout.mask_off);

                    run_sparse_plan(ctx.sparse_stage_plans, stage_key(Stage::Attention, kv_bucket_full),
                                    make_base_inputs(true, false, false, true, false), [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t smsg = 0x18;
                        GqaAttentionConfig ac;
                        ac.M = M;
                        ac.kv_bucket = kv_bucket_full;
                        ac.max_seq = max_seq;
                        ac.n_heads = l.n_heads;
                        ac.n_kv_heads = l.n_kv_heads;
                        ac.head_dim = l.head_dim;
                        ac.rotary_dim = rotary_dim;
                        ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                        ac.attn_scale = l.attn_scale;
                        ac.has_qk_norm = (l.q_norm_w != nullptr);
                        ac.attn_output_gate = l.attn_output_gate;
                        ac.rms_eps = l.qk_norm_eps;
                        ac.skip_kv_write = true;
                        ac.tag_q = kTagActNeuron; ac.offset_q = nlayout.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = nlayout.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = nlayout.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = nlayout.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                        if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                        ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = kv_buf->offset_of(l.v_cache);
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = rlayout.cos_off;
                        ac.offset_rope_sin = rlayout.sin_off;
                        ac.offset_attn_mask = rlayout.mask_off;
                        ac.emit_end_barrier = true;
                        ac.barrier_msg_id = smsg++;
                        emit_gqa_attention_4core(cmd, ac);
                        emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, smsg);
                    });
                } else {
                    const uint32_t q_proj_dim = l.n_heads * l.head_dim * (l.attn_output_gate ? 2u : 1u);
                    const uint32_t q_out_dim = l.n_heads * l.head_dim;
                    // Each batch consumes identical widths without changing a
                    // single reduction or adding padding. Tag-shift Q, O and
                    // positions independently. Masks and row IDs stream once.
                    const bool combine = direct_archive && !env_flag("CV84X6_NO_QSA_BATCH");
                    const auto batches = detail::batch_qsa_groups(groups, kv_bucket_full, combine);
                    auto q_tag = [](uint32_t j) { return uint8_t(14u + j); };
                    auto out_tag = [](uint32_t j) { return uint8_t(18u + j); };
                    auto rope_tag = [](uint32_t j) { return uint8_t(22u + j); };
                    // After KV writeback, groups are read-only on K/V and
                    // write disjoint attention rows. Keep mask and ID slices
                    // live until the last reader has finished, even on LRU
                    // eviction. Legacy staging uses one shared gather buffer.
                    const bool queue = combine && batches.size() > 1 && !env_flag("CV84X6_NO_QSA_QUEUE");
                    const bool mapped = ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped();
                    Pending pending;
                    size_t mask_pos = 0, id_pos = 0, mask_count = 0, id_count = 0;
                    if (queue) {
                        for (const auto& b : batches) {
                            const size_t rows = size_t(b.count) * b.width;
                            mask_count += rows * groups[b.first].tok_count;
                            if (b.indexed) id_count += rows;
                        }
                        if (rlayout.mask_off + mask_count * sizeof(float) > routing_w_off)
                            throw std::logic_error("QSA queued masks exceed scratch");
                        if (id_count) ensure_ion(ctx.qsa_sparse_kv_ion, id_count * sizeof(uint32_t));
                        indices.resize(id_count);
                        pending.reserve(batches.size());
                    }
                    std::vector<float> masks;
                    if (queue && !mapped) masks.resize(mask_count);
                    for (const auto& batch : batches) {
                        const auto& gs = groups[batch.first];
                        const bool do_gather = batch.indexed;
                        const uint32_t eff_kv_b = batch.width;
                        const size_t stride = size_t(gs.tok_count) * eff_kv_b;
                        const size_t gmask_bytes = stride * sizeof(float);
                        const size_t total = gmask_bytes * batch.count;
                        if (rlayout.mask_off + total > routing_w_off) throw std::logic_error("QSA mask exceeds scratch");
                        const uint64_t kv = kv_buf->base_addr + kv_stream_off0;
                        const uint64_t q = ctx.neuron_ion.device_addr() + nlayout.q;
                        const uint64_t out = ctx.neuron_ion.device_addr() + nlayout.attn_out;
                        const uint64_t rope = ctx.rope_mask_ion.device_addr();
                        std::vector<TensorBinding> in = {
                            {rope + rlayout.mask_off + mask_pos * sizeof(float), make_tagged_addr(kTagRopeMask, 0), 0},
                            {kv + kv_buf->offset_of(l.k_cache), make_tagged_addr(kTagKvKRead, 0), 0},
                            {kv + kv_buf->offset_of(l.v_cache), make_tagged_addr(kTagKvVRead, 0), 0},
                        };
                        uint32_t q_norm_sub = 0;
                        if (l.q_norm_w) {
                            const uint64_t qn_off = wbuf0->offset_of(l.q_norm_w);
                            q_norm_sub = static_cast<uint32_t>(qn_off & 255ULL);
                            in.push_back({wbuf0->base_addr + (qn_off & ~255ULL),
                                          make_tagged_addr(kTagLayerWeights, 0), 0});
                        }
                        if (!mapped && !queue) masks.resize(stride * batch.count);
                        auto* dst = mapped ? reinterpret_cast<float*>(
                            static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + rlayout.mask_off) : masks.data();
                        dst += mask_pos;
                        if (!queue && do_gather && direct_archive) indices.resize(size_t(eff_kv_b) * batch.count);
                        uint32_t rope_sub[4] = {0, 0, 0, 0};
                        uint64_t rope_sub_bits = 0;
                        for (uint32_t j = 0; j < batch.count; ++j) {
                            const auto& part = groups[batch.first + j];
                            const uint64_t pos = part.tok_begin;
                            // TPU coprocessor sg_api_multi_fullnet tag bases require 256-byte alignment;
                            // fold any sub-256B remainder (e.g. rotary_dim=64, odd pos -> +128B) into cos/sin offsets.
                            const uint64_t rope_byte_off = pos * half_R * sizeof(float);
                            rope_sub[j] = static_cast<uint32_t>(rope_byte_off & 255ULL);
                            rope_sub_bits |= (static_cast<uint64_t>(rope_sub[j]) << (8u * j));
                            in.push_back({q + pos * q_proj_dim * 2u, make_tagged_addr(q_tag(j), 0), 0});
                            in.push_back({out + pos * q_out_dim * 2u, make_tagged_addr(out_tag(j), 0), 0});
                            in.push_back({rope + (rope_byte_off & ~255ULL), make_tagged_addr(rope_tag(j), 0), 0});
                            auto* mask = dst + j * stride;
                            if (do_gather) {
                                std::memcpy(mask, part.local_mask.data(), gmask_bytes);
                                if (direct_archive) {
                                    detail::stripe_kv_rows(part.cells.data(), uint32_t(part.cells.size()),
                                                           eff_kv_b, max_seq, indices.data() + id_pos + j * eff_kv_b);
                                }
                            } else {
                                detail::expand_qsa_mask(part, eff_kv_b, mask);
                            }
                        }
                        if (queue) mask_pos += stride * batch.count;
                        else if (mapped) ctx.rope_mask_ion.flush(rlayout.mask_off, total);
                        else ctx.rope_mask_ion.upload(masks.data(), total, rlayout.mask_off);
                        const size_t sp_one = do_gather ? align_up_sz(
                            static_cast<size_t>(l.n_kv_heads) * eff_kv_b * l.head_dim * 2u, 4096u) : 0u;
                        if (do_gather) {
                            if (!direct_archive) stage_indices(gs, eff_kv_b, 2u * sp_one);
                            else if (!queue) upload_indices(0);
                            in.push_back({ctx.qsa_sparse_kv_ion.device_addr() + id_pos * sizeof(uint32_t),
                                          make_tagged_addr(12u, 0), 0});
                            if (queue) id_pos += size_t(eff_kv_b) * batch.count;
                        }
                        // K has already been normalized and stored. The group reads only Q norm.
                        uint32_t scale_bits, eps_bits;
                        std::memcpy(&scale_bits, &l.attn_scale, sizeof(scale_bits));
                        std::memcpy(&eps_bits, &l.qk_norm_eps, sizeof(eps_bits));
                        const Cv84x6BackendContext::SparseKey key{
                            M, gs.tok_count, eff_kv_b, max_seq, do_gather, l.n_heads, l.n_kv_heads,
                            l.head_dim, rotary_dim, uint64_t(l.rope.mode),
                            (uint64_t(scale_bits) << 32) | eps_bits,
                            uint64_t((l.q_norm_w ? 1u : 0u) | (l.attn_output_gate ? 2u : 0u) |
                                     (direct_archive && do_gather ? 4u : 0u) | (batch.count << 3)) |
                            (uint64_t(q_norm_sub) << 8) | (rope_sub_bits << 16)};
                        run_sparse_plan(ctx.sparse_fa_plans, key, in, [&](MultiCoreCmdBuffer& cmd) {
                            const bool staged = do_gather && !direct_archive;
                            if (staged) {
                                QsaSparseGatherKvConfig gc;
                                gc.n_kv_heads = l.n_kv_heads;
                                gc.head_dim = l.head_dim;
                                gc.src_max_seq = max_seq;
                                gc.dst_max_seq = gs.n_sel_aligned;
                                gc.tag_src_k = kTagKvKRead; gc.offset_src_k = 0;
                                gc.tag_src_v = kTagKvVRead; gc.offset_src_v = 0;
                                gc.tag_dst_k = 12u; gc.offset_dst_k = 0;
                                gc.tag_dst_v = 12u; gc.offset_dst_v = sp_one;
                                gc.emit_end_barrier = true;
                                gc.barrier_msg_id = 0x18;
                                emit_qsa_indexed_gather_kv(cmd, gc, 12u, 2u * sp_one);
                            }

                            for (uint32_t j = 0; j < batch.count; ++j) {
                                GqaAttentionConfig ac;
                                ac.M = gs.tok_count;
                                ac.kv_bucket = eff_kv_b;
                                ac.max_seq = staged ? gs.n_sel_aligned : max_seq;
                                ac.n_heads = l.n_heads;
                                ac.n_kv_heads = l.n_kv_heads;
                                ac.head_dim = l.head_dim;
                                ac.rotary_dim = rotary_dim;
                                ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                                ac.attn_scale = l.attn_scale;
                                ac.has_qk_norm = (l.q_norm_w != nullptr);
                                ac.attn_output_gate = l.attn_output_gate;
                                ac.rms_eps = l.qk_norm_eps;
                                ac.skip_kv_write = true;
                                ac.tag_q = q_tag(j);
                                ac.tag_out = out_tag(j);
                                ac.tag_qk_norm_w = kTagLayerWeights;
                                ac.offset_q_norm_w = q_norm_sub;
                                ac.offset_k_norm_w = q_norm_sub;
                                ac.tag_kv_k_read = staged ? 12u : kTagKvKRead;
                                ac.tag_kv_v_read = staged ? 12u : kTagKvVRead;
                                ac.offset_kv_k_read = 0;
                                ac.offset_kv_v_read = staged ? sp_one : 0;
                                ac.tag_kv_rows = do_gather && direct_archive ? 12u : 0;
                                ac.tag_rope_mask = rope_tag(j);
                                ac.tag_attn_mask = kTagRopeMask;
                                if (ac.tag_kv_rows) ac.offset_kv_rows = size_t(j) * eff_kv_b * sizeof(uint32_t);
                                ac.offset_rope_cos = rlayout.cos_off + rope_sub[j];
                                ac.offset_rope_sin = rlayout.sin_off + rope_sub[j];
                                ac.offset_attn_mask = j * gmask_bytes;
                                ac.emit_end_barrier = true;
                                ac.barrier_msg_id = 0x19 + j;
                                emit_gqa_attention_4core(cmd, ac);
                            }
                        }, queue ? &pending : nullptr);
                    }
                    if (queue) {
                        if (mapped) ctx.rope_mask_ion.flush(rlayout.mask_off, mask_count * sizeof(float));
                        else ctx.rope_mask_ion.upload(masks.data(), mask_count * sizeof(float), rlayout.mask_off);
                        if (id_count) upload_indices(0);
                        size_t issued = 0;
                        try {
                            for (const auto& item : pending) {
                                rt->launch_async(item.second);
                                ctx.stats.multi_fullnet_launches++;
                                if (++issued == 8) {
                                    issued = 0;
                                    rt->sync();
                                }
                            }
                        } catch (...) {
                            if (issued) rt->sync();
                            throw;
                        }
                        if (issued) rt->sync();
                    }

                    // Finish FA layer: wo + HcCombine_attn + HcMix_ffn + Router
                    run_sparse_plan(ctx.sparse_stage_plans, stage_key(Stage::Output, 0),
                                    make_base_inputs(false, false, false, true, false), [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, nlayout, q4, q4_base,
                                                             wbuf0, aux, /*emit_wo=*/true, msg);
                    });
                } // end else (any_do_gather)
            }
        }

        // C. Launch Static SharedExp_i ASYNC immediately to overlap with CPU routing + Wave 0 JIT!
        ProgramPtr sh_keepalive;
        const bool launched_sh = static_shexp_en && mw.has_shared;
        if (launched_sh) {
            sh_keepalive = get_cached_aux(shexp_key(i), [&](MultiCoreCmdBuffer& cmd) {
                const auto sc = shared_expert_config(g, i, mw, M, nlayout, mscratch);
                emit_moe_shared_expert_prefill_4core(cmd, sc);
            });
            auto sreq = sh_keepalive->request;
            sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            rt->launch_async(sreq);
            ctx.stats.multi_fullnet_launches++;
        }

        // Route tokens directly from mapped router_ion (zero copy) & Execute Bucketed Sparse MoE FFN!
        const float* scores_ptr = nullptr;
        {
            const size_t rb = static_cast<size_t>(M) * l.moe.n_experts * sizeof(float);
            if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
                ctx.router_ion.invalidate(0, rb);
                scores_ptr = static_cast<const float*>(ctx.router_ion.map());
            } else {
                rscores_fallback.resize(static_cast<size_t>(M) * l.moe.n_experts);
                ctx.router_ion.download(rscores_fallback.data(), rb, 0);
                scores_ptr = rscores_fallback.data();
            }
        }
        MoeRoutingParams rp;
        rp.n_experts = l.moe.n_experts;
        rp.top_k = l.moe.top_k;
        rp.gating_func = l.moe.gating_func;
        rp.normalize_weights = l.moe.normalize_weights;
        rp.norm_eps = l.moe.norm_eps;
        rp.clamp_min = l.moe.clamp_min;
        rp.weights_scale = l.moe.weights_scale;
        const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                   rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_p = aux.layers[i].exp_probs_b_host.empty()
                                  ? nullptr
                                  : aux.layers[i].exp_probs_b_host.data();
        MoeRouteResult route = moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);

        // Emit Bucketed MoE FFN via 4-thread direct-mapped-ION + 2-Wave Async Overlap + TPU coprocessor FIFO chaining!
        {
            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_bits = mw.up_bits;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_bits = mw.down_bits;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
            pc.base_up_w   = mw.up_w;   pc.base_up_q   = mw.up_q;   pc.stride_up   = mw.stride_up;
            pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w   = mw.sh_up_w;   pc.offset_shexp_up_q   = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = nlayout.norm;
            pc.offset_hidden = nlayout.hidden;
            pc.offset_packed_in = moe_base + mscratch.packed_in;
            pc.offset_packed_swiglu = moe_base + mscratch.packed_swiglu;
            pc.offset_packed_out = moe_base + mscratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + mscratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + mscratch.shexp_gate_f;
            if (vec_s4) upload_moe_routes(ctx, route, moe_base, mscratch, pc);
            pc.emit_shared_expert = !launched_sh;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = false;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            // Next stage uses cached static buffers (never touches moe_prefill_bdc[0/1] until its own sync!)
            const bool can_chain_async = (i + 1u == n_layers) || g.layers[i + 1u].is_gdn || linear_write;
            auto dispatch_final_moe = [&](const MultiFullnetRequest& req) {
                if (can_chain_async) rt->launch_async(req);
                else rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
            };

            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            if (do_wave_split) {
                const uint32_t split_idx = static_cast<uint32_t>(
                    std::max<size_t>(4u, route.buckets.size() / 3u));
                MoeFfnPrefillConfig w0 = pc;
                w0.bucket_begin = 0u;
                w0.bucket_end = split_idx;
                w0.emit_stage1_gather = true;
                w0.emit_stage4_scatter = false;
                MultiFullnetRequest req0;
                assemble_moe_wave(0, w0, route, req0);
                rt->launch_async(req0);
                ctx.stats.multi_fullnet_launches++;

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = split_idx;
                w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                w1.emit_stage1_gather = false;
                w1.emit_shared_expert = false;
                w1.emit_stage4_scatter = true;
                MultiFullnetRequest req1;
                assemble_moe_wave(1, w1, route, req1);
                dispatch_final_moe(req1);
            } else {
                MultiFullnetRequest mreq;
                assemble_moe_wave(static_cast<int>(i & 1u), pc, route, mreq);
                dispatch_final_moe(mreq);
            }
        }
    }

    // Complete last layer's HcCombine_ffn (cached in sparse_shexp_plans, syncs the FIFO tail!)
    {
        const Cv84x6BackendContext::SparseKey last_comb_key{
            g.structural_hash, 0x50000002ULL, M, q4_base + q4.hc_res, nlayout.hidden, q4_base + q4.hc_inj};
        auto lc_prog = get_cached_aux(last_comb_key, [&](MultiCoreCmdBuffer& cmd) {
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = g.hidden_size;
            cc.hc_mult = g.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = q4_base + q4.hc_res;
            cc.offset_block_out = nlayout.hidden;
            cc.offset_inject = q4_base + q4.hc_inj;
            cc.offset_res_out = q4_base + q4.hc_res;
            cc.fuse_next_rmsnorm = false;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = 0x18;
            emit_hc_combine_4core(cmd, cc);
        });
        auto lreq = lc_prog->request;
        lreq.inputs = make_base_inputs(false, false, false, false, false);
        rt->launch_sync(lreq);
        ctx.stats.multi_fullnet_launches++;
    }
    } // end else (!can_cache_prefill)

    // 3. Optional crop_after_nextn (inp_out_ids) on res_hc [M, hc * H] -> [n_outputs, hc * H]
    if (g.n_outputs == 0) {
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t n_out = g.n_outputs;
    if (g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
        bool identity = (n_out == M);
        if (identity) {
            for (uint32_t i = 0; i < n_out; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) { identity = false; break; }
            }
        }
        if (!identity) {
            const size_t row_bytes = static_cast<size_t>(g.hc_mult) * g.hidden_size * sizeof(uint16_t);
            std::vector<uint8_t> cropped_hc(static_cast<size_t>(n_out) * row_bytes);
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                auto* base_p = static_cast<uint8_t*>(ctx.neuron_ion.map()) + q4_base + q4.hc_res;
                for (uint32_t o = 0; o < n_out; ++o) {
                    const size_t src_r = static_cast<size_t>(
                        std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                    ctx.neuron_ion.invalidate(static_cast<size_t>(q4_base + q4.hc_res) + src_r * row_bytes, row_bytes);
                    std::memcpy(cropped_hc.data() + static_cast<size_t>(o) * row_bytes,
                                base_p + src_r * row_bytes, row_bytes);
                }
                std::memcpy(base_p, cropped_hc.data(), cropped_hc.size());
                ctx.neuron_ion.flush(static_cast<size_t>(q4_base + q4.hc_res), cropped_hc.size());
            } else {
                for (uint32_t o = 0; o < n_out; ++o) {
                    const size_t src_r = static_cast<size_t>(
                        std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                    ctx.neuron_ion.download(cropped_hc.data() + static_cast<size_t>(o) * row_bytes,
                                            row_bytes, static_cast<size_t>(q4_base + q4.hc_res) + src_r * row_bytes);
                }
                ctx.neuron_ion.upload(cropped_hc.data(), cropped_hc.size(), static_cast<size_t>(q4_base + q4.hc_res));
            }
        }
    }

    // 4. Final HC Head Mixer + LM Head on n_out rows (cached across chunks!)
    if (g.hc_head.active && g.has_lm_head) {
        const Cv84x6BackendContext::SparseKey head_key{
            g.structural_hash, 0x40000000ULL, n_out, q4_base + q4.hc_res,
            q4_base + q4.hc_xn, q4_base + q4.hc_lo, q4_base + q4.hc_gate, nlayout.norm};
        run_sparse_plan(ctx.sparse_shexp_plans, head_key, make_base_inputs(false, false, false, false, true),
                        [&](MultiCoreCmdBuffer& cmd) {
                            HcMixConfig hmc;
                            hmc.M = n_out;
                            hmc.has_inject = false;
                            hmc.skip_grouped_rmsnorm = false;
                            hmc.tag_act = kTagActNeuron;
                            hmc.offset_res_hc = q4_base + q4.hc_res;
                            hmc.offset_xn = q4_base + q4.hc_xn;
                            hmc.offset_lo = q4_base + q4.hc_lo;
                            hmc.offset_gate = q4_base + q4.hc_gate;
                            hmc.offset_mixed = nlayout.norm;
                            hmc.emit_end_barrier = true;
                            hmc.base_msg_id = 0x18;
                            bind_hc_mix_weights(g.hc_head, wbuf0, hmc);
                            emit_hc_mix_4core(cmd, hmc);

                            Cv84x6BufferContext* hb = nullptr;
                            RepackedTensorInfo hmeta;
                            if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                                throw std::runtime_error("cv84x6-qwen4: missing lm_head meta");
                            }
                            Dq2MatMulConfig lm;
                            lm.M = n_out;
                            lm.K = g.hidden_size;
                            lm.N = g.vocab_size;
                            lm.group_size = hmeta.group_size;
                            lm.weight_bits = hmeta.weight_bits;
                            lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                            lm.tag_input = kTagActNeuron;
                            lm.offset_input = nlayout.norm;
                            lm.tag_output = kTagLogitsOut;
                            lm.offset_output = 0;
                            lm.tag_weight = kTagLayerWeights;
                            lm.tag_scale_zp = kTagLayerWeights;
                            lm.offset_weight = hmeta.w_offset;
                            lm.offset_scale_zp = hmeta.q_offset;
                            lm.emit_barriers = true;
                            lm.start_msg_id = 0x22;
                            lm.end_msg_id = 0x23;
                            emit_dq2_matmul_4core(cmd, lm);
                        });

        const size_t total_elems = static_cast<size_t>(n_out) * g.vocab_size;
        const size_t total_bytes = total_elems * sizeof(uint16_t);
        if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_out - 1u);
            const size_t roff = static_cast<size_t>(r) * g.vocab_size;
            const size_t rbytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            if (mapped) {
                ctx.logits_ion.invalidate(roff * sizeof(uint16_t), rbytes);
                execute_bf16_sampling_chain(ctx, g, mapped + roff, g.vocab_size);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), rbytes, roff * sizeof(uint16_t));
                execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
            }
        } else if (!g.sampled_rows.empty()) {
            const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
            const uint16_t* base_p = mapped;
            if (mapped) {
                ctx.logits_ion.invalidate(0, total_bytes);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
                base_p = ctx.host_bf16_out.data();
            }
            for (const auto& sr : g.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, n_out - 1u);
                const uint16_t* rp_l = base_p + static_cast<size_t>(r) * g.vocab_size;
                uint32_t best = argmax_bf16_neon(rp_l, g.vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                float max_l = bf16_to_f32(rp_l[best]);
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
        } else {
            ctx.host_f32_out.resize(total_elems);
            if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
                ctx.logits_ion.invalidate(0, total_bytes);
                bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), ctx.host_f32_out.data(), total_elems);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
            }
            write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), true);
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif // CV84X6_ENABLE_BMLIB
