#include "ops.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

Qwen4ScratchLayout plan_qwen4_scratch_layout(uint32_t M, uint32_t hidden, uint32_t hc, uint32_t hc_lr,
                                             uint32_t ple_emb_dim, uint32_t ple_hist, uint32_t n_seqs,
                                             uint32_t idx_n_heads, uint32_t idx_head_dim) {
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
void bind_hc_mix_weights(const MatchedHcMix& hm, BufferContext* wbuf0, HcMixConfig& cfg) {
    cfg.hidden_size = static_cast<uint32_t>(hm.w_norm->ne[0]);
    cfg.hc_mult = hm.hc_mult;
    cfg.group_streams = !env_flag("CV84X6_NO_HC_GROUP");
    cfg.hc_low_rank = hm.hc_low_rank;
    cfg.rms_eps = hm.rms_eps;
    cfg.tag_weights = kTagLayerWeights;
    cfg.offset_w_norm = wbuf0->offset_of(hm.w_norm);

    BufferContext* tb = nullptr;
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
void emit_qwen4_gdn_attn_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M, uint32_t hidden_size,
                               const NeuronLayout& nlayout, BufferContext* wbuf0, BufferContext* rec_buf,
                               const MoeAuxLayerOffsets& ao, uint64_t gdn_conv4_layer_off, uint32_t gdn_n_seqs,
                               uint64_t gdn_conv_slot_stride, uint64_t gdn_rec_slot_stride, uint16_t& msg) {
    const uint32_t D = l.gdn_head_dim;
    const uint32_t key_dim = l.gdn_num_k_heads * D;
    const uint32_t val_dim = l.gdn_num_v_heads * D;
    const uint32_t conv_dim = 2u * key_dim + val_dim;

    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };

    BufferContext* tb = nullptr;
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
void emit_qwen4_fa_qkv_proj_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                                  uint32_t hidden_size, const NeuronLayout& nlayout, uint16_t& msg) {
    BufferContext* tb = nullptr;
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
void emit_qwen4_post_attn_to_router_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmGraph& g, size_t i, uint32_t M,
                                          const NeuronLayout& nlayout, const Qwen4ScratchLayout& q4,
                                          uint64_t q4_base, BufferContext* wbuf0, const MoeAuxPack& aux,
                                          bool emit_wo, uint16_t& msg, const MoeRouterTopKConfig* route,
                                          bool skip_router, uint32_t prefill_select_k,
                                          uint64_t prefill_iota_off) {
    const auto& l = g.layers[i];
    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };

    if (emit_wo) {
        BufferContext* tb = nullptr;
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

    if (skip_router) return;
    if (route) {
        emit_moe_router_topk_4core(cmd, *route, msg);
    } else if (prefill_select_k > 0u) {
        MoeRouterConfig rc = moe_router_config(g, i, M, nlayout, aux);
        rc.select_k = prefill_select_k;
        rc.offset_iota_u32 = prefill_iota_off;
        rc.barrier_msg_id = next_m();
        emit_moe_router_4core(cmd, rc);
    } else {
        emit_moe_layer_router_step(cmd, g, i, M, nlayout, aux, msg);
    }
}

} // namespace cv84x6::backend
