#include "vision_request.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

namespace cv84x6::backend {

void VitRequest::emit_vit_linear(MultiCoreCmdBuffer& cmd, uint32_t M, uint32_t K, uint32_t N,
                                 uint64_t in_off, uint8_t out_tag, uint64_t out_off,
                                 const ggml_tensor* w, const ggml_tensor* b,
                                 const MatchedVitClamp& cl, MatMulPostAct post_act,
                                 bool fuse_residual, uint64_t res_off,
                                 bool as_template, uint32_t w_slot, uint32_t b_slot,
                                 bool skip_in_clamp, uint16_t& msg,
                                 const VitLinearTagOverride* tag_ov) const {
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };
    const bool use_ov = (tag_ov != nullptr && tag_ov->w.tag != 0u);
    const RepackedTensorInfo* dq = find_vit_dq2(w);
    if (!dq) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = use_ov ? tag_ov->w.tag : vit_w_tag(w);
        mm.offset_weight = use_ov ? static_cast<uint64_t>(tag_ov->w.rem)
                                  : (as_template ? 0ULL : vit_w_off(w));
        mm.has_bias = (b != nullptr);
        mm.tag_bias = (use_ov && b) ? tag_ov->b.tag : kTagLayerWeights;
        mm.offset_bias = (use_ov && b)
                             ? static_cast<uint64_t>(tag_ov->b.rem)
                             : ((as_template || !b) ? 0ULL : wbuf->offset_of(b));
        mm.has_in_clamp = (!skip_in_clamp && cl.has_in);
        mm.in_clamp_min = cl.in_min;
        mm.in_clamp_max = cl.in_max;
        mm.has_out_clamp = cl.has_out;
        mm.out_clamp_min = cl.out_min;
        mm.out_clamp_max = cl.out_max;
        mm.post_act = post_act;
        mm.fuse_residual = fuse_residual;
        mm.tag_residual = kTagActNeuron;
        mm.offset_residual = res_off;
        mm.patch_slot_id = use_ov ? 0u : w_slot;
        mm.bias_slot_id = use_ov ? 0u : b_slot;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        return;
    }

    const uint8_t dq_w_tag = use_ov ? tag_ov->w.tag : kTagLayerWeights;
    const uint64_t dq_w_off = use_ov ? static_cast<uint64_t>(tag_ov->w.rem) : dq->w_offset;
    const uint8_t dq_q_tag = use_ov ? tag_ov->q.tag : kTagLayerWeights;
    const uint64_t dq_q_off = use_ov ? static_cast<uint64_t>(tag_ov->q.rem) : dq->q_offset;
    const uint8_t dq_b_tag = (use_ov && b) ? tag_ov->b.tag : kTagLayerWeights;
    const uint64_t dq_b_off = (use_ov && b) ? static_cast<uint64_t>(tag_ov->b.rem)
                                            : (b ? wbuf->offset_of(b) : 0ULL);
    const uint64_t w_hi_off = (dq->weight_bits == 5u || dq->weight_bits == 6u)
                                  ? (dq_w_off + static_cast<uint64_t>(dq->N) * (dq->K / 2u))
                                  : 0ULL;
    if (b != nullptr) {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.emit_barriers = false;
        Dq2MultiProjSpec pr;
        pr.N = N;
        pr.group_size = dq->group_size;
        pr.weight_bits = dq->weight_bits;
        pr.weight_signed = false;
        pr.sym_zp_bf16 = dq->sym_zp_bf16;
        pr.tag_output = out_tag;
        pr.offset_output = out_off;
        pr.tag_weight = dq_w_tag;
        pr.offset_weight = dq_w_off;
        pr.offset_weight_hi = w_hi_off;
        pr.tag_scale_zp = dq_q_tag;
        pr.offset_scale_zp = dq_q_off;
        pr.has_bias = true;
        pr.tag_bias = dq_b_tag;
        pr.offset_bias = dq_b_off;
        mm.projs.push_back(pr);
        emit_dq2_multi_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.group_size = dq->group_size;
        mm.weight_bits = dq->weight_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = dq->sym_zp_bf16;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = dq_w_tag;
        mm.offset_weight = dq_w_off;
        mm.offset_weight_hi = w_hi_off;
        mm.tag_scale_zp = dq_q_tag;
        mm.offset_scale_zp = dq_q_off;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    if (cl.has_out) {
        cmd.emit_all_cores_barrier(next_msg());
        ClampConfig cc;
        cc.M = M;
        cc.N = N;
        cc.min_val = cl.out_min;
        cc.max_val = cl.out_max;
        cc.tag_input = out_tag;
        cc.offset_input = out_off;
        cc.tag_output = out_tag;
        cc.offset_output = out_off;
        cc.emit_end_barrier = false;
        emit_clamp_4core(cmd, cc);
    }
    if (post_act == MatMulPostAct::GeluTanh || post_act == MatMulPostAct::GeluErf) {
        cmd.emit_all_cores_barrier(next_msg());
        GeluConfig gc;
        gc.M = M;
        gc.N = N;
        gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
        gc.tag_input = out_tag;
        gc.offset_input = out_off;
        gc.tag_output = out_tag;
        gc.offset_output = out_off;
        gc.emit_end_barrier = false;
        emit_gelu_4core(cmd, gc);
    }
    if (fuse_residual) {
        cmd.emit_all_cores_barrier(next_msg());
        ResidualAddConfig ra;
        ra.M = M;
        ra.hidden = N;
        ra.tag_a = out_tag;
        ra.offset_a = out_off;
        ra.tag_b = kTagActNeuron;
        ra.offset_b = res_off;
        ra.tag_output = out_tag;
        ra.offset_output = out_off;
        ra.emit_end_barrier = false;
        emit_residual_add_4core(cmd, ra);
    }
}

namespace {

inline uint16_t vit_next_msg(uint16_t& msg) noexcept {
    uint16_t m = msg;
    msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
    return m;
}

inline uint64_t emit_vit_dq2_in_clamp(MultiCoreCmdBuffer& cmd, uint32_t S, uint64_t src_off,
                                      uint64_t dst_off, uint32_t dim, const MatchedVitClamp& cl,
                                      uint16_t& msg) {
    if (!cl.has_in) return src_off;
    ClampConfig cc;
    cc.M = S;
    cc.N = dim;
    cc.min_val = cl.in_min;
    cc.max_val = cl.in_max;
    cc.tag_input = kTagActNeuron;
    cc.offset_input = src_off;
    cc.tag_output = kTagActNeuron;
    cc.offset_output = dst_off;
    cc.emit_end_barrier = true;
    cc.barrier_msg_id = vit_next_msg(msg);
    emit_clamp_4core(cmd, cc);
    return dst_off;
}

} // namespace

MultiCoreCmdBuffer VitRequest::build_vit_pre_qkv_cmd(const VitLayout& layout, const MatchedVitLayer& l) {
    MultiCoreCmdBuffer cmd(rt->topology());
    uint16_t msg = 0x18;
    cmd.emit_all_cores_barrier(vit_next_msg(msg));

    if (l.is_rmsnorm) {
        RmsNormConfig rn;
        rn.M = S;
        rn.hidden = H;
        rn.eps = l.ln1_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = layout.off_hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = wbuf->offset_of(l.ln1_w);
        rn.tag_output = kTagActNeuron;
        rn.offset_output = layout.off_norm;
        rn.weight_role = PatchRole::None;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = vit_next_msg(msg);
        emit_rmsnorm_4core(cmd, rn);
    } else {
        LayerNormConfig ln;
        ln.M = S;
        ln.hidden = H;
        ln.eps = l.ln1_eps;
        ln.has_bias = (l.ln1_b != nullptr);
        ln.tag_input = kTagActNeuron;
        ln.offset_input = layout.off_hidden;
        ln.tag_weight = kTagLayerWeights;
        ln.offset_weight = wbuf->offset_of(l.ln1_w);
        ln.tag_bias = kTagLayerWeights;
        ln.offset_bias = l.ln1_b ? wbuf->offset_of(l.ln1_b) : 0ULL;
        ln.tag_output = kTagActNeuron;
        ln.offset_output = layout.off_norm;
        ln.weight_role = PatchRole::None;
        ln.bias_role = PatchRole::None;
        ln.emit_end_barrier = true;
        ln.barrier_msg_id = vit_next_msg(msg);
        emit_layernorm_4core(cmd, ln);
    }

    const uint32_t l_n_kv = (l.n_kv_heads > 0u) ? l.n_kv_heads : n_heads;
    const uint32_t q_dim = n_heads * D;
    const uint32_t kv_dim = l_n_kv * D;
    const uint64_t k_planar_off = layout.off_qkv + static_cast<uint64_t>(S) * q_dim * 2ULL;
    const uint64_t v_planar_off = k_planar_off + static_cast<uint64_t>(S) * kv_dim * 2ULL;
    if (l.separate_qkv) {
        const ggml_tensor* ws[3] = {l.q_w, l.k_w, l.v_w};
        const ggml_tensor* bs[3] = {l.q_b, l.k_b, l.v_b};
        const uint32_t out_dims[3] = {q_dim, kv_dim, kv_dim};
        const uint64_t out_offs[3] = {layout.off_qkv, k_planar_off, v_planar_off};
        const MatchedVitClamp cs[3] = {l.q_clamp, l.k_clamp, l.v_clamp};
        bool dq_clamped = false;
        float dq_cmin = 0.0f, dq_cmax = 0.0f;
        for (int p = 0; p < 3; ++p) {
            const bool is_dq = (find_vit_dq2(ws[p]) != nullptr);
            uint64_t in_off = layout.off_norm;
            bool skip_in = false;
            if (is_dq && cs[p].has_in) {
                if (dq_clamped && cs[p].in_min == dq_cmin && cs[p].in_max == dq_cmax) {
                    in_off = layout.off_clamp_tmp;
                } else {
                    if (dq_clamped) cmd.emit_all_cores_barrier(vit_next_msg(msg));
                    in_off = emit_vit_dq2_in_clamp(cmd, S, layout.off_norm, layout.off_clamp_tmp, H, cs[p], msg);
                    dq_clamped = true;
                    dq_cmin = cs[p].in_min;
                    dq_cmax = cs[p].in_max;
                }
                skip_in = true;
            }
            emit_vit_linear(cmd, S, H, out_dims[p], in_off, kTagActNeuron, out_offs[p],
                            ws[p], bs[p], cs[p], MatMulPostAct::None, false, 0ULL,
                            false, 0u, 0u, skip_in, msg);
        }
        cmd.emit_all_cores_barrier(vit_next_msg(msg));
    } else {
        const bool is_dq = (find_vit_dq2(l.qkv_w) != nullptr);
        uint64_t in_off = (is_dq && l.q_clamp.has_in)
                              ? emit_vit_dq2_in_clamp(cmd, S, layout.off_norm, layout.off_clamp_tmp, H, l.q_clamp, msg)
                              : layout.off_norm;
        emit_vit_linear(cmd, S, H, 3u * H, in_off, kTagActNeuron, layout.off_qkv,
                        l.qkv_w, l.qkv_b, l.q_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, is_dq, msg);
        cmd.emit_all_cores_barrier(vit_next_msg(msg));
    }

    cmd.finalize();
    return cmd;
}

MultiCoreCmdBuffer VitRequest::build_vit_attn_cmd(const VitLayout& layout, size_t layer_idx,
                                                  const MatchedVitLayer& l,
                                                  const VitTagSlot* qn_slot,
                                                  const VitTagSlot* kn_slot) {
    MultiCoreCmdBuffer cmd(rt->topology());
    uint16_t msg = 0x18;
    cmd.emit_all_cores_barrier(vit_next_msg(msg));

    const uint32_t l_n_kv = (l.n_kv_heads > 0u) ? l.n_kv_heads : n_heads;
    const uint32_t q_dim = n_heads * D;
    const uint32_t kv_dim = l_n_kv * D;
    const uint64_t k_planar_off = layout.off_qkv + static_cast<uint64_t>(S) * q_dim * 2ULL;
    const uint64_t v_planar_off = k_planar_off + static_cast<uint64_t>(S) * kv_dim * 2ULL;

    VisionAttentionConfig va;
    va.S = S;
    va.S_kv = S;
    va.n_heads = n_heads;
    va.n_kv_heads = l_n_kv;
    va.head_dim = D;
    va.apply_rope = l.has_rope;
    va.rope_split_2d = l.rope_split_2d;
    va.qkv_planar = l.separate_qkv;
    va.attn_scale = l.attn_scale;
    va.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
    va.has_v_norm = l.has_v_norm;
    va.rms_eps = l.q_norm_w ? l.q_norm_eps : l.v_norm_eps;
    if (va.has_qk_norm && qn_slot && kn_slot && qn_slot->tag != 0u && kn_slot->tag != 0u) {
        va.tag_qk_norm_w = qn_slot->tag;
        va.tag_k_norm_w = kn_slot->tag;
        va.offset_q_norm_w = qn_slot->rem;
        va.offset_k_norm_w = kn_slot->rem;
    } else {
        va.tag_qk_norm_w = kTagLayerWeights;
        va.offset_q_norm_w = l.q_norm_w ? wbuf->offset_of(l.q_norm_w) : 0ULL;
        va.offset_k_norm_w = l.k_norm_w ? wbuf->offset_of(l.k_norm_w) : 0ULL;
    }
    va.tag_act = kTagActNeuron;
    va.offset_qkv = layout.off_qkv;
    va.offset_k_in = l.separate_qkv ? k_planar_off : 0ULL;
    va.offset_v_in = l.separate_qkv ? v_planar_off : 0ULL;
    va.offset_k_rot = layout.off_k_rot;
    va.offset_v_pad = layout.off_v_pad;
    va.offset_out = layout.off_attn_out;
    va.tag_rope_mask = kTagRopeMask;
    va.offset_rope_cos = layout.off_cos;
    va.offset_rope_sin = layout.off_sin;
    va.offset_tail_mask = (layer_idx < layout.layer_tmask_offs.size())
                              ? layout.layer_tmask_offs[layer_idx]
                              : layout.off_tmask;
    if (layer_idx < resolved_chunk_lens.size()) {
        va.chunk_lens = resolved_chunk_lens[layer_idx];
    }
    va.emit_end_barrier = true;
    va.barrier_msg_id = vit_next_msg(msg);
    emit_vision_attention_4core(cmd, va);

    cmd.finalize();
    return cmd;
}

MultiCoreCmdBuffer VitRequest::build_vit_post_ffn_cmd(const VitLayout& layout, const MatchedVitLayer& l) {
    MultiCoreCmdBuffer cmd(rt->topology());
    uint16_t msg = 0x18;
    cmd.emit_all_cores_barrier(vit_next_msg(msg));

    bool ln2_fused = false;
    {
        const bool is_dq = (find_vit_dq2(l.o_w) != nullptr);
        uint64_t o_in_off = (is_dq && l.o_clamp.has_in)
                                ? emit_vit_dq2_in_clamp(cmd, S, layout.off_attn_out, layout.off_clamp_tmp, H, l.o_clamp, msg)
                                : layout.off_attn_out;
        const bool post_attn = (l.attn_post_norm_w != nullptr);
        const bool sep_res = post_attn || is_dq;
        emit_vit_linear(cmd, S, H, H, o_in_off, kTagActNeuron,
                        sep_res ? layout.off_norm : layout.off_hidden,
                        l.o_w, l.o_b, l.o_clamp, MatMulPostAct::None, !sep_res, layout.off_hidden,
                        false, 0u, 0u, is_dq, msg);
        cmd.emit_all_cores_barrier(vit_next_msg(msg));
        if (!post_attn && is_dq) {
            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_norm;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = vit_next_msg(msg);
            emit_residual_add_4core(cmd, ra);
        }
        if (post_attn) {
            RmsNormConfig pn;
            pn.M = S;
            pn.hidden = H;
            pn.eps = l.attn_post_norm_eps;
            pn.tag_input = kTagActNeuron;
            pn.offset_input = layout.off_norm;
            pn.tag_weight = kTagLayerWeights;
            pn.offset_weight = wbuf->offset_of(l.attn_post_norm_w);
            pn.tag_output = kTagActNeuron;
            pn.offset_output = layout.off_clamp_tmp;
            pn.weight_role = PatchRole::None;
            pn.emit_end_barrier = true;
            pn.barrier_msg_id = vit_next_msg(msg);
            emit_rmsnorm_4core(cmd, pn);

            if (l.is_rmsnorm) {
                ResidualRmsNormConfig rrn;
                rrn.M = S;
                rrn.hidden = H;
                rrn.eps = l.ln2_eps;
                rrn.tag_a = kTagActNeuron;
                rrn.offset_a = layout.off_hidden;
                rrn.tag_b = kTagActNeuron;
                rrn.offset_b = layout.off_clamp_tmp;
                rrn.tag_weight = kTagLayerWeights;
                rrn.offset_weight = wbuf->offset_of(l.ln2_w);
                rrn.tag_hidden_out = kTagActNeuron;
                rrn.offset_hidden_out = layout.off_hidden;
                rrn.tag_norm_out = kTagActNeuron;
                rrn.offset_norm_out = layout.off_norm;
                rrn.weight_role = PatchRole::None;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = vit_next_msg(msg);
                emit_residual_rmsnorm_4core(cmd, rrn);
                ln2_fused = true;
            } else {
                ResidualAddConfig ra;
                ra.M = S;
                ra.hidden = H;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = layout.off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = layout.off_clamp_tmp;
                ra.tag_output = kTagActNeuron;
                ra.offset_output = layout.off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = vit_next_msg(msg);
                emit_residual_add_4core(cmd, ra);
            }
        }
    }

    if (!ln2_fused) {
        if (l.is_rmsnorm) {
            RmsNormConfig rn;
            rn.M = S;
            rn.hidden = H;
            rn.eps = l.ln2_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = layout.off_hidden;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = wbuf->offset_of(l.ln2_w);
            rn.tag_output = kTagActNeuron;
            rn.offset_output = layout.off_norm;
            rn.weight_role = PatchRole::None;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = vit_next_msg(msg);
            emit_rmsnorm_4core(cmd, rn);
        } else {
            LayerNormConfig ln;
            ln.M = S;
            ln.hidden = H;
            ln.eps = l.ln2_eps;
            ln.has_bias = (l.ln2_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = layout.off_hidden;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(l.ln2_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = l.ln2_b ? wbuf->offset_of(l.ln2_b) : 0ULL;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = layout.off_norm;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = vit_next_msg(msg);
            emit_layernorm_4core(cmd, ln);
        }
    }

    if (l.is_glu_ffn) {
        const bool g_dq = (find_vit_dq2(l.ffn_gate_w) != nullptr);
        const bool u_dq = (find_vit_dq2(l.fc1_w) != nullptr);
        uint64_t g_in = (g_dq && l.gate_clamp.has_in)
                            ? emit_vit_dq2_in_clamp(cmd, S, layout.off_norm, layout.off_clamp_tmp, H, l.gate_clamp, msg)
                            : layout.off_norm;
        emit_vit_linear(cmd, S, H, l.ffn_size, g_in, kTagActNeuron, layout.off_ffn_h,
                        l.ffn_gate_w, l.ffn_gate_b, l.gate_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, g_dq, msg);

        uint64_t u_in = layout.off_norm;
        if (u_dq && l.up_clamp.has_in) {
            if (g_dq && l.gate_clamp.has_in &&
                l.up_clamp.in_min == l.gate_clamp.in_min && l.up_clamp.in_max == l.gate_clamp.in_max) {
                u_in = layout.off_clamp_tmp;
            } else {
                if (g_dq && l.gate_clamp.has_in) cmd.emit_all_cores_barrier(vit_next_msg(msg));
                u_in = emit_vit_dq2_in_clamp(cmd, S, layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp, msg);
            }
        }
        emit_vit_linear(cmd, S, H, l.ffn_size, u_in, kTagActNeuron, layout.off_ffn_up,
                        l.fc1_w, l.fc1_b, l.up_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, u_dq, msg);
        cmd.emit_all_cores_barrier(vit_next_msg(msg));

        SwiGluConfig sg;
        sg.M = S;
        sg.ffn_size = l.ffn_size;
        sg.act = l.ffn_glu_act;
        sg.tag_gate = kTagActNeuron;
        sg.offset_gate = layout.off_ffn_h;
        sg.tag_up = kTagActNeuron;
        sg.offset_up = layout.off_ffn_up;
        sg.tag_output = kTagActNeuron;
        sg.offset_output = layout.off_ffn_h;
        sg.emit_end_barrier = true;
        sg.barrier_msg_id = vit_next_msg(msg);
        emit_swiglu_4core(cmd, sg);
    } else {
        const bool u_dq = (find_vit_dq2(l.fc1_w) != nullptr);
        uint64_t u_in = (u_dq && l.up_clamp.has_in)
                            ? emit_vit_dq2_in_clamp(cmd, S, layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp, msg)
                            : layout.off_norm;
        emit_vit_linear(cmd, S, H, l.ffn_size, u_in, kTagActNeuron, layout.off_ffn_h,
                        l.fc1_w, l.fc1_b, l.up_clamp,
                        l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh,
                        false, 0ULL, false, 0u, 0u, u_dq, msg);
        cmd.emit_all_cores_barrier(vit_next_msg(msg));
    }

    {
        const bool d_dq = (find_vit_dq2(l.fc2_w) != nullptr);
        uint64_t d_in = (d_dq && l.down_clamp.has_in)
                            ? emit_vit_dq2_in_clamp(cmd, S, layout.off_ffn_h,
                                                    l.is_glu_ffn ? layout.off_ffn_up : layout.off_ffn_h,
                                                    l.ffn_size, l.down_clamp, msg)
                            : layout.off_ffn_h;
        const bool post_ffn = (l.ffn_post_norm_w != nullptr);
        const bool sep_ffn_res = post_ffn || d_dq;
        emit_vit_linear(cmd, S, l.ffn_size, H, d_in, kTagActNeuron,
                        sep_ffn_res ? layout.off_norm : layout.off_hidden,
                        l.fc2_w, l.fc2_b, l.down_clamp, MatMulPostAct::None,
                        !sep_ffn_res, layout.off_hidden, false, 0u, 0u, d_dq, msg);
        cmd.emit_all_cores_barrier(vit_next_msg(msg));
        if (!post_ffn && d_dq) {
            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_norm;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = vit_next_msg(msg);
            emit_residual_add_4core(cmd, ra);
        }
        if (post_ffn) {
            RmsNormConfig pn;
            pn.M = S;
            pn.hidden = H;
            pn.eps = l.ffn_post_norm_eps;
            pn.tag_input = kTagActNeuron;
            pn.offset_input = layout.off_norm;
            pn.tag_weight = kTagLayerWeights;
            pn.offset_weight = wbuf->offset_of(l.ffn_post_norm_w);
            pn.tag_output = kTagActNeuron;
            pn.offset_output = layout.off_clamp_tmp;
            pn.weight_role = PatchRole::None;
            pn.emit_end_barrier = true;
            pn.barrier_msg_id = vit_next_msg(msg);
            emit_rmsnorm_4core(cmd, pn);

            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_clamp_tmp;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = vit_next_msg(msg);
            emit_residual_add_4core(cmd, ra);
        }
    }

    cmd.finalize();
    return cmd;
}

MultiCoreCmdBuffer VitRequest::build_vit_block_cmd(const VitLayout& layout, size_t layer_idx,
                                                   const MatchedVitLayer& l,
                                                   bool as_template, bool emit_start_barrier,
                                                   const VitLayerTagMap* tag_map) {
    const bool use_tags = (tag_map != nullptr && tag_map->active);
    if (use_tags) as_template = false;

    MultiCoreCmdBuffer cmd(rt->topology());
    uint16_t msg = 0x18;
    auto next_msg = [&]() -> uint16_t { return vit_next_msg(msg); };
    if (emit_start_barrier) {
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 1. Pre-Attention Norm (LayerNorm or RMSNorm): hidden -> norm
    if (l.is_rmsnorm) {
        RmsNormConfig rn;
        rn.M = S;
        rn.hidden = H;
        rn.eps = l.ln1_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = layout.off_hidden;
        rn.tag_weight = use_tags ? tag_map->ln1_w.tag : kTagLayerWeights;
        rn.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ln1_w.rem)
                                    : (as_template ? 0ULL : wbuf->offset_of(l.ln1_w));
        rn.tag_output = kTagActNeuron;
        rn.offset_output = layout.off_norm;
        rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
        rn.patch_slot_id = kVitSlotLn1W;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    } else {
        LayerNormConfig ln;
        ln.M = S;
        ln.hidden = H;
        ln.eps = l.ln1_eps;
        ln.has_bias = (l.ln1_b != nullptr);
        ln.tag_input = kTagActNeuron;
        ln.offset_input = layout.off_hidden;
        ln.tag_weight = use_tags ? tag_map->ln1_w.tag : kTagLayerWeights;
        ln.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ln1_w.rem)
                                    : (as_template ? 0ULL : wbuf->offset_of(l.ln1_w));
        ln.tag_bias = (use_tags && l.ln1_b) ? tag_map->ln1_b.tag : kTagLayerWeights;
        ln.offset_bias = (use_tags && l.ln1_b)
                             ? static_cast<uint64_t>(tag_map->ln1_b.rem)
                             : ((as_template || !l.ln1_b) ? 0ULL : wbuf->offset_of(l.ln1_b));
        ln.tag_output = kTagActNeuron;
        ln.offset_output = layout.off_norm;
        ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
        ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
        ln.patch_slot_id = kVitSlotLn1W;
        ln.bias_slot_id = kVitSlotLn1B;
        ln.emit_end_barrier = true;
        ln.barrier_msg_id = next_msg();
        emit_layernorm_4core(cmd, ln);
    }

    auto emit_dq2_in_clamp = [&](uint64_t src_off, uint64_t dst_off, uint32_t dim, const MatchedVitClamp& cl) -> uint64_t {
        return emit_vit_dq2_in_clamp(cmd, S, src_off, dst_off, dim, cl, msg);
    };

    // 2..4. Spatial Gated Conv2D OR Multi-Head/GQA Attention + Residual Add 1 -> hidden / norm
    bool ln2_fused = false;
    if (l.is_conv2d_layer) {
        MatchedVitClamp no_clamp;
        emit_vit_linear(cmd, S, H, 3u * H, layout.off_norm, kTagActNeuron, layout.off_qkv,
                        l.conv2d_in_proj_w, nullptr, no_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, true, msg);
        cmd.emit_all_cores_barrier(next_msg());

        GatedConv2dDwConfig cc;
        cc.grid_h = l.conv2d_spatial_w ? l.conv2d_grid_h : 1u;
        cc.grid_w = l.conv2d_spatial_w ? l.conv2d_grid_w : S;
        cc.hidden = H;
        cc.kh = l.conv2d_spatial_w ? l.conv2d_kh : 1u;
        cc.kw = l.conv2d_spatial_w ? l.conv2d_kw : 1u;
        cc.has_spatial_conv = (l.conv2d_spatial_w != nullptr);
        cc.tag_act = kTagActNeuron;
        cc.offset_proj = layout.off_qkv;
        cc.offset_out = layout.off_attn_out;
        cc.tag_weights = 18u;
        cc.offset_conv_w = (layer_idx < conv_w_layer_offs.size() && conv_w_layer_offs[layer_idx] != UINT64_MAX)
                               ? conv_w_layer_offs[layer_idx]
                               : 0ULL;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = next_msg();
        emit_gated_conv2d_dw_4core(cmd, cc);

        const bool out_is_dq = (find_vit_dq2(l.conv2d_out_proj_w) != nullptr);
        emit_vit_linear(cmd, S, H, H, layout.off_attn_out, kTagActNeuron,
                        out_is_dq ? layout.off_norm : layout.off_hidden,
                        l.conv2d_out_proj_w, nullptr, no_clamp, MatMulPostAct::None,
                        /*fuse_residual=*/!out_is_dq, layout.off_hidden,
                        false, 0u, 0u, true, msg);
        cmd.emit_all_cores_barrier(next_msg());
        if (out_is_dq) {
            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_norm;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, ra);
        }
    } else {
        // 2. QKV MatMul + fused LMEM Clamp/Bias: norm -> qkv (fused [S, 3H] or planar [Q, K, V])
        const uint32_t l_n_kv = (l.n_kv_heads > 0u) ? l.n_kv_heads : n_heads;
        const uint32_t q_dim = n_heads * D;
        const uint32_t kv_dim = l_n_kv * D;
        const uint64_t k_planar_off = layout.off_qkv + static_cast<uint64_t>(S) * q_dim * 2ULL;
        const uint64_t v_planar_off = k_planar_off + static_cast<uint64_t>(S) * kv_dim * 2ULL;
        if (l.separate_qkv) {
            const ggml_tensor* ws[3] = {l.q_w, l.k_w, l.v_w};
            const ggml_tensor* bs[3] = {l.q_b, l.k_b, l.v_b};
            const uint32_t out_dims[3] = {q_dim, kv_dim, kv_dim};
            const uint64_t out_offs[3] = {layout.off_qkv, k_planar_off, v_planar_off};
            const MatchedVitClamp cs[3] = {l.q_clamp, l.k_clamp, l.v_clamp};
            const uint32_t wslots[3] = {kVitSlotQW, kVitSlotKW, kVitSlotVW};
            const uint32_t bslots[3] = {kVitSlotQB, kVitSlotKB, kVitSlotVB};
            const VitLinearTagOverride ovs[3] = {
                use_tags ? VitLinearTagOverride{tag_map->q_w, tag_map->q_q, tag_map->q_b} : VitLinearTagOverride{},
                use_tags ? VitLinearTagOverride{tag_map->k_w, tag_map->k_q, tag_map->k_b} : VitLinearTagOverride{},
                use_tags ? VitLinearTagOverride{tag_map->v_w, tag_map->v_q, tag_map->v_b} : VitLinearTagOverride{},
            };
            bool dq_clamped = false;
            float dq_cmin = 0.0f, dq_cmax = 0.0f;
            for (int p = 0; p < 3; ++p) {
                const bool is_dq = (find_vit_dq2(ws[p]) != nullptr);
                uint64_t in_off = layout.off_norm;
                bool skip_in = false;
                if (is_dq && cs[p].has_in) {
                    if (dq_clamped && cs[p].in_min == dq_cmin && cs[p].in_max == dq_cmax) {
                        in_off = layout.off_clamp_tmp;
                    } else {
                        if (dq_clamped) cmd.emit_all_cores_barrier(next_msg());
                        in_off = emit_dq2_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, cs[p]);
                        dq_clamped = true;
                        dq_cmin = cs[p].in_min;
                        dq_cmax = cs[p].in_max;
                    }
                    skip_in = true;
                }
                emit_vit_linear(cmd, S, H, out_dims[p], in_off, kTagActNeuron, out_offs[p],
                                ws[p], bs[p], cs[p], MatMulPostAct::None, false, 0ULL,
                                as_template, wslots[p], bslots[p], skip_in, msg,
                                use_tags ? &ovs[p] : nullptr);
            }
            cmd.emit_all_cores_barrier(next_msg());
        } else {
            const bool is_dq = (find_vit_dq2(l.qkv_w) != nullptr);
            uint64_t in_off = (is_dq && l.q_clamp.has_in)
                                  ? emit_dq2_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.q_clamp)
                                  : layout.off_norm;
            const VitLinearTagOverride qkv_ov =
                use_tags ? VitLinearTagOverride{tag_map->qkv_w, tag_map->qkv_q, tag_map->qkv_b}
                         : VitLinearTagOverride{};
            emit_vit_linear(cmd, S, H, 3u * H, in_off, kTagActNeuron, layout.off_qkv,
                            l.qkv_w, l.qkv_b, l.q_clamp, MatMulPostAct::None, false, 0ULL,
                            as_template, kVitSlotQkvW, kVitSlotQkvB, is_dq, msg,
                            use_tags ? &qkv_ov : nullptr);
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 3. Optional Q/K/V-Norm + 2D Vision RoPE + Bidirectional FlashAttention (MHA or GQA): qkv -> attn_out
        {
            VisionAttentionConfig va;
            va.S = S;
            va.S_kv = S;
            va.n_heads = n_heads;
            va.n_kv_heads = l_n_kv;
            va.head_dim = D;
            va.apply_rope = l.has_rope;
            va.rope_split_2d = l.rope_split_2d;
            va.qkv_planar = l.separate_qkv;
            va.attn_scale = l.attn_scale;
            va.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
            va.has_v_norm = l.has_v_norm;
            va.rms_eps = l.q_norm_w ? l.q_norm_eps : l.v_norm_eps;
            if (use_tags && va.has_qk_norm) {
                va.tag_qk_norm_w = tag_map->q_norm_w.tag;
                va.tag_k_norm_w = tag_map->k_norm_w.tag;
                va.offset_q_norm_w = tag_map->q_norm_w.rem;
                va.offset_k_norm_w = tag_map->k_norm_w.rem;
            } else {
                va.tag_qk_norm_w = kTagLayerWeights;
                va.offset_q_norm_w = (as_template || !l.q_norm_w) ? 0ULL : wbuf->offset_of(l.q_norm_w);
                va.offset_k_norm_w = (as_template || !l.k_norm_w) ? 0ULL : wbuf->offset_of(l.k_norm_w);
            }
            va.tag_act = kTagActNeuron;
            va.offset_qkv = layout.off_qkv;
            va.offset_k_in = l.separate_qkv ? k_planar_off : 0ULL;
            va.offset_v_in = l.separate_qkv ? v_planar_off : 0ULL;
            va.offset_k_rot = layout.off_k_rot;
            va.offset_v_pad = layout.off_v_pad;
            va.offset_out = layout.off_attn_out;
            va.tag_rope_mask = kTagRopeMask;
            va.offset_rope_cos = layout.off_cos;
            va.offset_rope_sin = layout.off_sin;
            va.offset_tail_mask = (layer_idx < layout.layer_tmask_offs.size())
                                      ? layout.layer_tmask_offs[layer_idx]
                                      : layout.off_tmask;
            if (layer_idx < resolved_chunk_lens.size()) {
                va.chunk_lens = resolved_chunk_lens[layer_idx];
            }
            va.emit_end_barrier = true;
            va.barrier_msg_id = next_msg();
            emit_vision_attention_4core(cmd, va);
        }

        // 4. O-proj MatMul + optional Clamp/PostNorm + Residual Add (+ fused LN2 RMSNorm!) -> hidden / norm
        {
            const bool is_dq = (find_vit_dq2(l.o_w) != nullptr);
            uint64_t o_in_off = (is_dq && l.o_clamp.has_in)
                                    ? emit_dq2_in_clamp(layout.off_attn_out, layout.off_clamp_tmp, H, l.o_clamp)
                                    : layout.off_attn_out;
            const bool post_attn = (l.attn_post_norm_w != nullptr);
            const bool sep_res = post_attn || is_dq;
            const VitLinearTagOverride o_ov =
                use_tags ? VitLinearTagOverride{tag_map->o_w, tag_map->o_q, tag_map->o_b}
                         : VitLinearTagOverride{};
            emit_vit_linear(cmd, S, H, H, o_in_off, kTagActNeuron,
                            sep_res ? layout.off_norm : layout.off_hidden,
                            l.o_w, l.o_b, l.o_clamp, MatMulPostAct::None, !sep_res, layout.off_hidden,
                            as_template, kVitSlotOW, kVitSlotOB, is_dq, msg,
                            use_tags ? &o_ov : nullptr);
            cmd.emit_all_cores_barrier(next_msg());
            if (!post_attn && is_dq) {
                ResidualAddConfig ra;
                ra.M = S;
                ra.hidden = H;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = layout.off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = layout.off_norm;
                ra.tag_output = kTagActNeuron;
                ra.offset_output = layout.off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = next_msg();
                emit_residual_add_4core(cmd, ra);
            }
            if (post_attn) {
                RmsNormConfig pn;
                pn.M = S;
                pn.hidden = H;
                pn.eps = l.attn_post_norm_eps;
                pn.tag_input = kTagActNeuron;
                pn.offset_input = layout.off_norm;
                pn.tag_weight = use_tags ? tag_map->attn_post_norm_w.tag : kTagLayerWeights;
                pn.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->attn_post_norm_w.rem)
                                            : wbuf->offset_of(l.attn_post_norm_w);
                pn.tag_output = kTagActNeuron;
                pn.offset_output = layout.off_clamp_tmp;
                pn.weight_role = PatchRole::None;
                pn.emit_end_barrier = true;
                pn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, pn);

                if (l.is_rmsnorm && !as_template) {
                    // Fuse hidden += off_clamp_tmp and ln2 RMSNorm(hidden) -> off_norm into 1 pass!
                    ResidualRmsNormConfig rrn;
                    rrn.M = S;
                    rrn.hidden = H;
                    rrn.eps = l.ln2_eps;
                    rrn.tag_a = kTagActNeuron;
                    rrn.offset_a = layout.off_hidden;
                    rrn.tag_b = kTagActNeuron;
                    rrn.offset_b = layout.off_clamp_tmp;
                    rrn.tag_weight = use_tags ? tag_map->ln2_w.tag : kTagLayerWeights;
                    rrn.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ln2_w.rem)
                                                 : wbuf->offset_of(l.ln2_w);
                    rrn.tag_hidden_out = kTagActNeuron;
                    rrn.offset_hidden_out = layout.off_hidden;
                    rrn.tag_norm_out = kTagActNeuron;
                    rrn.offset_norm_out = layout.off_norm;
                    rrn.weight_role = PatchRole::None;
                    rrn.emit_end_barrier = true;
                    rrn.barrier_msg_id = next_msg();
                    emit_residual_rmsnorm_4core(cmd, rrn);
                    ln2_fused = true;
                } else {
                    ResidualAddConfig ra;
                    ra.M = S;
                    ra.hidden = H;
                    ra.tag_a = kTagActNeuron;
                    ra.offset_a = layout.off_hidden;
                    ra.tag_b = kTagActNeuron;
                    ra.offset_b = layout.off_clamp_tmp;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_output = layout.off_hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = next_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            }
        }
    }

    // 5. Pre-FFN Norm (LayerNorm or RMSNorm): hidden -> norm (skipped when already fused above!)
    if (!ln2_fused) {
        if (l.is_rmsnorm) {
            RmsNormConfig rn;
            rn.M = S;
            rn.hidden = H;
            rn.eps = l.ln2_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = layout.off_hidden;
            rn.tag_weight = use_tags ? tag_map->ln2_w.tag : kTagLayerWeights;
            rn.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ln2_w.rem)
                                        : (as_template ? 0ULL : wbuf->offset_of(l.ln2_w));
            rn.tag_output = kTagActNeuron;
            rn.offset_output = layout.off_norm;
            rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
            rn.patch_slot_id = kVitSlotLn2W;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        } else {
            LayerNormConfig ln;
            ln.M = S;
            ln.hidden = H;
            ln.eps = l.ln2_eps;
            ln.has_bias = (l.ln2_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = layout.off_hidden;
            ln.tag_weight = use_tags ? tag_map->ln2_w.tag : kTagLayerWeights;
            ln.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ln2_w.rem)
                                        : (as_template ? 0ULL : wbuf->offset_of(l.ln2_w));
            ln.tag_bias = (use_tags && l.ln2_b) ? tag_map->ln2_b.tag : kTagLayerWeights;
            ln.offset_bias = (use_tags && l.ln2_b)
                                 ? static_cast<uint64_t>(tag_map->ln2_b.rem)
                                 : ((as_template || !l.ln2_b) ? 0ULL : wbuf->offset_of(l.ln2_b));
            ln.tag_output = kTagActNeuron;
            ln.offset_output = layout.off_norm;
            ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
            ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
            ln.patch_slot_id = kVitSlotLn2W;
            ln.bias_slot_id = kVitSlotLn2B;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = next_msg();
            emit_layernorm_4core(cmd, ln);
        }
    }

    // 6. FFN Expansion (2-layer MLP or Gated GLU): norm -> ffn_h
    if (l.is_glu_ffn) {
        const bool g_dq = (find_vit_dq2(l.ffn_gate_w) != nullptr);
        const bool u_dq = (find_vit_dq2(l.fc1_w) != nullptr);
        const VitLinearTagOverride gate_ov =
            use_tags ? VitLinearTagOverride{tag_map->gate_w, tag_map->gate_q, tag_map->gate_b}
                     : VitLinearTagOverride{};
        const VitLinearTagOverride fc1_ov =
            use_tags ? VitLinearTagOverride{tag_map->fc1_w, tag_map->fc1_q, tag_map->fc1_b}
                     : VitLinearTagOverride{};
        uint64_t g_in = (g_dq && l.gate_clamp.has_in)
                            ? emit_dq2_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.gate_clamp)
                            : layout.off_norm;
        emit_vit_linear(cmd, S, H, l.ffn_size, g_in, kTagActNeuron, layout.off_ffn_h,
                        l.ffn_gate_w, l.ffn_gate_b, l.gate_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, g_dq, msg, use_tags ? &gate_ov : nullptr);

        uint64_t u_in = layout.off_norm;
        if (u_dq && l.up_clamp.has_in) {
            if (g_dq && l.gate_clamp.has_in &&
                l.up_clamp.in_min == l.gate_clamp.in_min && l.up_clamp.in_max == l.gate_clamp.in_max) {
                u_in = layout.off_clamp_tmp;
            } else {
                if (g_dq && l.gate_clamp.has_in) cmd.emit_all_cores_barrier(next_msg());
                u_in = emit_dq2_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp);
            }
        }
        emit_vit_linear(cmd, S, H, l.ffn_size, u_in, kTagActNeuron, layout.off_ffn_up,
                        l.fc1_w, l.fc1_b, l.up_clamp, MatMulPostAct::None, false, 0ULL,
                        false, 0u, 0u, u_dq, msg, use_tags ? &fc1_ov : nullptr);
        cmd.emit_all_cores_barrier(next_msg());

        SwiGluConfig sg;
        sg.M = S;
        sg.ffn_size = l.ffn_size;
        sg.act = l.ffn_glu_act;
        sg.tag_gate = kTagActNeuron;
        sg.offset_gate = layout.off_ffn_h;
        sg.tag_up = kTagActNeuron;
        sg.offset_up = layout.off_ffn_up;
        sg.tag_output = kTagActNeuron;
        sg.offset_output = layout.off_ffn_h;
        sg.emit_end_barrier = true;
        sg.barrier_msg_id = next_msg();
        emit_swiglu_4core(cmd, sg);
    } else {
        const bool u_dq = (find_vit_dq2(l.fc1_w) != nullptr);
        const VitLinearTagOverride fc1_ov =
            use_tags ? VitLinearTagOverride{tag_map->fc1_w, tag_map->fc1_q, tag_map->fc1_b}
                     : VitLinearTagOverride{};
        uint64_t u_in = (u_dq && l.up_clamp.has_in)
                            ? emit_dq2_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp)
                            : layout.off_norm;
        emit_vit_linear(cmd, S, H, l.ffn_size, u_in, kTagActNeuron, layout.off_ffn_h,
                        l.fc1_w, l.fc1_b, l.up_clamp,
                        l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh,
                        false, 0ULL, as_template, kVitSlotFc1W, kVitSlotFc1B, u_dq, msg,
                        use_tags ? &fc1_ov : nullptr);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 7. FC2/Down MatMul + optional Clamp/PostNorm + Residual Add -> hidden
    {
        const bool d_dq = (find_vit_dq2(l.fc2_w) != nullptr);
        const VitLinearTagOverride fc2_ov =
            use_tags ? VitLinearTagOverride{tag_map->fc2_w, tag_map->fc2_q, tag_map->fc2_b}
                     : VitLinearTagOverride{};
        uint64_t d_in = (d_dq && l.down_clamp.has_in)
                            ? emit_dq2_in_clamp(layout.off_ffn_h, l.is_glu_ffn ? layout.off_ffn_up : layout.off_ffn_h,
                                                l.ffn_size, l.down_clamp)
                            : layout.off_ffn_h;
        const bool post_ffn = (l.ffn_post_norm_w != nullptr);
        const bool sep_ffn_res = post_ffn || d_dq;
        emit_vit_linear(cmd, S, l.ffn_size, H, d_in, kTagActNeuron,
                        sep_ffn_res ? layout.off_norm : layout.off_hidden,
                        l.fc2_w, l.fc2_b, l.down_clamp, MatMulPostAct::None,
                        !sep_ffn_res, layout.off_hidden, as_template, kVitSlotFc2W, kVitSlotFc2B, d_dq, msg,
                        use_tags ? &fc2_ov : nullptr);
        cmd.emit_all_cores_barrier(next_msg());
        if (!post_ffn && d_dq) {
            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_norm;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, ra);
        }
        if (post_ffn) {
            RmsNormConfig pn;
            pn.M = S;
            pn.hidden = H;
            pn.eps = l.ffn_post_norm_eps;
            pn.tag_input = kTagActNeuron;
            pn.offset_input = layout.off_norm;
            pn.tag_weight = use_tags ? tag_map->ffn_post_norm_w.tag : kTagLayerWeights;
            pn.offset_weight = use_tags ? static_cast<uint64_t>(tag_map->ffn_post_norm_w.rem)
                                        : wbuf->offset_of(l.ffn_post_norm_w);
            pn.tag_output = kTagActNeuron;
            pn.offset_output = layout.off_clamp_tmp;
            pn.weight_role = PatchRole::None;
            pn.emit_end_barrier = true;
            pn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, pn);

            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = layout.off_hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = layout.off_clamp_tmp;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = layout.off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, ra);
        }
    }

    cmd.finalize();
    return cmd;
}

} // namespace cv84x6::backend
