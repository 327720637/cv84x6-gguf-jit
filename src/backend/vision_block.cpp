#include "vision_request.hpp"

namespace cv84x6::backend {

MultiCoreCmdBuffer VitRequest::build_vit_block_cmd(const VitLayout& layout, const MatchedVitLayer& l,
                                                   bool as_template, bool emit_start_barrier) {
    MultiCoreCmdBuffer cmd(rt->topology());
    uint16_t msg = 0x18;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };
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
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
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
        ln.tag_weight = kTagLayerWeights;
        ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
        ln.tag_bias = kTagLayerWeights;
        ln.offset_bias = (as_template || !l.ln1_b) ? 0ULL : wbuf->offset_of(l.ln1_b);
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

    auto emit_in_clamp = [&](uint64_t src_off, uint64_t dst_off, uint32_t dim, const MatchedVitClamp& cl) -> uint64_t {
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
        cc.barrier_msg_id = next_msg();
        emit_clamp_4core(cmd, cc);
        return dst_off;
    };

    // 2. QKV BF16 MatMul + optional Clamp/Bias: norm -> qkv (fused [S, 3H] or planar [3, S, H])
    if (l.separate_qkv) {
        const uint64_t plane_bytes = static_cast<uint64_t>(S) * H * 2ULL;
        const ggml_tensor* ws[3] = {l.q_w, l.k_w, l.v_w};
        const ggml_tensor* bs[3] = {l.q_b, l.k_b, l.v_b};
        const MatchedVitClamp cs[3] = {l.q_clamp, l.k_clamp, l.v_clamp};
        const uint32_t wslots[3] = {kVitSlotQW, kVitSlotKW, kVitSlotVW};
        const uint32_t bslots[3] = {kVitSlotQB, kVitSlotKB, kVitSlotVB};
        for (int p = 0; p < 3; ++p) {
            uint64_t in_off = emit_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, cs[p]);
            Bf16MatMulConfig mm;
            mm.M = S;
            mm.K = H;
            mm.N = H;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = in_off;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = layout.off_qkv + static_cast<uint64_t>(p) * plane_bytes;
            mm.tag_weight = vit_w_tag(ws[p]);
            mm.offset_weight = as_template ? 0ULL : vit_w_off(ws[p]);
            mm.has_bias = (bs[p] != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = (as_template || !bs[p]) ? 0ULL : wbuf->offset_of(bs[p]);
            mm.has_out_clamp = cs[p].has_out;
            mm.out_clamp_min = cs[p].out_min;
            mm.out_clamp_max = cs[p].out_max;
            mm.patch_slot_id = wslots[p];
            mm.bias_slot_id = bslots[p];
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            if (cs[p].has_in && p < 2) {
                cmd.emit_all_cores_barrier(next_msg());
            }
        }
        cmd.emit_all_cores_barrier(next_msg());
    } else {
        uint64_t in_off = emit_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.q_clamp);
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.K = H;
        mm.N = 3u * H;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = kTagActNeuron;
        mm.offset_output = layout.off_qkv;
        mm.tag_weight = vit_w_tag(l.qkv_w);
        mm.offset_weight = as_template ? 0ULL : vit_w_off(l.qkv_w);
        mm.has_bias = (l.qkv_b != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = (as_template || !l.qkv_b) ? 0ULL : wbuf->offset_of(l.qkv_b);
        mm.has_out_clamp = l.q_clamp.has_out;
        mm.out_clamp_min = l.q_clamp.out_min;
        mm.out_clamp_max = l.q_clamp.out_max;
        mm.patch_slot_id = kVitSlotQkvW;
        mm.bias_slot_id = kVitSlotQkvB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 3. Optional Q/K/V-Norm + 2D Vision RoPE + Bidirectional FlashAttention: qkv -> attn_out
    {
        VisionAttentionConfig va;
        va.S = S;
        va.S_kv = S;
        va.n_heads = n_heads;
        va.head_dim = D;
        va.apply_rope = l.has_rope;
        va.rope_split_2d = l.rope_split_2d;
        va.qkv_planar = l.separate_qkv;
        va.attn_scale = l.attn_scale;
        va.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
        va.has_v_norm = l.has_v_norm;
        va.rms_eps = l.q_norm_w ? l.q_norm_eps : l.v_norm_eps;
        va.tag_qk_norm_w = kTagLayerWeights;
        va.offset_q_norm_w = (as_template || !l.q_norm_w) ? 0ULL : wbuf->offset_of(l.q_norm_w);
        va.offset_k_norm_w = (as_template || !l.k_norm_w) ? 0ULL : wbuf->offset_of(l.k_norm_w);
        va.tag_act = kTagActNeuron;
        va.offset_qkv = layout.off_qkv;
        va.offset_k_rot = layout.off_k_rot;
        va.offset_v_pad = layout.off_v_pad;
        va.offset_out = layout.off_attn_out;
        va.tag_rope_mask = kTagRopeMask;
        va.offset_rope_cos = layout.off_cos;
        va.offset_rope_sin = layout.off_sin;
        va.offset_tail_mask = layout.off_tmask;
        va.emit_end_barrier = true;
        va.barrier_msg_id = next_msg();
        emit_vision_attention_4core(cmd, va);
    }

    // 4. O-proj BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
    {
        uint64_t o_in_off = emit_in_clamp(layout.off_attn_out, layout.off_clamp_tmp, H, l.o_clamp);
        const bool post_attn = (l.attn_post_norm_w != nullptr);
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.K = H;
        mm.N = H;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = o_in_off;
        mm.tag_output = kTagActNeuron;
        mm.offset_output = post_attn ? layout.off_norm : layout.off_hidden;
        mm.tag_weight = vit_w_tag(l.o_w);
        mm.offset_weight = as_template ? 0ULL : vit_w_off(l.o_w);
        mm.has_bias = (l.o_b != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = (as_template || !l.o_b) ? 0ULL : wbuf->offset_of(l.o_b);
        mm.has_out_clamp = l.o_clamp.has_out;
        mm.out_clamp_min = l.o_clamp.out_min;
        mm.out_clamp_max = l.o_clamp.out_max;
        mm.fuse_residual = !post_attn;
        mm.tag_residual = kTagActNeuron;
        mm.offset_residual = layout.off_hidden;
        mm.patch_slot_id = kVitSlotOW;
        mm.bias_slot_id = kVitSlotOB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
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

    // 5. Pre-FFN Norm (LayerNorm or RMSNorm): hidden -> norm
    if (l.is_rmsnorm) {
        RmsNormConfig rn;
        rn.M = S;
        rn.hidden = H;
        rn.eps = l.ln2_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = layout.off_hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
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
        ln.tag_weight = kTagLayerWeights;
        ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
        ln.tag_bias = kTagLayerWeights;
        ln.offset_bias = (as_template || !l.ln2_b) ? 0ULL : wbuf->offset_of(l.ln2_b);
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

    // 6. FFN Expansion (2-layer MLP or Gated GLU): norm -> ffn_h
    if (l.is_glu_ffn) {
        uint64_t g_in = emit_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.gate_clamp);
        Bf16MatMulConfig mg;
        mg.M = S;
        mg.K = H;
        mg.N = l.ffn_size;
        mg.tag_input = kTagActNeuron;
        mg.offset_input = g_in;
        mg.tag_output = kTagActNeuron;
        mg.offset_output = layout.off_ffn_h;
        mg.tag_weight = vit_w_tag(l.ffn_gate_w);
        mg.offset_weight = vit_w_off(l.ffn_gate_w);
        mg.has_bias = (l.ffn_gate_b != nullptr);
        mg.tag_bias = kTagLayerWeights;
        mg.offset_bias = l.ffn_gate_b ? wbuf->offset_of(l.ffn_gate_b) : 0ULL;
        mg.has_out_clamp = l.gate_clamp.has_out;
        mg.out_clamp_min = l.gate_clamp.out_min;
        mg.out_clamp_max = l.gate_clamp.out_max;
        mg.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mg);
        if (l.up_clamp.has_in) cmd.emit_all_cores_barrier(next_msg());

        uint64_t u_in = emit_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp);
        Bf16MatMulConfig mu;
        mu.M = S;
        mu.K = H;
        mu.N = l.ffn_size;
        mu.tag_input = kTagActNeuron;
        mu.offset_input = u_in;
        mu.tag_output = kTagActNeuron;
        mu.offset_output = layout.off_ffn_up;
        mu.tag_weight = vit_w_tag(l.fc1_w);
        mu.offset_weight = vit_w_off(l.fc1_w);
        mu.has_bias = (l.fc1_b != nullptr);
        mu.tag_bias = kTagLayerWeights;
        mu.offset_bias = l.fc1_b ? wbuf->offset_of(l.fc1_b) : 0ULL;
        mu.has_out_clamp = l.up_clamp.has_out;
        mu.out_clamp_min = l.up_clamp.out_min;
        mu.out_clamp_max = l.up_clamp.out_max;
        mu.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mu);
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
        uint64_t u_in = emit_in_clamp(layout.off_norm, layout.off_clamp_tmp, H, l.up_clamp);
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.K = H;
        mm.N = l.ffn_size;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = u_in;
        mm.tag_output = kTagActNeuron;
        mm.offset_output = layout.off_ffn_h;
        mm.tag_weight = vit_w_tag(l.fc1_w);
        mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc1_w);
        mm.has_bias = (l.fc1_b != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = (as_template || !l.fc1_b) ? 0ULL : wbuf->offset_of(l.fc1_b);
        mm.post_act = l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
        mm.has_out_clamp = l.up_clamp.has_out;
        mm.out_clamp_min = l.up_clamp.out_min;
        mm.out_clamp_max = l.up_clamp.out_max;
        mm.patch_slot_id = kVitSlotFc1W;
        mm.bias_slot_id = kVitSlotFc1B;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 7. FC2/Down BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
    {
        uint64_t d_in = l.down_clamp.has_in
                            ? emit_in_clamp(layout.off_ffn_h, l.is_glu_ffn ? layout.off_ffn_up : layout.off_ffn_h, l.ffn_size, l.down_clamp)
                            : layout.off_ffn_h;
        const bool post_ffn = (l.ffn_post_norm_w != nullptr);
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.K = l.ffn_size;
        mm.N = H;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = d_in;
        mm.tag_output = kTagActNeuron;
        mm.offset_output = post_ffn ? layout.off_norm : layout.off_hidden;
        mm.tag_weight = vit_w_tag(l.fc2_w);
        mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc2_w);
        mm.has_bias = (l.fc2_b != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = (as_template || !l.fc2_b) ? 0ULL : wbuf->offset_of(l.fc2_b);
        mm.has_out_clamp = l.down_clamp.has_out;
        mm.out_clamp_min = l.down_clamp.out_min;
        mm.out_clamp_max = l.down_clamp.out_max;
        mm.fuse_residual = !post_ffn;
        mm.tag_residual = kTagActNeuron;
        mm.offset_residual = layout.off_hidden;
        mm.patch_slot_id = kVitSlotFc2W;
        mm.bias_slot_id = kVitSlotFc2B;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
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
