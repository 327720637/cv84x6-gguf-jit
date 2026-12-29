#include "plans.hpp"
#include "vision_request.hpp"

#include <stdexcept>

namespace cv84x6::backend {

bool DenseLayerTemplate::matches(const TransformerLayerConfig& b, LayerPart requested) const {
    if (part != requested) return false;
    const auto& a = cfg;
    if (a.n_heads != b.n_heads || a.n_kv_heads != b.n_kv_heads || a.head_dim != b.head_dim ||
        a.hidden_size != b.hidden_size || a.rotary_dim != b.rotary_dim) return false;
    // Share only the arithmetic actually emitted by this part. In
    // particular a change in projection precision does not change the
    // FFN, and two different FFNs can use the same attention program.
    if (part == LayerPart::Ffn) {
        const auto& x = a.quant;
        const auto& y = b.quant;
        return a.ffn_size == b.ffn_size && a.ffn_glu_act == b.ffn_glu_act &&
               a.has_ffn_post_norm == b.has_ffn_post_norm &&
               a.ffn_post_norm_eps == b.ffn_post_norm_eps &&
               a.defer_ffn_post_norm == b.defer_ffn_post_norm &&
               a.has_out_scale == b.has_out_scale &&
               a.has_gated_ple == b.has_gated_ple &&
               a.ple_dim == b.ple_dim && a.ple_total_dim == b.ple_total_dim &&
               a.ple_glu_act == b.ple_glu_act &&
               a.ple_gate_tag == b.ple_gate_tag && a.ple_proj_tag == b.ple_proj_tag &&
               a.rms_eps == b.rms_eps &&
               a.skip_end_residual == b.skip_end_residual &&
               a.use_fused_swiglu == b.use_fused_swiglu && a.use_k_outer_resident_y == b.use_k_outer_resident_y &&
               x.group_size == y.group_size && x.half_pair_slots == y.half_pair_slots &&
               x.gate_bits == y.gate_bits && x.gate_sym_zp == y.gate_sym_zp &&
               x.up_bits == y.up_bits && x.up_sym_zp == y.up_sym_zp &&
               x.down_bits == y.down_bits && x.down_sym_zp == y.down_sym_zp &&
               x.ple_gate_bits == y.ple_gate_bits && x.ple_gate_sym_zp == y.ple_gate_sym_zp &&
               x.ple_proj_bits == y.ple_proj_bits && x.ple_proj_sym_zp == y.ple_proj_sym_zp;
    }
    if (part == LayerPart::OutputNorm)
        return a.quant.o_bits == b.quant.o_bits && a.quant.o_sym_zp == b.quant.o_sym_zp &&
               a.quant.group_size == b.quant.group_size && a.quant.half_pair_slots == b.quant.half_pair_slots &&
               a.has_o_bias == b.has_o_bias && a.has_attn_post_norm == b.has_attn_post_norm &&
               a.attn_post_norm_eps == b.attn_post_norm_eps &&
               a.rms_eps == b.rms_eps &&
               a.use_fused_res_norm == b.use_fused_res_norm && a.use_k_outer_resident_y == b.use_k_outer_resident_y;
    // All calls for an attention stage belong to this build (same KV
    // layout, flags, stream and mask). No projection weights are read.
    if (part == LayerPart::Attention)
        return a.has_qk_norm == b.has_qk_norm && a.has_full_qk_norm == b.has_full_qk_norm &&
               a.qk_norm_post_rope == b.qk_norm_post_rope &&
               a.has_v_norm == b.has_v_norm && a.v_norm_eps == b.v_norm_eps &&
               a.fused_qkv == b.fused_qkv &&
               a.k_eq_v == b.k_eq_v && a.fa_skip_kv_write == b.fa_skip_kv_write &&
               a.kv_bucket == b.kv_bucket && a.max_seq == b.max_seq &&
               a.fa_tag_kv_k_read == b.fa_tag_kv_k_read && a.fa_tag_kv_v_read == b.fa_tag_kv_v_read &&
               a.fa_tag_kv_k_write == b.fa_tag_kv_k_write && a.fa_tag_kv_v_write == b.fa_tag_kv_v_write &&
               a.fa_kv_read_stream_stride == b.fa_kv_read_stream_stride &&
               a.rope_mask.cos_off == b.rope_mask.cos_off && a.rope_mask.sin_off == b.rope_mask.sin_off &&
               a.rope_mask.mask_off == b.rope_mask.mask_off && a.rope_mask.kv_rows_off == b.rope_mask.kv_rows_off &&
               a.attn_output_gate == b.attn_output_gate &&
               a.attn_output_gate_separate == b.attn_output_gate_separate &&
               a.attn_output_gate_per_head == b.attn_output_gate_per_head &&
               a.has_attn_sinks == b.has_attn_sinks &&
               a.has_rope == b.has_rope &&
               a.rope_interleaved == b.rope_interleaved &&
               a.attn_scale == b.attn_scale && a.rms_eps == b.rms_eps;
    auto quant = [&](LayerQuantSpec q) {
        if (part == LayerPart::Qkv || part == LayerPart::Recurrent) {
            q.gate_bits = q.up_bits = q.down_bits = q.o_bits = 0;
            q.gate_sym_zp = q.up_sym_zp = q.down_sym_zp = q.o_sym_zp = 0;
            q.ple_gate_bits = q.ple_proj_bits = 0;
            q.ple_gate_sym_zp = q.ple_proj_sym_zp = 0;
        }
        return q;
    };
    return a.is_gdn == b.is_gdn && quant(a.quant) == quant(b.quant) && a.ffn_size == b.ffn_size &&
           a.ffn_glu_act == b.ffn_glu_act &&
           a.has_attn_post_norm == b.has_attn_post_norm && a.attn_post_norm_eps == b.attn_post_norm_eps &&
           a.has_ffn_post_norm == b.has_ffn_post_norm && a.ffn_post_norm_eps == b.ffn_post_norm_eps &&
           a.defer_ffn_post_norm == b.defer_ffn_post_norm &&
           a.has_prev_ffn_post_norm == b.has_prev_ffn_post_norm &&
           a.prev_ffn_post_norm_eps == b.prev_ffn_post_norm_eps &&
           a.has_out_scale == b.has_out_scale &&
           a.has_v_norm == b.has_v_norm && a.v_norm_eps == b.v_norm_eps &&
           a.fused_qkv == b.fused_qkv &&
           a.k_eq_v == b.k_eq_v && a.fa_skip_kv_write == b.fa_skip_kv_write &&
           a.kv_bucket == b.kv_bucket && a.max_seq == b.max_seq &&
           a.fa_tag_kv_k_read == b.fa_tag_kv_k_read && a.fa_tag_kv_v_read == b.fa_tag_kv_v_read &&
           a.fa_tag_kv_k_write == b.fa_tag_kv_k_write && a.fa_tag_kv_v_write == b.fa_tag_kv_v_write &&
           a.fa_kv_read_stream_stride == b.fa_kv_read_stream_stride &&
           a.rope_mask.cos_off == b.rope_mask.cos_off && a.rope_mask.sin_off == b.rope_mask.sin_off &&
           a.rope_mask.mask_off == b.rope_mask.mask_off && a.rope_mask.kv_rows_off == b.rope_mask.kv_rows_off &&
           a.has_gated_ple == b.has_gated_ple && a.ple_dim == b.ple_dim &&
           a.ple_total_dim == b.ple_total_dim && a.ple_glu_act == b.ple_glu_act &&
           a.ple_gate_tag == b.ple_gate_tag && a.ple_proj_tag == b.ple_proj_tag &&
           a.has_q_bias == b.has_q_bias && a.has_k_bias == b.has_k_bias &&
           a.has_v_bias == b.has_v_bias && a.has_o_bias == b.has_o_bias &&
           a.has_attn_gate_bias == b.has_attn_gate_bias &&
           a.has_qk_norm == b.has_qk_norm && a.has_full_qk_norm == b.has_full_qk_norm &&
           a.qk_norm_post_rope == b.qk_norm_post_rope &&
           a.attn_output_gate == b.attn_output_gate &&
           a.attn_output_gate_separate == b.attn_output_gate_separate &&
           a.attn_output_gate_per_head == b.attn_output_gate_per_head &&
           a.has_attn_sinks == b.has_attn_sinks &&
           a.has_rope == b.has_rope &&
           a.rope_interleaved == b.rope_interleaved &&
           a.attn_scale == b.attn_scale && a.rms_eps == b.rms_eps &&
           a.gdn_num_k_heads == b.gdn_num_k_heads && a.gdn_num_v_heads == b.gdn_num_v_heads &&
           a.gdn_head_dim == b.gdn_head_dim && a.gdn_conv_kernel == b.gdn_conv_kernel &&
           a.gdn_rec_state_bf16 == b.gdn_rec_state_bf16 &&
           a.gdn_serial_short == b.gdn_serial_short &&
           a.use_multi_proj == b.use_multi_proj && a.use_fused_swiglu == b.use_fused_swiglu &&
           a.use_fused_res_norm == b.use_fused_res_norm && a.use_k_outer_resident_y == b.use_k_outer_resident_y &&
           a.skip_start_barrier == b.skip_start_barrier &&
           a.fuse_input_res_norm == b.fuse_input_res_norm && a.skip_end_residual == b.skip_end_residual;
}

size_t CachedLlmPlan::launch_prefill(BareRuntime& rt, MultiFullnetRequest& req, BufferContext& weights) const {
    std::shared_ptr<IonBuffer> packed;
    VisionHalfPackHandle single_pack;
    if (!half_projections.empty()) {
        if (half_paired) {
            // The embedding graph has no logits output. Reuse its reserved
            // tag; even eight KV streams leave this address available.
            packed = weights.pack_half(rt, half_projections, true, true);
            req.inputs.push_back({packed->device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        } else {
            single_pack = pack_vision_half_cached(weights, rt, half_projections, true);
            if (!single_pack.dev_addr) {
                throw std::runtime_error("cv84x6-ggml: failed to pack F16 projections");
            }
            req.inputs.push_back({single_pack.dev_addr, make_tagged_addr(/*tag=*/16u, 0), 0});
        }
    }
    if (runs.empty()) {
        cmd.fill_request(req);
        rt.launch_sync(req);
        return 1;
    }
    AsyncScopeGuard async_guard(rt);
    const auto inputs = req.inputs;
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!layer_bases.empty()) {
            const auto& base = layer_bases.at(i);
            for (size_t j = 0; j < inputs.size(); ++j)
                req.inputs[j].user_addr = inputs[j].user_addr + base[extract_tag(inputs[j].compiled_addr)];
        }
        runs[i]->fill_request(req);
        rt.launch_async(req);
    }
    rt.sync_if_inflight();
    async_guard.dismiss();
    return runs.size();
}

} // namespace cv84x6::backend
