#include "request.hpp"

#include <cstring>

namespace cv84x6::backend {

uint8_t* MoeRequest::write_decode_input(const NeuronLayout& layout) {
    const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
    uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.stage_in_ion, layout.hidden, 0, tok_bytes);
        rt->sync_all();
        return mapped_neuron;
    }
    if (mapped_neuron) {
        auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + layout.hidden);
        if (batch.input.use_fused_get_rows) {
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr, g.M,
                                      g.hidden_size, g.tok_embd_scale, dst_bf16);
        } else {
            std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
        }
        ctx.neuron_ion.flush(layout.hidden, tok_bytes);
    } else {
        if (batch.input.use_fused_get_rows) {
            ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
            dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr, g.M,
                                      g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        }
        ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, layout.hidden);
    }
    return mapped_neuron;
}

ggml_status MoeRequest::finish_decode(const NeuronLayout& layout) {
    if (g.has_output_norm && g.has_lm_head && g.n_outputs == g.M) {
        const bool norm_is_output =
            g.h_nextn_tensor != nullptr && (g.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
        if (state.gdn_is_replay || g.h_nextn_dev || norm_is_output) nextn.publish(layout);
        nextn.ready(NextTokenRows::HeadPolicy::MoE);
    } else if (g.has_output_norm && !g.has_lm_head && g.n_outputs > 0u) {
        const size_t n_elems = static_cast<size_t>(g.M) * g.hidden_size;
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            ctx.neuron_ion.invalidate(layout.hidden, n_elems * sizeof(uint16_t));
            nextn.materialize_h_nextn_from_hidden_bf16(
                reinterpret_cast<const uint16_t*>(m_neu + layout.hidden), g.M);
        } else {
            ctx.host_bf16_out.resize(n_elems);
            ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), layout.hidden);
            nextn.materialize_h_nextn_from_hidden_bf16(ctx.host_bf16_out.data(), g.M);
        }
    } else if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = layout.hidden;
    } else if (g.final_hidden_tensor != nullptr) {
        nextn.write_stage_hidden_from_ion(layout, g.M);
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
