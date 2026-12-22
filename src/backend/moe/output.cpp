#include "request.hpp"

#include <cstring>

namespace cv84x6::backend {

uint8_t* MoeRequest::write_decode_input(const NeuronLayout& layout) {
    const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
    uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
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
    if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(layout);
    nextn.ready(NextTokenRows::HeadPolicy::MoE);
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
