#pragma once

#include "backend/buffer.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct ResolvedMoeWeights {
    uint64_t gate_w = 0, gate_q = 0, stride_gate = 0;
    uint64_t up_w = 0, up_q = 0, stride_up = 0;
    uint64_t down_w = 0, down_q = 0, stride_down = 0;
    uint32_t gate_bits = 4, up_bits = 4, down_bits = 4, group_size = 32;
    uint16_t gate_sym_zp = 0, up_sym_zp = 0, down_sym_zp = 0;
    MoeSlicedWeightLayout gate_sliced;
    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;
    bool has_shared = false, has_shared_gate = false;
    uint64_t sh_gate_w = 0, sh_gate_q = 0;
    uint64_t sh_up_w = 0, sh_up_q = 0;
    uint64_t sh_down_w = 0, sh_down_q = 0;
    uint64_t sh_gate_inp = 0;
    bool sh_gate_bf16 = false;
    uint32_t sh_gate_bits = 8, sh_up_bits = 8, sh_down_bits = 8;
    uint16_t sh_gate_sym_zp = 0, sh_up_sym_zp = 0, sh_down_sym_zp = 0;
};

bool resolve_moe_layer_weights(const MatchedLlmLayer& l,
                               BufferContext* wbuf0,
                               ResolvedMoeWeights& out);
const MoeAuxPack& ensure_moe_aux_pack(BufferContext* wbuf0,
                                      BareRuntime& rt,
                                      const MatchedLlmGraph& g);

} // namespace cv84x6::backend
