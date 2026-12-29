#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_moe.hpp"
#include "ggml.h"
#ifdef CV84X6_ENABLE_BMLIB
#include "cv84x6/runtime.hpp"
#endif

#include <string>
#include <vector>

namespace cv84x6::backend {

struct BufferContext;

struct RepackedTensorInfo {
    uint64_t w_offset = 0;      // Offset of expert 0 weights inside owning buffer
    uint64_t q_offset = 0;      // Offset of expert 0 scale_zp inside owning buffer
    uint64_t expert_stride = 0; // Byte stride between consecutive experts (when E > 1, legacy layout)
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t E = 1;
    uint32_t weight_bits = 4;
    uint32_t group_size = 32;
    uint16_t sym_zp_bf16 = 0;   // 0 = 4B scale_zp; 0x4100/0x4300 = 2B symmetric scale_bf16
    bool exact_g128 = false;
    ggml_type orig_type = GGML_TYPE_Q4_K;
    MoeSlicedWeightLayout moe_sliced; // Populated when E > 1 uses Expert-Major N-Sliced GDMA_gather layout
    // Only kept on host mock mode (non-bmlib) for exact CPU simulation tests
#ifndef CV84X6_ENABLE_BMLIB
    std::vector<Dq2PackedWeight> host_packed_exps;
#endif
};

#ifdef CV84X6_ENABLE_BMLIB
struct MoeAuxLayerOffsets {
    uint64_t gdn_conv_w_off = 0;
    uint64_t ple_conv_w_off = 0;
    uint64_t sc_conv_w_off = 0;
    uint64_t gdn_alpha_bf16_off = 0;
    uint64_t gdn_beta_bf16_off = 0;
    uint64_t router_w_bf16_off = 0;
    uint64_t router_bias_off = 0;
    uint64_t exp_probs_b_off = 0;
    uint64_t down_exps_scale_off = 0;
    bool gdn_alpha_is_bf16 = false;
    bool gdn_beta_is_bf16 = false;
    bool router_is_bf16 = false;
    bool has_router_bias = false;
    bool has_exp_probs_b = false;
    bool has_down_exps_scale = false;
    std::vector<float> router_bias_host;
    std::vector<float> exp_probs_b_host;
    std::vector<float> down_exps_scale_host;
};

struct MoeAuxPack {
    IonBuffer aux_ion;
    uint64_t iota_u32_off = 0; // [max_E] uint32_t {0, 1, ..., max_E-1} for on-chip Top-K
    uint32_t max_experts = 0;
    std::vector<MoeAuxLayerOffsets> layers;
};

struct HalfProjection {
    uint64_t source, dest;
    uint32_t rows, width;
    bool operator==(const HalfProjection& b) const {
        return source == b.source && dest == b.dest && rows == b.rows && width == b.width;
    }
    uint64_t end(bool pair = true) const { return dest + uint64_t(rows) * width * (pair ? 4u : 2u); }
};
#endif

bool map_ggml_quant_type(ggml_type tp, GgmlType& out);
bool is_repackable_weight(const ggml_tensor* t);
void calc_repacked_layout(const ggml_tensor* t, size_t& out_w_bytes, size_t& out_q_offset, size_t& out_q_bytes,
                          size_t& out_expert_stride, size_t& out_total_bytes, uint32_t& out_bits,
                          uint32_t& out_group_size);
void repack_and_upload_tensor(BufferContext* ctx, ggml_tensor* tensor, const uint8_t* raw_data);
void repack_and_upload_row_k_slices(const std::vector<BufferContext*>& rank_bufs,
                                    const std::vector<ggml_tensor*>& rank_views,
                                    const uint8_t* raw_full,
                                    ggml_type type,
                                    uint32_t K_full,
                                    uint32_t N,
                                    uint32_t E);

#ifdef CV84X6_ENABLE_BMLIB
std::string scale_group_key(const ggml_tensor* t);
bool resolve_weight_meta(const ggml_tensor* t, BufferContext*& out_buf, RepackedTensorInfo& out_meta);
bool resolve_head_weight_meta(const ggml_tensor* t, BufferContext*& out_buf, RepackedTensorInfo& out_meta);
uint64_t ensure_gdn_conv_w_transposed_addr(BufferContext* wbuf, const ggml_tensor* conv_w, BareRuntime& rt);
bool map_ggml_embd_type(ggml_type tp, GgmlType& out);
void dequant_embd_rows_to_bf16(const ggml_tensor* embd_w, GgmlType gt, const int32_t* tok_ids, uint32_t n_rows,
                               uint32_t hidden_size, float scale, uint16_t* dst_bf16);
#endif

} // namespace cv84x6::backend
