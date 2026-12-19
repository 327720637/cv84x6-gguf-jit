#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

struct CpuRefKvCache {
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t max_seq = 0;
    uint32_t head_dim = 0;
    // Layout: [layer][h_kv * max_seq * head_dim + pos * head_dim + d]
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    // GDN persistent states (lazily initialized per GDN layer):
    //   gdn_conv[layer]: [conv_kernel * conv_dim] time-major [k, ch]
    //   gdn_rec[layer]:  [num_v_heads * head_dim * head_dim] layout S_T[vh, v, k]
    std::vector<std::vector<float>> gdn_conv;
    std::vector<std::vector<float>> gdn_rec;

    void init(uint32_t nl, uint32_t nkv, uint32_t ms, uint32_t hd);
    void clear();
};

// Exact pure-FP32 reference forward for a single Transformer layer directly from GGUF
// Input/Output hidden: [M, hidden_size] FP32
std::vector<float> cpu_ref_layer_forward(const GgufFile& gguf, uint32_t layer_idx,
                                         const std::vector<float>& hidden_in,
                                         uint32_t M, uint32_t start_pos,
                                         CpuRefKvCache& kv_cache);

// Dequantize a single token row from token_embd.weight directly from GGUF into FP32 [hidden_size]
std::vector<float> cpu_ref_embed_token(const GgufFile& gguf, uint32_t token_id);

// Exact pure-FP32 reference forward for the full model (all layers + output_norm + lm_head)
// Returns logits [vocab_size] for the LAST token of `token_ids`!
// Uses multi-threading (num_threads <= 0 auto-detects).
std::vector<float> cpu_ref_model_forward(const GgufFile& gguf,
                                         const std::vector<uint32_t>& token_ids,
                                         uint32_t start_pos,
                                         CpuRefKvCache& kv_cache,
                                         int num_threads = 0);

// Cosine similarity and max absolute error helpers
struct AccuracyStats {
    double cosine = 0.0;
    float max_abs_err = 0.0f;
    float mean_abs_err = 0.0f;
    uint32_t nan_count = 0;
    uint32_t inf_count = 0;
};

AccuracyStats compute_accuracy(const std::vector<float>& ref, const std::vector<float>& got);

} // namespace cv84x6
