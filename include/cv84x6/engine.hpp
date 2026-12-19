#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6 {

constexpr uint8_t kTagHeadInput = 13; // Points to final token hidden state for output_norm + lm_head

struct EngineOptions {
    uint32_t max_seq = 2048;
    uint32_t prefill_chunk = 64;
    int num_threads = 0; // 0 = auto-detect (8 on EVB Cortex-A55)
    int dev_id = 0;
    std::string fw_path = "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so";
};

struct LoadBreakdown {
    double mmap_ms = 0.0;
    double repack_ms = 0.0;
    double tokenizer_ms = 0.0;
    double upload_ms = 0.0;
    double jit_patch_ms = 0.0;
    double total_ms = 0.0;

    size_t layer_weights_bytes = 0;
    size_t head_weights_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t cmd_buffers_bytes = 0;
    size_t scratch_bytes = 0;
    size_t total_static_ion_bytes = 0;
};

struct SamplingParams {
    float temperature = 0.0f; // 0.0 = deterministic greedy argmax
    float top_p = 1.0f;
    uint32_t seed = 42;
};

struct GenerationResult {
    std::vector<uint32_t> prompt_tokens;
    std::vector<uint32_t> generated_tokens;
    std::string text;
    std::string finish_reason; // "stop" or "length"

    double prefill_ms = 0.0;
    double ttft_ms = 0.0;
    double decode_total_ms = 0.0;
    double decode_npu_ms = 0.0;
    double decode_host_prep_ms = 0.0;
    double decode_logits_sample_ms = 0.0;
    uint32_t decode_launches_per_tok = 1;
    uint32_t total_prefill_launches = 0;
};

class GgufJitEngine {
public:
    GgufJitEngine() = default;
    ~GgufJitEngine() = default;

    GgufJitEngine(const GgufJitEngine&) = delete;
    GgufJitEngine& operator=(const GgufJitEngine&) = delete;

    // Load GGUF model onto CV84X6 NPU (zero tpu-mlir, zero libbmrt.so)
    bool load(const std::string& gguf_path, const EngineOptions& opts = {},
              std::string* err_msg = nullptr);

    void reset_kv();
    uint32_t kv_pos() const { return cur_pos_; }
    uint32_t max_seq() const { return opts_.max_seq; }

    const GgufFile& gguf() const { return gguf_; }
    const ModelConfig& model_config() const { return gguf_.model_config(); }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const LoadBreakdown& load_stats() const { return load_stats_; }

    // Forward a batch of tokens starting at cur_pos_, advances cur_pos_ by tokens.size(),
    // and returns FP32 logits [vocab_size] for the LAST token.
    std::vector<float> forward_prefill(const std::vector<uint32_t>& tokens,
                                       uint32_t* out_launches = nullptr);

    // Forward a single decode token at cur_pos_, advances cur_pos_ by 1,
    // and returns FP32 logits [vocab_size].
    // Uses 1 single MULTI_FULLNET launch (all 28 layers + output_norm + lm_head)!
    std::vector<float> forward_decode(uint32_t token_id,
                                      double* out_host_prep_ms = nullptr,
                                      double* out_npu_ms = nullptr,
                                      double* out_d2s_ms = nullptr);

    // Sample a token from FP32 logits
    static uint32_t sample_token(const std::vector<float>& logits,
                                 const SamplingParams& params,
                                 uint64_t& rng_state);

    // High-level generation (updates persistent KV cache so multi-turn calls continue seamlessly!)
    GenerationResult generate_tokens(const std::vector<uint32_t>& prompt_tokens,
                                     uint32_t max_new_tokens,
                                     const SamplingParams& sampling = {},
                                     std::function<void(uint32_t, const std::string&)> on_token = nullptr);

    // Pure-NPU timing helper: measure pure NPU execution time vs host overhead on current KV state
    size_t current_ion_bytes() const;

private:
    const UploadedCmdBuffer& get_or_build_decode_plan(uint32_t kv_bucket);
    const UploadedCmdBuffer& get_or_build_prefill_plan(uint32_t M, uint32_t kv_bucket);
    void embed_tokens_bf16(const std::vector<uint32_t>& tokens, std::vector<uint16_t>& out) const;
    void run_standalone_head(uint32_t last_token_index, std::vector<float>& out_logits);

    static uint32_t choose_decode_kv_bucket(uint32_t pos, uint32_t max_seq);

    EngineOptions opts_;
    GgufFile gguf_;
    BpeTokenizer tokenizer_;
    std::unique_ptr<BareRuntime> rt_;
    LoadBreakdown load_stats_;

    // Per-layer quant spec and offsets in layers_weights_ion_
    std::vector<LayerQuantSpec> layer_quants_;
    std::vector<LayerWeightOffsets> layer_offsets_;
    uint64_t kv_layer_stride_bytes_ = 0;

    // Head weight offsets in head_weights_ion_
    uint64_t output_norm_off_ = 0;
    uint64_t lm_head_w_off_ = 0;
    uint64_t lm_head_q_off_ = 0;
    uint32_t lm_head_bits_ = 8;
    uint32_t vocab_size_ = 0;

    // Static ION buffers
    IonBuffer layers_weights_ion_;
    IonBuffer head_weights_ion_;
    IonBuffer kv_k_ion_;
    IonBuffer kv_v_ion_;
    IonBuffer neuron_ion_;
    IonBuffer rope_mask_ion_;
    IonBuffer logits_ion_;

    NeuronLayout neuron_layout_;
    size_t max_rope_mask_bytes_ = 0;

    // Output head CMD (both raw for fusing into Decode 29-group and uploaded for standalone Prefill tail)
    MultiCoreCmdBuffer head_cmd_raw_;
    UploadedCmdBuffer head_cmd_up_;

    // Cached 29-group Decode plans keyed by kv_bucket
    std::unordered_map<uint32_t, UploadedCmdBuffer> decode_plans_;
    // Cached 28-group Prefill plans keyed by (uint64_t(M) << 32) | kv_bucket
    std::unordered_map<uint64_t, UploadedCmdBuffer> prefill_plans_;

    // Reusable host scratch buffers (zero per-token heap allocation!)
    std::vector<uint8_t> rope_host_buf_;
    std::vector<uint16_t> logits_bf16_buf_;
    std::vector<uint16_t> embed_bf16_buf_;

    uint32_t cur_pos_ = 0;
    size_t cached_cmd_ion_bytes_ = 0;
};

} // namespace cv84x6
