#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/tokenizer.hpp"
#include "cv84x6/vision_encoder.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6 {

constexpr uint8_t kTagHeadInput = 13; // Points to final token hidden state for output_norm + lm_head

struct EngineOptions {
    uint32_t max_seq = 2048;
    uint32_t prefill_chunk = 0; // 0 = auto (512 for hybrid GDN WY, 64 for Qwen3 FA)
    bool enable_wy_prefill = true;
    bool enable_q5k_unpack = true;
    bool enable_q6k_unpack = true;
    bool enable_q6k_lmhead_unpack = true;
    bool enable_multi_proj = true;          // Generic shared-input fused multi-projection MatMul
    bool enable_fused_swiglu = true;        // Generic in-LMEM fused gate+up+SwiGLU
    bool enable_fused_res_norm = true;      // Generic fused ResidualAdd + RMSNorm
    bool enable_k_outer_resident_y = true;  // Generic K-outer resident-Y multi-K tiling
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
    size_t gdn_state_bytes = 0;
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

    // Load multimodal vision projector (mmproj-BF16.gguf) onto shared BareRuntime
    bool load_mmproj(const std::string& mmproj_path, std::string* err_msg = nullptr);
    bool has_vision() const { return vision_ != nullptr && vision_->is_loaded(); }
    VisionEncoder* vision_encoder() { return vision_.get(); }
    const VisionEncoder* vision_encoder() const { return vision_.get(); }
    BareRuntime* runtime() { return rt_.get(); }

    void reset_kv();
    uint32_t kv_pos() const { return cur_pos_; }
    int32_t mrope_pos() const { return mrope_pos_; }
    uint32_t max_seq() const { return opts_.max_seq; }

    const GgufFile& gguf() const { return gguf_; }
    const ModelConfig& model_config() const { return gguf_.model_config(); }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const LoadBreakdown& load_stats() const { return load_stats_; }

    // Forward a batch of tokens starting at cur_pos_, advances cur_pos_ & mrope_pos_ by tokens.size(),
    // and returns FP32 logits [vocab_size] for the LAST token.
    std::vector<float> forward_prefill(const std::vector<uint32_t>& tokens,
                                       uint32_t* out_launches = nullptr);

    // Expand each single <|image_pad|> placeholder in `tokens` to `images[i].num_vis_tokens` copies
    std::vector<uint32_t> expand_multimodal_tokens(
        const std::vector<uint32_t>& tokens,
        const std::vector<VisionEncodeResult>& images) const;

    // Forward a multimodal prompt (text tokens + pre-encoded 4-core NPU vision embeddings) using 3D M-RoPE!
    std::vector<float> forward_prefill_multimodal(
        const std::vector<uint32_t>& expanded_tokens,
        const std::vector<VisionEncodeResult>& images,
        uint32_t* out_launches = nullptr);

    // High-level multimodal generation (updates persistent KV/GDN cache + mrope_pos_ for multi-turn follow-ups!)
    GenerationResult generate_multimodal(
        const std::vector<uint32_t>& expanded_tokens,
        const std::vector<VisionEncodeResult>& images,
        uint32_t max_new_tokens,
        const SamplingParams& sampling = {},
        std::function<void(uint32_t, const std::string&)> on_token = nullptr);

    // Evaluate exact continuous causal perplexity (PPL = exp(mean NLL)) over a fixed token sequence.
    // Resets KV/GDN state, processes tokens[:-1] via prefill chunks, and scores every position i -> tokens[i+1].
    double eval_ppl_tokens(const std::vector<uint32_t>& tokens,
                           double* out_mean_nll = nullptr,
                           size_t* out_steps = nullptr);

    // Forward a single decode token at cur_pos_, advances cur_pos_ by 1,
    // and returns FP32 logits [vocab_size].
    // Uses 1 single MULTI_FULLNET launch (all layers + output_norm + lm_head)!
    std::vector<float> forward_decode(uint32_t token_id,
                                      double* out_host_prep_ms = nullptr,
                                      double* out_npu_ms = nullptr,
                                      double* out_d2s_ms = nullptr);

    // Fast greedy decode step: downloads BF16 logits directly into reusable buffer and runs
    // SIMD/integer BF16 argmax with ZERO FP32 conversion or heap allocation!
    uint32_t forward_decode_greedy(uint32_t token_id,
                                   double* out_host_prep_ms = nullptr,
                                   double* out_npu_ms = nullptr,
                                   double* out_d2s_sample_ms = nullptr);

    // Sample a token from FP32 logits
    static uint32_t sample_token(const std::vector<float>& logits,
                                 const SamplingParams& params,
                                 uint64_t& rng_state);

    // Ultra-fast Greedy Argmax directly on BF16 uint16_t logits (NEON SIMD on aarch64)
    static uint32_t sample_bf16_greedy(const uint16_t* logits_bf16, size_t vocab_size);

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
    void embed_single_token_bf16(uint32_t token_id, std::vector<uint16_t>& out) const;
    void fill_decode_rope_and_mask_fast(int32_t logical_pos, uint32_t kv_pos,
                                        uint32_t kv_bucket);
    void run_standalone_head(uint32_t last_token_index, std::vector<float>& out_logits);
    GenerationResult finish_generation_from_logits(
        const std::vector<uint32_t>& prompt_tokens,
        const std::vector<float>& first_logits,
        double prefill_ms,
        uint32_t prefill_launches,
        uint32_t max_new_tokens,
        const SamplingParams& sampling,
        std::function<void(uint32_t, const std::string&)> on_token);

    static uint32_t choose_decode_kv_bucket(uint32_t pos, uint32_t max_seq);
    static uint32_t choose_prefill_kv_bucket(uint32_t pos, uint32_t max_seq);

    EngineOptions opts_;
    GgufFile gguf_;
    BpeTokenizer tokenizer_;
    std::unique_ptr<BareRuntime> rt_;
    std::unique_ptr<VisionEncoder> vision_;
    LoadBreakdown load_stats_;

    // Per-layer quant spec, offsets, and hybrid FA/GDN indices
    std::vector<LayerQuantSpec> layer_quants_;
    std::vector<LayerWeightOffsets> layer_offsets_;
    std::vector<int32_t> fa_layer_index_;   // -1 for GDN layers; 0..n_fa-1 for FA layers
    std::vector<int32_t> gdn_layer_index_;  // -1 for FA layers; 0..n_gdn-1 for GDN layers
    uint32_t n_fa_layers_ = 0;
    uint32_t n_gdn_layers_ = 0;
    bool has_attn_output_gate_ = false;
    bool has_qk_norm_ = false;
    uint64_t kv_layer_stride_bytes_ = 0;
    uint64_t gdn_conv_layer_stride_bytes_ = 0;
    uint64_t gdn_rec_layer_stride_bytes_ = 0;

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
    IonBuffer gdn_conv_ion_;
    IonBuffer gdn_rec_ion_;
    IonBuffer neuron_ion_;
    IonBuffer rope_mask_ion_;
    IonBuffer logits_ion_;

    NeuronLayout neuron_layout_;
    size_t max_rope_mask_bytes_ = 0;

    // Output head CMD (both raw for fusing into Decode 29-group and uploaded for standalone Prefill tail)
    MultiCoreCmdBuffer head_cmd_raw_;
    UploadedCmdBuffer head_cmd_up_;

    // Cached 29/33-group Decode plans keyed by kv_bucket (bounded LRU to keep long-ctx ION small!)
    static constexpr size_t kMaxCachedDecodePlans = 2;
    static constexpr size_t kMaxCachedPrefillPlans = 4;
    // Cached patched GDN decode layers (kv_bucket-independent: reuse across bucket switches!)
    std::vector<MultiCoreCmdBuffer> gdn_decode_layer_cmds_;
    std::unordered_map<uint32_t, UploadedCmdBuffer> decode_plans_;
    std::deque<uint32_t> decode_plan_lru_;
    // Cached full-chunk Prefill plans (M == opts_.prefill_chunk) keyed by (uint64_t(M) << 32) | kv_bucket
    std::unordered_map<uint64_t, UploadedCmdBuffer> prefill_plans_;
    std::deque<uint64_t> prefill_plan_lru_;
    // Single-slot cache for variable tail Prefill chunks (M != opts_.prefill_chunk) to bound ION usage
    uint64_t tail_prefill_key_ = 0;
    UploadedCmdBuffer tail_prefill_plan_;

    // Precomputed RoPE inv_freq and reusable host scratch buffers (zero per-token heap allocation!)
    std::vector<double> rope_inv_freq_;
    std::vector<uint8_t> rope_host_buf_;
    std::vector<uint16_t> logits_bf16_buf_;
    std::vector<uint16_t> embed_bf16_buf_;
    uint32_t image_pad_id_ = 248056u;
    uint32_t vision_start_id_ = 248053u;
    uint32_t vision_end_id_ = 248054u;

    uint32_t cur_pos_ = 0;
    int32_t mrope_pos_ = 0;
    size_t cached_cmd_ion_bytes_ = 0;
};

} // namespace cv84x6
