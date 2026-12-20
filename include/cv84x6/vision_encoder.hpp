#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/vision.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cv84x6 {

struct VisionLoadStats {
    double parse_ms = 0.0;
    double pack_upload_ms = 0.0;
    double total_ms = 0.0;
    size_t static_weights_ion_bytes = 0;
};

struct VisionEncodeStats {
    // Batched calls report amortized times per image and peak memory per batch.
    uint32_t batch_size = 1;
    uint32_t orig_w = 0;
    uint32_t orig_h = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t num_patches = 0;
    uint32_t num_vis_tokens = 0;
    bool plan_cache_hit = false;

    double preprocess_ms = 0.0;
    double jit_ms = 0.0;
    double upload_ms = 0.0;
    double npu_ms = 0.0;
    double download_ms = 0.0;
    double total_ms = 0.0;

    size_t act_ion_bytes = 0;
    size_t dyn_ion_bytes = 0;
    size_t cmd_ion_bytes = 0;
    size_t out_ion_bytes = 0;
    size_t total_ion_bytes = 0;
};

struct VisionEncodeResult {
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t num_vis_tokens = 0;
    uint32_t out_dim = 0;
    std::vector<uint16_t> embeds_bf16; // [num_vis_tokens, out_dim] BF16
    VisionEncodeStats stats;
};

// 100% 4-Core NPU Vision Encoder (zero tpu-mlir, zero libbmrt.so)
// Dynamically supports arbitrary image resolutions via 1-launch 26-group MULTI_FULLNET.
class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder() = default;

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Load mmproj-BF16.gguf weights onto shared BareRuntime ION
    bool load(const std::string& mmproj_path, BareRuntime& rt, std::string* err_msg = nullptr);

    bool is_loaded() const { return loaded_; }
    const VisionConfig& vision_config() const { return mmproj_.vision_config(); }
    const VisionLoadStats& load_stats() const { return load_stats_; }

    // Encode an RGB image or image file into [num_vis_tokens, projection_dim] BF16 embeddings on 4-core NPU
    bool encode_image(const ImageRgb& img, VisionEncodeResult& out,
                      uint64_t min_pixels = 65536ULL, uint64_t max_pixels = 16777216ULL,
                      std::string* err_msg = nullptr);
    bool encode_image_file(const std::string& path, VisionEncodeResult& out,
                           uint64_t min_pixels = 65536ULL, uint64_t max_pixels = 16777216ULL,
                           std::string* err_msg = nullptr);

    // Encode 1..kMaxVisionImages same-grid RGB images in one submission.
    // Preserves order and per-image coordinates. On error out is unchanged.
    bool encode_batch(const std::vector<ImageRgb>& images, std::vector<VisionEncodeResult>& out,
                      uint64_t min_pixels = 65536ULL, uint64_t max_pixels = 16777216ULL,
                      std::string* err_msg = nullptr);

    // Release temporary dynamic buffers (act/dyn/cmd/out) while keeping static weights loaded
    void release_dynamic_cache();

    size_t current_ion_bytes() const;

private:
    bool ensure_plan(uint32_t grid_h, uint32_t grid_w, uint32_t images,
                     double& out_jit_ms, bool& out_cache_hit);
    bool encode_impl(const ImageRgb* images, uint32_t count, VisionEncodeResult* outputs,
                     uint64_t min_pixels, uint64_t max_pixels, std::string* err_msg);

    bool loaded_ = false;
    BareRuntime* rt_ = nullptr;
    GgufFile mmproj_;
    VisionLoadStats load_stats_;
    VitWeightOffsets w_off_;

    // Static ION weights (all 24 ViT blocks + patch_embd + pos_embd + post_ln + merger)
    IonBuffer weights_ion_;

    // Single-slot dynamic resolution cache (bounded peak ION across arbitrary dynamic resolutions!)
    uint32_t cached_gh_ = 0;
    uint32_t cached_gw_ = 0;
    VitActLayout cached_act_;
    VitDynamicLayout cached_dyn_;
    IonBuffer act_ion_;
    IonBuffer dyn_ion_;
    IonBuffer out_ion_;
    MultiFullnetRequest plan_cmd_;
    IonBuffer plan_storage_;
    std::vector<uint8_t> dyn_host_buf_;
};

} // namespace cv84x6
