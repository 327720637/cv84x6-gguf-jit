#pragma once

#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cv84x6 {

// ============================================================================
// Pure C++17 Image Decode, Qwen3-VL/Qwen3.5 Preprocessing, 2D/3D RoPE,
// and 4-Core NPU ViT JIT Command Buffer Builders (zero external libraries!)
// ============================================================================

// Fixed Tag assignment for standalone 1-launch 26-group 4-Core NPU Vision Encoder
constexpr uint8_t kTagVitAct = 4;        // Activation scratch (hidden, norm, qkv, k_rot, v_pad, ffn_mid, th_scratch)
constexpr uint8_t kTagVitWeights = 9;    // Static BF16/F32 ViT weights (patch_embd, pos_embd, 24 blocks, post_ln, merger)
constexpr uint8_t kTagVitDynamic = 10;   // Per-image dynamic inputs (pixels, B_h, B_w_even/odd, 2D RoPE cos/sin, tail_mask)
constexpr uint8_t kTagVitOut = 12;       // Final merged vision embeddings [S/4, projection_dim] BF16

// PatchTable slot IDs inside a single ViT block template (patched 24x for blocks 0..23)
enum VitPatchSlot : uint32_t {
    kVitSlotLn1W = 201,
    kVitSlotLn1B = 202,
    kVitSlotQkvW = 203,
    kVitSlotQkvB = 204,
    kVitSlotOutW = 205,
    kVitSlotOutB = 206,
    kVitSlotLn2W = 207,
    kVitSlotLn2B = 208,
    kVitSlotUpW = 209,
    kVitSlotUpB = 210,
    kVitSlotDownW = 211,
    kVitSlotDownB = 212,
};

struct ImageRgb {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb; // Row-major [height, width, 3] RGB888
};

// Decode PNG/JPEG/BMP/PPM/TGA/GIF from file path or memory bytes (via stb_image.h)
bool load_image_rgb(const std::string& path, ImageRgb& out, std::string* err_msg = nullptr);
bool decode_image_rgb_memory(const uint8_t* data, size_t size, ImageRgb& out,
                             std::string* err_msg = nullptr);

// Exact Qwen2VL / Qwen3.5 smart_resize (banker's rounding matching Python round())
bool smart_resize(uint32_t height, uint32_t width,
                  uint64_t min_pixels, uint64_t max_pixels,
                  uint32_t factor, uint32_t& out_h, uint32_t& out_w,
                  std::string* err_msg = nullptr);

// Pillow-compatible Catmull-Rom (a=-0.5) bicubic resize (supports both upsampling & anti-aliased downsampling)
void pil_resize_bicubic(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                        uint8_t* dst, uint32_t dst_w, uint32_t dst_h);

struct PreprocessedImage {
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;       // Resized height / patch_size (multiple of spatial_merge_size)
    uint32_t grid_w = 0;       // Resized width / patch_size (multiple of spatial_merge_size)
    uint32_t num_patches = 0;  // grid_t * grid_h * grid_w
    uint32_t num_vis_tokens = 0; // num_patches / (spatial_merge_size^2)
    uint32_t patch_dim = 0;    // 3 * temporal_patch_size * patch_size * patch_size (1536)

    // Patch pixel vectors [num_patches, patch_dim] in 2x2 merge-block order:
    //   each row holds [frame0(C,pH,pW), frame1(C,pH,pW)] matching v.patch_embd.weight + .weight.1
    std::vector<float> pixels_f32;
    std::vector<uint16_t> pixels_bf16;

    // 2D Vision RoPE tables [num_patches, head_dim/2] FP32
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;

    // Separable bilinear interpolation weights for 4-core NPU 2D learned pos_embed:
    //   bh:      [grid_h, side] BF16
    //   bw_even: [grid_w/2, side] BF16 (even columns j=0,2,4,...)
    //   bw_odd:  [grid_w/2, side] BF16 (odd columns j=1,3,5,...)
    uint32_t pos_grid_side = 48;
    std::vector<uint16_t> bh_bf16;
    std::vector<uint16_t> bw_even_bf16;
    std::vector<uint16_t> bw_odd_bf16;
};

// Full Qwen3.5 image preprocessing pipeline:
//   smart_resize -> Pillow bicubic resize -> normalize -> merge-block patchify -> 2D RoPE & bilinear tables
bool preprocess_qwen35_image(const ImageRgb& img,
                             const VisionConfig& vcfg,
                             PreprocessedImage& out,
                             uint64_t min_pixels = 65536ULL,
                             uint64_t max_pixels = 16777216ULL,
                             std::string* err_msg = nullptr);

// Build 3D M-RoPE position IDs [3, seq_len] (rows: T, H, W) for a multimodal prompt
// containing 0, 1, or more images. Returns the next logical 1D position index after the prompt!
struct ImageGridDim {
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
};

int32_t build_mrope_position_ids(const std::vector<uint32_t>& token_ids,
                                 const std::vector<ImageGridDim>& image_grids,
                                 uint32_t image_pad_id,
                                 uint32_t spatial_merge_size,
                                 int32_t start_mrope_pos,
                                 std::vector<int32_t>& out_pos3);

// ============================================================================
// 4-Core NPU ViT Layouts & JIT Builders
// ============================================================================

struct VitBlockWeightOffsets {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t up_w = 0, up_b = 0;
    uint64_t down_w = 0, down_b = 0;
};

struct VitWeightOffsets {
    uint64_t patch_w = 0;    // [hidden, 1536] BF16 (concat of patch_embd.weight + .weight.1)
    uint64_t patch_b = 0;    // [hidden] F32
    uint64_t pos_emb_w = 0;  // [side*side, hidden] BF16
    std::vector<VitBlockWeightOffsets> blocks;
    uint64_t post_ln_w = 0, post_ln_b = 0;
    uint64_t mm0_w = 0, mm0_b = 0; // [merge_dim, merge_dim] BF16, [merge_dim] F32
    uint64_t mm2_w = 0, mm2_b = 0; // [proj_dim, merge_dim] BF16, [proj_dim] F32
    uint64_t total_bytes = 0;
};

struct VitActLayout {
    uint32_t images = 1;
    uint64_t hidden = 0;      // [S, hidden] BF16 (in-place residual stream across 24 blocks)
    uint64_t norm = 0;        // [S, hidden] BF16 (also aliases post_ln output = merger input [S/4, 4*hidden]!)
    uint64_t qkv = 0;         // [S, 3*hidden] BF16
    uint64_t k_rot = 0;       // [n_heads, S_pad, head_dim] BF16
    uint64_t v_pad = 0;       // [n_heads, S_pad, head_dim] BF16
    uint64_t attn_out = 0;    // [S, hidden] BF16
    uint64_t proj_tmp = 0;    // [S, hidden] BF16
    uint64_t ffn_mid = 0;     // [S, ffn_size] BF16 (also aliases merger mm0 out [S/4, 4*hidden] & th_scratch!)
    uint64_t th_scratch = 0;  // [grid_h, side, hidden] BF16 (used only in stem, aliases ffn_mid/qkv!)
    uint32_t s_pad = 0;
    uint32_t b_kv = 0;
    uint64_t total_bytes = 0;
};

struct VitDynamicLayout {
    uint32_t images = 1;
    uint64_t pixels_off = 0;    // [S, patch_dim] BF16
    uint64_t bh_off = 0;        // [grid_h, side] BF16
    uint64_t bw_even_off = 0;   // [grid_w/2, side] BF16
    uint64_t bw_odd_off = 0;    // [grid_w/2, side] BF16
    uint64_t rope_cos_off = 0;  // [S, head_dim/2] F32
    uint64_t rope_sin_off = 0;  // [S, head_dim/2] F32
    uint64_t tail_mask_off = 0; // [1, b_kv] F32
    uint64_t total_bytes = 0;
};

// Grids are per image. Linear operators consume images * grid_h * grid_w rows.
// Only per-image K/V scratch and one set of RoPE/mask tables are required.
constexpr uint32_t kMaxVisionImages = 4;
constexpr uint32_t kMaxPackedPatches = 4096;

VitActLayout plan_vit_act_layout(uint32_t grid_h, uint32_t grid_w,
                                 const VisionConfig& vcfg, uint32_t images = 1);

VitDynamicLayout plan_vit_dynamic_layout(uint32_t grid_h, uint32_t grid_w,
                                         const VisionConfig& vcfg, uint32_t images = 1);

void fill_vit_dynamic_buffer(std::vector<uint8_t>& out_buf,
                             const VitDynamicLayout& dyn,
                             const PreprocessedImage& prep,
                             const VisionConfig& vcfg);

void fill_vit_dynamic_batch(std::vector<uint8_t>& out_buf, const VitDynamicLayout& dyn,
                            const PreprocessedImage* items, uint32_t count,
                            const VisionConfig& vcfg);

// 1. Stem: PatchEmbed (BF16 MatMul + Bias) + 1/2/4-Core NPU 2D Bilinear PosEmbed Add -> hidden [S, H]
MultiCoreCmdBuffer jit_vit_stem_4core(uint32_t grid_h, uint32_t grid_w,
                                      const VisionConfig& vcfg,
                                      const VitActLayout& act,
                                      const VitDynamicLayout& dyn,
                                      const VitWeightOffsets& w,
                                      uint32_t num_cores = kCoreNum,
                                      uint32_t core_start = 0);

// 2. Patchable ViT Block Template (pass zeroed VitBlockWeightOffsets, then patch 24x via patch_vit_block_cmd_buffer!)
MultiCoreCmdBuffer jit_vit_block_4core(uint32_t S,
                                       const VisionConfig& vcfg,
                                       const VitActLayout& act,
                                       const VitDynamicLayout& dyn,
                                       const VitBlockWeightOffsets& w = {},
                                       uint32_t num_cores = kCoreNum,
                                       uint32_t core_start = 0);

size_t patch_vit_block_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                                  const VitBlockWeightOffsets& w);

// 3. Post-LN + 2x2 Spatial Merger (zero-copy [S, H] -> [S/4, 4H]) + mm.0(GELU) + mm.2 -> [S/4, proj_dim]
MultiCoreCmdBuffer jit_vit_merger_4core(uint32_t S,
                                        const VisionConfig& vcfg,
                                        const VitActLayout& act,
                                        const VitWeightOffsets& w,
                                        bool merger_use_erf_gelu = true,
                                        uint32_t num_cores = kCoreNum,
                                        uint32_t core_start = 0);

// Pure FP32 CPU reference for full Qwen3.5 ViT (used in host unit tests & verification)
std::vector<float> cpu_ref_vit_forward(const GgufFile& mmproj,
                                       const PreprocessedImage& prep);

} // namespace cv84x6
