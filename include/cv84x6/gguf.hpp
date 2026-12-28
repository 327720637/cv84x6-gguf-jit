#pragma once

#include "cv84x6/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6 {

// Standard GGML tensor quantization types (subset used by Qwen/Llama GGUFs)
enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ4_XS = 23,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
};

inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

inline float ue4m3_to_fp32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    const float raw = (exp == 0u)
                          ? static_cast<float>(man) * (1.0f / 512.0f)
                          : (1.0f + static_cast<float>(man) * 0.125f) *
                                (static_cast<float>(1u << exp) * (1.0f / 128.0f));
    return raw * 0.5f;
}

const char* ggml_type_name(GgmlType t);
void ggml_type_block_info(GgmlType t, size_t& block_elems, size_t& block_bytes);

struct ModelConfig {
    std::string architecture;
    std::string name;
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t ffn_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t rotary_dim = 0;               // 0 = full head_dim; Qwen3.5 = 64 (Partial RoPE)
    uint32_t context_length = 0;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;

    // Hybrid Gated DeltaNet (GDN / SSM) architecture metadata (Qwen3.5)
    uint32_t full_attention_interval = 0;  // 0 = all full attention; Qwen3.5 = 4
    uint32_t ssm_conv_kernel = 0;          // Qwen3.5 = 4
    uint32_t ssm_state_size = 0;           // Qwen3.5 = 128 (head_k_dim = head_v_dim)
    uint32_t ssm_group_count = 0;          // Qwen3.5 = 16 (linear_num_key_heads)
    uint32_t ssm_time_step_rank = 0;       // Qwen3.5 = 32 (linear_num_value_heads)
    uint32_t ssm_inner_size = 0;           // Qwen3.5 = 4096 (linear_value_dim)
    bool has_gdn_tensors = false;          // Pure-topology fallback inferred from GDN/SSM tensors

    // 3D M-RoPE section metadata (from *.rope.dimension_sections, e.g. [11, 11, 10])
    uint32_t mrope_section[3] = {0, 0, 0};
    bool mrope_interleaved = false;

    bool has_gdn_hybrid() const {
        return ssm_inner_size > 0 || has_gdn_tensors;
    }
    bool prefer_wy_prefill_chunk(bool enable_wy_prefill = true) const {
        return has_gdn_hybrid() && enable_wy_prefill;
    }
    bool has_mrope() const {
        return (mrope_section[0] + mrope_section[1] + mrope_section[2]) > 0;
    }
    uint32_t effective_rotary_dim() const {
        if (rotary_dim > 0 && (head_dim == 0 || rotary_dim <= head_dim)) {
            return rotary_dim;
        }
        return head_dim;
    }
    bool is_gdn_layer(uint32_t layer_idx) const {
        return has_gdn_hybrid() && full_attention_interval > 0 &&
               ((layer_idx + 1u) % full_attention_interval != 0u);
    }
};

struct VisionConfig {
    bool has_vision_encoder = false;
    std::string projector_type;
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t ffn_size = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t patch_size = 16;
    uint32_t temporal_patch_size = 2;
    uint32_t spatial_merge_size = 2;
    uint32_t projection_dim = 0;
    uint32_t image_size = 0;
    uint32_t num_position_embeddings = 0; // Derived from v.position_embd.weight shape[0]
    float ln_eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    bool use_gelu = true;
};

struct TokenizerMeta {
    std::string model;
    std::string pre;
    std::string chat_template;
    uint32_t vocab_size = 0;
    uint32_t eos_token_id = 0;
    uint32_t bos_token_id = 0;
    uint32_t pad_token_id = 0;
    bool add_bos_token = false;
    bool has_tokens = false;
    bool has_merges = false;
    uint64_t tokens_count = 0;
    uint64_t merges_count = 0;
};

struct GgufTensorInfo {
    std::string name;
    uint32_t ndim = 0;
    std::vector<uint64_t> gguf_dims;   // Native GGUF order: [ne0 (innermost), ne1, ...]
    std::vector<uint64_t> shape;       // Row-major order: [out_dim, in_dim] (reversed gguf_dims)
    GgmlType type = GgmlType::F32;
    uint64_t data_offset = 0;          // Relative to data_start
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr;     // Pointer into mmap / backing buffer
};

// Packed weight ready for CV84X6 hardware dq2 (W4-g32, W8-g32) or LMEM bit-unpack (W5-g32, W6-g16)
constexpr uint16_t kSymZpQ4_0 = 0x4100u;  // bf16(8.0f)
constexpr uint16_t kSymZpQ5_0 = 0x4180u;  // bf16(16.0f) for lossless Q5_0 dq2
constexpr uint16_t kSymZpQ8_0 = 0x4300u;  // bf16(128.0f)
constexpr uint16_t kSymZpMxfp4 = 0x4140u; // bf16(12.0f) for lossless 4-bit MXFP4 E2M1

inline constexpr bool is_mxfp4_weight(uint32_t weight_bits, uint16_t sym_zp_bf16) {
    return weight_bits == 4u && sym_zp_bf16 == kSymZpMxfp4;
}

inline constexpr bool is_nvfp4_weight(uint32_t weight_bits, uint16_t sym_zp_bf16, uint32_t group_size) {
    return weight_bits == 4u && sym_zp_bf16 == kSymZpMxfp4 && group_size == 16u;
}

struct Dq2PackedWeight {
    uint32_t N = 0;              // Output features (rows of W)
    uint32_t K = 0;              // Input features (cols of W, multiple of group_size; 128 for W6, 32 for W5)
    uint32_t group_size = 32;    // 32 / 64 / 128 / 256 (for W6, each u32 holds 2 packed BF16 g=16 scales)
    uint32_t weight_bits = 4;    // 4 (W4), 5 (compact Q5_K/Q5_0/Q5_1), 6 (compact Q6_K), or 8 (W8)
    bool weight_signed = false;  // false = unsigned (uint4/uint8)

    // Weight bytes:
    //   - W4: row-major [N, K/2]
    //   - W8: row-major [N, K]
    //   - W5 (split-plane): Plane 0 W_lo4 [N, K/2] at +0, Plane 1 W_hi1 [N, K/8] at +N*(K/2)
    //   - W6 (split-plane): Plane 0 W_lo4 [N, K/2] at +0, Plane 1 W_hi2 [N, K/4] at +N*(K/2)
    std::vector<uint8_t> weights;
    // Row-major [N, K / group_size]:
    //   - W4/W5/W8 (sym_zp_bf16 == 0): each uint32 = (scale_bf16 << 16) | zp_bf16
    //   - W6:                          each uint32 = (scale_g16_odd_bf16 << 16) | scale_g16_even_bf16
    std::vector<uint32_t> scale_zp;
    // Compact 2B symmetric scale mode (sym_zp_bf16 != 0, e.g. Q4_0=0x4100 or Q8_0=0x4300):
    //   Row-major [N, K / group_size] of uint16_t scale_bf16 (expanded to u32 in LMEM before dq2, 0 precision loss)
    std::vector<uint16_t> scale_bf16;
    uint16_t sym_zp_bf16 = 0;

    bool has_sym_scale_2b() const { return sym_zp_bf16 != 0; }
    size_t scale_elem_bytes() const { return has_sym_scale_2b() ? sizeof(uint16_t) : sizeof(uint32_t); }
    uint32_t plane0_k_bytes() const { return (weight_bits == 8) ? K : (K / 2u); }
    uint32_t plane1_k_bytes() const {
        if (weight_bits == 5) return K / 8u;
        if (weight_bits == 6) return K / 4u;
        return 0u;
    }
    uint32_t k_bytes() const { return plane0_k_bytes() + plane1_k_bytes(); }
    size_t plane1_byte_offset() const { return static_cast<size_t>(N) * plane0_k_bytes(); }
    uint32_t num_groups() const { return K / group_size; }
};

// All four FP16 scale bit patterns must match before conversion to BF16.
// Q4_0 and Q8_0 have a tensor-wide constant zero point.
bool has_exact_g128_scales(GgmlType type, const uint8_t* raw, size_t bytes, uint32_t K);
void compact_g128_scales(uint16_t* scales, size_t groups);

struct RepackOptions {
    bool compact_q5k = true;        // true -> 5-bit split-plane (weight_bits=5); false -> W8-g32
    bool compact_q6k = true;        // true -> 6-bit split-plane (weight_bits=6); false -> W8-g32
    bool compact_sym_scale = false; // true -> 2B BF16 scale for symmetric Q4_0/Q8_0 (0 precision loss)
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& other) noexcept;
    GgufFile& operator=(GgufFile&& other) noexcept;

    // Open a .gguf file via mmap (read-only)
    bool open(const std::string& path, std::string* err_msg = nullptr);

    // Parse from an in-memory buffer (caller must keep buffer alive or pass owned vector)
    bool open_memory(std::vector<uint8_t> buffer, std::string* err_msg = nullptr);

    void close();
    bool is_open() const { return data_ != nullptr; }

    uint32_t version() const { return version_; }
    uint64_t tensor_count() const { return tensors_.size(); }
    uint64_t kv_count() const { return kv_count_; }
    uint32_t alignment() const { return alignment_; }
    size_t file_size() const { return size_; }

    const ModelConfig& model_config() const { return model_cfg_; }
    const VisionConfig& vision_config() const { return vision_cfg_; }
    const TokenizerMeta& tokenizer_meta() const { return tok_meta_; }

    const GgufTensorInfo* find_tensor(const std::string& name) const;
    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }

    // Lazy extraction of tokenizer vocabulary, merges, and token types
    bool read_tokenizer_tokens(std::vector<std::string>& out_tokens,
                               std::string* err_msg = nullptr) const;
    bool read_tokenizer_merges(std::vector<std::string>& out_merges,
                               std::string* err_msg = nullptr) const;
    bool read_tokenizer_token_types(std::vector<int32_t>& out_types,
                                    std::string* err_msg = nullptr) const;

private:
    bool parse_buffer(std::string* err_msg);

    int fd_ = -1;
    bool is_mmap_ = false;
    std::vector<uint8_t> owned_buf_;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;

    uint32_t version_ = 0;
    uint64_t kv_count_ = 0;
    uint32_t alignment_ = 32;
    size_t data_start_ = 0;
    size_t tokens_array_offset_ = 0;
    size_t merges_array_offset_ = 0;
    size_t token_types_array_offset_ = 0;

    ModelConfig model_cfg_;
    VisionConfig vision_cfg_;
    TokenizerMeta tok_meta_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

// ============================================================================
// Pure FP32 Dequantization Reference (all Phase 1 supported GGML types)
// ============================================================================

std::vector<float> dequantize_tensor_to_f32(const GgufTensorInfo& info);
std::vector<float> dequantize_raw_to_f32(const uint8_t* raw, size_t numel, GgmlType type);

// Direct raw-GGML-row -> BF16 dequantization (zero FP32 intermediate buffer, supports optional scale)
void dequantize_raw_to_bf16(const uint8_t* raw, size_t numel, GgmlType type,
                            uint16_t* dst, float scale = 1.0f);

// ============================================================================
// Zero-Requantization Repackers to CV84X6 dq2 (W4-g32 & W8-g32)
// ============================================================================

// Repack Q4_K [N, K] -> CV84X6 dq2 W4-g32 (zero secondary quantization, exact sc==0 guard)
Dq2PackedWeight repack_q4k_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q5_K [N, K] -> compact 5-bit split-plane (W_lo4 + W_hi1, zero secondary quantization)
Dq2PackedWeight repack_q5k_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q5_K [N, K] -> CV84X6 dq2 W8-g32 (zero secondary quantization: exact 5-bit [0..31] in u8)
Dq2PackedWeight repack_q5k_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q6_K [N, K] -> compact 6-bit split-plane (W_lo4 + W_hi2 + native g16 BF16 scales, zero secondary quantization)
Dq2PackedWeight repack_q6k_to_dq2_w6_g16(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q6_K [N, K] -> CV84X6 dq2 W8-g32 (lossless-grade uint8 asymmetric g32)
Dq2PackedWeight repack_q6k_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q4_0 [N, K] -> CV84X6 dq2 W4-g32 (exact, zp=8.0; optional 2B symmetric scale)
Dq2PackedWeight repack_q4_0_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale = false);

// Repack Q4_1 [N, K] -> CV84X6 dq2 W4-g32 (exact, scale=d, zp=-m/d with d==0 guard)
Dq2PackedWeight repack_q4_1_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q5_0 [N, K] -> compact 5-bit split-plane W5-g32 for any K % 32 == 0
// (Full256 / Half128 / Block32 layouts, exact zp=16.0, optional 2B symmetric scale)
Dq2PackedWeight repack_q5_0_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale = false);

// Repack Q5_1 [N, K] -> compact 5-bit split-plane W5-g32 for any K % 32 == 0
// (Full256 / Half128 / Block32 layouts, exact scale=d, zp=-m/d with d==0 guard)
Dq2PackedWeight repack_q5_1_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q8_0 [N, K] -> CV84X6 dq2 W8-g32 (exact, q_u8 = q_s8 + 128, zp=128.0; optional 2B symmetric scale)
Dq2PackedWeight repack_q8_0_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K,
                                          bool compact_sym_scale = false);

// Repack MXFP4 [N, K] -> compact 4-bit + 2B BF16 scale (sym_zp_bf16 = kSymZpMxfp4 = 12.0, 0.5625 B/elem)
Dq2PackedWeight repack_mxfp4_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack NVFP4 [N, K] -> compact 4-bit + 2B BF16 g=16 scale (sym_zp_bf16 = kSymZpMxfp4, 0.625 B/elem)
Dq2PackedWeight repack_nvfp4_to_dq2_w4_g16(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack Q3_K [N, K] -> compact 6-bit split-plane (exact g16 BF16 scales + 3-bit signed quants, zero requantization)
Dq2PackedWeight repack_q3k_to_dq2_w6_g16(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack IQ3_S [N, K] -> CV84X6 dq2 W4-g32 (exact 16 odd grid levels +-1..+-15 -> [0..15], zp=7.5, zero requantization)
Dq2PackedWeight repack_iq3s_to_dq2_w4_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack IQ4_NL [N, K] -> compact 5-bit split-plane W5-g32 (K % 256 == 0) or W8-g32
Dq2PackedWeight repack_iq4nl_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack IQ4_XS [N, K] -> compact 5-bit split-plane W5-g32 (K % 256 == 0)
Dq2PackedWeight repack_iq4xs_to_dq2_w5_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack IQ4_NL [N, K] -> CV84X6 dq2 W8-g32 (exact non-linear LUT mapping, zp=127.0)
Dq2PackedWeight repack_iq4nl_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack IQ4_XS [N, K] -> CV84X6 dq2 W8-g32 (exact non-linear LUT mapping, zp=127.0)
Dq2PackedWeight repack_iq4xs_to_dq2_w8_g32(const uint8_t* raw, uint32_t N, uint32_t K);

// Repack FP32/FP16/BF16 [N, K] -> CV84X6 dq2 W8-g32 (high-precision uint8 asymmetric g32)
Dq2PackedWeight repack_float_to_dq2_w8_g32(const float* data, uint32_t N, uint32_t K);

// Dispatch helper: repacks any supported 2D quantized GGUF tensor into Dq2PackedWeight
Dq2PackedWeight repack_tensor_to_dq2(const GgufTensorInfo& info,
                                     const RepackOptions& opts = {});

// Multi-threaded repacker for large 2D tensors (e.g., 248320x2560 token_embd -> lm_head)
Dq2PackedWeight repack_tensor_to_dq2_parallel(const GgufTensorInfo& info, int num_threads = 0,
                                              const RepackOptions& opts = {});

// Exact CPU simulator of CV84X6 hardware dq2: bf16((q - zp_bf16) * scale_bf16)
std::vector<float> simulate_dq2_to_f32(const Dq2PackedWeight& packed);

} // namespace cv84x6
