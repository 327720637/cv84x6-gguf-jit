#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>
#include <vector>

namespace cv84x6 {

// Fixed Tag assignment for full-model single-launch execution (Tags 4..12)
constexpr uint8_t kTagActNeuron = 4;     // Activation scratch buffer (H, Q, K, V, Gate, Up, ...)
constexpr uint8_t kTagKvKRead = 5;       // Persistent K Cache base (pos=0)
constexpr uint8_t kTagKvVRead = 6;       // Persistent V Cache base (pos=0)
constexpr uint8_t kTagKvKWrite = 7;      // Persistent K Cache shifted by +pos*head_dim*2
constexpr uint8_t kTagKvVWrite = 8;      // Persistent V Cache shifted by +pos*head_dim*2
constexpr uint8_t kTagLayerWeights = 9;  // All 28 layers' weights + scale_zp + F32 norms
constexpr uint8_t kTagRopeMask = 10;     // Per-step dynamic RoPE cos/sin + Attention mask
constexpr uint8_t kTagHeadWeights = 11;  // output_norm F32 + lm_head W8 + scale_zp
constexpr uint8_t kTagLogitsOut = 12;    // [1, vocab_size] BF16 logits output

// PatchTable slot IDs inside a single-layer template
enum LayerPatchSlot : uint32_t {
    kSlotAttnNormW = 1,
    kSlotQProj = 2,
    kSlotKProj = 3,
    kSlotVProj = 4,
    kSlotQNormW = 5,
    kSlotKNormW = 6,
    kSlotKvKRead = 7,
    kSlotKvVRead = 8,
    kSlotKvKWrite = 9,
    kSlotKvVWrite = 10,
    kSlotOProj = 11,
    kSlotFfnNormW = 12,
    kSlotGateProj = 13,
    kSlotUpProj = 14,
    kSlotDownProj = 15,
};

struct LayerQuantSpec {
    uint32_t q_bits = 4;
    uint32_t k_bits = 4;
    uint32_t v_bits = 4;
    uint32_t o_bits = 4;
    uint32_t gate_bits = 4;
    uint32_t up_bits = 4;
    uint32_t down_bits = 4;
    uint32_t group_size = 32;

    bool operator==(const LayerQuantSpec& o) const {
        return q_bits == o.q_bits && k_bits == o.k_bits && v_bits == o.v_bits &&
               o_bits == o.o_bits && gate_bits == o.gate_bits && up_bits == o.up_bits &&
               down_bits == o.down_bits && group_size == o.group_size;
    }
};

// Offsets of all weights for one Transformer layer inside kTagLayerWeights ION buffer
struct LayerWeightOffsets {
    uint64_t attn_norm_w = 0; // F32 [hidden]
    uint64_t q_w = 0, q_q = 0;
    uint64_t k_w = 0, k_q = 0;
    uint64_t v_w = 0, v_q = 0;
    uint64_t q_norm_w = 0;    // F32 [head_dim]
    uint64_t k_norm_w = 0;    // F32 [head_dim]
    uint64_t o_w = 0, o_q = 0;
    uint64_t ffn_norm_w = 0;  // F32 [hidden]
    uint64_t gate_w = 0, gate_q = 0;
    uint64_t up_w = 0, up_q = 0;
    uint64_t down_w = 0, down_q = 0;
};

// Activation scratch offsets inside kTagActNeuron ION buffer (all BF16, 4096B aligned)
struct NeuronLayout {
    uint64_t hidden = 0;      // [M, hidden_size] (in-place input & output of each layer!)
    uint64_t norm = 0;        // [M, hidden_size]
    uint64_t q = 0;           // [M, n_heads * head_dim]
    uint64_t k = 0;           // [M, n_kv_heads * head_dim]
    uint64_t v = 0;           // [M, n_kv_heads * head_dim]
    uint64_t attn_out = 0;    // [M, n_heads * head_dim]
    uint64_t proj_tmp = 0;    // [M, hidden_size] (O-proj / Down-proj output before ResidualAdd)
    uint64_t gate = 0;        // [M, ffn_size]
    uint64_t up = 0;          // [M, ffn_size]
    uint64_t swiglu = 0;      // [M, ffn_size]
    uint64_t total_bytes = 0;
};

// Dynamic per-step RoPE + Attention Mask layout inside kTagRopeMask ION buffer (all F32)
struct RopeMaskLayout {
    uint64_t cos_off = 0;     // [M, head_dim / 2] F32
    uint64_t sin_off = 0;     // [M, head_dim / 2] F32
    uint64_t mask_off = 0;    // [M, kv_bucket] F32
    uint64_t total_bytes = 0;
};

struct TransformerLayerConfig {
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_seq = 2048;

    uint32_t hidden_size = 1024;
    uint32_t ffn_size = 3072;
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    float rms_eps = 1e-6f;
    bool has_qk_norm = true;

    LayerQuantSpec quant;
    NeuronLayout neuron;
    RopeMaskLayout rope_mask;
    LayerWeightOffsets weights; // Base offsets (0 for patchable template!)
    uint64_t kv_k_layer_offset = 0;
    uint64_t kv_v_layer_offset = 0;
};

struct OutputHeadConfig {
    uint32_t hidden_size = 1024;
    uint32_t vocab_size = 151936;
    uint32_t lm_head_bits = 8;
    uint32_t group_size = 32;
    float rms_eps = 1e-6f;

    uint8_t tag_input = kTagActNeuron;
    uint64_t offset_input = 0; // Points to token hidden state [1, hidden_size] BF16
    uint8_t tag_norm_tmp = kTagActNeuron;
    uint64_t offset_norm_tmp = 0;

    uint8_t tag_head_weights = kTagHeadWeights;
    uint64_t offset_output_norm_w = 0; // F32 [hidden_size]
    uint64_t offset_lm_head_w = 0;
    uint64_t offset_lm_head_q = 0;

    uint8_t tag_logits = kTagLogitsOut;
    uint64_t offset_logits = 0; // [1, vocab_size] BF16
};

NeuronLayout plan_neuron_layout(uint32_t max_M, uint32_t hidden_size, uint32_t ffn_size,
                                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim);

RopeMaskLayout plan_rope_mask_layout(uint32_t M, uint32_t head_dim, uint32_t kv_bucket);

// Generate a complete finalized single-layer 4-core command buffer (1 cmd_group)
MultiCoreCmdBuffer jit_transformer_layer_4core(const TransformerLayerConfig& cfg);

// Patch a template layer command buffer (generated with weights=0, kv_layer_offset=0)
// in-place to target a specific layer's weights & KV cache slice!
size_t patch_layer_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                              const LayerWeightOffsets& w,
                              uint64_t kv_k_layer_off,
                              uint64_t kv_v_layer_off);

// Generate finalized 4-core output_norm + lm_head command buffer (M=1)
MultiCoreCmdBuffer jit_output_head_4core(const OutputHeadConfig& cfg);

// Fill host buffer with NEOX RoPE cos/sin [M, head_dim/2] F32 and causal/decode mask [M, kv_bucket] F32
void fill_rope_and_mask_buffer(std::vector<uint8_t>& out_buf,
                               const RopeMaskLayout& layout,
                               uint32_t start_pos, uint32_t M,
                               uint32_t head_dim, uint32_t kv_bucket,
                               float rope_theta);

} // namespace cv84x6
