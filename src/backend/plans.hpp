#pragma once

#include "buffer.hpp"
#include "layer_bindings.hpp"
#include "moe_program.hpp"
#include "static_program.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_mtp.hpp"

#include <array>
#include <memory>
#include <vector>

namespace cv84x6::backend {

// Reuse immutable, unbound recurrent layer templates across attention buckets.
// Per-layer tensor addresses and replay state never enter this cache.
using detail::LayerPart;

struct DenseLayerTemplate {
    LayerPart part = LayerPart::Whole;
    TransformerLayerConfig cfg;
    MultiCoreCmdBuffer code;
    detail::LayerBindings::Usage used{};

    bool matches(const TransformerLayerConfig& b, LayerPart requested) const;
};

// A recurrent run is independent of the attention window. Keep its exact
// template identity (including quantization) and relative tensor bindings.
// Execution always supplies the current bases, including recurrent state.
using ProgramPtr = std::shared_ptr<const detail::StaticProgram>;
struct RecurrentRun {
    std::vector<const MultiCoreCmdBuffer*> code;
    std::vector<detail::LayerBindings> bindings;
    ProgramPtr image;
};

struct RecurrentTemplates {
    using Key = std::array<uint64_t, 14 + GqaAttentionConfig::kMaxTagStreams>;
    Key owner{};
    std::vector<std::shared_ptr<const DenseLayerTemplate>> layers;
    std::vector<RecurrentRun> runs; // pointers owned by layers
};

struct CachedLlmPlan {
    detail::StaticProgram cmd;
    std::vector<ProgramPtr> runs;
    std::vector<detail::LayerBindings::Bases> layer_bases;
    std::vector<HalfProjection> half_projections;
    bool half_paired = true;

    // Keep one launch for decode and verification.
    // Submit prefill spans to the same ordered queue, bounding outstanding
    // requests. On submission failure drain earlier work before returning.
    size_t launch_prefill(BareRuntime& rt, MultiFullnetRequest& req, BufferContext& weights) const;
    NeuronLayout neuron_layout;
    RopeMaskLayout rope_layout;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint32_t chunk_M = 1;
    uint32_t kv_bucket = 64;
    bool includes_head = false;
    uint32_t n_groups = 0;
};

struct CachedHeadPlan {
    detail::StaticProgram cmd;
    uint32_t M = 1;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_stride = 0; // 0 => contiguous (= vocab_size); > vocab_size => strided padded rows in logits_ion
    uint64_t weight_hash = 0;
};

struct CachedMtpPlan {
    uint64_t score_offset = 0;
    size_t score_bytes = 0;
    size_t guard_bytes = 0;
    detail::StaticProgram cmd;
    MtpNeuronLayout neuron_layout;
    RopeMaskLayout rope_layout;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t rope_total_bytes = 0;
    uint64_t post_proj_out_off = 0;
    uint32_t chunk_M = 1;
    uint32_t kv_bucket = 64;
    bool includes_lm_head = false;
    bool includes_post_proj = false;
    bool c2c_bcast_inputs = false;
    uint64_t prep_addrs_hash = 0;
    PreparedLaunch fused_prep;
    int32_t kv_w_input_idx = -1;
};

struct CachedVitPlan {
    uint64_t structural_hash = 0;
    uint32_t n_patches = 0;
    uint32_t hidden_size = 0;
    uint32_t s_pad = 0;
    uint32_t b_kv = 0;
    bool has_patch_embed = false;
    uint32_t patch_k = 0;
    uint64_t act_patch_in_off = 0;
    uint64_t act_pos_res_off = 0;
    uint64_t act_hidden_off = 0;
    uint64_t act_out_off = 0;
    uint64_t dyn_cos_off = 0;
    uint64_t dyn_sin_off = 0;
    uint64_t dyn_tmask_off = 0;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    IonBuffer out_ion;
    detail::StaticProgram cmd;
    uint32_t n_groups = 0;
};

struct CachedVisionAuxPlan {
    uint64_t off_in0 = 0;
    uint64_t off_in1 = 0;
    uint64_t off_in2 = 0;
    uint64_t dyn_tmask_off = 0;
    uint32_t b_kv = 0;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    IonBuffer out_ion;
    detail::StaticProgram cmd;
};

struct CachedMoeDecodePlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    RopeMaskLayout rope_layout;
    uint64_t routing_w_off = 0;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    bool use_fast_tag_shift = false;
    bool routing_w_eu_padded = true;
    MoeDecodeMode decode_mode = MoeDecodeMode::ZeroBubble;
    // launch_cmds[0] = Attn_0 + Router_0
    // launch_cmds[i] (1..L-1) = MoE_FFN_{i-1} + Attn_i + Router_i (1 single cmd_group!)
    // launch_cmds[L] = MoE_FFN_{L-1} + OutputNorm + LM_Head
    std::vector<detail::StaticProgram> launch_cmds;
    std::vector<std::array<uint8_t, 8>> gu_tags;
    std::vector<std::array<uint8_t, 8>> down_tags;
    // Prebuilt zero-alloc launch templates per step (in-place patchable sg_api_multi_fullnet)
    uint64_t payload_addrs_hash = 0;
    std::vector<PreparedLaunch> prepared_launches;
    std::vector<int32_t> payload_kv_r_idx; // input index of kTagKvKRead (-1 if GDN/head)
    std::vector<int32_t> payload_kv_w_idx; // input index of kTagKvKWrite (-1 if GDN/head)
    std::vector<int32_t> payload_exp_idx;  // input index of first expert binding (-1 for step 0)
    // Cached QSA long-context O(1) sparse post-gather FA + wo + HC + Router cmds per layer
    std::vector<detail::StaticProgram> q4_stages;
    std::vector<detail::StaticProgram> qsa_post_cmds;
    uint32_t qsa_sparse_kv_bucket = 0;
};

struct CachedMoeOnChipPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    RopeMaskLayout rope_layout;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    detail::StaticProgram cmd; // 1 SINGLE chained command buffer for all L layers + OutputHead!
    uint64_t payload_addrs_hash = 0;
    PreparedLaunch prepared_launch;
    int32_t payload_kv_r_idx = -1;
    int32_t payload_kv_w_idx = -1;
};

// Coalesced incremental RoPE+mask cache flush (dc cvac is non-destructive on contiguous read-only buffers).
// Merges 3 split ioctls into 1 when span <= 8192 B, otherwise merges cos+sin + mask (3 -> 2).
inline void flush_incr_rope_mask(IonBuffer& rope_mask_ion, const RopeMaskLayout& layout,
                                 uint32_t half_R, uint32_t mask_idx) {
    const size_t cos_off = static_cast<size_t>(layout.cos_off);
    const size_t sin_off = static_cast<size_t>(layout.sin_off);
    const size_t cs_bytes = static_cast<size_t>(half_R) * sizeof(float);
    const size_t mask_off = static_cast<size_t>(layout.mask_off) + static_cast<size_t>(mask_idx) * sizeof(float);
    const size_t mask_end = mask_off + sizeof(float);
    if (mask_end > cos_off && (mask_end - cos_off) <= 8192u) {
        rope_mask_ion.flush(cos_off, mask_end - cos_off);
        return;
    }
    const size_t sin_end = sin_off + cs_bytes;
    if (sin_off >= cos_off && sin_end > cos_off) {
        rope_mask_ion.flush(cos_off, sin_end - cos_off);
    } else {
        rope_mask_ion.flush(cos_off, cs_bytes);
        rope_mask_ion.flush(sin_off, cs_bytes);
    }
    rope_mask_ion.flush(mask_off, sizeof(float));
}

struct CachedMoePrefillAttnPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    RopeMaskLayout rope_layout;
    uint32_t chunk_M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    uint32_t fa_n_streams = 1;
    bool fa_per_stream_kv_read = false;
    bool fa_per_token_kv_write = false;
    bool has_head = false;
    // Only ordinary prefill sets this owner. CB, HC and decode use different
    // router outputs and cannot lend their programs to a prefill request.
    using Owner = std::array<uint64_t, 13>;
    Owner prefill_owner{};
    std::vector<uint32_t> prefill_selection;
    uint64_t prefill_iota_offset = 0;
    using Program = std::shared_ptr<const detail::StaticProgram>;
    std::vector<Program> attn_router_cmds;
    std::vector<detail::MoeProgramBases> attn_bases;
    std::vector<uint64_t> shared_bases;
    void bind_prefill(size_t li, MultiFullnetRequest& req) const {
        attn_bases[li].bind(req);
        attn_router_cmds[li]->fill_request(req);
    }
    std::vector<MultiCoreCmdBuffer> cb_tails;
    std::vector<Program> shexp_cmds; // Static per-layer SharedExp (launched async before routing!)
    detail::StaticProgram head_cmd;                // Optional M=B batched OutputNorm + lm_head (for CB B=2..8)
    std::vector<std::shared_ptr<const detail::StaticProgram>> q4_gdn_cmds;
    detail::StaticProgram q4_hc_init_cmd;          // Optional Qwen4 HcInit
    detail::StaticProgram q4_ple_cmd;              // Optional Qwen4 HcCombine(i-1)+PLE
    detail::StaticProgram q4_last_combine_cmd;     // Optional Qwen4 final HcCombine_ffn
};

struct BidirStage {
    std::vector<std::pair<uint32_t, uint8_t>> weight_bindings; // (global weight_bufs idx, local tag)
    UploadedCmdBuffer cmd;
};

struct CachedBidirPlan {
    uint64_t structural_hash = 0;
    uint32_t S = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;

    uint64_t act_total_bytes = 0;
    uint64_t off_hidden = 0;
    uint64_t off_embd_out = 0;
    uint64_t rope_mask_total_bytes = 0;
    std::vector<uint64_t> mask_domain_offs;
    std::vector<uint64_t> rope_domain_cos_offs;
    std::vector<uint64_t> rope_domain_sin_offs;

    std::vector<BidirStage> stages;
};

struct CachedShortConvLlmPlan {
    uint64_t key = 0;
    uint32_t M = 0;
    uint32_t sc_n_seqs = 1;
    bool batched_decode = false;
    std::vector<uint32_t> dom_kv_buckets;
    std::vector<uint64_t> dom_kv_read_strides;
    std::vector<std::vector<KvWriteRun>> dom_runs;
    std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>> dom_sub256_offs;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    bool includes_head = false;
    bool apply_embd_norm = false;
    uint32_t head_M = 0;
    uint32_t head_row_start = 0;

    uint64_t act_total_bytes = 0;
    uint64_t off_hidden = 0;
    uint64_t off_norm = 0;
    uint64_t rm_total_bytes = 0;
    std::vector<uint64_t> dom_cos_offs;
    std::vector<uint64_t> dom_sin_offs;
    std::vector<uint64_t> dom_mask_offs;
    uint64_t logits_bytes = 0;

    UploadedCmdBuffer cmd;
};

struct CachedParallelMoeDecodePlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint64_t off_dense_act = 0;
    uint64_t off_dense_out = 0;
    uint64_t off_moe_norm = 0;
    uint64_t off_router_in = 0;
    uint64_t off_moe_out = 0;
    uint64_t total_act_bytes = 0;
    uint32_t max_experts = 0;
    bool includes_head = false;
    detail::StaticProgram cmd;
};

struct CachedParallelMoePrefillPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint64_t off_dense_act = 0;
    uint64_t off_dense_out = 0;
    uint64_t off_moe_norm = 0;
    uint64_t off_router_in = 0;
    uint64_t off_moe_out = 0;
    uint64_t total_act_bytes = 0;
    uint32_t chunk_M = 1;
    uint32_t max_experts = 0;
    bool includes_head = false;
    std::vector<uint32_t> prefill_selection;
    uint64_t prefill_iota_offset = 0;
    size_t route_id_base = 0;
    size_t route_weight_base = 0;
    size_t route_bytes = 0;
    std::vector<detail::StaticProgram> pre_cmds;
    std::vector<detail::StaticProgram> dense_cmds;
    std::vector<MultiCoreCmdBuffer> post_cmds;
    std::vector<MultiCoreCmdBuffer> pair_tails;
    detail::StaticProgram head_cmd;
};

} // namespace cv84x6::backend
