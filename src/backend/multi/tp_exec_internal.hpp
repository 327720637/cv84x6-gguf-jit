// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "execute.hpp"
#include "sharding.hpp"
#include "tp_plan_cache.hpp"
#include "tp_program_slab.hpp"
#include "backend/buffer.hpp"
#include "backend/dense_request.hpp"
#include "backend/plans.hpp"
#include "backend/moe/request.hpp"
#include "cv84x6/jit_c2c.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

// ============================================================================
// TP Profiling Accumulator (CV84X6_TP_PROFILE=1)
// ============================================================================

struct TpProfileStats {
    bool enabled = false;
    uint64_t dec_calls = 0;
    uint64_t dec_tokens = 0;
    double dec_prep_us = 0.0;
    double dec_npu_attn_us = 0.0;
    double dec_ar_attn_us = 0.0;
    double dec_npu_ffn_us = 0.0;
    double dec_ar_ffn_us = 0.0;
    double dec_npu_head_us = 0.0;
    double dec_logits_us = 0.0;

    uint64_t pp_calls = 0;
    uint64_t pp_tokens = 0;
    double pp_prep_us = 0.0;
    double pp_compute_us = 0.0;
    double pp_ar_tail_us = 0.0;
    double pp_head_us = 0.0;

    void dump_if_enabled() const;
};

// ============================================================================
// Cached TP Plans (owned via BackendContext::tp_cache)
// ============================================================================

struct TpDenseRankPlan {
    NeuronLayout neuron_layout;
    RopeMaskLayout rope_layout;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    bool ffn_only = false;
    bool includes_head = false;
    uint32_t vocab_rank = 0;
    std::vector<uint8_t> ffn_replicated;

    // Full-TP (!ffn_only): attn_cmds[i] + ffn_cmds[i] per layer
    // FFN-only (ffn_only): attn_cmds[i] holds whole fused layer [Attn+ResNorm+FFN]
    // C2C fused (c2c_fused): c2c_fused_segs holds 1 launch for Decode (M <= 8), or
    // layer-chunked C2C segments for Prefill (M > 8) to stay well below the 20-bit cmd_id ceiling.
    bool c2c_fused = false;
    bool c2c_bcast_inputs = false;
    std::vector<IonBuffer> cmd_slabs;
    std::vector<TpProgramRef> attn_cmds;
    std::vector<TpProgramRef> ffn_cmds;
    TpProgramRef head_cmd;
    std::vector<TpProgramRef> c2c_fused_segs;
    struct BoundSegment {
        ProgramPtr image;
        detail::LayerBindings::Bases bases;
        size_t layers;
    };
    std::vector<BoundSegment> c2c_segments;
    ProgramPtr cache_update;

    // Pre-encoded PreparedLaunch payloads for zero-alloc decode (rebuilt only if ION addresses change)
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> attn_prep;
    std::vector<PreparedLaunch> ffn_prep;
    PreparedLaunch head_prep;
    PreparedLaunch fused_prep;
    std::vector<int32_t> attn_kv_r_idx; // First KV read input index (-1 if GDN)
    std::vector<int32_t> attn_kv_w_idx; // First KV write input index (-1 if GDN)
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpMoeRankPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    RopeMaskLayout rope_layout;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    bool ffn_only = false;
    bool gather_mode = false;
    bool includes_head = false;
    bool c2c_bcast_inputs = false;
    uint32_t vocab_rank = 0;
    size_t score_bytes = 0;
    size_t guard_stride = 0;

    // Full-TP gather_mode: attn_cmds[i] = sharded Attn/GDN (skip_post_attn_res_norm=true)
    //                      moe_cmds[i]  = FusedResNorm + RouterTopK + OnChipMoE(fuse_res=(r==0))
    // FFN-only gather_mode: attn_cmds[i] = full Attn/GDN + ResNorm + RouterTopK + OnChipMoE(fuse_res=(r==0))
    // Union / Prefill mode: attn_cmds[i] = Attn/GDN (+ C2C_AR + ResNorm + Router when c2c_prefill!)
    //                       moe_cmds[i]  = ResNorm+Router (when !ffn_only && !c2c_prefill)
    //                       ffn_ar_cmd   = C2C_AR(hidden) (when c2c_prefill)
    bool c2c_fused = false;
    bool c2c_prefill = false;
    std::vector<uint32_t> prefill_selection;
    size_t prefill_iota_offset = 0;
    std::vector<IonBuffer> cmd_slabs;
    std::vector<TpProgramRef> attn_cmds;
    std::vector<TpProgramRef> moe_cmds;
    std::vector<TpProgramRef> shexp_cmds;
    TpProgramRef ffn_ar_cmd;
    TpProgramRef head_cmd;
    TpProgramRef fused_cmd;

    // Pre-encoded PreparedLaunch payloads for zero-alloc gather decode
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> attn_prep;
    std::vector<PreparedLaunch> moe_prep;
    PreparedLaunch head_prep;
    PreparedLaunch fused_prep;
    std::vector<int32_t> attn_kv_r_idx;
    std::vector<int32_t> attn_kv_w_idx;
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpPmoeRankPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint64_t off_dense_act = 0;
    uint64_t off_dense_out = 0;
    uint64_t off_moe_out = 0;
    uint64_t off_moe_norm = 0;
    uint64_t off_router_in = 0;
    uint64_t total_act_bytes = 0;
    bool dense_fused_glu = false;
    bool contiguous_ar_pair = false;
    uint32_t M = 1;
    uint32_t max_experts = 0;
    bool ffn_only = false;
    bool c2c_prefill = false;
    bool overlap_dense_c2c = false;
    uint32_t swa_sub_M = 0;
    std::vector<uint32_t> swa_sub_r_shifts;
    std::vector<uint32_t> swa_sub_bkts;
    std::vector<bool> swa_sub_causal;
    std::vector<RopeMaskLayout> swa_sub_ropes;
    int swa_sub_domain = -1;
    std::vector<uint32_t> prefill_selection;
    size_t prefill_iota_offset = 0;
    std::vector<IonBuffer> cmd_slabs;
    std::vector<TpProgramRef> attn_cmds;
    std::vector<TpProgramRef> post_attn_router_cmds;
    std::vector<TpProgramRef> dense_cmds;
    std::vector<TpProgramRef> combine_cmds;
    TpProgramRef ffn_ar_combine_cmd;
    std::array<IonBuffer, 2> moe_cdma_ion;
};

struct TpHeadRankPlan {
    detail::StaticProgram cmd;
    uint32_t M = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_rank = 0;
    uint64_t weight_hash = 0;
    bool fuse_res = false;
};

struct TpCachedGraphEntry {
    uint64_t structural_hash = 0;
    const void* wbuf_virt = nullptr;
    const void* attn_norm0_data = nullptr;
    const void* first_fa_k_data = nullptr;
    const void* first_fa_k_buf = nullptr;
    const void* first_gdn_s_data = nullptr;
    const void* first_gdn_s_buf = nullptr;
    const void* lm_head_data = nullptr;
    size_t n_layers = 0;
    bool ffn_only = false;
    bool has_lm_head = false;
    bool has_output_norm = false;
    bool has_fused_get_rows = false;
    bool has_moe_resolved = false;
    std::vector<MatchedLlmGraph> rank_g;
    std::vector<BufferContext*> rank_wbuf;
    std::vector<MoeLayers> rank_moe_layers;
    std::vector<LlmBatch> rank_moe_batch_tpl;
    std::vector<const MoeAuxPack*> rank_aux;
    bool has_rec_fast = false;
    std::vector<uint64_t> rank_gdn_conv4_base;
    std::vector<uint64_t> rank_gdn_conv4_slot_bytes;
    std::vector<uint64_t> rank_gdn_rec_slot_bytes;
    std::vector<uint32_t> rank_gdn_n_rows;
    std::vector<std::vector<uint64_t>> rank_gdn_conv4_layer_offs;
};

struct TpC2cSegment {
    struct Layer {
        DenseLayerTemplate shape;
        detail::LayerBindings binding;
        detail::LayerBindings::Bases origin;
    };
    std::vector<Layer> layers;
    detail::LayerBindings::Usage usage;
    ProgramPtr program;
};

struct TpC2cTemplates {
    RecurrentTemplates::Key owner{};
    std::vector<std::shared_ptr<const TpC2cSegment>> images;
};

struct TpDraftRankPlan {
    std::vector<detail::StaticProgram> before_reduce;
    CachedMtpPlan tail;
};

// Cross-plan half-layer (Attn/GDN + C2C_AR, or FFN + C2C_AR) template cache
// entry for C2C fused decode (M <= 8). Decoupling FFN and FA halves from
// per-round GDN replay counts lets FA and FFN templates hit 100% across all
// replay plans and collapses 64-layer compiles from ~38 to ~3-4 templates.
struct TpDecodeHalfTpl {
    bool is_ffn = false;
    bool is_gdn = false;
    bool skip_ar = false;
    DenseLayerTemplate shape;
    uint32_t M = 0;
    uint32_t fa_n_streams = 0;
    bool fa_per_stream_kv_read = false;
    bool fa_per_token_kv_write = false;
    std::array<uint32_t, GqaAttentionConfig::kMaxTagStreams> fa_sub256{};
    uint32_t gdn_n_seqs = 0;
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    std::array<uint32_t, GqaAttentionConfig::kMaxTagStreams> gdn_replay_n_rep{};
    uint64_t layout_sig = 0;
    uint16_t start_msg = 0x18;
    uint16_t end_msg = 0x18;
    uint32_t seq_parity = 0;
    uint32_t seq_delta = 0;
    MultiCoreCmdBuffer raw;
    std::array<AppendableCoreTemplate, kCoreNum> cores;
};

struct MultiTpCache {
    static constexpr size_t kMaxPlans = 48;
    static constexpr size_t kMaxDecodeHalfTpls = 96;
    TpPlanCache<TpDenseRankPlan, kMaxPlans> dense_plans;
    TpPlanCache<TpDraftRankPlan, kMaxPlans> draft_plans;
    std::vector<TpC2cTemplates> c2c_recurrent; // one owner per rank
    std::vector<std::vector<TpDecodeHalfTpl>> c2c_decode_half_tpls; // one pool per rank
    TpPlanCache<TpMoeRankPlan, kMaxPlans> moe_plans;
    TpPlanCache<TpPmoeRankPlan, kMaxPlans> pmoe_plans;
    std::vector<TpHeadRankPlan> head_plans;
    TpCachedGraphEntry graph_cache;
    TpProfileStats prof;

    bool c2c_probed = false;
    double remap_last_us = 0.0;
    double tp_resolve_us = 0.0;
    double tp_batch_attn_us = 0.0;
    double tp_aux_us = 0.0;
    double tp_state_us = 0.0;
    double tp_rope_io_us = 0.0;
    double tp_write_rm_us = 0.0;
    double tp_patch_us = 0.0;

    MultiTpCache();
    ~MultiTpCache();
};

// Shared MoE rank state passed between execute_tp_moe, execute_tp_moe_decode, and execute_tp_moe_prefill.
struct TpMoeRankState {
    BareRuntime* rt = nullptr;
    BufferContext* wbuf = nullptr;
    MoeLayers layers_owned;
    const MoeLayers* layers_ptr = nullptr;
    LlmBatch batch{};
    RecurrentBatch state{};
    const MoeAuxPack* aux = nullptr;
    std::vector<uint64_t> gdn_conv4_layer_offs_owned;
    const std::vector<uint64_t>* gdn_conv4_layer_offs_ptr = nullptr;
    uint64_t gdn_conv4_run_base = 0;
    uint64_t gdn_rec_run_base = 0;
    bool ok = false;
};

struct TpMoeExecContext {
    BackendContext& ctx;
    MultiDeviceGroup& group;
    const MatchedLlmGraph& g;
    const std::vector<MatchedLlmGraph>& rank_g;
    bool ffn_only = false;
    size_t n_ranks = 0;
    size_t n_layers = 0;
    MultiTpCache& cache;
    bool prof = false;
    bool prof2 = false;
    bool has_full_head = false;
    std::chrono::steady_clock::time_point fn_t0{};
    std::chrono::steady_clock::time_point tp_prep0{};
    std::vector<TpMoeRankState> rs;
};

// ============================================================================
// Shared TP Infrastructure (src/backend/multi/tp_exec.cpp)
// ============================================================================

MultiTpCache& ensure_tp_cache(BackendContext& ctx);

PreparedLaunch make_tp_prepared_launch(const MultiFullnetRequest& req);

void allreduce_same_off(DeviceLink& link, const std::vector<IonBuffer*>& bufs, size_t off, size_t n_elems);

void fill_tp_dense_layer_cfg(const BackendContext& sc,
                             const MatchedLlmGraph& sg,
                             size_t i,
                             uint32_t M,
                             uint32_t kv_bucket,
                             uint32_t max_seq,
                             uint32_t n_heads,
                             uint32_t n_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             const NeuronLayout& nlayout,
                             const RopeMaskLayout& rlayout,
                             BufferContext* wbuf,
                             BufferContext* kv_buf,
                             BufferContext* rec_buf,
                             uint64_t gdn_conv4_off,
                             uint64_t gdn_conv_w_off,
                             const LlmPlanExecConfig& pcfg,
                             bool fused_swiglu,
                             TransformerLayerConfig& tcfg,
                             uint64_t& out_gdn_conv_w_off);

const uint16_t* gather_tp_logits(BackendContext& ctx, MultiDeviceGroup& group, uint32_t n_rows,
                                 uint32_t full_vocab, uint32_t vocab_rank);

void run_tp_sharded_prefill_head(BackendContext& ctx,
                                 MultiDeviceGroup& group,
                                 const MatchedLlmGraph& g,
                                 const std::vector<MatchedLlmGraph>& rank_g,
                                 const std::vector<BufferContext*>& rank_wbuf,
                                 const uint16_t* hidden_bf16,
                                 uint32_t n_rows,
                                 bool is_moe_head);

void pack_rank_conv_weights(BareRuntime& rt,
                            BufferContext* wbuf,
                            const MatchedLlmGraph& sg,
                            size_t n_gdn_layers,
                            uint32_t gdn_conv_dim,
                            uint64_t& out_base,
                            std::vector<uint64_t>& out_offs);

// ============================================================================
// TP Engine Sub-Modules
// ============================================================================

ggml_status execute_tp_dense(BackendContext& ctx,
                             MultiDeviceGroup& group,
                             const MatchedLlmGraph& g,
                             const std::vector<MatchedLlmGraph>& rank_g,
                             bool ffn_only);

void write_tp_moe_hidden_to_rank(TpMoeExecContext& exec,
                                 size_t r,
                                 const NeuronLayout& nl,
                                 const std::vector<uint32_t>& tok_list,
                                 bool contiguous,
                                 uint32_t c0);

ggml_status execute_tp_moe(BackendContext& ctx,
                           MultiDeviceGroup& group,
                           const MatchedLlmGraph& g,
                           const std::vector<MatchedLlmGraph>& rank_g,
                           bool ffn_only);

ggml_status execute_tp_moe_prefill(TpMoeExecContext& exec);

ggml_status execute_tp_multidomain(BackendContext& ctx,
                                   MultiDeviceGroup& group,
                                   const MatchedLlmGraph& g,
                                   const std::vector<MatchedLlmGraph>& rank_g,
                                   bool ffn_only);

ggml_status execute_tp_pmoe(BackendContext& ctx,
                            MultiDeviceGroup& group,
                            const MatchedLlmGraph& g,
                            const std::vector<MatchedLlmGraph>& rank_g,
                            bool ffn_only);

#endif

} // namespace cv84x6::backend
