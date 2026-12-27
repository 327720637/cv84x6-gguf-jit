// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "execute.hpp"
#include "sharding.hpp"
#include "tp_plan_cache.hpp"
#include "backend/buffer.hpp"
#include "backend/hc/ops.hpp"
#include "backend/hc/request.hpp"
#include "backend/moe/ops.hpp"
#include "cv84x6/isa.hpp"
#include "expert_gather.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

constexpr uint8_t kTpQsaPoolTag = 17u;
constexpr uint8_t kTpQsaMaskTag = 18u;
constexpr uint8_t kTpQsaScoresTag = 22u;

// ============================================================================
// ION-Resident Sharded PLE Table Cache (eliminates random NVMe page faults
// on low-RAM hosts while keeping Host RSS strictly bounded during streaming!)
// ============================================================================

struct PleIonShard {
    IonBuffer ion;
    const uint8_t* mapped = nullptr;
    uint64_t row_begin = 0;
    uint64_t row_end = 0;
};

struct PleIonCache {
    const void* table_data = nullptr;
    size_t table_bytes = 0;
    uint64_t total_rows = 0;
    size_t row_stride = 0;
    bool ready = false;
    bool attempted = false;
    std::vector<PleIonShard> shards;

    void reset();
    bool ensure_loaded(BackendContext& ctx, const ggml_tensor* table);
    void gather_rows(GgmlType type, const int32_t* ids, uint32_t count,
                     uint32_t width, float scale, uint16_t* dst);
};

// ============================================================================
// Cached Fused C2C Decode & Prefill Plans for HC+PLE+QSA+GDN/FA+MoE
// ============================================================================

struct TpHcRankPlan {
    NeuronLayout neuron{};
    MoeScratchLayout moe{};
    Qwen4ScratchLayout hc{};
    RopeMaskLayout rope{};
    uint64_t moe_base = 0;
    uint64_t q4_base = 0;
    size_t raw_base = 0;
    size_t raw_stride = 0;
    size_t guard_base = 0;
    size_t route_score_bytes = 0;
    size_t guard_stride = 0;
    size_t guard_bytes = 0;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t qsa_sparse_kv_b = 0;
    uint32_t qsa_score_width = 0;
    uint64_t qsa_indices_off = 0;
    uint32_t qsa_bcast_bytes = 0;
    size_t rope_total_bytes = 0;
    uint32_t vocab_rank = 0;
    uint8_t ple_conv_tag = 16;
    bool c2c_bcast_inputs = false;
    bool c2c_bcast_bf16_only = false;
    bool use_qsa_sparse = false;
    bool direct_archive = false;
    bool join_scores = false;

    std::vector<detail::StaticProgram> fused_segs;
    std::vector<detail::StaticProgram> fused_segs_joined;
    std::vector<size_t> qsa_seg_layers;
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> seg_preps;
    std::vector<PreparedLaunch> seg_preps_joined;
    std::vector<int32_t> seg_pool_slot_idx;
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpHcPrefillRankPlan {
    NeuronLayout neuron{};
    MoeScratchLayout moe{};
    Qwen4ScratchLayout hc{};
    RopeMaskLayout rope{};
    uint64_t moe_base = 0;
    uint64_t q4_base = 0;
    uint32_t M = 0;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    bool use_qsa_sparse = false;
    bool equal_ms = false;
    bool c2c_bcast_inputs = false;
    bool c2c_bcast_qsa_mask = false;
    uint64_t qsa_mask_bf16_off = 0;
    size_t rope_total_bytes = 0;
    uint32_t n_streams = 1;
    std::vector<uint32_t> prefill_selection;
    uint64_t prefill_iota_off = 0;

    detail::StaticProgram ple_cmd;
    size_t ple_layer_idx = SIZE_MAX;
    detail::StaticProgram last_combine_cmd;
    std::vector<detail::StaticProgram> attn_cmds;     // GDN or dense FA (+ C2C + PostAttn + Router_r0 / Shexp_r1)
    std::vector<detail::StaticProgram> qsa_pre_cmds;  // Sparse QSA FA pre-score (HcMix+QsaPrep+Qkv+KvWrite)
    std::vector<detail::StaticProgram> qsa_post_cmds; // Sparse QSA FA post-score (Gqa+Wo+C2C+PostAttn+Router_r0/Shexp_r1)
    std::vector<detail::StaticProgram> shexp_cmds;    // Rank 0 static SharedExp_i
};

struct TpHcCache {
    static constexpr size_t kMaxPlans = 16;
    PleIonCache ple_ion;
    TpPlanCache<TpHcRankPlan, kMaxPlans> c2c_plans;
    TpPlanCache<TpHcPrefillRankPlan, kMaxPlans> prefill_plans;
};

struct TpHcRankState {
    BareRuntime* rt = nullptr;
    BufferContext* wbuf = nullptr;
    HcInputs graph{};
    HcHistory history{};
    const MoeAuxPack* aux = nullptr;
    uint64_t aux_base = 0;
    std::vector<detail::ExpertGatherView> views;
    bool gather_ok = false;
};

// Shared execution state prepared by execute_tp_hc and passed by reference to Decode/Prefill engines.
struct TpHcExecContext {
    BackendContext& ctx;
    MultiDeviceGroup& group;
    const MatchedLlmGraph& g;
    const std::vector<MatchedLlmGraph>& rank_g;
    bool ffn_only = false;
    size_t n_ranks = 0;
    size_t n_layers = 0;
    uint32_t M = 0;
    double hc_t_entry = 0.0;
    TpHcCache& tp_hc_cache;
    std::vector<TpHcRankState> rs;
    uint32_t ple_emb_dim = 0;
    std::vector<uint16_t> host_ple_bf16;
    bool outids_identity = false;
    uint32_t qsa_n_kv = 0;
    uint32_t strm0 = 0;
    bool all_same_stream = true;
    bool use_qsa_sparse = false;
    uint32_t qsa_score_width = 0;
    uint32_t kv_bucket = 64;
    bool is_batched_decode = false;
    bool is_m1_decode = false;
    bool all_gather_ok = false;
};

// Prepared Path B metadata shared between C2C Prefill (Path B1) and Host Fallback (Path B2).
struct TpHcPrefillPrepared {
    std::vector<KvWriteRun> fa_runs;
    bool linear_write = false;
    bool equal_ms = false;
    bool use_c2c_prefill = false;
    bool fa_causal_suffix = false;
    std::vector<float> hcos;
    std::vector<float> hsin;
    std::vector<float> hmask;
    size_t in_bytes = 0;
    size_t ple_bytes = 0;
    size_t cs_bytes = 0;
    size_t mask_bytes = 0;
    uint64_t kv_w_shift_p = 0;
    uint32_t ms_tps = 0;
    bool vec_s4 = false;
    bool cb_zb = false;
};

// ============================================================================
// Internal Helpers (src/backend/multi/tp_hc_helpers.cpp)
// ============================================================================

TpHcCache& ensure_tp_hc_cache(BackendContext& ctx);

void emit_ddr_bf16_to_f32_4core(MultiCoreCmdBuffer& cmd,
                                uint8_t src_tag,
                                uint64_t src_off,
                                uint8_t dst_tag,
                                uint64_t dst_off,
                                uint32_t n_elems,
                                uint16_t& msg);

void emit_qsa_prep_tp(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                      uint32_t hidden_size, uint32_t rotary_dim, uint64_t norm_off,
                      uint64_t qidx_off, uint64_t kraw_off, const RopeMaskLayout& rope,
                      BufferContext* wbuf, uint16_t& msg);

void prepare_qsa_pool_mask_rank0(BackendContext& sc0, const HcInputs& gr0, uint32_t M, uint32_t score_width);

void prepare_qsa_pool_keys_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                 BackendContext::QsaIdxMirror& st, uint32_t score_width);

void emit_qsa_score_tp(MultiCoreCmdBuffer& scmd, uint32_t M, uint32_t score_width,
                       const HcInputs& gr0, uint64_t qidx_off,
                       uint8_t pool_tag, uint8_t mask_tag, uint8_t scores_tag,
                       uint16_t barrier_msg_id = 0x18);

const float* run_qsa_score_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                 const MatchedLlmLayer& l0, uint32_t M, uint32_t score_width,
                                 uint64_t qidx_off, bool already_joined, std::vector<float>& score_copy);

void run_qsa_score_and_mask_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                  const MatchedLlmLayer& l0, uint32_t M, uint32_t qsa_n_kv,
                                  uint32_t kv_bucket, uint32_t score_width, uint64_t qidx_off,
                                  float* dst_mask, bool already_joined = false);

void build_qsa_dense_mask(const HcInputs& graph, const BackendContext& sc0,
                          uint32_t qsa_n_kv, uint32_t M, uint32_t kv_b, float* dst);

void emit_fa_wo_proj(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                     uint32_t hidden_size, const NeuronLayout& nlayout, uint16_t& msg);

void emit_ple_layer_tp(MultiCoreCmdBuffer& cmd, const MatchedLlmGraph& rg, size_t idx, uint32_t M,
                       uint32_t ple_emb_dim, const NeuronLayout& nlayout, const Qwen4ScratchLayout& hc,
                       uint64_t q4_base, BufferContext* wbuf, const MoeAuxPack& aux,
                       const HcHistory& history, uint8_t ple_conv_tag, uint16_t& msg);

PreparedLaunch make_tp_hc_prepared_launch(const MultiFullnetRequest& req);

void emit_ephemeral_tp(BackendContext& sc, BareRuntime* rt, MultiCoreCmdBuffer& cmd,
                       const std::vector<TensorBinding>& inputs, int pool_slot);

void allreduce_hidden_tp(BackendContext& ctx, MultiDeviceGroup& group, uint64_t hidden_off, size_t n_elems);

// ============================================================================
// Decode & Prefill Execution Sub-Modules
// ============================================================================

ggml_status execute_tp_hc_decode(TpHcExecContext& exec);

void build_tp_hc_prefill_c2c_rank_plan(TpHcExecContext& exec,
                                       const TpHcPrefillPrepared& prep,
                                       size_t r,
                                       bool want_select_rows,
                                       bool want_prefill_c2c_bcast,
                                       bool want_qsa_mask_c2c_bcast,
                                       TpHcPrefillRankPlan& pl);

ggml_status execute_tp_hc_prefill(TpHcExecContext& exec);

ggml_status execute_tp_hc_prefill_host(TpHcExecContext& exec, TpHcPrefillPrepared& prep);

#endif

} // namespace cv84x6::backend
