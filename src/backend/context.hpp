#pragma once

#include "common.hpp"
#include "device.hpp"
#include "stats.hpp"
#include "lookup_warmup.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/jit_mtp.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "plans.hpp"
#include "vision_plan.hpp"
#include "bounded_cache.hpp"
#endif

#include <algorithm>
#include <array>
#include <deque>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

struct WhisperBackendState;
struct TdnnBackendState;
struct MultiTpCache;
namespace sd_exec { struct SdRuntimeState; }

struct CachedCgraphLlmEntry {
    const ggml_cgraph* cgraph = nullptr;
    int n_nodes = 0;
    // Key node spot-checks for O(1) zero-false-positive validation (incl. multi-seq FA/GDN + all B=1..8 sampled_rows)
    static constexpr size_t kMaxProbes = 64;
    size_t n_probes = 0;
    int probe_idx[kMaxProbes] = {};
    const ggml_tensor* probe_ptr[kMaxProbes] = {};
    const void* probe_data[kMaxProbes] = {};
    const ggml_tensor* probe_src0_ptr[kMaxProbes] = {};
    const ggml_tensor* probe_src1_ptr[kMaxProbes] = {};
    ggml_op probe_op[kMaxProbes] = {};
    int64_t probe_ne0[kMaxProbes] = {};
    int64_t probe_ne1[kMaxProbes] = {};
    int64_t probe_ne2[kMaxProbes] = {};
    int64_t probe_ne3[kMaxProbes] = {};
    size_t probe_view_offs[kMaxProbes] = {};
    size_t probe_src0_view_offs[kMaxProbes] = {};
    size_t probe_src1_view_offs[kMaxProbes] = {};
    size_t probe_src5_view_offs[kMaxProbes] = {};
    int64_t probe_src1_ne0[kMaxProbes] = {};
    int32_t probe_op_param1[kMaxProbes] = {};
    int32_t probe_op_param2[kMaxProbes] = {};
    int prefix_end = 0;
    MatchedLlmGraph matched;
};

struct CachedCgraphMtpEntry {
    const ggml_cgraph* cgraph = nullptr;
    int n_nodes = 0;
    static constexpr size_t kMaxProbes = 24;
    size_t n_probes = 0;
    int probe_idx[kMaxProbes] = {};
    const ggml_tensor* probe_ptr[kMaxProbes] = {};
    ggml_op probe_op[kMaxProbes] = {};
    int64_t probe_ne0[kMaxProbes] = {};
    int64_t probe_ne1[kMaxProbes] = {};
    size_t probe_view_offs[kMaxProbes] = {};
    int prefix_end = 0;
    MatchedMtpGraph matched;
};

struct CachedCgraphSdEntry {
    const ggml_cgraph* cgraph = nullptr;
    int n_nodes = 0;
    static constexpr size_t kMaxProbes = 24;
    size_t n_probes = 0;
    int probe_idx[kMaxProbes] = {};
    const ggml_tensor* probe_ptr[kMaxProbes] = {};
    const void* probe_data[kMaxProbes] = {};
    const ggml_tensor* probe_src0_ptr[kMaxProbes] = {};
    const ggml_tensor* probe_src1_ptr[kMaxProbes] = {};
    ggml_op probe_op[kMaxProbes] = {};
    int64_t probe_ne0[kMaxProbes] = {};
    int64_t probe_ne1[kMaxProbes] = {};
    int64_t probe_ne2[kMaxProbes] = {};
    int64_t probe_ne3[kMaxProbes] = {};
    size_t probe_view_offs[kMaxProbes] = {};
    int32_t probe_op_param1[kMaxProbes] = {};
    int32_t probe_op_param2[kMaxProbes] = {};
};

// One instance per GGML backend. Plan caches, scratch, statistics and
// deferred logits generations never migrate between backend instances.
struct BackendContext {
    explicit BackendContext(DeviceContext& device);
    ~BackendContext();

#ifdef CV84X6_ENABLE_BMLIB
    // Call after obtaining the device runtime. Some executors map on growth
    // only, or reuse attention scratch without touching recurrent metadata.
    enum class ScratchPolicy { Recurrent, MapOnGrowth, AttentionOnly };
    void ensure_ion(IonBuffer& buf, size_t need, ScratchPolicy policy = ScratchPolicy::Recurrent);
    void begin_logits_generation();
    void drain_after_error() noexcept;
#endif
    BackendContext(const BackendContext&) = delete;
    BackendContext& operator=(const BackendContext&) = delete;

    DeviceContext* const dev_ctx;
    std::vector<std::unique_ptr<BackendContext>> multi_sub_ctxs;
    bool ensure_multi_sub_ctxs();
    detail::LookupWarmup lookup_warmup;
    uint64_t lookup_warmup_bytes = uint64_t(std::max(0, env_int("CV84X6_LOOKUP_WARM_MIB", 0))) << 20;
    bool opt_multi_proj = true;
    bool opt_fused_swiglu = true;
    bool opt_fused_res_norm = true;
    bool opt_k_outer = true;
    bool opt_fused_get_rows = true;
    bool opt_mmap_ion = true;
    bool opt_incr_rope = true;
    bool opt_stoch_sampling = true;
    bool opt_vit_template = true;
    bool opt_interlayer_fusion = true;
    bool debug = false;
    bool print_stats = false;
    bool per_graph_stats = false;
    bool profile = false;
    bool probed_onchip = false;
    bool probed_host = false;
    // Created lazily, registered only to invalidate cached weights on buffer free.
    std::shared_ptr<sd_exec::SdRuntimeState> sd_state;
    BackendStats stats;
    ProfileAccum prof;

    // O(1) cgraph structural match cache (avoids re-traversing ~1,000+ nodes per decode token!)
    static constexpr size_t kMaxCgraphCache = 32;
    std::vector<CachedCgraphLlmEntry> cgraph_llm_cache;
    std::vector<CachedCgraphMtpEntry> cgraph_mtp_cache;
    std::vector<CachedCgraphSdEntry> cgraph_sd_cache;

    // Cached RoPE inverse frequency tables (eliminates per-step std::pow!)
    RopeFreqTable llm_rope_table;
    RopeFreqTable mtp_rope_table;
    RopeFreqTable vit_rope_table;
    RopeFreqTable qsa_rope_table;

#ifdef CV84X6_ENABLE_BMLIB
    struct QsaIdxMirror {
        std::vector<uint16_t> raw_k_bf16;
        std::vector<uint16_t> pooled_k_bf16;
        std::vector<int32_t> last_pool_cells;
        std::vector<float> k_norm_f32;
        IonBuffer kpool_packed_ion;
        uint32_t kpool_packed_cap = 0;
    };
    std::unordered_map<const ggml_tensor*, QsaIdxMirror> qsa_idx_mirrors;
    IonBuffer qsa_mask_ion;
    using ScoreKey = std::array<uint64_t, 5>;
    struct ShapeHash {
        template<size_t N>
        size_t operator()(const std::array<uint64_t, N>& key) const noexcept {
            size_t hash = 0;
            for (const auto field : key) hash = (hash ^ field) * 1099511628211ULL;
            return hash;
        }
    };
    detail::BoundedCache<ScoreKey, detail::StaticProgram, ShapeHash> qsa_score_cmd_cache{32, 16u << 20};

    // Sparse prefill changes physical indices every group, but not the operation shape.
    using SparseKey = std::array<uint64_t, 12>;
    detail::BoundedCache<SparseKey, detail::StaticProgram, ShapeHash> sparse_gdn_plans{128, 384u << 20};
    detail::BoundedCache<SparseKey, detail::StaticProgram, ShapeHash> sparse_shexp_plans{192, 128u << 20};
    detail::BoundedCache<SparseKey, detail::StaticProgram, ShapeHash> sparse_stage_plans{192, 384u << 20};
    detail::BoundedCache<SparseKey, detail::StaticProgram, ShapeHash> sparse_fa_plans{128, 128u << 20};

    // Reusable scratch ION buffers (grown on demand, mmap'd when opt_mmap_ion is ON)
    IonBuffer neuron_ion;
    IonBuffer neuron_ion_b;     // Second activation slot for TP A/B prefill overlap
    IonBuffer rope_mask_ion;
    IonBuffer rope_mask_ion_b;  // Second RoPE/mask slot for TP A/B prefill overlap
    IonBuffer stage_in_ion;     // Inter-stage handoff activation buffer slot 0 for PP stage r > 0
    IonBuffer stage_in_ion_b;   // Inter-stage handoff activation buffer slot 1 (double-buffered ping-pong)
    IonBuffer stage_out_ion;    // Inter-stage handoff output staging slot 0 for PP stage r < N-1
    IonBuffer stage_out_ion_b;  // Inter-stage handoff output staging slot 1 (double-buffered ping-pong)
    uint32_t stage_in_slot = 0;
    std::function<void()> on_stage_in_consumed;
    bool use_stage_in_ion = false;
    bool stage_output_keep_in_ion = false;
    uint64_t stage_out_hidden_off = 0;
    bool pp_inter_ubatch_allowed = false;
    DeviceLink multi_link;
    std::shared_ptr<MultiTpCache> tp_cache;
    std::shared_ptr<void> tp_hc_cache;
    std::shared_ptr<void> pp_async_state;
    void drain_pp_async();
    IonBuffer& active_stage_in_buf() noexcept {
        return (stage_in_slot == 1u && stage_in_ion_b.valid()) ? stage_in_ion_b : stage_in_ion;
    }
    IonBuffer logits_ion;
    IonBuffer router_ion;
    IonBuffer qsa_kpool_ion;
    IonBuffer qsa_scores_ion;
    IonBuffer qsa_sparse_kv_ion;
    // Triple-buffered mapped ION command pools for zero-copy MoE Prefill/CB wave pipelining!
    std::array<std::array<IonBuffer, kCoreNum>, 3> moe_prefill_bdc;
    std::array<std::array<IonBuffer, kCoreNum>, 3> moe_prefill_gdma;
    std::array<IonBuffer, 3> moe_prefill_cdma;
    // Packed single-DMA command pools for non-mmap (PCIe EP) MoE wave uploads (1 s2d per wave vs 8)
    std::array<IonBuffer, 3> moe_prefill_cmd_packed;
    std::vector<uint8_t> cached_gdn_wy_bytes;

    // Incremental decode causal mask state (4-byte mask update per decode step!)
    uint64_t last_mask_ion_addr = 0;
    uint64_t last_mask_kv_epoch = 0;
    uint32_t last_mask_kv_bucket = 0;
    uint32_t last_mask_pos = 0;

    // Lazy logits generation & deferred prefill hidden buffer
    uint64_t pending_logits_gen = 0;
    bool pending_head_unconsumed = false;
    std::vector<uint16_t> pending_hidden_bf16;

    // Bounded LRU caches for compiled MULTI_FULLNET plans
    static constexpr size_t kMaxDecodePlans = 32;
    static constexpr size_t kMaxPrefillPlans = 48;
    static constexpr size_t kMaxVitPlans = 4;
    std::unordered_map<uint64_t, CachedLlmPlan> decode_plans;
    std::deque<uint64_t> decode_lru;
    std::unordered_map<uint64_t, CachedLlmPlan> prefill_plans;
    std::deque<uint64_t> prefill_lru;
    std::unordered_map<uint64_t, CachedMoeDecodePlan> moe_decode_plans;
    std::deque<uint64_t> moe_decode_lru;
    std::unordered_map<uint64_t, CachedMoeOnChipPlan> moe_onchip_plans;
    std::deque<uint64_t> moe_onchip_lru;
    std::unordered_map<uint64_t, CachedMoePrefillAttnPlan> moe_prefill_plans;
    std::deque<uint64_t> moe_prefill_lru;
    uint64_t tail_moe_prefill_key = 0;
    CachedMoePrefillAttnPlan tail_moe_prefill_plan;
    // One working set per phase. Never keep a full copy per layer.
    RecurrentTemplates recurrent_decode, recurrent_prefill;
    // Single-slot tail prefill & output head & LRU ViT/MTP plan caches
    uint64_t tail_prefill_key = 0;
    CachedLlmPlan tail_prefill_plan;
    CachedHeadPlan head_plan;
    CachedHeadPlan mtp_head_plan;
    static constexpr size_t kMaxMtpPlans = 32;
    std::unordered_map<uint64_t, CachedMtpPlan> mtp_plans;
    std::deque<uint64_t> mtp_lru;
    uint64_t tail_mtp_key = 0;
    CachedMtpPlan tail_mtp_plan;
    std::unordered_map<uint64_t, CachedVitPlan> vit_plans;
    std::deque<uint64_t> vit_lru;
    IonBuffer vit_act_ion;
    IonBuffer vit_dyn_ion;
    IonBuffer vit_out_ion;
    std::unordered_map<uint64_t, VitRunPlan> vit_run_plans;
    std::unordered_map<uint64_t, std::vector<VitSharedProgramEntry>> vit_shared_programs;
    static constexpr size_t kMaxVisionAuxPlans = 32;
    std::unordered_map<uint64_t, CachedVisionAuxPlan> vision_aux_plans;
    std::deque<uint64_t> vision_aux_lru;
    std::shared_ptr<WhisperBackendState> whisper_state_owner;
    std::shared_ptr<TdnnBackendState> tdnn_state_owner;
    std::unordered_map<uint64_t, CachedBidirPlan> bidir_plans;
    std::deque<uint64_t> bidir_lru;
    std::unordered_map<uint64_t, CachedShortConvLlmPlan> shortconv_plans;
    std::deque<uint64_t> shortconv_lru;
    std::unordered_map<uint64_t, CachedParallelMoeDecodePlan> pmoe_decode_plans;
    std::deque<uint64_t> pmoe_decode_lru;
    std::unordered_map<uint64_t, CachedParallelMoePrefillPlan> pmoe_prefill_plans;
    std::deque<uint64_t> pmoe_prefill_lru;
    uint64_t tail_pmoe_prefill_key = 0;
    CachedParallelMoePrefillPlan tail_pmoe_prefill_plan;
#endif

    // Reusable host scratch buffers (zero per-token heap churn!)
#ifdef CV84X6_ENABLE_BMLIB
    MultiFullnetRequest launch_req;
#endif
    std::vector<float> host_f32_in;
    std::vector<uint16_t> host_bf16_in;
    std::vector<uint16_t> host_bf16_h_in;
    std::vector<uint16_t> host_bf16_pos;
    std::vector<uint16_t> host_bf16_out;
    std::vector<float> host_f32_out;
    std::vector<float> host_f32_hnextn;
    std::vector<uint8_t> host_rope_buf;
    std::vector<int32_t> host_pos_buf;
    std::vector<int32_t> host_tok_ids_buf;
    std::vector<int64_t> host_kidxs_buf;
    std::vector<int64_t> host_h_idxs_buf;
    std::vector<int32_t> host_h_rows_buf;
    std::vector<int32_t> host_rep_n_buf;
    std::vector<int32_t> host_outids_buf;
    std::vector<float> host_freq_factors;
    std::vector<uint16_t> host_mask_f16;
    std::vector<int32_t> host_kv_rows_buf;
    std::vector<int32_t> host_scopy_buf;
    bool has_prestaged_scopy = false;
    std::vector<uint8_t> host_cmd_pack_buf;
};

} // namespace cv84x6::backend
