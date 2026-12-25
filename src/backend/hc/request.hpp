#pragma once

#include "ops.hpp"
#include "expert_gather.hpp"

namespace cv84x6::backend {

// Layer and KV metadata is read once for an HC graph. None of the
// per-batch pool cells or host vectors are retained by a compiled plan.
struct HcInputs {
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    const MatchedLlmLayer* first_ple = nullptr;
    size_t n_gdn_layers = 0;
    size_t n_qsa_layers = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t max_ffn_exp = 0, max_ffn_shexp = 0, max_top_k = 0, max_experts = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    uint32_t idx_n_heads = 0, idx_head_dim = 0, qsa_kpool = 0, qsa_top_k = 0;
    uint32_t ple_hist = 0;
    bool any_attn_gate = false;
    bool all_fast_tag_shift = true;
    std::vector<ResolvedMoeWeights> moe_w{};
    uint32_t max_seq = 0, n_kv_streams = 0;
    uint64_t kv_stream_bytes = 0;
    uint32_t n_pool = 0;
    uint32_t n_new_pools = 0;
    std::vector<int64_t> host_idx_k_idxs;
    std::vector<int32_t> host_pool_cells;
    std::vector<int32_t> host_pool_idxs;
    std::vector<uint16_t> host_pool_mask_f16;
    std::vector<int32_t> host_tail_idxs;
    std::vector<int32_t> host_new_pool_idxs;
    std::vector<int64_t> host_new_pool_rep;
    std::vector<int32_t> host_new_pool_pos;

    bool resolve(const MatchedLlmGraph& g, BufferContext* wbuf0);
    bool stage(BackendContext& ctx, const MatchedLlmGraph& g);
};

// Returns true iff build_qsa_dense_mask(graph, kidxs, qsa_n_kv, M, kv_b) is bit-exact
// equivalent to a causal-suffix mask (col <= cell0 + m for 0 <= m < M, cell0 + M == kv_b)
// and eligible for tiled diagonal_mask in emit_gqa_attention_4core.
bool is_qsa_dense_causal_suffix(const HcInputs& graph, const int64_t* kidxs,
                                uint32_t qsa_n_kv, uint32_t M, uint32_t kv_b,
                                uint32_t cell0);

struct HcHistory {
    std::vector<uint64_t> gdn_conv4_layer_offs;
    uint64_t gdn_conv4_base = 0;
    uint64_t ple_conv_base = 0;
    uint32_t gdn_n_seqs = 1;
    uint32_t gdn_rs_head = 0;
    uint64_t gdn_conv4_slot_bytes = 0;
    uint64_t gdn_rec_slot_bytes = 0;
    uint64_t ple_conv_slot_bytes = 0;
    uint64_t gdn_conv4_run_base = 0, gdn_rec_run_base = 0, ple_conv_run_base = 0;
};

struct HcScratch {
    NeuronLayout neuron{};
    MoeScratchLayout moe{};
    Qwen4ScratchLayout hc{};
    RopeMaskLayout rope{};
    uint64_t moe_base = 0, q4_base = 0, routing_w_off = 0;
    bool gather = false, fast_decode = false, one_launch = false;
    std::vector<detail::ExpertGatherView> views;
    size_t raw_base = 0, raw_stride = 0, guard_base = 0;
    size_t route_score_bytes = 0, guard_stride = 0, guard_bytes = 0;
    uint32_t half_R = 0, qsa_sparse_kv_b = 0, n_pool_aligned = 0;
    std::vector<KvWriteRun> fa_kv_write_runs;
};

struct HcDecodeConfig {
    bool is_batched;
    uint32_t kv_bucket;
    MoeDecodeMode dec_mode;
    uint32_t p2_tn;
    bool eu_pad_rw;
    uint8_t ple_conv_tag, sparse_tag;
};

// Built only on a decode plan miss. Worker i owns the command streams
// for its step. The caller joins the streams in layer order.
struct HcStages {
    std::vector<MoeRouterTopKConfig> routes;
    std::vector<MultiCoreCmdBuffer> stages, posts;
};

struct HcPrefill {
    bool use_direct_mmap_moe, wave_split_en, static_shexp_en, vec_s4, cb_zb;
    MultiCoreCmdBuffer moe_cmd;
    bool gdn_fp32_p;
    uint32_t wave_div = 4u;
    bool linear_write = false, equal_multistream_write = false;
    bool dense_qsa_prefill = false;
    std::vector<uint32_t> prefill_selection{};
    uint64_t prefill_iota_off = 0;
};

// A single graph_compute invocation. The backend owns all caches and
// scratch ION, the weight buffer owns the shared auxiliary pack.
struct HcRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    const HcInputs& graph;
    const MoeAuxPack& aux;
    const uint64_t aux_base = aux.aux_ion.device_addr();
    const size_t n_layers = g.layers.size();
    const uint32_t M = g.M;
    const uint32_t nc = rt->num_cores();
    HcHistory history{};
    HcScratch scratch{};

    const uint32_t ple_emb_dim = g.has_ple ? g.ple_n_heads * g.ple_head_dim : 0u;
    std::vector<uint16_t> host_ple_bf16{};
    uint32_t qsa_n_kv = 0, kv_bucket_full = 0;
    uint64_t kv_stream_off0 = 0;
    bool all_same_stream = true, use_qsa_sparse = false;
    bool join_scores = false, settled = false, direct_archive = false;
    uint32_t score_width = 0;
    std::vector<float> score_copy{};
    std::vector<uint32_t> indices{};
    static constexpr uint8_t pool_tag = 18, pool_mask_tag = 19, scores_tag = 20;
    enum class SparseStage : uint64_t { Projection, Attention, Output };

    uint64_t raw_offset(size_t i) const {
        return scratch.one_launch ? scratch.raw_base + i * scratch.raw_stride : scratch.q4_base + scratch.hc.qsa_kraw;
    }

    bool boundary(size_t step) const {
        return !scratch.gather || step == n_layers || (!scratch.one_launch && !g.layers[step].is_gdn);
    }

    bool prepare_history();
    bool prepare_embeddings();
    bool prepare_visibility();

    void prepare_scratch();
    void build_exact_qsa_dense_mask(uint32_t m_start, uint32_t cur_m, uint32_t kv_b, float* dst);

    void launch_ephemeral_cmd(MultiCoreCmdBuffer& cmd, const std::vector<TensorBinding>& inputs, int pool_slot = 0);
    std::vector<TensorBinding> make_base_inputs(bool with_kv, bool with_gdn, bool with_ple, bool with_router,
                                                bool with_logits, uint64_t kv_w_shift_bytes = 0ULL);
    detail::StaticProgram upload_program(const MultiCoreCmdBuffer& cmd);

    void prepare_scores();
    void emit_score(MultiCoreCmdBuffer& cmd);
    void bind_score(std::vector<TensorBinding>& in, const IonBuffer& keys);
    const float* score_pool(const IonBuffer& keys, bool joined = false);
    void upload_indices(size_t offset);
    void stage_indices(const QsaGroupSelection& gs, uint32_t rows, size_t offset);

    ggml_status publish_decode(std::vector<float>& host_router_scores);
    ggml_status publish_prefill();

    void prepare_pool(BackendContext::QsaIdxMirror& st);
    ggml_status decode();

    CachedMoeDecodePlan* decode_plan(uint64_t plan_key, const HcDecodeConfig& opts);

    void emit_layer_attn_stage(const HcDecodeConfig& opts, const std::vector<MoeRouterTopKConfig>& routes,
                               MultiCoreCmdBuffer& cmd, size_t idx, bool skip_attn_norm, uint16_t& msg);
    void build_step(const HcDecodeConfig& opts, HcStages& parts, CachedMoeDecodePlan& built, size_t step);

    ggml_status prefill();
    BackendContext::SparseKey gdn_key(const HcPrefill& opts, size_t i);
    BackendContext::SparseKey shexp_key(size_t i);
    uint16_t emit_hc_prefix(MultiCoreCmdBuffer& cmd, size_t i);
    void emit_gdn(MultiCoreCmdBuffer& cmd, size_t i, const HcPrefill& opts);

    CachedMoePrefillAttnPlan* prefill_plan(const HcPrefill& opts);

    void run_cached(HcPrefill& opts, CachedMoePrefillAttnPlan* pplan);

    void assemble_moe_wave(HcPrefill& opts, int buf_slot, const MoeFfnPrefillConfig& wpc,
                           const MoeRouteResult& route, MultiFullnetRequest& out_req);
    void run_experts(HcPrefill& opts, size_t i, std::vector<float>& rscores_fallback);

    bool sparse_prefill(HcPrefill& opts);
    BackendContext::SparseKey make_stage_key(size_t layer_idx, SparseStage phase, uint32_t bucket,
                                             uint32_t select_k = 0);
    void prepare_qsa_plans(HcPrefill& opts);
    ProgramPtr run_ple(const HcPrefill& opts, size_t i);

    bool project_fa(const HcPrefill& opts, size_t i);

    void sparse_attention(const HcPrefill& opts, size_t i);

    using Pending = std::vector<std::pair<ProgramPtr, MultiFullnetRequest>>;

    template<class Cache, class Key>
    ProgramPtr cache_program(Cache& cache, const Key& key, const MultiCoreCmdBuffer& cmd) {
        auto uploaded = std::make_shared<detail::StaticProgram>(upload_program(cmd));
        const size_t bytes = uploaded->storage.size();
        return cache.insert(key, std::move(uploaded), bytes);
    }

    // Only command images are cached. Rebind every graph's inputs and
    // retain the program until the corresponding queued request is drained.
    template <class Cache, class Key, class Emit>
    void run_sparse_plan(Cache& cache, const Key& key, const std::vector<TensorBinding>& inputs, Emit&& emit,
                         Pending* enqueue = nullptr) {
        auto plan = cache.find(key);
        if (!plan) {
            MultiCoreCmdBuffer cmd(rt->topology());
            emit(cmd);
            cmd.finalize();
            plan = cache_program(cache, key, cmd);
        }
        auto req = plan->request;
        req.inputs = inputs;
        if (enqueue) {
            enqueue->emplace_back(std::move(plan), std::move(req));
        } else {
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
        }
    }

    template<class Emit>
    ProgramPtr get_cached_aux(const BackendContext::SparseKey& key, Emit&& emit) {
        auto prog = ctx.sparse_shexp_plans.find(key);
        if (!prog) {
            MultiCoreCmdBuffer cmd(rt->topology());
            emit(cmd);
            cmd.finalize();
            prog = cache_program(ctx.sparse_shexp_plans, key, cmd);
        }
        return prog;
    }
};

} // namespace cv84x6::backend
