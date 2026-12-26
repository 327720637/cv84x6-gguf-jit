#pragma once

#include "ops.hpp"
#include "backend/llm_batch.hpp"
#include "backend/next_token.hpp"
#include "backend/sequence.hpp"

#include <functional>

namespace cv84x6::backend {

// Sizing and projected addresses for this graph. Keep one entry per
// transformer layer so mixed dense/expert schedules use graph indices.
struct MoeLayers {
    bool any_dense_needs_gate_up = false;
    bool all_fast_tag_shift = false;
    bool all_moe_sliced = true;
    size_t first_moe_idx = 0;
    uint32_t plan_ffn_size = 0;
    uint32_t max_ffn_exp = 0, max_ffn_shexp = 0, max_top_k = 0, max_experts = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    bool any_sep_attn_gate = false;
    bool any_shortconv = false;
    std::vector<ResolvedMoeWeights> moe_w;

    bool resolve(const BackendContext& ctx, const MatchedLlmGraph& g, BufferContext* wbuf0, LlmBatch& batch);
    NeuronLayout neuron_layout(uint32_t rows, uint32_t hidden_size) const;
};

// Constructed on the stack after input validation. These references never
// escape graph_compute. Only the backend owns cached plans and scratch.
struct MoeRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    const MoeLayers& layers;
    const LlmBatch& batch;
    const RecurrentBatch& state;
    const MoeAuxPack& aux;
    const uint64_t aux_base = aux.aux_ion.device_addr();
    const size_t n_layers = g.layers.size();
    NextTokenRows nextn{ctx, g, wbuf0};

    std::vector<uint64_t> gdn_conv4_layer_offs{};
    uint64_t gdn_conv4_run_base = 0;
    uint64_t gdn_rec_run_base = 0;
    uint64_t sc_rec_run_base = 0;
    std::vector<float> host_router_scores{};

    ggml_status run();
    MoeAttnCbParams make_cb(bool first = true, bool last = true) const;

    // Each route owns its plan key and its launch bindings.
    ggml_status gather_decode(bool cb_gather);
    ggml_status host_decode();
    ggml_status union_decode();
    ggml_status prefill();

    struct GatherConfig {
        uint32_t kv_bucket, p2_tn;
        bool cb_gather, per_stream_read, gdn_fp32;
        size_t score_bytes, guard_stride;
        std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams> kv_w_sub256{};
    };
    CachedMoeOnChipPlan* gather_plan(const GatherConfig& config, const detail::DecodeRows& compact);
    void profile_gather(CachedMoeOnChipPlan* plan, uint32_t p2_tn, uint32_t local_c0, double total_ms);

    struct HostConfig {
        uint32_t kv_bucket, p2_tn;
        MoeDecodeMode dec_mode;
        bool single_grp, gdn_fp32, eu_pad_rw;
    };
    CachedMoeDecodePlan* host_plan(const HostConfig& config);
    void profile_host(CachedMoeDecodePlan* plan, const HostConfig& config, uint32_t local_c0, uint64_t kv_read_base,
                      uint64_t kv_write_base, double t_route_ms, double t_gdn_steps_ms, double t_fa_steps_ms);

    struct UnionConfig {
        uint32_t kv_bucket;
        bool per_stream_read, gdn_fp32, static_shexp, pair_cb, device_topk;
        size_t id_base, weight_base;
        std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams> kv_w_sub256{};
    };
    CachedMoePrefillAttnPlan* union_plan(const UnionConfig& config, const detail::DecodeRows& compact);

    struct PrefillConfig {
        bool want_all_outputs;
        bool gdn_fp32, static_shexp, wave_split_en;
        size_t wave_div;
        bool vec_s4, cb_zb;
    };
    using AttentionRequest = std::function<MultiFullnetRequest(size_t)>;
    CachedMoePrefillAttnPlan build_prefill_attn_plan(const PrefillConfig& config, uint32_t cur_M,
                                                     uint32_t kv_bucket, const MoeAttnCbParams& cb);
    void run_moe_prefill_chunk(const PrefillConfig& config, const std::vector<uint32_t>& tok_list,
                               CachedMoePrefillAttnPlan* plan, const AttentionRequest& make_attn_req,
                               const detail::PrefillRows* packed = nullptr);
    void run_prefill_layers(const PrefillConfig& config, CachedMoePrefillAttnPlan* plan, uint32_t cur_M,
                            uint64_t moe_base, const AttentionRequest& make_attn_req);

    uint8_t* write_decode_input(const NeuronLayout& layout);
    ggml_status finish_decode(const NeuronLayout& layout);

    void assemble_wave(int buf_slot, const MoeFfnPrefillConfig& pc, const MoeRouteResult& route,
                       MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req, double& out_jit_ms,
                       double& out_up_ms, size_t& out_bdc_b, size_t& out_gdma_b, bool do_prof,
                       const MultiCoreCmdBuffer* tail = nullptr);
    void submit_payload(const std::vector<uint8_t>& payload);
    void submit_prepared(const PreparedLaunch& prepared);
    void submit(const MultiFullnetRequest& request);
    void enqueue(const MultiFullnetRequest& request);

    // Bind the dependent request after enqueueing its producer. The second
    // sync drains both launches. Count the pair only after that sync succeeds.
    template<class BindNext>
    void submit_pair(const MultiFullnetRequest& first, BindNext bind_next) {
        rt->launch_async(first);
        rt->launch_sync(bind_next());
        ctx.stats.multi_fullnet_launches += 2;
    }
};

} // namespace cv84x6::backend
