#pragma once

#include "weights.hpp"
#include "backend/context.hpp"

namespace cv84x6::backend {

// Keep the KV rows distinct from router (11), aux (13) and GDN (14,15) even in a single launch.
inline constexpr uint8_t kMoeMultiKvReadTags[GqaAttentionConfig::kMaxTagStreams]  = {5, 6, 7, 8, 16, 17, 18, 19};
inline constexpr uint8_t kMoeMultiKvWriteTags[GqaAttentionConfig::kMaxTagStreams] = {22, 23, 24, 25, 26, 27, 28, 29};

struct MoeAttnCbParams {
    // A verify batch can have M KV writes but just one recurrent sequence.
    std::array<uint32_t, GqaAttentionConfig::kMaxTagStreams> accepted{};
    bool keep = false;
    uint64_t replay_key = 0;
    uint32_t index_streams = 0;
    uint32_t fa_n_streams = 1;
    bool fa_per_stream_kv_read = false;
    bool fa_per_token_kv_write = false;
    std::vector<KvWriteRun> fa_kv_write_runs;
    bool fa_causal_suffix = false;
    uint32_t gdn_n_seqs = 1;
    uint64_t gdn_conv_slot_stride = 0;
    uint64_t gdn_rec_slot_stride = 0;
    bool skip_start_barrier = false;
};

MoeDecodeMode parse_moe_decode_mode();
void upload_moe_routes(BackendContext& ctx, const MoeRouteResult& route, uint64_t base,
                       const MoeScratchLayout& layout, MoeFfnPrefillConfig& pc);
MoeFfnPrefillConfig shared_expert_config(const MatchedLlmGraph& g, size_t i,
                                         const ResolvedMoeWeights& mw, uint32_t rows,
                                         const NeuronLayout& nlayout,
                                         const MoeScratchLayout& mscratch);
void fill_moe_attn_layer_cfg(const BackendContext& ctx,
                             const MatchedLlmGraph& g,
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
                             BufferContext* wbuf0,
                             BufferContext* kv_buf,
                             BufferContext* rec_buf,
                             const MoeAuxPack& aux,
                             uint64_t gdn_conv4_layer_off,
                             const MoeAttnCbParams& cb,
                             TransformerLayerConfig& tcfg);
MoeRouterConfig moe_router_config(const MatchedLlmGraph& g, size_t i, uint32_t M,
                                    const NeuronLayout& nlayout, const MoeAuxPack& aux);
MoeRouterTopKConfig make_router_topk(const MatchedLlmGraph& g, const MoeAuxPack& aux,
                                     size_t i, const NeuronLayout& nlayout);
MoeFfnOnChipDecodeConfig make_gather_ffn(const MatchedLlmGraph& g, size_t i,
                                         const ResolvedMoeWeights& mw, const NeuronLayout& nlayout,
                                         const MoeScratchLayout& mscratch, const MoeRouterTopKConfig& rtk,
                                         uint32_t p2_tn, bool fuse_residual);
void check_route_guard(const MatchedLlmGraph& g, const float* guard,
                       size_t score_bytes, size_t guard_stride);
void emit_moe_layer_router_step(MultiCoreCmdBuffer& cmd,
                                const MatchedLlmGraph& g,
                                size_t i,
                                uint32_t M,
                                const NeuronLayout& nlayout,
                                const MoeAuxPack& aux,
                                uint16_t& msg);

} // namespace cv84x6::backend
