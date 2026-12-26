#pragma once

#include "context.hpp"

namespace cv84x6::backend {

detail::DecodeRows compact_decode_rows(const BackendContext& ctx, uint32_t batch, uint32_t streams,
                                       uint32_t max_seq, uint32_t cols, bool mapped, uint32_t slices, bool shifted);
uint32_t choose_kv_bucket(uint32_t max_pos_plus_1, uint32_t max_seq, bool is_prefill = false);
uint32_t choose_prefill_chunk(const MatchedLlmGraph& g);
bool consistent_short_gdn(const MatchedLlmGraph& g);
bool sync_recurrent_states(BackendContext& ctx, BareRuntime& rt, BufferContext& buf, const MatchedLlmGraph& g,
                           const MatchedLlmLayer& first, uint32_t rows, uint64_t conv_pitch, bool replay,
                           uint64_t ple_pitch = 0);

// Dense and routed blocks must own the same recurrent history, including
// partially accepted speculative steps. Addresses are rebound per graph.
// Layer offsets below are in recurrent-layer order, excluding FA layers.
struct RecurrentBatch {
    std::vector<uint64_t> gdn_conv4_layer_offs;
    uint64_t gdn_conv4_base = 0;
    uint32_t gdn_n_seqs = 1;
    uint32_t gdn_rs_head = 0;
    uint64_t gdn_conv4_slot_bytes = 0;
    uint64_t gdn_rec_slot_bytes = 0;
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {};
    uint64_t gdn_spk_slot_bytes = 0;
    uint64_t gdn_spv_slot_bytes = 0;
    uint64_t gdn_spgb_slot_bytes = 0;
    uint32_t sc_n_seqs = 1;
    uint32_t sc_rs_head = 0;
    uint64_t sc_slot_bytes = 0;
    bool has_shortconv_state = false;

    bool prepare(BackendContext& ctx, BareRuntime* rt, BufferContext* rec_buf, const MatchedLlmGraph& g,
                 const MatchedLlmLayer* first_gdn, size_t n_gdn_layers, uint32_t gdn_conv_dim);
    bool prepare_shortconv(BackendContext& ctx, BareRuntime* rt, BufferContext* rec_buf, const MatchedLlmGraph& g,
                           const MatchedLlmLayer* first_shortconv, size_t n_shortconv_layers);
    void bind_pending(MultiFullnetRequest& req) const;
};

} // namespace cv84x6::backend
