#pragma once

#include "conformer.hpp"
#include "whisper_state.hpp"

#include <deque>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

struct ConformerEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_stem_in = 0;
    uint64_t off_enc_out = 0;
    uint64_t off_tail_mask = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t out_dim = 0;
    uint32_t out_dim_pad = 0;
    uint32_t head_dim = 0;
    bool has_rope = false;
    RopeOpSpec rope_spec;
    RopeFreqTable rope_table;
};

struct ConformerCrossKvPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    detail::StaticProgram prog;
    IonBuffer act_ion;
    uint64_t off_enc_in = 0;
    uint32_t n_enc = 0;
    uint32_t S_pad = 0;
    uint32_t H = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
};

struct ConformerCrossKvCache {
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint64_t structural_hash = 0;
    uint64_t enc_hash_lo = 0;
    uint64_t enc_hash_hi = 0;
    uint32_t n_layers = 0;
    uint32_t n_enc = 0;
    uint32_t S_pad = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct ConformerSelfKvCache {
    const ggml_tensor* kv_k_tensor = nullptr;
    const ggml_tensor* kv_v_tensor = nullptr;
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint32_t n_layers = 0;
    uint32_t max_seq = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct ConformerDecProgEntry {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_hidden_in = 0;
    uint64_t off_result_norm = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_self_mask = 0;
    uint64_t off_cross_mask = 0;
    uint32_t M = 0;
    uint32_t M_head = 0;
    uint32_t kv_bucket = 0;
    uint32_t S_cross_pad = 0;
    uint32_t vocab_pad = 0;
    bool tail_single_row = false;
};

struct ConformerStftPlan {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer w_ion;
    uint64_t off_in = 0;
    uint64_t off_out = 0;
    uint64_t off_w_re = 0;
    uint64_t off_w_im = 0;
    uint64_t off_w_mel = 0;
    uint32_t n_frames = 0;
    uint32_t frame_size = 0;
    uint32_t frame_size_pad = 0;
    uint32_t n_fft_bins = 0;
    uint32_t n_fft_pad = 0;
    uint32_t n_mel = 0;
    uint32_t n_mel_pad = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
};

struct StreamConfEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_stem_in[2] = {0, 0};
    uint64_t off_stem1_last = 0;
    uint64_t off_pos_emb = 0;
    uint64_t off_kq_mask = 0;
    uint64_t off_enc_out = 0;
    std::vector<uint64_t> off_state_in_k;
    std::vector<uint64_t> off_state_in_v;
    std::vector<uint64_t> off_state_out_k;
    std::vector<uint64_t> off_state_out_v;
    std::vector<uint64_t> off_state_in_conv;
    std::vector<uint64_t> off_state_out_conv;
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t out_dim = 0;
    uint32_t out_dim_pad = 0;
    uint32_t C = 0;
    uint32_t P = 0;
    uint32_t stem1_w = 0;
    uint32_t stem1_ch = 0;
};

struct ConformerBackendState {
    std::unordered_map<uint64_t, ConformerStftPlan> stft_plans;
    std::unordered_map<uint64_t, ConformerEncPlan> enc_plans;
    std::deque<uint64_t> enc_plan_lru;
    std::unordered_map<uint64_t, StreamConfEncPlan> stream_enc_plans;
    std::deque<uint64_t> stream_enc_plan_lru;
    static constexpr size_t kMaxEncPlans = 8;

    WhisperPackedSlab dec_wslab;
    std::vector<uint16_t> host_tok_embd_bf16;
    uint32_t host_tok_embd_rows = 0;
    uint32_t host_tok_embd_cols = 0;
    const ggml_tensor* host_tok_embd_tensor = nullptr;

    RopeFreqTable dec_rope_table;
    std::unordered_map<uint64_t, ConformerCrossKvPlan> cross_kv_plans;
    ConformerCrossKvCache cross_kv;
    ConformerSelfKvCache self_kv;

    std::unordered_map<uint64_t, ConformerDecProgEntry> dec_progs;
    std::deque<uint64_t> dec_prog_lru;
    static constexpr size_t kMaxDecProgs = 32;

    IonBuffer logits_ion;
};

inline ConformerBackendState& get_conformer_state(BackendContext& ctx) {
    auto& ws = get_whisper_state(ctx);
    if (!ws.conformer_state) {
        ws.conformer_state = std::make_shared<ConformerBackendState>();
    }
    return *ws.conformer_state;
}

} // namespace cv84x6::backend
