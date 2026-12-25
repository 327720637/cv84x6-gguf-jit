#pragma once

#include "backend/moe/ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"

namespace cv84x6::backend {

struct Qwen4ScratchLayout {
    uint64_t hc_res = 0;      // [M, hc * hidden] BF16
    uint64_t hc_xn = 0;       // [M, hc * hidden] BF16
    uint64_t hc_gate = 0;     // [M, hc * hidden] BF16 (aliases ple_key before attn_mix)
    uint64_t hc_lo = 0;       // [M, hc_lr] BF16
    uint64_t hc_inj = 0;      // [M, hc] BF16
    uint64_t ple_emb = 0;     // [M, ple_emb_dim] BF16
    uint64_t ple_cbuf = 0;    // [n_seqs, hist + n_seq_tokens, hc * hidden] BF16 (M > n_seqs)
    uint64_t qsa_qidx = 0;    // [M, idx_n_heads * idx_head_dim] BF16
    uint64_t qsa_kraw = 0;    // [M, idx_head_dim] BF16
    uint64_t total_bytes = 0;
};

Qwen4ScratchLayout plan_qwen4_scratch_layout(uint32_t M, uint32_t hidden, uint32_t hc, uint32_t hc_lr,
                                             uint32_t ple_emb_dim, uint32_t ple_hist, uint32_t n_seqs,
                                             uint32_t idx_n_heads, uint32_t idx_head_dim);
void bind_hc_mix_weights(const MatchedHcMix& hm, BufferContext* wbuf0, HcMixConfig& cfg);
void emit_qwen4_gdn_attn_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M, uint32_t hidden_size,
                               const NeuronLayout& nlayout, BufferContext* wbuf0, BufferContext* rec_buf,
                               const MoeAuxLayerOffsets& ao, uint64_t gdn_conv4_layer_off, uint32_t gdn_n_seqs,
                               uint64_t gdn_conv_slot_stride, uint64_t gdn_rec_slot_stride, uint16_t& msg);
void emit_qwen4_fa_qkv_proj_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                                  uint32_t hidden_size, const NeuronLayout& nlayout, uint16_t& msg);
void emit_qwen4_post_attn_to_router_4core(MultiCoreCmdBuffer& cmd, const MatchedLlmGraph& g, size_t i, uint32_t M,
                                          const NeuronLayout& nlayout, const Qwen4ScratchLayout& q4,
                                          uint64_t q4_base, BufferContext* wbuf0, const MoeAuxPack& aux,
                                          bool emit_wo, uint16_t& msg, const MoeRouterTopKConfig* route = nullptr,
                                          bool skip_router = false, uint32_t prefill_select_k = 0,
                                          uint64_t prefill_iota_off = 0);
void update_qsa_idx_cache_layer(BackendContext& ctx, const MatchedLlmLayer& l, uint32_t M, uint32_t max_seq,
                                uint32_t n_kv_streams, const uint16_t* k_raw_bf16, const int64_t* idx_k_idxs,
                                const int32_t* new_pool_idxs, const int64_t* new_pool_rep,
                                const int32_t* new_pool_pos, uint32_t n_new, const RopeFreqTable& rope_table);

} // namespace cv84x6::backend
