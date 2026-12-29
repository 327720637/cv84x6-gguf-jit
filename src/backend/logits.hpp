#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <vector>

namespace cv84x6::backend {

struct BackendContext;
struct BufferContext;

#ifdef CV84X6_ENABLE_BMLIB
// Entries live in the output buffer, borrowing the producing backend's
// scratch for exactly one generation. Backend destruction revokes all entries.
enum class PendingLogitsKind {
    ReadyIon,      // Batched/single decode: BF16 logits already in backend_ctx->logits_ion
    ReadyMultiIon, // TP sharded decode/prefill: BF16 [n_outputs, V/N] in each multi_sub_ctxs[r]->logits_ion
    ReadyNormIon,  // Lazy BF16 output_norm (t_h_nextn) in backend_ctx->neuron_ion at norm_ion_off
    DeferredHead,  // Prefill M>=1: hidden states in backend_ctx->pending_hidden_bf16, head not launched yet
};

struct PendingLogitsEntry {
    PendingLogitsKind kind = PendingLogitsKind::ReadyIon;
    BackendContext* backend_ctx = nullptr;
    uint64_t gen = 0;
    uint32_t n_outputs = 1;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_stride = 0; // 0 => contiguous (= vocab_size); > vocab_size => strided padded rows in logits_ion
    uint32_t multi_vocab_rank = 0; // Per-rank vocab size for ReadyMultiIon (== vocab_size when head is replicated)
    uint64_t norm_ion_off = 0;
    uint64_t structural_hash = 0;
    // DeferredHead weight bindings (all reside in wbuf0)
    ggml_backend_buffer_t wbuf_handle = nullptr;
    uint64_t output_norm_w_off = 0;
    float output_norm_eps = 1e-6f;
    uint64_t lm_head_w_off = 0;
    uint64_t lm_head_q_off = 0;
    uint32_t lm_head_bits = 4;
    uint32_t lm_head_gs = 32;
    uint16_t lm_head_sym_zp = 0;
    bool lm_head_is_f16 = false;
    bool has_output_bias = false;
    uint64_t output_b_off = 0;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
};

bool materialize_deferred_head_direct(const PendingLogitsEntry& entry, void* dst, size_t offset, size_t size);
bool try_materialize_pending_logits(BufferContext* bctx, uint64_t base_off, void* dst, size_t offset, size_t size);
#endif

} // namespace cv84x6::backend
