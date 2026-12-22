#pragma once

#include "buffer.hpp"
#include "common.hpp"
#include "ggml.h"

#include <cstdint>
#include <limits>
#include <mutex>

namespace cv84x6::backend {

// Direct pointer view into host or cached-mmap ION storage for scalar fallback
// kernels. Eliminates per-op std::vector<float> heap churn and redundant copies
// while preserving DMA cache coherence, host shadow invalidation, and alias safety.
struct DirectTensorView {
    uint8_t* ptr = nullptr;
    BufferContext* bctx = nullptr;
    uintptr_t storage_id = 0;
    uint64_t span_lo = 0;
    uint64_t span_hi = 0;
    bool is_contiguous = false;

    bool valid() const noexcept { return ptr != nullptr; }

    static bool compute_span(const ggml_tensor* t, uint64_t& out_len) noexcept {
        if (!t || ggml_blck_size(t->type) != 1) return false;
        const uint64_t width = static_cast<uint64_t>(ggml_type_size(t->type));
        if (width == 0u) return false;
        uint64_t max_rel = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] <= 0) return false;
            const uint64_t cnt_m1 = static_cast<uint64_t>(t->ne[d] - 1);
            const uint64_t stride = static_cast<uint64_t>(t->nb[d]);
            if (cnt_m1 > 0u && stride > (std::numeric_limits<uint64_t>::max() - max_rel) / cnt_m1) {
                return false;
            }
            max_rel += cnt_m1 * stride;
        }
        if (width > std::numeric_limits<uint64_t>::max() - max_rel) return false;
        out_len = max_rel + width;
        return true;
    }

    static bool try_bind(const ggml_tensor* t, bool for_write, DirectTensorView& out) {
        out = DirectTensorView{};
        if (!t || !t->data) return false;
        uint64_t span_len = 0;
        if (!compute_span(t, span_len)) return false;

        const ggml_tensor* base = t->view_src ? t->view_src : t;
        out.is_contiguous = ggml_is_contiguous(t);

        if (base->buffer == nullptr || ggml_backend_buffer_is_host(base->buffer)) {
            out.ptr = static_cast<uint8_t*>(t->data);
            out.storage_id = 0;
            out.span_lo = reinterpret_cast<uintptr_t>(out.ptr);
            if (span_len > std::numeric_limits<uint64_t>::max() - out.span_lo) return false;
            out.span_hi = out.span_lo + span_len;
            return true;
        }

        BufferContext* bctx = find_buffer(base->buffer);
        if (!bctx) return false;
        const uintptr_t data_addr = reinterpret_cast<uintptr_t>(t->data);
        if (data_addr < bctx->base_addr) return false;
        const uint64_t off = static_cast<uint64_t>(data_addr - bctx->base_addr);
        if (off > bctx->size || span_len > bctx->size - off) return false;
        const uint64_t end = off + span_len;
        const uint64_t base_off = bctx->offset_of(base);

        {
            std::lock_guard<std::mutex> lk(bctx->mu);
            if (bctx->repacked_map.find(base_off) != bctx->repacked_map.end()) return false;
            for (const auto& kv : bctx->kv_layouts) {
                if (kv.second.base_off < end && kv.second.end_off > off) return false;
            }
            if (!for_write) {
                for (const auto& kv : bctx->host_shadows) {
                    if (kv.first < end && kv.first + kv.second.bytes.size() > off) return false;
                }
#ifdef CV84X6_ENABLE_BMLIB
                for (const auto& kv : bctx->pending_logits) {
                    const auto& e = kv.second;
                    const uint64_t bytes = static_cast<uint64_t>(e.n_outputs) * e.vocab_size * sizeof(float);
                    if (kv.first < end && kv.first + bytes > off) return false;
                }
#endif
            }
        }

#ifdef CV84X6_ENABLE_BMLIB
        if (!bctx->ion.valid() || env_flag("CV84X6_NO_MMAP_ION")) return false;
        if (off > bctx->ion.size() || span_len > bctx->ion.size() - off) return false;
        uint8_t* mapped = static_cast<uint8_t*>(bctx->ion.map());
        if (!mapped) return false;
        out.ptr = mapped + off;
#else
        out.ptr = bctx->host_mem.data() + bctx->host_align_pad + off;
#endif
        out.bctx = bctx;
        out.storage_id = reinterpret_cast<uintptr_t>(bctx);
        out.span_lo = off;
        out.span_hi = end;
        return true;
    }

    void prepare_read() const {
#ifdef CV84X6_ENABLE_BMLIB
        if (bctx && span_hi > span_lo) {
            bctx->ion.invalidate(static_cast<size_t>(span_lo), static_cast<size_t>(span_hi - span_lo));
        }
#endif
    }

    void prepare_write() const {
#ifdef CV84X6_ENABLE_BMLIB
        if (bctx && span_hi > span_lo) {
            // Non-contiguous or unaligned-cacheline writes preserve untouched
            // neighbor bytes in the same 64B cache line before flushing back.
            if (!is_contiguous || (span_lo & 63ULL) != 0ULL || (span_hi & 63ULL) != 0ULL) {
                bctx->ion.invalidate(static_cast<size_t>(span_lo), static_cast<size_t>(span_hi - span_lo));
            }
        }
#endif
    }

    void commit_write() const {
        if (!bctx || span_hi <= span_lo) return;
#ifdef CV84X6_ENABLE_BMLIB
        bctx->ion.flush(static_cast<size_t>(span_lo), static_cast<size_t>(span_hi - span_lo));
#endif
        std::lock_guard<std::mutex> lk(bctx->mu);
        bctx->invalidate_writes(span_lo, static_cast<size_t>(span_hi - span_lo));
    }

    static bool overlaps(const DirectTensorView& a, const DirectTensorView& b) noexcept {
        return a.valid() && b.valid() && a.storage_id == b.storage_id &&
               a.span_lo < b.span_hi && b.span_lo < a.span_hi;
    }

    static bool identical_layout(const ggml_tensor* a, const ggml_tensor* b) noexcept {
        if (!a || !b || a->type != b->type || a->data != b->data) return false;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) return false;
        }
        return true;
    }
};

} // namespace cv84x6::backend
