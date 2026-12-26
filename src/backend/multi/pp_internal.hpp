#pragma once

#include "execute.hpp"
#include "pp_policy.hpp"
#include "backend/buffer.hpp"
#include "backend/context.hpp"
#include "backend/hc/request.hpp"
#include "cv84x6/isa.hpp"
#include "static_program.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

struct PpChunkSpec {
    std::vector<uint32_t> tok_list;
    bool contiguous = false;
    uint32_t c0 = 0;
    bool equal_multistream = false;
    uint32_t streams = 1;
    uint32_t tps = 0;
    uint32_t t0 = 0;
    bool is_first = false;
    bool is_last = false;
    uint32_t fixed_kv_bucket = 0;
};

// Cached unidirectional C2C CDMA transfer programs keyed by n_bytes (for optional CV84X6_PP_C2C=1).
struct PpC2cTransferEntry {
    detail::StaticProgram prog[2];
};

// Persistent N-stage (N=2, 4, ...) async ping-pong + inter-ubatch pipeline owned by BackendContext::pp_async_state.
// Thread safety contract:
//   - Main thread (Rank 0) owns sc[0], stage_out_ions[0][0..1], and submits N-stage work packets.
//   - Transfer thread `hop` owns DeviceLink::copy_d2d from sc[hop].stage_out[slot] -> sc[hop+1].stage_in[slot].
//   - Stage thread `r - 1` owns sc[r] exclusively while any task is in flight (r = 1 .. N-1).
//   - drain() waits for all in-flight tasks across all hops and stages and rethrows any captured error.
class PpAsyncPipeline {
public:
    PpAsyncPipeline(BackendContext& parent, MultiDeviceGroup& group);
    ~PpAsyncPipeline();

    PpAsyncPipeline(const PpAsyncPipeline&) = delete;
    PpAsyncPipeline& operator=(const PpAsyncPipeline&) = delete;

    // Ensure double-buffered staging ION on ranks 0..N-2 (stage_out) and ranks 1..N-1 (stage_in) >= bytes.
    // Drains only if reallocation is actually needed (steady state: zero overhead!).
    void ensure_handoff_capacity(size_t bytes);

    // Acquire next ping-pong slot (0/1) for Stage 0 output copy (waits only if xfer[0] still holds slot).
    uint32_t acquire_out_slot();

    // Submit a completed Stage 0 output in sc0's stage_out[slot] for N-stage async execution.
    // `stage_fns` has size == n_ranks - 1 (stage_fns[r - 1] executes rank r).
    void submit_handoff(uint32_t slot, size_t bytes, std::vector<std::function<void()>> stage_fns);

    // Convenience 2-stage overload (N == 2).
    void submit_handoff(uint32_t slot, size_t bytes, std::function<void()> stage1_fn);

    // Wait for all queued transfers and downstream stage jobs to complete. Rethrows first captured exception.
    void drain();

    bool has_inflight() const noexcept {
        return sched_.has_inflight();
    }

    // Register / consume deferred logits materialization for the most recently submitted async ubatch.
    using AsyncLogitsFn = std::function<void(void* dst, size_t offset, size_t size)>;
    void set_pending_async_logits(const ggml_tensor* tensor, AsyncLogitsFn fn);
    void clear_pending_async_logits();
    bool try_enqueue_get_tensor_async(const ggml_tensor* tensor, void* data, size_t offset, size_t size);
    bool try_materialize_sync_logits(const ggml_tensor* tensor, void* data, size_t offset, size_t size);

    // Optional hardware C2C unidirectional handoff (CV84X6_PP_C2C=1, 2-chip 4-core C2C topology only).
    bool try_c2c_handoff(IonBuffer& dst, size_t dst_off,
                         const IonBuffer& src, size_t src_off,
                         size_t bytes);

    // Timing stats for CV84X6_PP_PROFILE=1
    uint64_t xfer_us_total() const noexcept { return sched_.xfer_us_total.load(std::memory_order_relaxed); }
    uint64_t xfer_count() const noexcept { return sched_.xfer_count.load(std::memory_order_relaxed); }
    uint64_t stage_us_total() const noexcept { return sched_.stage_us_total.load(std::memory_order_relaxed); }
    uint64_t stage_count() const noexcept { return sched_.stage_count.load(std::memory_order_relaxed); }

private:
    BackendContext& parent_;
    MultiDeviceGroup& group_;
    PpAsyncScheduler sched_;

    size_t allocated_cap_ = 0;

    std::mutex logits_mu_;
    const ggml_tensor* pending_logits_tensor_ = nullptr;
    AsyncLogitsFn pending_logits_fn_;

    std::mutex c2c_mu_;
    std::unordered_map<uint64_t, PpC2cTransferEntry> c2c_cache_;
};

// Obtain (or lazily create & register drain hook for) the parent BackendContext's PpAsyncPipeline.
PpAsyncPipeline& ensure_pp_async_pipeline(BackendContext& ctx, MultiDeviceGroup& group);

// Stage-output intra-device copy helper: matches DeviceLink's HostStaging tile granularity
// when neither hop endpoint supports ION mmap so multi-MiB handoffs stay 1:1 pipelined.
inline void copy_pp_stage_out_for_hop(IonBuffer& out_buf,
                                      const IonBuffer& neuron_ion,
                                      size_t src_off,
                                      size_t bytes,
                                      bool dst_supports_mmap,
                                      bool force_host_xfer) {
    const bool host_staging_hop = force_host_xfer || (!out_buf.supports_mmap() && !dst_supports_mmap);
    if (!host_staging_hop || bytes <= DeviceLink::kStagingChunkBytes) {
        out_buf.copy_from(neuron_ion, 0, src_off, bytes);
        return;
    }
    for (size_t off = 0; off < bytes; off += DeviceLink::kStagingChunkBytes) {
        const size_t chunk = std::min(DeviceLink::kStagingChunkBytes, bytes - off);
        out_buf.copy_from(neuron_ion, off, src_off + off, chunk);
    }
}

// Native HC + QSA + PLE PP=2/4 execution (Decode M<=8 + Micro-batched & Inter-ubatch Async Prefill M>8).
ggml_status execute_multi_pp_hc(BackendContext& ctx,
                                MultiDeviceGroup& group,
                                const MatchedLlmGraph& g,
                                const std::vector<MatchedLlmGraph>& stage_g);

#endif

} // namespace cv84x6::backend
