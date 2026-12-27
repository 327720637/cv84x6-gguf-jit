#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(CV84X6_ENABLE_BMLIB) && !defined(CV84X6_PP_C2C_CACHE_ONLY)
#include "execute.hpp"
#include "pp_policy.hpp"
#include "backend/buffer.hpp"
#include "backend/context.hpp"
#include "backend/hc/request.hpp"
#include "cv84x6/isa.hpp"
#include "static_program.hpp"

#include <atomic>
#include <deque>
#include <functional>
#include <thread>
#endif

namespace cv84x6::backend {

inline constexpr size_t kMaxC2cEntries = 24u;
inline constexpr size_t kMaxC2cCmdBytes = 4ULL * 1024ULL * 1024ULL;

// Thread-safe bounded LRU cache with strong-reference in-flight lifetime protection
// and per-key single-flight miss deduplication.
// - Cache hits copy std::shared_ptr<Entry> and release the mutex immediately before use.
// - Eviction or clear() only drops the cache's reference (outside the mutex), so any
//   in-flight caller keeps its Entry (and its StaticProgram ION storage) alive until done.
// - Concurrent misses for the same key share a single unlocked build_fn() execution.
template <typename Entry>
class PpC2cProgramCache {
public:
    explicit PpC2cProgramCache(size_t max_entries = kMaxC2cEntries,
                               size_t max_bytes = kMaxC2cCmdBytes)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    PpC2cProgramCache(const PpC2cProgramCache&) = delete;
    PpC2cProgramCache& operator=(const PpC2cProgramCache&) = delete;

    // Look up `key` or invoke `build_fn() -> std::pair<std::shared_ptr<Entry>, size_t>`.
    template <typename BuildFn>
    std::shared_ptr<Entry> get_or_build(uint64_t key, BuildFn&& build_fn) {
        std::shared_ptr<InflightState> state;
        std::vector<std::shared_ptr<Entry>> evicted;
        uint64_t build_gen = 0u;

        {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                if (auto it = entries_.find(key); it != entries_.end()) {
                    order_.splice(order_.begin(), order_, it->second.order_it);
                    ++hits_;
                    return it->second.entry;
                }
                if (auto inf = inflight_.find(key); inf != inflight_.end()) {
                    auto wait_state = inf->second;
                    wait_state->cv.wait(lk, [&]() { return wait_state->done; });
                    if (wait_state->error) {
                        std::rethrow_exception(wait_state->error);
                    }
                    return wait_state->result;
                }

                // Register single-flight slot before pre-evicting so OOM here leaves cache intact.
                auto new_state = std::make_shared<InflightState>();
                inflight_.emplace(key, new_state);
                state = std::move(new_state);
                ++misses_;
                build_gen = generation_;
                if (max_entries_ > 0u && entries_.size() >= max_entries_) {
                    evict_lru_locked(evicted);
                }
                break;
            }
        }

        // Release any pre-evicted entries outside the mutex before allocating the replacement.
        evicted.clear();

        std::shared_ptr<Entry> built_entry;
        size_t entry_bytes = 0u;
        std::exception_ptr build_err;
        try {
            auto res = build_fn();
            built_entry = std::move(res.first);
            entry_bytes = res.second;
        } catch (...) {
            build_err = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!build_err && built_entry && build_gen == generation_ && max_entries_ > 0u &&
                (max_bytes_ == 0u || entry_bytes <= max_bytes_)) {
                while (!entries_.empty() &&
                       (entries_.size() >= max_entries_ ||
                        (max_bytes_ > 0u && total_bytes_ + entry_bytes > max_bytes_))) {
                    evict_lru_locked(evicted);
                }
                try {
                    order_.push_front(key);
                    try {
                        auto [it, inserted] = entries_.emplace(
                            key, CacheNode{built_entry, entry_bytes, order_.begin()});
                        if (inserted) {
                            total_bytes_ += entry_bytes;
                        } else {
                            order_.pop_front();
                            order_.splice(order_.begin(), order_, it->second.order_it);
                        }
                    } catch (...) {
                        order_.pop_front();
                        throw;
                    }
                } catch (...) {
                    // Metadata allocation failed; keep cache invariants intact and still return built_entry.
                }
            }
            state->result = built_entry;
            state->error = build_err;
            state->done = true;
            inflight_.erase(key);
        }

        state->cv.notify_all();
        evicted.clear();

        if (build_err) {
            std::rethrow_exception(build_err);
        }
        return built_entry;
    }

    void clear() {
        std::vector<std::shared_ptr<Entry>> dropped;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++generation_;
            try {
                dropped.reserve(entries_.size());
            } catch (...) {
            }
            for (auto& kv : entries_) {
                try {
                    dropped.push_back(std::move(kv.second.entry));
                } catch (...) {
                }
            }
            entries_.clear();
            order_.clear();
            total_bytes_ = 0u;
        }
        // Destroy dropped references outside mu_.
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    size_t max_entries() const noexcept { return max_entries_; }
    size_t max_bytes() const noexcept { return max_bytes_; }

    uint64_t hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return hits_;
    }

    uint64_t misses() const {
        std::lock_guard<std::mutex> lk(mu_);
        return misses_;
    }

    uint64_t evictions() const {
        std::lock_guard<std::mutex> lk(mu_);
        return evictions_;
    }

private:
    struct CacheNode {
        std::shared_ptr<Entry> entry;
        size_t bytes = 0u;
        std::list<uint64_t>::iterator order_it;
    };

    struct InflightState {
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<Entry> result;
        std::exception_ptr error;
    };

    void evict_lru_locked(std::vector<std::shared_ptr<Entry>>& evicted) noexcept {
        if (order_.empty()) return;
        const uint64_t victim_key = order_.back();
        order_.pop_back();
        auto it = entries_.find(victim_key);
        if (it == entries_.end()) return;
        total_bytes_ -= it->second.bytes;
        std::shared_ptr<Entry> victim = std::move(it->second.entry);
        entries_.erase(it);
        ++evictions_;
        try {
            evicted.push_back(std::move(victim));
        } catch (...) {
        }
    }

    mutable std::mutex mu_;
    size_t max_entries_ = kMaxC2cEntries;
    size_t max_bytes_ = kMaxC2cCmdBytes;
    size_t total_bytes_ = 0u;
    uint64_t generation_ = 0u;
    uint64_t hits_ = 0u;
    uint64_t misses_ = 0u;
    uint64_t evictions_ = 0u;
    std::list<uint64_t> order_;
    std::unordered_map<uint64_t, CacheNode> entries_;
    std::unordered_map<uint64_t, std::shared_ptr<InflightState>> inflight_;
};

#if defined(CV84X6_ENABLE_BMLIB) && !defined(CV84X6_PP_C2C_CACHE_ONLY)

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

    size_t allocated_cap_ = 0;

    std::mutex logits_mu_;
    const ggml_tensor* pending_logits_tensor_ = nullptr;
    AsyncLogitsFn pending_logits_fn_;

    PpC2cProgramCache<PpC2cTransferEntry> c2c_cache_;

    // Declared last so worker threads drain and join before cache/logits members destroy.
    PpAsyncScheduler sched_;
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
