#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cv84x6::backend {

// Pure PP micro-chunk selection policy (host unit-testable, zero hardware dependency).
// - When `inter_ubatch_async` is true (non-output prefill ubatch overlapping across calls),
//   keep larger chunks so MoE 256-expert weights are not re-scanned needlessly while stages
//   already overlap across consecutive ubatches!
//   * For N=2: keep M <= 2048 unsplit on MoE/HC and M <= 512 unsplit on Dense (zero regression).
//   * For N>=4: keep M <= 512 unsplit on MoE/HC (eliminates 4x128 over-splitting across -ub 512
//     ubatches!), and split M == 2048 into 512-token chunks (4 chunks/ubatch -> 8 chunks across
//     pp4K, 27.3% bubble vs 60% at K=2, exact 2 MiB single-DMA handoff on H=2048). On Dense,
//     256-token chunks are already compute-bound and keep handoff <= 2 MiB on H <= 4096.
// - When single-ubatch (n_out > 0 and downstream idle), balance pipeline bubble (N-1)/(K+N-1)
//   against per-expert weight scan count (keep K >= n_ranks when M allows).
inline uint32_t choose_pp_micro_chunk_policy(uint32_t M,
                                             bool is_moe,
                                             bool is_hc,
                                             bool inter_ubatch_async,
                                             int env_override = 0,
                                             size_t n_ranks = 2u) noexcept {
    if (M == 0u) return 0u;
    if (env_override >= 16) {
        return std::min<uint32_t>(M, static_cast<uint32_t>(env_override));
    }
    if (inter_ubatch_async) {
        if (n_ranks >= 4u) {
            if (is_moe || is_hc) {
                if (M <= 512u) return M;
                if (M <= 2048u) return 512u;
                return 1024u;
            }
            if (M <= 256u) return M;
            return 256u;
        }
        // Inter-ubatch async pipeline (N=2) overlaps ubatch t on Stage 1 with ubatch t+1 on Stage 0.
        // Avoid splitting M <= 2048 so 256-expert MoE / HC weights are scanned only once per ubatch!
        if (is_moe || is_hc) {
            if (M <= 2048u) return M;
            return 1024u;
        }
        if (M <= 512u) return M;
        return 256u;
    }
    if (n_ranks >= 4u) {
        // N>=4 pipeline stages: keep K >= n_ranks micro-chunks when M allows so pipeline
        // bubble (N-1)/(K+N-1) stays bounded while still preserving MoE expert batching.
        if (is_moe || is_hc) {
            if (M >= 4096u) return 1024u;
            if (M >= 2048u) return 512u;
            if (M >= 1024u) return 256u;
            if (M >= 512u) return 128u;
            if (M >= 256u) return 64u;
            return std::max<uint32_t>(32u, M / 4u);
        }
        if (M >= 2048u) return 256u;
        if (M >= 512u) return 128u;
        if (M >= 256u) return 64u;
        return std::max<uint32_t>(16u, M / 4u);
    }
    if (is_moe || is_hc) {
        if (M >= 2048u) return 1024u;
        if (M >= 1024u) return 512u;
        if (M >= 512u) return 256u;
        if (M >= 256u) return 128u;
        return std::max<uint32_t>(32u, M / 2u);
    }
    if (M >= 2048u) return 256u;
    if (M >= 512u) return 128u;
    if (M >= 256u) return 64u;
    return std::max<uint32_t>(16u, M / 4u);
}

// Per-chunk QSA new-pool partition: assigns each newly completed/regrouped QSA pool to the
// earliest micro-chunk by which all of its member raw keys belonging to the current ubatch
// have been written. Preserves 100% bit-exact QSA pooled key cache semantics under micro-batching.
struct QsaPoolChunkSlice {
    uint32_t n_new_pools = 0;
    std::vector<int32_t> new_pool_idxs;
    std::vector<int64_t> new_pool_rep;
    std::vector<int32_t> new_pool_pos;
};

inline std::vector<QsaPoolChunkSlice> partition_qsa_new_pools_for_chunks(
    const std::vector<std::vector<uint32_t>>& chunk_tok_lists,
    const int64_t* idx_k_idxs,
    uint32_t M,
    uint32_t qsa_kpool,
    const int32_t* new_pool_idxs,
    const int64_t* new_pool_rep,
    const int32_t* new_pool_pos,
    uint32_t n_new_pools,
    bool has_pool_pos = true) {
    const size_t K = chunk_tok_lists.size();
    std::vector<QsaPoolChunkSlice> out(K);
    if (K == 0u || n_new_pools == 0u || qsa_kpool == 0u || !new_pool_idxs || !new_pool_rep) {
        return out;
    }
    if (K == 1u) {
        out[0].n_new_pools = n_new_pools;
        out[0].new_pool_idxs.assign(new_pool_idxs,
                                    new_pool_idxs + static_cast<size_t>(qsa_kpool) * n_new_pools);
        out[0].new_pool_rep.assign(new_pool_rep, new_pool_rep + n_new_pools);
        if (has_pool_pos && new_pool_pos) {
            out[0].new_pool_pos.assign(new_pool_pos, new_pool_pos + static_cast<size_t>(4u) * n_new_pools);
        }
        return out;
    }

    std::unordered_map<int64_t, size_t> cell_to_chunk;
    cell_to_chunk.reserve(static_cast<size_t>(M) * 2u);
    if (idx_k_idxs) {
        for (size_t k = 0; k < K; ++k) {
            for (uint32_t m : chunk_tok_lists[k]) {
                if (m < M) {
                    cell_to_chunk[idx_k_idxs[m]] = k;
                }
            }
        }
    }

    std::vector<std::vector<uint32_t>> chunk_orig_p(K);
    for (uint32_t p = 0; p < n_new_pools; ++p) {
        size_t target_k = 0u;
        const int32_t* prow = new_pool_idxs + static_cast<size_t>(p) * qsa_kpool;
        for (uint32_t j = 0; j < qsa_kpool; ++j) {
            auto it = cell_to_chunk.find(static_cast<int64_t>(prow[j]));
            if (it != cell_to_chunk.end() && it->second > target_k) {
                target_k = it->second;
            }
        }
        auto& dst = out[target_k];
        dst.n_new_pools++;
        dst.new_pool_idxs.insert(dst.new_pool_idxs.end(), prow, prow + qsa_kpool);
        dst.new_pool_rep.push_back(new_pool_rep[p]);
        chunk_orig_p[target_k].push_back(p);
    }
    if (has_pool_pos && new_pool_pos) {
        // GGML MRoPE/IMRoPE new_pool_pos is SoA [4, n_new_pools]: axis ax at [ax * n_new_pools + p].
        for (size_t k = 0; k < K; ++k) {
            auto& dst = out[k];
            const auto& orig = chunk_orig_p[k];
            if (orig.empty()) continue;
            dst.new_pool_pos.resize(static_cast<size_t>(4u) * orig.size());
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                const int32_t* src_ax = new_pool_pos + static_cast<size_t>(ax) * n_new_pools;
                int32_t* dst_ax = dst.new_pool_pos.data() + static_cast<size_t>(ax) * orig.size();
                for (size_t i = 0; i < orig.size(); ++i) {
                    dst_ax[i] = src_ax[orig[i]];
                }
            }
        }
    }
    return out;
}

// Pure double-buffered ping-pong slot assignment and theoretical bubble ratio helper.
struct PpPingPongSchedule {
    size_t n_chunks = 0;
    size_t n_ranks = 0;
    size_t n_steps = 0;
    double bubble_fraction = 0.0;
    double theoretical_speedup = 1.0;
    std::vector<uint32_t> chunk_slots; // Ping-pong buffer slot (0/1) per chunk
};

inline PpPingPongSchedule build_pp_pingpong_schedule(size_t K, size_t n_ranks) {
    PpPingPongSchedule s;
    s.n_chunks = K;
    s.n_ranks = n_ranks;
    if (K == 0u || n_ranks == 0u) return s;
    s.n_steps = K + n_ranks - 1u;
    s.bubble_fraction = static_cast<double>(n_ranks - 1u) / static_cast<double>(s.n_steps);
    s.theoretical_speedup =
        (static_cast<double>(n_ranks) * static_cast<double>(K)) / static_cast<double>(s.n_steps);
    s.chunk_slots.resize(K);
    for (size_t k = 0; k < K; ++k) {
        s.chunk_slots[k] = static_cast<uint32_t>(k & 1u);
    }
    return s;
}

// ============================================================================
// Pure C++17 N-Stage Double-Buffered Async Pipeline Scheduler (N >= 2, TSan-clean)
// ============================================================================
// Decouples N-stage concurrency (per-hop transfer threads + per-stage worker threads,
// double-buffered handoff slots, early upstream slot release, FIFO tail callbacks,
// exception propagation, deadlock-free drain & shutdown) from hardware bmlib/ION so
// the exact production scheduler is directly unit-tested under Host Release, ASan & TSan.
class PpAsyncScheduler {
public:
    using XferFn = std::function<void(size_t hop, uint32_t slot, size_t bytes)>;
    using CopyOutFn = std::function<void(size_t rank, uint32_t out_slot, size_t bytes)>;
    using StageFn = std::function<void(uint32_t in_slot, const std::function<void()>& release_in)>;
    using TailFn = std::function<void()>;

    static constexpr uint32_t kTailSlot = UINT32_MAX;

    PpAsyncScheduler(size_t n_stages, XferFn xfer_fn, CopyOutFn copy_out_fn)
        : n_stages_(n_stages),
          n_hops_(n_stages >= 2u ? n_stages - 1u : 0u),
          xfer_fn_(std::move(xfer_fn)),
          copy_out_fn_(std::move(copy_out_fn)) {
        if (n_stages_ < 2u) {
            throw std::invalid_argument("PpAsyncScheduler requires n_stages >= 2");
        }
        for (size_t h = 0; h < n_hops_; ++h) {
            hops_.emplace_back();
        }
    }

    ~PpAsyncScheduler() {
        try {
            drain();
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            notify_all_locked();
        }
        for (auto& t : xfer_thrs_) {
            if (t.joinable()) t.join();
        }
        for (auto& t : stage_thrs_) {
            if (t.joinable()) t.join();
        }
    }

    PpAsyncScheduler(const PpAsyncScheduler&) = delete;
    PpAsyncScheduler& operator=(const PpAsyncScheduler&) = delete;

    size_t num_stages() const noexcept { return n_stages_; }
    size_t num_hops() const noexcept { return n_hops_; }

    bool has_inflight() const noexcept {
        return inflight_tasks_.load(std::memory_order_acquire) > 0u;
    }

    // Acquire next ping-pong slot (0/1) for Stage 0 output handoff.
    uint32_t acquire_out_slot() {
        std::unique_lock<std::mutex> lk(mu_);
        start_workers_locked();
        auto& h0 = hops_[0];
        const uint32_t slot = h0.next_out_slot;
        h0.cv_out_free.wait(lk, [&]() { return !h0.slot_out_busy[slot] || err_ != nullptr; });
        if (err_) {
            lk.unlock();
            drain();
            throw std::runtime_error("PpAsyncScheduler: upstream pipeline error");
        }
        h0.next_out_slot ^= 1u;
        return slot;
    }

    // Submit a completed Stage 0 output in stage_out[0][slot] for N-stage async execution.
    // `stage_fns` must have size == n_stages - 1 (stage_fns[r - 1] runs on rank r).
    void submit_handoff(uint32_t slot, size_t bytes, std::vector<StageFn> stage_fns) {
        if (slot >= 2u) {
            throw std::invalid_argument("PpAsyncScheduler::submit_handoff invalid ping-pong slot");
        }
        if (stage_fns.size() != n_hops_) {
            throw std::invalid_argument("PpAsyncScheduler::submit_handoff stage_fns size mismatch");
        }
        submit({slot, bytes, 0, std::move(stage_fns), {}});
    }

    // Enqueue a FIFO tail callback that runs on the final stage (rank N - 1) strictly after
    // all previously submitted chunks complete on rank N - 1.
    void submit_tail(TailFn fn) {
        submit({kTailSlot, 0, 0, {}, std::move(fn)});
    }

    // Wait for all queued transfers and stages across all N ranks to complete.
    // Rethrows the first captured exception (and clears error state for clean recovery).
    void drain() {
        std::exception_ptr e;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_drain_.wait(lk, [&]() {
                if (inflight_tasks_.load(std::memory_order_acquire) != 0u) return false;
                for (const auto& h : hops_) {
                    if (!h.xfer_q.empty() || !h.stage_q.empty()) return false;
                }
                return true;
            });
            next_seq_ = 0;
            for (auto& h : hops_) h.completed_xfer_seq = 0;
            e = std::exchange(err_, nullptr);
        }
        if (e) std::rethrow_exception(e);
    }

    std::atomic<uint64_t> xfer_us_total{0};
    std::atomic<uint64_t> xfer_count{0};
    std::atomic<uint64_t> stage_us_total{0};
    std::atomic<uint64_t> stage_count{0};

private:
    struct Item {
        uint32_t slot = 0;
        size_t bytes = 0;
        uint64_t seq = 0;
        std::vector<StageFn> stage_fns;
        TailFn tail_fn;
    };

    struct HopState {
        std::condition_variable cv_out_free;
        std::condition_variable cv_in_free;
        std::condition_variable cv_xfer;
        std::condition_variable cv_stage;
        bool slot_out_busy[2] = {false, false};
        bool slot_in_busy[2] = {false, false};
        uint32_t next_out_slot = 0;
        uint64_t completed_xfer_seq = 0;
        std::deque<Item> xfer_q;
        std::deque<Item> stage_q;
    };

    void submit(Item item) {
        auto& first = hops_.front();
        {
            std::lock_guard<std::mutex> lk(mu_);
            start_workers_locked();
            // Queue growth can throw. Only a queued item owns a slot, wave or
            // in-flight count, otherwise a subsequent drain could wait forever.
            auto& queued = first.xfer_q.emplace_back(std::move(item));
            if (queued.slot != kTailSlot) {
                first.slot_out_busy[queued.slot] = true;
                queued.seq = next_seq_++;
            }
            inflight_tasks_.fetch_add(1u, std::memory_order_release);
        }
        first.cv_xfer.notify_one();
    }

    void notify_all_locked() {
        for (auto& h : hops_) {
            h.cv_out_free.notify_all();
            h.cv_in_free.notify_all();
            h.cv_xfer.notify_all();
            h.cv_stage.notify_all();
        }
        cv_wave_.notify_all();
        cv_drain_.notify_all();
    }

    void finish_one_inflight_locked(std::exception_ptr error = nullptr) {
        if (error && !err_) {
            // Hand off the exception before the caller can wake up and rethrow.
            err_ = std::move(error);
            notify_all_locked();
        }
        if (inflight_tasks_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            cv_drain_.notify_all();
        }
    }

    // An item already in flight must complete exactly once, even if the next
    // queue cannot grow. Route the error back through drain() on the caller.
    bool forward_locked(std::deque<Item>& queue, Item&& item, std::exception_ptr error = nullptr) {
        if (!error) {
            try {
                queue.push_back(std::move(item));
                return true;
            } catch (...) {
                error = std::current_exception();
            }
        }
        finish_one_inflight_locked(std::move(error));
        return false;
    }

    void start_workers_locked() {
        if (stage_thrs_.size() == n_hops_) return;
        xfer_thrs_.reserve(n_hops_);
        stage_thrs_.reserve(n_hops_);
        // A failed thread start may leave the last transfer without its stage.
        // Resume there on retry, before accepting any work.
        for (size_t h = stage_thrs_.size(); h < n_hops_; ++h) {
            if (xfer_thrs_.size() == h) {
                xfer_thrs_.emplace_back(&PpAsyncScheduler::xfer_loop, this, h);
            }
            stage_thrs_.emplace_back(&PpAsyncScheduler::stage_loop, this, h);
        }
    }

    void xfer_loop(size_t hop) {
        auto& hs = hops_[hop];
        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> lk(mu_);
                hs.cv_xfer.wait(lk, [&]() { return stop_ || !hs.xfer_q.empty(); });
                if (stop_ && hs.xfer_q.empty()) return;
                item = std::move(hs.xfer_q.front());
                hs.xfer_q.pop_front();

                if (item.slot == kTailSlot) {
                    if (err_) {
                        finish_one_inflight_locked();
                        continue;
                    }
                    if (!forward_locked(hs.stage_q, std::move(item))) continue;
                    lk.unlock();
                    hs.cv_stage.notify_one();
                    continue;
                }

                // Downstream-first wave-chronological backpressure (N >= 3):
                // Order transfers strictly by (wave = seq + hop, -hop) so downstream hops
                // h2 > hop within the same wave complete before upstream hop `hop` grabs
                // the shared PCIe fabric. Eliminates inter-stage jitter on quad_pcie_sw /
                // quad_pcie_cascade while preserving full N-stage double-buffered compute
                // overlap. Vacuous for N == 2 (n_hops_ == 1).
                if (hop + 1u < n_hops_) {
                    const uint64_t wave = item.seq + static_cast<uint64_t>(hop);
                    if (wave >= 1u) {
                        cv_wave_.wait(lk, [&]() {
                            if (stop_ || err_ != nullptr) return true;
                            for (size_t h2 = hop + 1u; h2 < n_hops_; ++h2) {
                                if (wave >= static_cast<uint64_t>(h2)) {
                                    const uint64_t need = wave - static_cast<uint64_t>(h2) + 1u;
                                    if (hops_[h2].completed_xfer_seq < need) return false;
                                }
                            }
                            return true;
                        });
                    }
                }

                // Wait until stage (hop + 1) has consumed stage_in[hop][item.slot].
                hs.cv_in_free.wait(lk, [&]() {
                    return stop_ || !hs.slot_in_busy[item.slot] || err_ != nullptr;
                });
                if (err_) {
                    hs.slot_out_busy[item.slot] = false;
                    finish_one_inflight_locked();
                    hs.cv_out_free.notify_all();
                    continue;
                }
                if (stop_) {
                    hs.slot_out_busy[item.slot] = false;
                    finish_one_inflight_locked();
                    hs.cv_out_free.notify_all();
                    return;
                }
                hs.slot_in_busy[item.slot] = true;
            }

            std::exception_ptr xfer_err;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                xfer_fn_(hop, item.slot, item.bytes);
            } catch (...) {
                xfer_err = std::current_exception();
            }
            const uint64_t dt_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            xfer_us_total.fetch_add(dt_us, std::memory_order_relaxed);
            xfer_count.fetch_add(1u, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(mu_);
                const auto slot = item.slot;
                hs.slot_out_busy[slot] = false;
                if (!forward_locked(hs.stage_q, std::move(item), std::move(xfer_err))) {
                    hs.slot_in_busy[slot] = false;
                    continue;
                }
                hs.completed_xfer_seq = hs.stage_q.back().seq + 1u;
            }
            cv_wave_.notify_all();
            hs.cv_out_free.notify_all();
            hs.cv_stage.notify_one();
        }
    }

    void stage_loop(size_t stage_idx) {
        const size_t rank = stage_idx + 1u;
        const bool is_final = (rank + 1u == n_stages_);
        auto& hs = hops_[stage_idx];

        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> lk(mu_);
                hs.cv_stage.wait(lk, [&]() { return stop_ || !hs.stage_q.empty(); });
                if (stop_ && hs.stage_q.empty()) return;
                item = std::move(hs.stage_q.front());
                hs.stage_q.pop_front();
            }

            if (item.slot == kTailSlot) {
                std::exception_ptr tail_err;
                bool has_err = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    has_err = (err_ != nullptr);
                    if (!has_err && !is_final) {
                        // Forward FIFO tail marker to downstream hop (rank -> rank + 1).
                        if (forward_locked(hops_[rank].xfer_q, std::move(item))) {
                            hops_[rank].cv_xfer.notify_one();
                        }
                        continue;
                    }
                    if (has_err) {
                        finish_one_inflight_locked();
                        continue;
                    }
                }
                try {
                    if (item.tail_fn) item.tail_fn();
                } catch (...) {
                    tail_err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    finish_one_inflight_locked(std::move(tail_err));
                }
                continue;
            }

            bool released_in = false;
            auto release_in = [&]() {
                if (released_in) return;
                released_in = true;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    hs.slot_in_busy[item.slot] = false;
                }
                hs.cv_in_free.notify_all();
            };

            std::exception_ptr stage_err;
            const auto t0 = std::chrono::steady_clock::now();
            bool cancelled;
            {
                std::lock_guard<std::mutex> lk(mu_);
                cancelled = err_ != nullptr;
            }
            if (!cancelled) {
                try {
                    if (item.stage_fns[stage_idx]) {
                        item.stage_fns[stage_idx](item.slot, release_in);
                    }
                } catch (...) {
                    stage_err = std::current_exception();
                }
            }
            // Always release upstream stage_in slot BEFORE waiting on any downstream slot_out!
            release_in();

            const uint64_t dt_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            stage_us_total.fetch_add(dt_us, std::memory_order_relaxed);
            stage_count.fetch_add(1u, std::memory_order_relaxed);

            if (cancelled || stage_err || is_final) {
                std::lock_guard<std::mutex> lk(mu_);
                finish_one_inflight_locked(std::move(stage_err));
                continue;
            }

            // Intermediate stage (1 <= rank < n_stages - 1): acquire downstream out slot,
            // copy neuron_ion -> stage_out[out_slot], and hand off to hop `rank`.
            auto& next_hs = hops_[rank];
            uint32_t out_slot = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                out_slot = next_hs.next_out_slot;
                next_hs.cv_out_free.wait(lk, [&]() {
                    return stop_ || !next_hs.slot_out_busy[out_slot] || err_ != nullptr;
                });
                if (err_) {
                    finish_one_inflight_locked();
                    continue;
                }
                if (stop_) {
                    finish_one_inflight_locked();
                    return;
                }
                next_hs.next_out_slot ^= 1u;
            }

            std::exception_ptr copy_err;
            try {
                copy_out_fn_(rank, out_slot, item.bytes);
            } catch (...) {
                copy_err = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                item.slot = out_slot;
                if (!forward_locked(next_hs.xfer_q, std::move(item), std::move(copy_err))) continue;
                next_hs.slot_out_busy[out_slot] = true;
            }
            next_hs.cv_xfer.notify_one();
        }
    }

    size_t n_stages_ = 2;
    size_t n_hops_ = 1;
    XferFn xfer_fn_;
    CopyOutFn copy_out_fn_;

    std::mutex mu_;
    std::condition_variable cv_wave_;
    std::condition_variable cv_drain_;
    bool stop_ = false;
    uint64_t next_seq_ = 0;
    std::atomic<size_t> inflight_tasks_{0};
    std::exception_ptr err_;

    std::deque<HopState> hops_;
    std::vector<std::thread> xfer_thrs_;
    std::vector<std::thread> stage_thrs_;
};

} // namespace cv84x6::backend
