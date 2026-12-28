#include "backend/multi/pp_policy.hpp"
#define CV84X6_PP_C2C_CACHE_ONLY
#include "backend/multi/pp_internal.hpp"
#undef CV84X6_PP_C2C_CACHE_ONLY
#include "allocation_fault.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using cv84x6::backend::PpAsyncScheduler;
using cv84x6::backend::PpC2cProgramCache;

namespace {

void check_recovery(PpAsyncScheduler& scheduler) {
    ASSERT_TRUE(!scheduler.has_inflight());
    size_t stages = 0;
    // Reuse both slots, including the one held by a failed transfer.
    for (int i = 0; i < 3; ++i) {
        const auto slot = scheduler.acquire_out_slot();
        std::vector<PpAsyncScheduler::StageFn> fns(scheduler.num_hops());
        fns.back() = [&](uint32_t, const auto&) { ++stages; };
        scheduler.submit_handoff(slot, 16, std::move(fns));
    }
    scheduler.submit_tail([&] { ASSERT_EQ(stages, 3u); });
    scheduler.drain();
    ASSERT_EQ(stages, 3u);
}

TEST_CASE(reject_invalid_slots_before_queueing) {
    PpAsyncScheduler scheduler(2, [](auto...) {}, [](auto...) {});
    for (uint32_t slot : {2u, PpAsyncScheduler::kTailSlot}) {
        bool rejected = false;
        try {
            scheduler.submit_handoff(slot, 16, std::vector<PpAsyncScheduler::StageFn>(1));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
    }
    check_recovery(scheduler);
}

TEST_CASE(retry_partially_started_workers) {
    // Sweep allocations instead of depending on the thread library's layout.
    for (size_t n = 1; n <= 32; ++n) {
        PpAsyncScheduler scheduler(4, [](auto...) {}, [](auto...) {});
        try {
            {
                test_fw::AllocationFault fault(n);
                scheduler.acquire_out_slot();
            }
            ASSERT_TRUE(n > 1);
            return;
        } catch (const std::bad_alloc&) {
            check_recovery(scheduler);
        }
    }
    ASSERT_TRUE(false);
}

TEST_CASE(failed_submission_does_not_leave_phantom_work) {
    for (bool tail : {false, true}) {
        PpAsyncScheduler scheduler(4, [](auto...) {}, [](auto...) {});
        bool caught = false;
        for (int i = 0; !caught && i < 256; ++i) {
            const auto slot = scheduler.acquire_out_slot();
            std::vector<PpAsyncScheduler::StageFn> fns(scheduler.num_hops());
            try {
                test_fw::AllocationFault fault(1);
                if (tail) scheduler.submit_tail([] {});
                else scheduler.submit_handoff(slot, 16, std::move(fns));
            } catch (const std::bad_alloc&) {
                caught = true;
            }
            scheduler.drain();
        }
        ASSERT_TRUE(caught);
        check_recovery(scheduler);
    }
}

TEST_CASE(worker_queue_failure_reaches_drain) {
    for (bool transfer : {false, true}) {
        bool inject = true;
        PpAsyncScheduler scheduler(4,
            [&](size_t hop, uint32_t, size_t) {
                if (inject && transfer && hop == 0) test_fw::fail_after = 1;
            },
            [&](size_t rank, uint32_t, size_t) {
                if (inject && !transfer && rank == 1) test_fw::fail_after = 1;
            });
        bool caught = false;
        for (int i = 0; !caught && i < 256; ++i) {
            const auto slot = scheduler.acquire_out_slot();
            scheduler.submit_handoff(slot, 16, std::vector<PpAsyncScheduler::StageFn>(3));
            try {
                scheduler.drain();
            } catch (const std::bad_alloc&) {
                caught = true;
            }
        }
        ASSERT_TRUE(caught);
        inject = false;
        check_recovery(scheduler);
    }
}

TEST_CASE(transfer_copy_and_tail_errors_preserve_the_original_exception) {
    for (const std::string fail : {"transfer", "copy", "tail"}) {
        bool inject = true;
        PpAsyncScheduler scheduler(4,
            [&](size_t hop, uint32_t, size_t) {
                if (inject && fail == "transfer" && hop == 1) throw std::runtime_error("transfer");
            },
            [&](size_t rank, uint32_t, size_t) {
                if (inject && fail == "copy" && rank == 2) throw std::runtime_error("copy");
            });
        scheduler.submit_handoff(scheduler.acquire_out_slot(), 16, std::vector<PpAsyncScheduler::StageFn>(3));
        scheduler.submit_tail([] { throw std::runtime_error("tail"); });
        std::string message;
        try {
            scheduler.drain();
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        ASSERT_EQ(message, fail);
        inject = false;
        check_recovery(scheduler);
    }
}

struct TrackedC2cEntry {
    uint64_t key = 0;
    std::vector<uint64_t> payload;
    std::atomic<int>* live_counter = nullptr;

    TrackedC2cEntry(uint64_t k, std::atomic<int>* counter)
        : key(k), payload(16, k ^ 0xA5A5A5A5ULL), live_counter(counter) {
        if (live_counter) live_counter->fetch_add(1, std::memory_order_relaxed);
    }
    ~TrackedC2cEntry() {
        if (live_counter) live_counter->fetch_sub(1, std::memory_order_relaxed);
    }
};

TEST_CASE(c2c_cache_bounded_lru_and_byte_budget_eviction) {
    std::atomic<int> live{0};
    {
        PpC2cProgramCache<TrackedC2cEntry> cache(4u, 0u);
        for (uint64_t k = 1; k <= 10; ++k) {
            auto sp = cache.get_or_build(k, [&]() {
                return std::make_pair(std::make_shared<TrackedC2cEntry>(k, &live), size_t(64));
            });
            ASSERT_TRUE(sp != nullptr);
            ASSERT_EQ(sp->key, k);
            ASSERT_TRUE(cache.size() <= 4u);
        }
        ASSERT_EQ(cache.size(), 4u);
        ASSERT_EQ(cache.evictions(), 6u);
        ASSERT_EQ(live.load(), 4);

        // Touch oldest remaining key (7) so key 8 becomes LRU.
        auto hit7 = cache.get_or_build(7, [&]() -> std::pair<std::shared_ptr<TrackedC2cEntry>, size_t> {
            ASSERT_TRUE(false); // must be a hit
            return {nullptr, 0u};
        });
        ASSERT_EQ(hit7->key, 7u);
        ASSERT_EQ(cache.hits(), 1u);

        // Insert key 11 -> must evict 8, keeping 7 resident.
        auto sp11 = cache.get_or_build(11, [&]() {
            return std::make_pair(std::make_shared<TrackedC2cEntry>(11, &live), size_t(64));
        });
        ASSERT_EQ(sp11->key, 11u);
        ASSERT_EQ(cache.size(), 4u);

        // Key 7 must still hit; key 8 must miss and rebuild.
        bool built_7 = false;
        auto hit7_again = cache.get_or_build(7, [&]() {
            built_7 = true;
            return std::make_pair(std::make_shared<TrackedC2cEntry>(7, &live), size_t(64));
        });
        ASSERT_TRUE(!built_7);
        ASSERT_EQ(hit7_again.get(), hit7.get());

        bool built_8 = false;
        auto miss8 = cache.get_or_build(8, [&]() {
            built_8 = true;
            return std::make_pair(std::make_shared<TrackedC2cEntry>(8, &live), size_t(64));
        });
        ASSERT_TRUE(built_8);
        ASSERT_EQ(miss8->key, 8u);
    }
    ASSERT_EQ(live.load(), 0);

    // Byte budget enforcement + oversized entry passthrough + nullptr + exception + bad_alloc recovery.
    {
        PpC2cProgramCache<TrackedC2cEntry> cache(16u, 256u);
        for (uint64_t k = 1; k <= 5; ++k) {
            auto sp = cache.get_or_build(k, [&]() {
                return std::make_pair(std::make_shared<TrackedC2cEntry>(k, &live), size_t(100));
            });
            ASSERT_TRUE(sp != nullptr);
            ASSERT_TRUE(cache.total_bytes() <= 256u);
            ASSERT_TRUE(cache.size() <= 2u);
        }
        ASSERT_EQ(cache.size(), 2u);
        ASSERT_EQ(cache.total_bytes(), 200u);

        // Oversized entry (> max_bytes) returns valid entry without violating total_bytes() <= max_bytes().
        auto big = cache.get_or_build(99, [&]() {
            return std::make_pair(std::make_shared<TrackedC2cEntry>(99, &live), size_t(300));
        });
        ASSERT_TRUE(big != nullptr);
        ASSERT_EQ(big->key, 99u);
        ASSERT_TRUE(cache.total_bytes() <= 256u);

        // Build returning nullptr must not populate cache.
        auto empty = cache.get_or_build(100, [&]() -> std::pair<std::shared_ptr<TrackedC2cEntry>, size_t> {
            return {nullptr, 0u};
        });
        ASSERT_TRUE(empty == nullptr);

        // Build throwing runtime_error propagates and leaves cache usable.
        bool threw = false;
        try {
            (void)cache.get_or_build(101, [&]() -> std::pair<std::shared_ptr<TrackedC2cEntry>, size_t> {
                throw std::runtime_error("build-boom");
            });
        } catch (const std::runtime_error& e) {
            threw = (std::string(e.what()) == "build-boom");
        }
        ASSERT_TRUE(threw);

        // Retry same key after failure must succeed cleanly.
        auto ok = cache.get_or_build(101, [&]() {
            return std::make_pair(std::make_shared<TrackedC2cEntry>(101, &live), size_t(100));
        });
        ASSERT_TRUE(ok != nullptr);
        ASSERT_EQ(ok->key, 101u);

        // Allocation fault during cache publish must keep cache invariants intact.
        for (size_t n = 1; n <= 8; ++n) {
            try {
                test_fw::AllocationFault fault(n);
                auto sp = cache.get_or_build(200 + n, [&]() {
                    return std::make_pair(std::make_shared<TrackedC2cEntry>(200 + n, &live), size_t(64));
                });
                ASSERT_TRUE(sp != nullptr);
            } catch (const std::bad_alloc&) {
            }
            ASSERT_TRUE(cache.size() <= 16u);
            ASSERT_TRUE(cache.total_bytes() <= 256u);
        }
    }
    ASSERT_EQ(live.load(), 0);
}

TEST_CASE(c2c_cache_inflight_lifetime_survives_eviction_and_clear) {
    std::atomic<int> live{0};
    PpC2cProgramCache<TrackedC2cEntry> cache(2u, 0u);

    auto inflight = cache.get_or_build(42, [&]() {
        return std::make_pair(std::make_shared<TrackedC2cEntry>(42, &live), size_t(64));
    });
    std::weak_ptr<TrackedC2cEntry> wp = inflight;
    ASSERT_EQ(live.load(), 1);
    ASSERT_TRUE(!wp.expired());

    // Evict key 42 while inflight shared_ptr is still held.
    for (uint64_t k = 100; k < 108; ++k) {
        auto sp = cache.get_or_build(k, [&]() {
            return std::make_pair(std::make_shared<TrackedC2cEntry>(k, &live), size_t(64));
        });
        ASSERT_TRUE(sp != nullptr);
    }
    ASSERT_EQ(cache.size(), 2u);
    ASSERT_TRUE(!wp.expired());
    ASSERT_EQ(live.load(), 3); // 2 cached + 1 evicted but still in-flight
    ASSERT_EQ(inflight->key, 42u);
    ASSERT_EQ(inflight->payload[0], 42u ^ 0xA5A5A5A5ULL);

    // Clearing the cache must still keep the in-flight entry alive.
    cache.clear();
    ASSERT_EQ(cache.size(), 0u);
    ASSERT_EQ(cache.total_bytes(), 0u);
    ASSERT_TRUE(!wp.expired());
    ASSERT_EQ(live.load(), 1);
    ASSERT_EQ(inflight->payload[15], 42u ^ 0xA5A5A5A5ULL);

    // Dropping the last in-flight reference immediately destroys the entry.
    inflight.reset();
    ASSERT_TRUE(wp.expired());
    ASSERT_EQ(live.load(), 0);
}

TEST_CASE(c2c_cache_concurrent_same_key_singleflight_and_eviction_stress) {
    std::atomic<int> live{0};

    // 1. Single-flight deduplication on concurrent miss for the exact same key.
    {
        PpC2cProgramCache<TrackedC2cEntry> cache(4u, 0u);
        constexpr int kThreads = 8;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> build_calls{0};
        std::vector<std::shared_ptr<TrackedC2cEntry>> results(kThreads);
        std::vector<std::thread> thrs;
        thrs.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            thrs.emplace_back([&, t]() {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                results[t] = cache.get_or_build(777u, [&]() {
                    build_calls.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return std::make_pair(std::make_shared<TrackedC2cEntry>(777u, &live), size_t(128));
                });
            });
        }
        while (ready.load(std::memory_order_acquire) < kThreads) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : thrs) th.join();

        ASSERT_EQ(build_calls.load(), 1);
        ASSERT_TRUE(results[0] != nullptr);
        for (int t = 1; t < kThreads; ++t) {
            ASSERT_EQ(results[t].get(), results[0].get());
        }
        results.clear();
        cache.clear();
    }
    ASSERT_EQ(live.load(), 0);

    // 2. Concurrent multi-thread hit / miss / eviction / clear / error stress.
    {
        PpC2cProgramCache<TrackedC2cEntry> cache(6u, 512u);
        constexpr int kThreads = 8;
        constexpr int kIters = 200;
        std::vector<std::thread> thrs;
        thrs.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            thrs.emplace_back([&, t]() {
                for (int i = 0; i < kIters; ++i) {
                    const uint64_t key = static_cast<uint64_t>((i * 7 + t * 3) % 24 + 1);
                    if (t == 0 && (i % 45 == 0)) {
                        cache.clear();
                    }
                    try {
                        auto sp = cache.get_or_build(key, [&, key, i]() {
                            if (key == 13u && (i % 4 == 0)) {
                                throw std::runtime_error("transient-c2c-build-error");
                            }
                            return std::make_pair(
                                std::make_shared<TrackedC2cEntry>(key, &live), size_t(64));
                        });
                        if (sp) {
                            // Simulate unlocked group_.parallel_run(...) while peers evict.
                            std::this_thread::yield();
                            ASSERT_EQ(sp->key, key);
                            ASSERT_EQ(sp->payload[0], key ^ 0xA5A5A5A5ULL);
                            ASSERT_EQ(sp->payload[15], key ^ 0xA5A5A5A5ULL);
                        }
                    } catch (const std::runtime_error&) {
                    }
                    ASSERT_TRUE(cache.size() <= 6u);
                    ASSERT_TRUE(cache.total_bytes() <= 512u);
                }
            });
        }
        for (auto& th : thrs) th.join();
        ASSERT_TRUE(cache.size() <= 6u);
        ASSERT_TRUE(cache.total_bytes() <= 512u);
        cache.clear();
        ASSERT_EQ(cache.size(), 0u);
        ASSERT_EQ(cache.total_bytes(), 0u);
    }
    ASSERT_EQ(live.load(), 0);
}

struct ProbingC2cEntry;

class C2cUnlockProbeCoordinator {
public:
    using CacheType = PpC2cProgramCache<ProbingC2cEntry>;

    C2cUnlockProbeCoordinator(CacheType& cache, uint64_t probe_key)
        : cache_(cache), probe_key_(probe_key) {
        worker_ = std::thread([this]() { worker_loop(); });
        worker_id_ = worker_.get_id();
    }

    ~C2cUnlockProbeCoordinator() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++req_seq_;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    C2cUnlockProbeCoordinator(const C2cUnlockProbeCoordinator&) = delete;
    C2cUnlockProbeCoordinator& operator=(const C2cUnlockProbeCoordinator&) = delete;

    // Invoked from ProbingC2cEntry::~ProbingC2cEntry(). Performs zero heap allocations.
    void verify_unlocked_in_dtor() noexcept {
        if (std::this_thread::get_id() == worker_id_) return;
        dtor_calls_.fetch_add(1, std::memory_order_relaxed);

        uint64_t target_seq = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            target_seq = ++req_seq_;
        }
        cv_.notify_all();

        bool peer_completed = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            peer_completed = cv_.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                return done_seq_ >= target_seq;
            });
        }
        if (!peer_completed) {
            lock_held_failures_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Peer acquired and released cache mutex, so same-thread query cannot deadlock.
        (void)cache_.size();
        same_thread_size_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    void sync_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return done_seq_ >= req_seq_; });
    }

    int dtor_calls() const noexcept { return dtor_calls_.load(std::memory_order_relaxed); }
    int lock_held_failures() const noexcept { return lock_held_failures_.load(std::memory_order_relaxed); }
    int same_thread_size_calls() const noexcept { return same_thread_size_calls_.load(std::memory_order_relaxed); }
    int peer_queries() const noexcept { return peer_queries_.load(std::memory_order_relaxed); }

private:
    void worker_loop() {
        uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || req_seq_ > seen; });
                if (stop_) return;
                seen = req_seq_;
            }
            (void)cache_.size();
            (void)cache_.get_or_build(probe_key_, []() -> std::pair<std::shared_ptr<ProbingC2cEntry>, size_t> {
                return {nullptr, 0u};
            });
            peer_queries_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_seq_ = seen;
            }
            cv_.notify_all();
        }
    }

    CacheType& cache_;
    uint64_t probe_key_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t req_seq_ = 0u;
    uint64_t done_seq_ = 0u;
    bool stop_ = false;
    std::thread worker_;
    std::thread::id worker_id_;
    std::atomic<int> dtor_calls_{0};
    std::atomic<int> lock_held_failures_{0};
    std::atomic<int> same_thread_size_calls_{0};
    std::atomic<int> peer_queries_{0};
};

struct ProbingC2cEntry {
    uint64_t key = 0u;
    std::atomic<int>* live_counter = nullptr;
    C2cUnlockProbeCoordinator* probe = nullptr;

    ProbingC2cEntry(uint64_t k, std::atomic<int>* live, C2cUnlockProbeCoordinator* p)
        : key(k), live_counter(live), probe(p) {
        if (live_counter) live_counter->fetch_add(1, std::memory_order_relaxed);
    }

    ~ProbingC2cEntry() {
        if (probe) probe->verify_unlocked_in_dtor();
        if (live_counter) live_counter->fetch_sub(1, std::memory_order_relaxed);
    }
};

TEST_CASE(c2c_cache_oom_eviction_destroys_entries_outside_mutex) {
    std::atomic<int> live{0};

    // 1. Post-build byte-budget eviction under immediate AllocationFault(1) armed in build_fn.
    {
        PpC2cProgramCache<ProbingC2cEntry> cache(16u, 256u);
        constexpr uint64_t kHitKey = 1u;
        C2cUnlockProbeCoordinator probe(cache, kHitKey);
        struct CacheClearGuard {
            PpC2cProgramCache<ProbingC2cEntry>& c;
            ~CacheClearGuard() { c.clear(); }
        } clear_guard{cache};

        // Pin hit key externally so peer cache.get_or_build(kHitKey) hits without destroying it.
        auto pinned_hit = cache.get_or_build(kHitKey, [&]() {
            return std::make_pair(std::make_shared<ProbingC2cEntry>(kHitKey, &live, nullptr), size_t(64));
        });
        ASSERT_TRUE(pinned_hit != nullptr);

        // Populate two probe victims (keys 2, 3 -> total 256 B).
        for (uint64_t k : {uint64_t(2), uint64_t(3)}) {
            auto sp = cache.get_or_build(k, [&]() {
                return std::make_pair(std::make_shared<ProbingC2cEntry>(k, &live, &probe), size_t(96));
            });
            ASSERT_TRUE(sp != nullptr);
        }
        // Touch kHitKey so LRU order (MRU -> LRU) is [1, 3, 2].
        auto hit = cache.get_or_build(kHitKey, [&]() -> std::pair<std::shared_ptr<ProbingC2cEntry>, size_t> {
            ASSERT_TRUE(false);
            return {nullptr, 0u};
        });
        ASSERT_EQ(hit.get(), pinned_hit.get());
        ASSERT_EQ(cache.size(), 3u);
        ASSERT_EQ(cache.total_bytes(), 256u);

        // Trigger byte-budget eviction of both victims (keys 2 & 3) under AllocationFault(1).
        std::shared_ptr<ProbingC2cEntry> sp4;
        {
            struct FaultResetGuard {
                ~FaultResetGuard() { test_fw::fail_after = 0; }
            } reset_guard;
            sp4 = cache.get_or_build(4u, [&]() {
                auto entry = std::make_shared<ProbingC2cEntry>(4u, &live, nullptr);
                test_fw::fail_after = 1; // Fail the very next heap allocation inside publish/evict.
                return std::make_pair(std::move(entry), size_t(192));
            });
        }
        probe.sync_idle();

        ASSERT_TRUE(sp4 != nullptr);
        ASSERT_EQ(sp4->key, 4u);
        ASSERT_EQ(cache.evictions(), 2u);
        ASSERT_EQ(probe.dtor_calls(), 2);
        ASSERT_EQ(probe.lock_held_failures(), 0);
        ASSERT_EQ(probe.same_thread_size_calls(), 2);
        ASSERT_EQ(probe.peer_queries(), 2);
        ASSERT_EQ(cache.size(), 1u);
        ASSERT_EQ(cache.total_bytes(), 64u);
    }
    ASSERT_EQ(live.load(), 0);

    // 2. Sweep AllocationFault(1..12) across pre-eviction and publish-eviction paths.
    {
        PpC2cProgramCache<ProbingC2cEntry> cache(3u, 256u);
        constexpr uint64_t kHitKey = 1u;
        C2cUnlockProbeCoordinator probe(cache, kHitKey);
        struct CacheClearGuard {
            PpC2cProgramCache<ProbingC2cEntry>& c;
            ~CacheClearGuard() { c.clear(); }
        } clear_guard{cache};

        auto pinned_hit = cache.get_or_build(kHitKey, [&]() {
            return std::make_pair(std::make_shared<ProbingC2cEntry>(kHitKey, &live, nullptr), size_t(32));
        });
        ASSERT_TRUE(pinned_hit != nullptr);

        uint64_t next_key = 10u;
        for (size_t n = 1; n <= 12; ++n) {
            // Ensure cache is at capacity with kHitKey as MRU before injecting fault n.
            while (cache.size() < 3u) {
                const uint64_t fill_key = next_key++;
                auto sp = cache.get_or_build(fill_key, [&]() {
                    return std::make_pair(std::make_shared<ProbingC2cEntry>(fill_key, &live, &probe), size_t(64));
                });
                ASSERT_TRUE(sp != nullptr);
            }
            (void)cache.get_or_build(kHitKey, [&]() {
                return std::make_pair(pinned_hit, size_t(32));
            });
            const uint64_t k = next_key++;
            try {
                test_fw::AllocationFault fault(n);
                auto sp = cache.get_or_build(k, [&]() {
                    return std::make_pair(std::make_shared<ProbingC2cEntry>(k, &live, &probe), size_t(64));
                });
                ASSERT_TRUE(sp != nullptr);
            } catch (const std::bad_alloc&) {
            }
            probe.sync_idle();
            ASSERT_TRUE(cache.size() <= 3u);
            ASSERT_TRUE(cache.total_bytes() <= 256u);
        }

        // Continuous AllocationFault(1) pressure during repeated byte-budget evictions.
        for (int iter = 0; iter < 8; ++iter) {
            const uint64_t fill_key = next_key++;
            auto fill_sp = cache.get_or_build(fill_key, [&]() {
                return std::make_pair(std::make_shared<ProbingC2cEntry>(fill_key, &live, &probe), size_t(128));
            });
            ASSERT_TRUE(fill_sp != nullptr);
            fill_sp.reset();
            (void)cache.get_or_build(kHitKey, [&]() {
                return std::make_pair(pinned_hit, size_t(32));
            });

            const uint64_t evict_key = next_key++;
            {
                struct FaultResetGuard {
                    ~FaultResetGuard() { test_fw::fail_after = 0; }
                } reset_guard;
                auto sp = cache.get_or_build(evict_key, [&]() {
                    auto entry = std::make_shared<ProbingC2cEntry>(evict_key, &live, nullptr);
                    test_fw::fail_after = 1;
                    return std::make_pair(std::move(entry), size_t(200));
                });
                ASSERT_TRUE(sp != nullptr);
            }
            probe.sync_idle();
            ASSERT_TRUE(cache.size() <= 3u);
            ASSERT_TRUE(cache.total_bytes() <= 256u);
        }

        ASSERT_TRUE(probe.dtor_calls() > 0);
        ASSERT_EQ(probe.lock_held_failures(), 0);
        ASSERT_EQ(probe.same_thread_size_calls(), probe.dtor_calls());
        cache.clear();
        probe.sync_idle();
        ASSERT_EQ(probe.lock_held_failures(), 0);
    }
    ASSERT_EQ(live.load(), 0);
}

TEST_CASE(c2c_cache_oom_clear_zero_alloc_and_destroys_outside_mutex) {
    std::atomic<int> live{0};
    {
        PpC2cProgramCache<ProbingC2cEntry> cache(8u, 1024u);
        constexpr uint64_t kProbeMissKey = 88888u;
        C2cUnlockProbeCoordinator probe(cache, kProbeMissKey);
        struct CacheClearGuard {
            PpC2cProgramCache<ProbingC2cEntry>& c;
            ~CacheClearGuard() { c.clear(); }
        } clear_guard{cache};

        for (uint64_t k = 1; k <= 6; ++k) {
            auto sp = cache.get_or_build(k, [&]() {
                return std::make_pair(std::make_shared<ProbingC2cEntry>(k, &live, &probe), size_t(64));
            });
            ASSERT_TRUE(sp != nullptr);
        }
        ASSERT_EQ(cache.size(), 6u);
        ASSERT_EQ(cache.total_bytes(), 384u);
        ASSERT_EQ(live.load(), 6);

        // clear() must perform zero heap allocations and destroy all 6 entries outside mu_.
        std::size_t remaining_fault = 0u;
        {
            test_fw::AllocationFault fault(1);
            cache.clear();
            remaining_fault = test_fw::fail_after;
        }
        probe.sync_idle();

        ASSERT_EQ(remaining_fault, 1u);
        ASSERT_EQ(probe.dtor_calls(), 6);
        ASSERT_EQ(probe.lock_held_failures(), 0);
        ASSERT_EQ(probe.same_thread_size_calls(), 6);
        ASSERT_EQ(probe.peer_queries(), 6);
        ASSERT_EQ(cache.size(), 0u);
        ASSERT_EQ(cache.total_bytes(), 0u);
        ASSERT_EQ(live.load(), 0);

        // Cache remains fully usable after OOM-injected clear().
        auto sp_after = cache.get_or_build(42u, [&]() {
            return std::make_pair(std::make_shared<ProbingC2cEntry>(42u, &live, &probe), size_t(128));
        });
        ASSERT_TRUE(sp_after != nullptr);
        ASSERT_EQ(cache.size(), 1u);
        ASSERT_EQ(cache.total_bytes(), 128u);
        sp_after.reset();

        std::size_t remaining_fault_2 = 0u;
        {
            test_fw::AllocationFault fault(1);
            cache.clear();
            remaining_fault_2 = test_fw::fail_after;
        }
        probe.sync_idle();
        ASSERT_EQ(remaining_fault_2, 1u);
        ASSERT_EQ(probe.dtor_calls(), 7);
        ASSERT_EQ(probe.lock_held_failures(), 0);
        ASSERT_EQ(probe.same_thread_size_calls(), 7);
    }
    ASSERT_EQ(live.load(), 0);
}

} // namespace

int main() { return test_fw::run_all("PP scheduler fault injection"); }
