#include "backend/multi/pp_policy.hpp"
#define CV84X6_PP_C2C_CACHE_ONLY
#include "backend/multi/pp_internal.hpp"
#undef CV84X6_PP_C2C_CACHE_ONLY
#include "allocation_fault.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <memory>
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

} // namespace

int main() { return test_fw::run_all("PP scheduler fault injection"); }
