#include "backend/multi/pp_policy.hpp"
#include "allocation_fault.hpp"
#include "test_framework.hpp"

#include <string>

using cv84x6::backend::PpAsyncScheduler;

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

} // namespace

int main() { return test_fw::run_all("PP scheduler fault injection"); }
