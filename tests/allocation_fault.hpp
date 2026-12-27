#pragma once

#include <cstddef>
#include <new>

namespace test_fw {

// Fail one allocation on the calling thread only. Workers can also arm the
// counter from a callback to exercise the next queue insertion.
extern thread_local std::size_t fail_after;

struct AllocationFault {
    explicit AllocationFault(std::size_t n) { fail_after = n; }
    AllocationFault(const AllocationFault&) = delete;
    AllocationFault& operator=(const AllocationFault&) = delete;
    ~AllocationFault() { fail_after = 0; }
};

// Exercise every allocation up to the first successful run, independently of
// how many allocations this standard library requires to start each thread.
template<class Operation>
bool sweep_allocation_failures(Operation operation) {
    for (std::size_t n = 1; n <= 32; ++n) {
        try {
            AllocationFault fault(n);
            operation();
            if (fail_after != 0) return n > 1;
        } catch (const std::bad_alloc&) {
        }
    }
    return false;
}

} // namespace test_fw
