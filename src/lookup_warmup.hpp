#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cv84x6::detail {

// Optional serving warmup for a host-mapped lazy lookup table. The caller
// supplies an explicit byte budget. No copy, pin, VMA policy change or
// persistent pointer dereference. On a recycled address the worst outcome
// is a missed hint, never stale data.
class LookupWarmup {
    uintptr_t last_base_ = 0;
    size_t last_size_ = 0;
public:
    template <class Hint>
    size_t request(const void* table, size_t size, uint64_t budget, size_t page, Hint hint) {
        const auto base = reinterpret_cast<uintptr_t>(table);
        if (!table || !size || size > budget || !page || (page & (page - 1)) ||
            base > UINTPTR_MAX - size || (last_base_ == base && last_size_ == size)) return 0;
        last_base_ = base;
        last_size_ = size;
        // Bound each hint by a typical Linux readahead window. A single
        // multi-GiB WILLNEED may only bring in the start of a mapping.
        const size_t span = std::max<size_t>(128u << 10, page);
        const uintptr_t start = base & ~(uintptr_t(page) - 1);
        const uintptr_t end = base + size;
        size_t issued = 0;
        for (uintptr_t p = start; p < end;) {
            const size_t bytes = std::min<size_t>(span, end - p);
            if (!hint(p, bytes)) break;
            p += bytes;
            issued = p - base;
        }
        return issued;
    }

#if defined(__linux__)
    size_t prefetch(const void* table, size_t size, uint64_t budget) {
        static const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) return 0;
        return request(table, size, budget, size_t(page), [](uintptr_t p, size_t bytes) {
            return madvise(reinterpret_cast<void*>(p), bytes, MADV_WILLNEED) == 0;
        });
    }
#else
    size_t prefetch(const void*, size_t, uint64_t) { return 0; }
#endif
};

} // namespace cv84x6::detail
