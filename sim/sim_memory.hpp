#pragma once

#include "sim_topology.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cv84x6::sim {

// Quiet NaN poison pattern (0x7FC0 in BF16 and 0x7FC07FC0 in FP32).
constexpr uint16_t kSimPoisonBf16 = 0x7FC0u;
constexpr uint32_t kSimPoisonU32 = 0x7FC07FC0u;

inline void fill_sim_nan_poison(uint8_t* dst, size_t bytes) noexcept {
    const uint32_t pat = kSimPoisonU32;
    size_t i = 0;
    for (; bytes - i >= 4u; i += 4u) {
        std::memcpy(dst + i, &pat, 4u);
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((i & 1u) ? 0x7Fu : 0xC0u);
    }
}

// Most allocations see only a handful of offsets. Keep these inline and
// retain exact 64-bit keys when a tiled transfer exceeds that fast path.
struct OffsetHistory {
    std::array<uint64_t, 16> first{};
    size_t used = 0;
    std::unordered_set<uint64_t> more;

    bool repeated(uint64_t offset) {
        for (size_t i = 0; i < used; ++i) {
            if (first[i] == offset) return true;
        }
        if (used == first.size()) return !more.insert(offset).second;
        first[used++] = offset;
        return false;
    }
};

struct VirtualIonAlloc {
    uint64_t phys_addr = 0;
    uint64_t size_bytes = 0;
    uint32_t heap_id = 0;
    uint64_t generation = 0; // Incremented on any host/DMA write to invalidate decoded cmd caches
    uint64_t allocation_id = 0; // Stable across writes, changes on address reuse.
    bool retired = false; // host descriptor released, queued DMA may still resolve it
    OffsetHistory writes, reads;
    std::atomic<bool> is_cmd_buf{false};
    std::vector<uint8_t> host_mem;
};

struct VirtualHeapRuntime {
    uint32_t heap_id = 0;
    uint64_t base_addr = 0;
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t peak_used_bytes = 0;
    // Free-list of [start, length] address intervals for reusable allocation without address exhaustion.
    std::map<uint64_t, uint64_t> free_blocks;
};

// Thread-safe virtual ION memory manager for one simulated CV84X6 chip.
// Allocates backing host memory lazily per bm_malloc_device_byte*_u64 call,
// enforces strict bounds checks, supports multi-heap (TPU heap 0 + VPP heap 1),
// cached mmap + coherency tracking, and optional 0x7FC0 NaN poisoning.
class VirtualIonPool {
public:
    explicit VirtualIonPool(const VirtualDeviceSpec& spec, bool poison_nan = false);

    bool alloc(uint64_t size_bytes, uint32_t heap_mask,
               uint64_t& out_phys_addr, uint32_t& out_heap_id, uint64_t* out_id = nullptr);
    bool owns(uint64_t base, uint64_t id, uint64_t size) const;
    void retire(uint64_t base);
    bool free(uint64_t phys_addr);

    bool write(uint64_t phys_addr, const void* src, uint64_t size_bytes,
               bool* out_repeated = nullptr, uint64_t* out_alloc_id = nullptr);
    bool read(uint64_t phys_addr, void* dst, uint64_t size_bytes, bool* out_repeated = nullptr) const;
    bool copy_d2d(uint64_t dst_phys, uint64_t src_phys, uint64_t size_bytes);
    bool memset_dev(uint64_t phys_addr, int value, uint64_t size_bytes);

    bool mmap_addr(uint64_t phys_addr, uint64_t& out_vaddr);
    bool unmap_vaddr(void* vaddr, uint64_t size_bytes);
    bool flush_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes,
                     bool* out_repeated = nullptr, uint64_t* out_alloc_id = nullptr);
    bool invalidate_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated = nullptr) const;

    // Resolve a physical ION range [phys_addr, phys_addr + size_bytes) to a direct host pointer.
    // Returns false and populates err on any out-of-bounds or unmapped access.
    bool resolve(uint64_t phys_addr, uint64_t size_bytes, bool is_write,
                 uint8_t*& out_ptr, uint64_t* out_generation, std::string& err,
                 uint64_t* out_alloc_base = nullptr, uint64_t* out_alloc_id = nullptr) const;

    // Resolve the contiguous backing slice starting at phys_addr (for lock-free per-launch Tag caching).
    bool resolve_slice(uint64_t phys_addr, uint8_t*& out_ptr, uint64_t& out_avail_bytes,
                       const VirtualIonAlloc** out_alloc = nullptr) const;

    // Optional logical sub-allocation slice bounds (used by slab allocators so simulator
    // bounds checks catch sub-allocation overflows inside a 32 MiB slab chunk).
    void register_logical_slice(uint64_t phys_addr, uint64_t size_bytes);
    void unregister_logical_slice(uint64_t phys_addr);

    uint32_t total_heaps() const noexcept { return static_cast<uint32_t>(heaps_.size()); }
    bool query_heap_stat(uint32_t heap_id, uint64_t& total_bytes, uint64_t& avail_bytes,
                         uint64_t& used_bytes, uint64_t& start_addr) const;
    uint64_t heap_peak_bytes(uint32_t heap_id) const;
    uint64_t total_used_bytes() const;
    uint64_t total_peak_bytes() const;
    bool supports_mmap() const noexcept { return supports_mmap_; }
    void set_poison_nan(bool en) noexcept { poison_nan_ = en; }
    bool poison_nan() const noexcept { return poison_nan_; }

private:
    VirtualIonAlloc* find_alloc_locked(uint64_t phys_addr) const;

    mutable std::mutex mu_;
    bool supports_mmap_ = true;
    std::atomic<bool> poison_nan_{false};
    std::vector<VirtualHeapRuntime> heaps_;
    // Ordered by base phys_addr for O(log N) interval lookup via upper_bound.
    std::map<uint64_t, std::unique_ptr<VirtualIonAlloc>> allocs_;
    // Active logical slices registered within larger slab chunks (base -> size_bytes).
    std::map<uint64_t, uint64_t> logical_slices_;
    // Slab chunk base addresses that have registered logical slices.
    std::unordered_set<uint64_t> slab_chunk_bases_;
    // One entry per successful mapping, including repeated or interior mappings.
    std::unordered_multimap<uintptr_t, uint64_t> vaddr_to_phys_;
};

} // namespace cv84x6::sim
