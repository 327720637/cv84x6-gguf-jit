#include "sim_memory.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace cv84x6::sim {

namespace {

constexpr uint64_t kIonAlignBytes = 4096ULL;
// Old device descriptors must stay invalid even after a full runtime reset.
std::atomic<uint64_t> next_allocation_id{1};

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return ((v + a - 1ULL) / a) * a;
}

void coalesce_free_block(std::map<uint64_t, uint64_t>& free_blocks,
                         uint64_t addr, uint64_t len) {
    if (len == 0) return;
    // Insert first so a failed allocation cannot lose adjacent free ranges.
    auto it = free_blocks.emplace(addr, len).first;
    auto next = std::next(it);
    if (next != free_blocks.end() && addr + len == next->first) {
        it->second += next->second;
        free_blocks.erase(next);
    }
    if (it != free_blocks.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == addr) {
            prev->second += it->second;
            free_blocks.erase(it);
        }
    }
}

} // namespace

VirtualIonPool::VirtualIonPool(const VirtualDeviceSpec& spec, bool poison_nan)
    : supports_mmap_(spec.is_soc), poison_nan_(poison_nan) {
    heaps_.reserve(spec.heaps.size());
    for (const auto& h : spec.heaps) {
        if (h.heap_id >= 32 || !h.total_bytes || h.base_phys_addr > UINT64_MAX - h.total_bytes) {
            throw std::invalid_argument("Invalid ION heap");
        }
        for (const auto& other : heaps_) {
            if (other.heap_id == h.heap_id ||
                (other.base_addr < h.base_phys_addr + h.total_bytes &&
                 h.base_phys_addr < other.base_addr + other.total_bytes)) {
                throw std::invalid_argument("Duplicate or overlapping ION heap");
            }
        }
        VirtualHeapRuntime rt;
        rt.heap_id = h.heap_id;
        rt.base_addr = h.base_phys_addr;
        rt.total_bytes = h.total_bytes;
        rt.used_bytes = 0;
        rt.peak_used_bytes = 0;
        rt.free_blocks[h.base_phys_addr] = h.total_bytes;
        heaps_.push_back(std::move(rt));
    }
}

VirtualIonAlloc* VirtualIonPool::find_alloc_locked(uint64_t phys_addr) const {
    if (allocs_.empty()) return nullptr;
    auto it = allocs_.upper_bound(phys_addr);
    if (it == allocs_.begin()) return nullptr;
    --it;
    VirtualIonAlloc* a = it->second.get();
    if (phys_addr >= a->phys_addr && (phys_addr - a->phys_addr) < a->size_bytes) {
        return a;
    }
    return nullptr;
}

bool VirtualIonPool::alloc(uint64_t size_bytes, uint32_t heap_mask,
                           uint64_t& out_phys_addr, uint32_t& out_heap_id, uint64_t* out_id) {
    if (!size_bytes || size_bytes > SIZE_MAX - (kIonAlignBytes - 1u)) return false;
    const uint64_t aligned_sz = align_up_u64(size_bytes, kIonAlignBytes);

    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t eff_mask = (heap_mask == 0u) ? 0xFFFFFFFFu : heap_mask;

    for (auto& heap : heaps_) {
        if ((eff_mask & (1u << heap.heap_id)) == 0u) continue;
        // First-fit search in free_blocks
        for (auto it = heap.free_blocks.begin(); it != heap.free_blocks.end(); ++it) {
            if (it->second >= aligned_sz) {
                const uint64_t base = it->first;
                const uint64_t rem = it->second - aligned_sz;
                // Prepare all throwing allocations before changing the free list.
                auto alloc_obj = std::make_unique<VirtualIonAlloc>();
                alloc_obj->phys_addr = base;
                alloc_obj->size_bytes = size_bytes;
                alloc_obj->heap_id = heap.heap_id;
                alloc_obj->allocation_id = next_allocation_id.fetch_add(1, std::memory_order_relaxed);
                alloc_obj->host_mem.resize(static_cast<size_t>(aligned_sz), 0);
                if (poison_nan_) {
                    fill_sim_nan_poison(alloc_obj->host_mem.data(), alloc_obj->host_mem.size());
                }

                const uint64_t id = alloc_obj->allocation_id;
                if (!allocs_.emplace(base, std::move(alloc_obj)).second) return false;
                auto block = heap.free_blocks.extract(it);
                if (rem) {
                    block.key() = base + aligned_sz;
                    block.mapped() = rem;
                    heap.free_blocks.insert(std::move(block));
                }
                if (out_id) *out_id = id;
                heap.used_bytes += aligned_sz;
                heap.peak_used_bytes = std::max(heap.peak_used_bytes, heap.used_bytes);
                out_phys_addr = base;
                out_heap_id = heap.heap_id;
                return true;
            }
        }
    }
    return false;
}

bool VirtualIonPool::owns(uint64_t base, uint64_t id, uint64_t size) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(base);
    return it != allocs_.end() && !it->second->retired && it->second->allocation_id == id &&
           size <= it->second->size_bytes;
}

void VirtualIonPool::retire(uint64_t base) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(base);
    if (it != allocs_.end()) it->second->retired = true;
}

bool VirtualIonPool::free(uint64_t phys_addr) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(phys_addr);
    if (it == allocs_.end()) return false;
    VirtualIonAlloc* a = it->second.get();
    // Drop any logical slice metadata belonging to this backing chunk.
    slab_chunk_bases_.erase(a->phys_addr);
    for (auto sl = logical_slices_.lower_bound(a->phys_addr);
         sl != logical_slices_.end() && sl->first < a->phys_addr + a->size_bytes; ) {
        sl = logical_slices_.erase(sl);
    }
    for (auto m = vaddr_to_phys_.begin(); m != vaddr_to_phys_.end();) {
        if (m->second == phys_addr) m = vaddr_to_phys_.erase(m);
        else ++m;
    }
    for (auto& heap : heaps_) {
        if (heap.heap_id == a->heap_id) {
            const uint64_t reserved = align_up_u64(a->size_bytes, kIonAlignBytes);
            coalesce_free_block(heap.free_blocks, a->phys_addr, reserved);
            heap.used_bytes -= reserved;
            break;
        }
    }
    allocs_.erase(it);
    return true;
}

bool VirtualIonPool::write(uint64_t phys_addr, const void* src, uint64_t size_bytes,
                           bool* out_repeated, uint64_t* out_alloc_id) {
    if (out_repeated) *out_repeated = false;
    if (out_alloc_id) *out_alloc_id = 0;
    if (size_bytes == 0) return true;
    if (!src) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memcpy(a->host_mem.data() + off, src, static_cast<size_t>(size_bytes));
    ++a->generation;
    const bool repeated = a->writes.repeated(off) && !a->is_cmd_buf;
    if (out_repeated) *out_repeated = repeated;
    if (out_alloc_id) *out_alloc_id = a->is_cmd_buf ? 0ULL : a->allocation_id;
    return true;
}

bool VirtualIonPool::read(uint64_t phys_addr, void* dst, uint64_t size_bytes, bool* out_repeated) const {
    if (out_repeated) *out_repeated = false;
    if (size_bytes == 0) return true;
    if (!dst) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memcpy(dst, a->host_mem.data() + off, static_cast<size_t>(size_bytes));
    const bool repeated = a->reads.repeated(off);
    if (out_repeated) *out_repeated = repeated;
    return true;
}

bool VirtualIonPool::copy_d2d(uint64_t dst_phys, uint64_t src_phys, uint64_t size_bytes) {
    if (size_bytes == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* dst_a = find_alloc_locked(dst_phys);
    VirtualIonAlloc* src_a = find_alloc_locked(src_phys);
    if (!dst_a || !src_a) return false;
    const uint64_t dst_off = dst_phys - dst_a->phys_addr;
    const uint64_t src_off = src_phys - src_a->phys_addr;
    if (size_bytes > dst_a->size_bytes - dst_off || size_bytes > src_a->size_bytes - src_off) {
        return false;
    }
    std::memmove(dst_a->host_mem.data() + dst_off,
                 src_a->host_mem.data() + src_off,
                 static_cast<size_t>(size_bytes));
    ++dst_a->generation;
    return true;
}

bool VirtualIonPool::memset_dev(uint64_t phys_addr, int value, uint64_t size_bytes) {
    if (size_bytes == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a || a->retired) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return false;
    std::memset(a->host_mem.data() + off, value, static_cast<size_t>(size_bytes));
    ++a->generation;
    return true;
}

bool VirtualIonPool::mmap_addr(uint64_t phys_addr, uint64_t& out_vaddr) {
    if (!supports_mmap_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    uint8_t* ptr = a->host_mem.data() + off;
    vaddr_to_phys_.emplace(reinterpret_cast<uintptr_t>(ptr), a->phys_addr);
    out_vaddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return true;
}

bool VirtualIonPool::unmap_vaddr(void* vaddr, uint64_t size_bytes) {
    if (!vaddr || !size_bytes) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(vaddr);
    auto it = vaddr_to_phys_.find(addr);
    if (it == vaddr_to_phys_.end()) return false;
    const auto& a = *allocs_.at(it->second);
    const uint64_t offset = addr - reinterpret_cast<uintptr_t>(a.host_mem.data());
    if (offset > a.size_bytes || size_bytes > a.size_bytes - offset) return false;
    vaddr_to_phys_.erase(it);
    return true;
}

bool VirtualIonPool::flush_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes,
                                 bool* out_repeated, uint64_t* out_alloc_id) {
    if (out_repeated) *out_repeated = false;
    if (out_alloc_id) *out_alloc_id = 0;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t base_off = phys_addr - a->phys_addr;
    if (offset > a->size_bytes - base_off || size_bytes > a->size_bytes - base_off - offset) {
        return false;
    }
    // Host wrote through mmap: bump generation so cached decoded command streams re-decode.
    ++a->generation;
    const uint64_t key_off = base_off + offset;
    const bool repeated = a->writes.repeated(key_off) && !a->is_cmd_buf;
    if (out_repeated) *out_repeated = repeated;
    if (out_alloc_id) *out_alloc_id = a->is_cmd_buf ? 0ULL : a->allocation_id;
    return true;
}

bool VirtualIonPool::invalidate_range(uint64_t phys_addr, uint64_t offset, uint64_t size_bytes, bool* out_repeated) const {
    if (out_repeated) *out_repeated = false;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t base_off = phys_addr - a->phys_addr;
    if (offset > a->size_bytes - base_off || size_bytes > a->size_bytes - base_off - offset) {
        return false;
    }
    const uint64_t key_off = base_off + offset;
    const bool repeated = a->reads.repeated(key_off);
    if (out_repeated) *out_repeated = repeated;
    return true;
}

void VirtualIonPool::register_logical_slice(uint64_t phys_addr, uint64_t size_bytes) {
    if (size_bytes == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return;
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) return;
    slab_chunk_bases_.insert(a->phys_addr);
    logical_slices_[phys_addr] = size_bytes;
}

void VirtualIonPool::unregister_logical_slice(uint64_t phys_addr) {
    std::lock_guard<std::mutex> lk(mu_);
    logical_slices_.erase(phys_addr);
}

bool VirtualIonPool::resolve(uint64_t phys_addr, uint64_t size_bytes, bool is_write,
                             uint8_t*& out_ptr, uint64_t* out_generation, std::string& err,
                             uint64_t* out_alloc_base, uint64_t* out_alloc_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) {
        std::ostringstream oss;
        oss << "Virtual ION " << (is_write ? "write" : "read")
            << " to unallocated phys_addr=0x" << std::hex << phys_addr
            << " len=" << std::dec << size_bytes;
        err = oss.str();
        return false;
    }
    const uint64_t off = phys_addr - a->phys_addr;
    if (size_bytes > a->size_bytes - off) {
        std::ostringstream oss;
        oss << "Virtual ION OOB " << (is_write ? "write" : "read")
            << " phys_addr=0x" << std::hex << phys_addr
            << " off=" << std::dec << off
            << " len=" << size_bytes
            << " alloc_size=" << a->size_bytes;
        err = oss.str();
        return false;
    }
    if (slab_chunk_bases_.count(a->phys_addr) != 0u) {
        auto sl = logical_slices_.upper_bound(phys_addr);
        if (sl == logical_slices_.begin()) {
            std::ostringstream oss;
            oss << "Virtual ION slice OOB " << (is_write ? "write" : "read")
                << " to unallocated slab gap phys_addr=0x" << std::hex << phys_addr
                << " len=" << std::dec << size_bytes;
            err = oss.str();
            return false;
        }
        --sl;
        const uint64_t sl_off = phys_addr - sl->first;
        if (sl_off >= sl->second || size_bytes > sl->second - sl_off) {
            std::ostringstream oss;
            oss << "Virtual ION slice OOB " << (is_write ? "write" : "read")
                << " phys_addr=0x" << std::hex << phys_addr
                << " slice_base=0x" << sl->first
                << " off=" << std::dec << sl_off
                << " len=" << size_bytes
                << " slice_size=" << sl->second;
            err = oss.str();
            return false;
        }
    }
    out_ptr = a->host_mem.data() + off;
    if (is_write) ++a->generation;
    if (out_generation) *out_generation = a->generation;
    if (out_alloc_id) *out_alloc_id = a->allocation_id;
    if (out_alloc_base) {
        *out_alloc_base = a->phys_addr;
        a->is_cmd_buf = true;
    }
    return true;
}

bool VirtualIonPool::resolve_slice(uint64_t phys_addr, uint8_t*& out_ptr, uint64_t& out_avail_bytes,
                                   const VirtualIonAlloc** out_alloc) const {
    std::lock_guard<std::mutex> lk(mu_);
    VirtualIonAlloc* a = find_alloc_locked(phys_addr);
    if (!a) return false;
    const uint64_t off = phys_addr - a->phys_addr;
    uint64_t avail = a->size_bytes - off;
    if (slab_chunk_bases_.count(a->phys_addr) != 0u) {
        auto sl = logical_slices_.upper_bound(phys_addr);
        if (sl == logical_slices_.begin()) return false;
        --sl;
        const uint64_t sl_off = phys_addr - sl->first;
        if (sl_off >= sl->second) return false;
        avail = std::min(avail, sl->second - sl_off);
    }
    out_ptr = a->host_mem.data() + off;
    out_avail_bytes = avail;
    if (out_alloc) *out_alloc = a;
    return true;
}

bool VirtualIonPool::query_heap_stat(uint32_t heap_id, uint64_t& total_bytes, uint64_t& avail_bytes,
                                     uint64_t& used_bytes, uint64_t& start_addr) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& h : heaps_) {
        if (h.heap_id == heap_id) {
            total_bytes = h.total_bytes;
            used_bytes = h.used_bytes;
            avail_bytes = (h.total_bytes >= h.used_bytes) ? (h.total_bytes - h.used_bytes) : 0ULL;
            start_addr = h.base_addr;
            return true;
        }
    }
    return false;
}

uint64_t VirtualIonPool::heap_peak_bytes(uint32_t heap_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& h : heaps_) {
        if (h.heap_id == heap_id) return h.peak_used_bytes;
    }
    return 0ULL;
}

uint64_t VirtualIonPool::total_used_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t s = 0;
    for (const auto& h : heaps_) s += h.used_bytes;
    return s;
}

uint64_t VirtualIonPool::total_peak_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t s = 0;
    for (const auto& h : heaps_) s += h.peak_used_bytes;
    return s;
}

} // namespace cv84x6::sim
