#include "cv84x6/runtime.hpp"
#include "parallel.hpp"
#include "bf16_neon.hpp"

#include "bmlib_runtime.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

// Bare libbmlib multi-core launch, core affinity & per-core sync symbols (ZERO libbmrt dependency)
extern "C" bm_status_t tpu_kernel_launch_from_multi_cores(
    bm_handle_t handle, tpu_kernel_function_t function, void* args, size_t size,
    int group_num, int block_num);

extern "C" bm_status_t bm_thread_sync_from_core(bm_handle_t handle, int core_id);

extern "C" bm_status_t bm_set_core_affinity(bm_handle_t handle, int core_start, int core_num);

namespace cv84x6 {

static_assert(sizeof(bm_device_mem_u64_t) <= 64, "bm_device_mem_u64_t exceeds IonBuffer inline storage");

namespace {

inline bm_device_mem_u64_t as_bm_mem(const uint8_t storage[64]) {
    bm_device_mem_u64_t mem;
    std::memcpy(&mem, storage, sizeof(mem));
    return mem;
}

bool query_handle_ion_heaps(bm_handle_t h, uint32_t heap_mask, std::vector<IonHeapStat>& out_heaps) {
    out_heaps.clear();
    unsigned int n_heaps = 0;
    if (bm_get_gmem_total_heap_num(h, &n_heaps) != BM_SUCCESS || n_heaps == 0) {
        return false;
    }
    const unsigned int cap = std::min<unsigned int>(n_heaps, 31u);
    for (unsigned int id = 0; id < cap; ++id) {
        if (heap_mask != 0u && (heap_mask & (1u << id)) == 0u) {
            continue;
        }
        bm_heap_stat_byte_t st{};
        // Work around libsophon PCIe path bug where BMDEV_GET_HEAP_STAT_BYTE populates
        // `st` on success but still returns BM_ERR_FAILURE due to a missing brace.
        const bm_status_t qst = bm_get_gmem_heap_stat_byte_by_id(h, &st, id);
        if ((qst == BM_SUCCESS || (st.mem_total > 0 && st.mem_avail <= st.mem_total)) &&
            st.mem_total > 0) {
            out_heaps.push_back(IonHeapStat{
                id,
                static_cast<size_t>(st.mem_total),
                static_cast<size_t>(st.mem_avail),
            });
        }
    }
    return !out_heaps.empty();
}

uint32_t resolve_env_heap_mask_or_zero() {
    const auto env_mask = parse_ion_heap_mask_env();
    return env_mask.has_value() ? *env_mask : 0u;
}

// On unmapped PCIe devices, every standalone bm_malloc_device_byte*_u64 creates a
// kernel dma-buf file descriptor in the calling process. Sub-allocating small buffers
// (<= 4 MiB) out of 32 MiB slab chunks prevents fd exhaustion (EMFILE) on large
// multi-layer models without introducing any extra libbmlib symbols.
constexpr size_t kIonSlabMaxAllocBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kIonSlabChunkBytes = 32ULL * 1024ULL * 1024ULL;

bm_status_t alloc_raw_ion(bm_handle_t handle,
                          uint32_t total_heaps,
                          uint32_t ion_heap_mask,
                          bool explicit_heap_mask,
                          size_t alloc_sz,
                          uint32_t heap_mask,
                          bm_device_mem_u64_t& out_mem,
                          int& out_heap) {
    out_mem = bm_device_mem_u64_t{};
    out_heap = 0;
    bm_status_t st = BM_ERR_FAILURE;

    // Single-heap devices without an explicit override keep the legacy direct call.
    const bool use_legacy_single = !explicit_heap_mask && total_heaps <= 1u &&
                                   (heap_mask == 0u || heap_mask == 1u);
    if (use_legacy_single) {
        st = bm_malloc_device_byte_u64(handle, &out_mem,
                                       static_cast<unsigned long long>(alloc_sz));
        out_heap = 0;
        return st;
    }

    const uint32_t valid_mask = (total_heaps >= 31u) ? 0x7FFFFFFFu : ((1u << total_heaps) - 1u);
    const uint32_t eff_mask = (heap_mask == 0u ? ion_heap_mask : heap_mask) & valid_mask;
    if (eff_mask == 0u) {
        throw std::invalid_argument("alloc_ion_with_mask: empty effective heap mask");
    }

    // Prefer lower heap IDs first (heap 0 = TPU) and transparently overflow to higher heaps (heap 1 = VPP).
    // When multiple heaps are active, pre-check available bytes so full heaps do not spam bmlib errors.
    uint32_t skipped_mask = 0u;
    for (uint32_t hid = 0; hid < total_heaps; ++hid) {
        if ((eff_mask & (1u << hid)) == 0u) continue;
        if (total_heaps >= 2u && (eff_mask & ~(1u << hid)) != 0u) {
            bm_heap_stat_byte_t hst{};
            const bm_status_t qst = bm_get_gmem_heap_stat_byte_by_id(handle, &hst, hid);
            if ((qst == BM_SUCCESS || (hst.mem_total > 0 && hst.mem_avail <= hst.mem_total)) &&
                hst.mem_total > 0 && static_cast<size_t>(hst.mem_avail) < alloc_sz) {
                skipped_mask |= (1u << hid);
                continue;
            }
        }
        st = bm_malloc_device_byte_heap_mask_u64(
            handle, &out_mem, static_cast<int>(1u << hid),
            static_cast<unsigned long long>(alloc_sz));
        if (st == BM_SUCCESS) {
            out_heap = static_cast<int>(hid);
            return st;
        }
    }
    if (st != BM_SUCCESS && skipped_mask != 0u) {
        for (uint32_t hid = 0; hid < total_heaps; ++hid) {
            if ((skipped_mask & (1u << hid)) == 0u) continue;
            st = bm_malloc_device_byte_heap_mask_u64(
                handle, &out_mem, static_cast<int>(1u << hid),
                static_cast<unsigned long long>(alloc_sz));
            if (st == BM_SUCCESS) {
                out_heap = static_cast<int>(hid);
                return st;
            }
        }
    }
    return st;
}

} // namespace

struct IonSlabRange {
    size_t offset = 0;
    size_t size = 0;
};

struct IonSlabChunk {
    bm_device_mem_u64_t mem{};
    uint64_t base_addr = 0;
    size_t capacity = 0;
    size_t used_bytes = 0;
    size_t live_slices = 0;
    int heap_id = 0;
    std::vector<IonSlabRange> free_ranges;
    std::vector<IonSlabRange> quarantined_ranges;
};

using SimRegisterIonSliceFn = void (*)(bm_handle_t, uint64_t, uint64_t);
using SimUnregisterIonSliceFn = void (*)(bm_handle_t, uint64_t);

// Acquired before warmup. Constructor unwinding destroys its local buffers
// first, and the final IonBuffer retains this owner until after unmap/free.
struct RuntimeDevice {
    bm_handle_t handle = nullptr;
    tpu_kernel_module_t module = nullptr;
    int dev_id = 0;
    int sync_core_start = 0;
    bool supports_mmap = true;
    bool slab_pool_ready = false;
    std::atomic<uint32_t> inflight{0};
    std::mutex submit_mu;
    std::mutex slab_mu;
    std::vector<std::shared_ptr<IonSlabChunk>> slab_chunks;
    std::vector<bm_device_mem_u64_t> quarantined_standalone;
    size_t live_standalone_allocs = 0;
    SimRegisterIonSliceFn sim_reg_slice = nullptr;
    SimUnregisterIonSliceFn sim_unreg_slice = nullptr;

    void init_sim_slice_hooks() noexcept {
#if defined(__linux__)
        void* s_reg = ::dlsym(RTLD_DEFAULT, "cv84x6_sim_register_ion_slice");
        void* s_unreg = ::dlsym(RTLD_DEFAULT, "cv84x6_sim_unregister_ion_slice");
        if (!s_reg || !s_unreg) {
            for (const char* lib : {"libcv84x6_sim_bmlib.so", "libbmlib.so.0", "libbmlib.so"}) {
                void* dl = ::dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
                if (!dl) continue;
                if (!s_reg) s_reg = ::dlsym(dl, "cv84x6_sim_register_ion_slice");
                if (!s_unreg) s_unreg = ::dlsym(dl, "cv84x6_sim_unregister_ion_slice");
                ::dlclose(dl);
                if (s_reg && s_unreg) break;
            }
        }
        if (s_reg && s_unreg) {
            std::memcpy(&sim_reg_slice, &s_reg, sizeof(sim_reg_slice));
            std::memcpy(&sim_unreg_slice, &s_unreg, sizeof(sim_unreg_slice));
        }
#endif
    }

    void notify_sim_slice_alloc(uint64_t addr, uint64_t size) noexcept {
        if (sim_reg_slice && handle && size > 0) {
            sim_reg_slice(handle, addr, size);
        }
    }

    void notify_sim_slice_free(uint64_t addr) noexcept {
        if (sim_unreg_slice && handle && addr != 0) {
            sim_unreg_slice(handle, addr);
        }
    }

    // Insert a reclaimed range into chunk->free_ranges (capacity pre-reserved at alloc time,
    // so this never allocates or throws) and coalesce with adjacent free ranges.
    static void insert_and_coalesce_free_range_noexcept(IonSlabChunk& chunk,
                                                        size_t offset,
                                                        size_t bytes) noexcept {
        auto& ranges = chunk.free_ranges;
        auto it = std::lower_bound(
            ranges.begin(), ranges.end(), offset,
            [](const IonSlabRange& r, size_t off) { return r.offset < off; });
        it = ranges.insert(it, IonSlabRange{offset, bytes});

        auto next = it + 1;
        if (next != ranges.end() && it->offset + it->size == next->offset) {
            it->size += next->size;
            ranges.erase(next);
        }
        if (it != ranges.begin()) {
            auto prev = it - 1;
            if (prev->offset + prev->size == it->offset) {
                prev->size += it->size;
                ranges.erase(it);
            }
        }
    }

    // Reclaim any quarantined ION buffers/slices once a hardware sync has succeeded.
    // Performs zero heap allocations and preserves reserved vector capacities so
    // future noexcept release/quarantine paths remain OOM-safe across recovery cycles.
    void reclaim_quarantined_noexcept() noexcept {
        if (!handle) return;
        {
            std::lock_guard<std::mutex> lk(slab_mu);
            for (size_t i = 0; i < slab_chunks.size(); ) {
                auto& c = slab_chunks[i];
                if (!c || c->quarantined_ranges.empty()) {
                    ++i;
                    continue;
                }
                for (const auto& qr : c->quarantined_ranges) {
                    notify_sim_slice_free(c->base_addr + static_cast<uint64_t>(qr.offset));
                    insert_and_coalesce_free_range_noexcept(*c, qr.offset, qr.size);
                    if (c->used_bytes >= qr.size) c->used_bytes -= qr.size;
                    else c->used_bytes = 0;
                }
                c->quarantined_ranges.clear();
                if (c->used_bytes == 0 && c->live_slices == 0 && c->capacity > 0) {
                    bm_device_mem_u64_t mem = c->mem;
                    c->capacity = 0;
                    c->free_ranges.clear();
                    slab_chunks.erase(slab_chunks.begin() + static_cast<ptrdiff_t>(i));
                    bm_free_device_u64(handle, mem);
                } else {
                    ++i;
                }
            }
        }
        // Drain quarantined standalone allocations in fixed stack batches without
        // swapping away quarantined_standalone's pre-reserved capacity.
        bm_device_mem_u64_t batch[32];
        for (;;) {
            size_t count = 0;
            {
                std::lock_guard<std::mutex> lk(slab_mu);
                while (!quarantined_standalone.empty() && count < 32u) {
                    batch[count++] = quarantined_standalone.back();
                    quarantined_standalone.pop_back();
                }
            }
            if (count == 0u) break;
            for (size_t i = 0; i < count; ++i) {
                bm_free_device_u64(handle, batch[i]);
            }
        }
    }

    // Drain in-flight work. Preserves inflight != 0 on sync failure so callers never
    // mistake an unsynced/failed device for idle. On success, reclaims any quarantined ION.
    bool sync_if_inflight_checked(bm_status_t* out_status = nullptr) noexcept {
        if (out_status) *out_status = BM_SUCCESS;
        if (inflight.load(std::memory_order_acquire) == 0u) return true;
        std::lock_guard<std::mutex> lk(submit_mu);
        if (inflight.load(std::memory_order_relaxed) == 0u) return true;
        bm_status_t st = BM_SUCCESS;
        if (handle) {
            st = bm_thread_sync_from_core(handle, sync_core_start);
        }
        if (out_status) *out_status = st;
        if (st != BM_SUCCESS) {
            return false;
        }
        inflight.store(0u, std::memory_order_release);
        reclaim_quarantined_noexcept();
        return true;
    }

    void release_slab_slice(const std::shared_ptr<IonSlabChunk>& chunk,
                            size_t offset,
                            size_t bytes,
                            bool synced) noexcept {
        if (!chunk || bytes == 0) return;
        bm_device_mem_u64_t mem_to_free{};
        bool should_free = false;
        {
            std::lock_guard<std::mutex> lk(slab_mu);
            if (chunk->live_slices > 0) --chunk->live_slices;
            if (!synced) {
                // Sync failed: quarantine slice so alloc_ion never reuses this address while
                // DMA may still be active. Capacity was pre-reserved at allocation time.
                chunk->quarantined_ranges.push_back(IonSlabRange{offset, bytes});
                return;
            }
            notify_sim_slice_free(chunk->base_addr + static_cast<uint64_t>(offset));
            insert_and_coalesce_free_range_noexcept(*chunk, offset, bytes);

            if (chunk->used_bytes >= bytes) {
                chunk->used_bytes -= bytes;
            } else {
                chunk->used_bytes = 0;
            }

            if (chunk->used_bytes == 0 && chunk->live_slices == 0 &&
                chunk->quarantined_ranges.empty() && chunk->capacity > 0) {
                mem_to_free = chunk->mem;
                chunk->capacity = 0;
                chunk->free_ranges.clear();
                should_free = true;
                slab_chunks.erase(
                    std::remove_if(slab_chunks.begin(), slab_chunks.end(),
                                   [&](const std::shared_ptr<IonSlabChunk>& c) {
                                       return c.get() == chunk.get();
                                   }),
                    slab_chunks.end());
            }
        }
        if (should_free && handle) {
            bm_free_device_u64(handle, mem_to_free);
        }
    }

    void release_standalone_mem(const bm_device_mem_u64_t& mem, bool synced) noexcept {
        if (!handle) return;
        if (!synced) {
            std::lock_guard<std::mutex> lk(slab_mu);
            if (live_standalone_allocs > 0) --live_standalone_allocs;
            // Capacity was pre-reserved at alloc_ion() time -> guaranteed noexcept, zero alloc.
            quarantined_standalone.push_back(mem);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(slab_mu);
            if (live_standalone_allocs > 0) --live_standalone_allocs;
        }
        bm_free_device_u64(handle, mem);
    }

    ~RuntimeDevice() {
        const bool synced = sync_if_inflight_checked();
        std::vector<std::shared_ptr<IonSlabChunk>> leftover_chunks;
        std::vector<bm_device_mem_u64_t> leftover_standalone;
        {
            std::lock_guard<std::mutex> lk(slab_mu);
            leftover_chunks.swap(slab_chunks);
            leftover_standalone.swap(quarantined_standalone);
        }
        if (handle && synced) {
            for (auto& c : leftover_chunks) {
                if (c && c->capacity > 0) {
                    bm_free_device_u64(handle, c->mem);
                    c->capacity = 0;
                }
            }
            for (const auto& mem : leftover_standalone) {
                bm_free_device_u64(handle, mem);
            }
        }
        // Only release the module reference. Firmware must stay resident.
        if (module) tpu_kernel_free_module(handle, module);
        if (handle) bm_dev_free(handle);
    }
};

// ============================================================================
// Multi-Device Discovery (SoC + PCIe EP)
// ============================================================================

std::vector<DeviceInfo> enumerate_devices() {
    std::vector<DeviceInfo> out;
    int count = 0;
    if (bm_dev_getcount(&count) != BM_SUCCESS || count <= 0) {
        return out;
    }
    out.reserve(static_cast<size_t>(count));
    for (int d = 0; d < count; ++d) {
        bm_handle_t h = nullptr;
        if (bm_dev_request(&h, d) != BM_SUCCESS || h == nullptr) {
            continue;
        }
        DeviceInfo info;
        info.dev_id = d;
        struct bm_misc_info misc{};
        if (bm_get_misc_info(h, &misc) == BM_SUCCESS) {
            info.mode = (misc.pcie_soc_mode == 0) ? DeviceMode::PcieEp : DeviceMode::Soc;
            info.chip_id = misc.chipid;
            info.core_count = (misc.tpu_core_num > 0) ? static_cast<uint32_t>(misc.tpu_core_num) : kCoreNum;
            info.domain_bdf = misc.domain_bdf;
        }
        const uint32_t env_mask = resolve_env_heap_mask_or_zero();
        if (query_handle_ion_heaps(h, env_mask, info.heaps)) {
            for (const auto& hp : info.heaps) {
                if (hp.heap_id == 0u) {
                    info.heap0_total_bytes = hp.total_bytes;
                    info.heap0_avail_bytes = hp.avail_bytes;
                }
                info.total_ion_bytes += hp.total_bytes;
                info.avail_ion_bytes += hp.avail_bytes;
            }
        }
        bm_dev_free(h);
        out.push_back(info);
    }
    return out;
}

bool query_device_ion_heaps(int dev_id, std::vector<IonHeapStat>& out_heaps) {
    out_heaps.clear();
    bm_handle_t h = nullptr;
    if (bm_dev_request(&h, dev_id) != BM_SUCCESS || h == nullptr) {
        return false;
    }
    const bool ok = query_handle_ion_heaps(h, resolve_env_heap_mask_or_zero(), out_heaps);
    bm_dev_free(h);
    return ok;
}

bool query_device_ion_memory(int dev_id, size_t& free_bytes, size_t& total_bytes) {
    std::vector<IonHeapStat> heaps;
    if (!query_device_ion_heaps(dev_id, heaps)) {
        return false;
    }
    size_t sum_free = 0;
    size_t sum_total = 0;
    for (const auto& hp : heaps) {
        sum_free += hp.avail_bytes;
        sum_total += hp.total_bytes;
    }
    free_bytes = sum_free;
    total_bytes = sum_total;
    return true;
}

// ============================================================================
// IonBuffer
// ============================================================================

IonBuffer::~IonBuffer() {
    release();
}

IonBuffer::IonBuffer(IonBuffer&& other) noexcept
    : device_(std::move(other.device_)), slab_chunk_(std::move(other.slab_chunk_)),
      slab_offset_(other.slab_offset_), dev_addr_(other.dev_addr_), size_(other.size_),
      heap_id_(other.heap_id_), mapped_ptr_(other.mapped_ptr_) {
    std::memcpy(mem_storage_, other.mem_storage_, sizeof(mem_storage_));
    other.slab_offset_ = 0;
    other.dev_addr_ = 0;
    other.size_ = 0;
    other.heap_id_ = 0;
    other.mapped_ptr_ = nullptr;
    std::memset(other.mem_storage_, 0, sizeof(mem_storage_));
}

IonBuffer& IonBuffer::operator=(IonBuffer&& other) noexcept {
    if (this != &other) {
        release();
        device_ = std::move(other.device_);
        slab_chunk_ = std::move(other.slab_chunk_);
        slab_offset_ = other.slab_offset_;
        dev_addr_ = other.dev_addr_;
        size_ = other.size_;
        heap_id_ = other.heap_id_;
        mapped_ptr_ = other.mapped_ptr_;
        std::memcpy(mem_storage_, other.mem_storage_, sizeof(mem_storage_));
        other.slab_offset_ = 0;
        other.dev_addr_ = 0;
        other.size_ = 0;
        other.heap_id_ = 0;
        other.mapped_ptr_ = nullptr;
        std::memset(other.mem_storage_, 0, sizeof(mem_storage_));
    }
    return *this;
}

void IonBuffer::release() {
    // Invariant: drain in-flight NPU work before unmapping/freeing ION memory
    // so DMA engines never read/write released physical addresses.
    // If sync fails, quarantine the allocation without throwing so neither the
    // slab pool nor the driver can reuse the physical address while DMA may be active.
    bool synced = true;
    if (device_ && size_ > 0) {
        synced = device_->sync_if_inflight_checked();
    }
    unmap();
    if (device_ && size_ > 0) {
        if (slab_chunk_) {
            device_->release_slab_slice(slab_chunk_, slab_offset_, size_, synced);
        } else {
            device_->release_standalone_mem(as_bm_mem(mem_storage_), synced);
        }
    }
    slab_chunk_.reset();
    slab_offset_ = 0;
    device_.reset();
    dev_addr_ = 0;
    size_ = 0;
    heap_id_ = 0;
    mapped_ptr_ = nullptr;
    std::memset(mem_storage_, 0, sizeof(mem_storage_));
}

int IonBuffer::dev_id() const noexcept {
    return device_ ? device_->dev_id : -1;
}

bool IonBuffer::supports_mmap() const noexcept {
    return device_ ? device_->supports_mmap : false;
}

void* IonBuffer::map() {
    if (!valid()) return nullptr;
    if (!device_->supports_mmap || slab_chunk_ != nullptr) return nullptr;
    if (mapped_ptr_ != nullptr) return mapped_ptr_;
    unsigned long long vaddr = 0;
    bm_device_mem_u64_t mem = as_bm_mem(mem_storage_);
    bm_status_t st = bm_mem_mmap_device_mem_u64(device_->handle, &mem, &vaddr);
    if (st != BM_SUCCESS || vaddr == 0) {
        return nullptr;
    }
    mapped_ptr_ = reinterpret_cast<void*>(static_cast<uintptr_t>(vaddr));
    return mapped_ptr_;
}

void IonBuffer::unmap() {
    if (mapped_ptr_ != nullptr && device_ && size_ > 0) {
        bm_mem_unmap_device_mem_u64(device_->handle, mapped_ptr_,
                                    static_cast<unsigned long long>(size_));
    }
    mapped_ptr_ = nullptr;
}

void IonBuffer::flush(size_t offset, size_t bytes) {
    if (!valid() || mapped_ptr_ == nullptr || bytes == 0) return;
    if (offset >= size_) return;
    size_t start = offset & ~static_cast<size_t>(63u);
    size_t end = std::min(size_, align_up_sz(offset + std::min(bytes, size_ - offset), 64u));
    size_t len = end - start;
    if (len == 0) return;
    bm_device_mem_u64_t mem = as_bm_mem(mem_storage_);
    bm_status_t st = bm_mem_flush_partial_device_mem_u64(
        device_->handle, &mem,
        static_cast<unsigned long long>(start),
        static_cast<unsigned long long>(len));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_mem_flush_partial_device_mem_u64 failed: status=" + std::to_string(st));
    }
}

void IonBuffer::invalidate(size_t offset, size_t bytes) const {
    if (!valid() || mapped_ptr_ == nullptr || bytes == 0) return;
    if (offset >= size_) return;
    size_t start = offset & ~static_cast<size_t>(63u);
    size_t end = std::min(size_, align_up_sz(offset + std::min(bytes, size_ - offset), 64u));
    size_t len = end - start;
    if (len == 0) return;
    bm_device_mem_u64_t mem = as_bm_mem(mem_storage_);
    bm_status_t st = bm_mem_invalidate_partial_device_mem_u64(
        device_->handle, &mem,
        static_cast<unsigned long long>(start),
        static_cast<unsigned long long>(len));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_mem_invalidate_partial_device_mem_u64 failed: status=" + std::to_string(st));
    }
}

void IonBuffer::upload(const void* src, size_t bytes, size_t dst_offset) {
    if (!valid()) throw std::runtime_error("IonBuffer::upload on empty buffer");
    if (dst_offset > size_ || bytes > size_ - dst_offset) {
        throw std::out_of_range("IonBuffer::upload exceeds allocated ION size");
    }
    if (bytes == 0) return;
    if (mapped_ptr_ != nullptr) {
        std::memcpy(static_cast<uint8_t*>(mapped_ptr_) + dst_offset, src, bytes);
        flush(dst_offset, bytes);
        return;
    }
    bm_status_t st = bm_memcpy_s2d_partial_offset_u64(
        device_->handle, as_bm_mem(mem_storage_),
        const_cast<void*>(src), static_cast<unsigned long long>(bytes),
        static_cast<unsigned long long>(slab_offset_ + dst_offset));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_memcpy_s2d_partial_offset_u64 failed: status=" + std::to_string(st));
    }
}

void IonBuffer::download(void* dst, size_t bytes, size_t src_offset) const {
    if (!valid()) throw std::runtime_error("IonBuffer::download on empty buffer");
    if (src_offset > size_ || bytes > size_ - src_offset) {
        throw std::out_of_range("IonBuffer::download exceeds allocated ION size");
    }
    if (bytes == 0) return;
    if (mapped_ptr_ != nullptr) {
        invalidate(src_offset, bytes);
        std::memcpy(dst, static_cast<const uint8_t*>(mapped_ptr_) + src_offset, bytes);
        return;
    }
    bm_status_t st = bm_memcpy_d2s_partial_offset_u64(
        device_->handle, dst, as_bm_mem(mem_storage_),
        static_cast<unsigned long long>(bytes),
        static_cast<unsigned long long>(slab_offset_ + src_offset));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_memcpy_d2s_partial_offset_u64 failed: status=" + std::to_string(st));
    }
}

void IonBuffer::copy_from(const IonBuffer& src, size_t dst_offset, size_t src_offset, size_t bytes) {
    if (!valid() || !src.valid()) throw std::runtime_error("IonBuffer::copy_from on empty buffer");
    if (dst_offset > size_ || bytes > size_ - dst_offset || src_offset > src.size_ || bytes > src.size_ - src_offset) {
        throw std::out_of_range("IonBuffer::copy_from exceeds allocated ION size");
    }
    if (bytes == 0) return;
    bm_status_t st = bm_memcpy_d2d_byte_u64(
        device_->handle,
        as_bm_mem(mem_storage_), static_cast<unsigned long long>(slab_offset_ + dst_offset),
        as_bm_mem(src.mem_storage_), static_cast<unsigned long long>(src.slab_offset_ + src_offset),
        static_cast<unsigned long long>(bytes));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_memcpy_d2d_byte_u64 failed: status=" + std::to_string(st));
    }
    if (mapped_ptr_ != nullptr) {
        invalidate(dst_offset, bytes);
    }
}

void IonBuffer::zero() {
    zero_range(0, size_);
}

void IonBuffer::zero_range(size_t offset, size_t bytes) {
    if (!valid() || bytes == 0) return;
    if (offset > size_ || bytes > size_ - offset) {
        throw std::out_of_range("IonBuffer::zero_range exceeds allocated ION size");
    }
    // Drain in-flight NPU work before zeroing so device/CPU memset cannot race with
    // queued asynchronous launches accessing this ION buffer. Propagate sync failures
    // without touching device memory or clearing in-flight state.
    bm_status_t sst = BM_SUCCESS;
    if (!device_->sync_if_inflight_checked(&sst)) {
        throw std::runtime_error("bm_thread_sync_from_core(" +
                                 std::to_string(device_->sync_core_start) +
                                 ") failed before zero_range: status=" + std::to_string(sst));
    }
    if (mapped_ptr_ != nullptr && bytes <= 64ULL * 1024ULL * 1024ULL) {
        std::memset(static_cast<uint8_t*>(mapped_ptr_) + offset, 0, bytes);
        flush(offset, bytes);
        return;
    }
    // Chunked 256 MiB memset so > 4 GiB ION buffers never overflow 32-bit bm_device_mem_t size
    constexpr size_t kChunk = 256ULL * 1024ULL * 1024ULL;
    for (size_t done = 0; done < bytes; done += kChunk) {
        size_t len = std::min(kChunk, bytes - done);
        bm_device_mem_t slice = bm_mem_from_device(dev_addr_ + offset + done, static_cast<unsigned int>(len));
        bm_status_t st = bm_memset_device(device_->handle, 0, slice);
        if (st != BM_SUCCESS) {
            throw std::runtime_error("bm_memset_device failed: status=" + std::to_string(st));
        }
    }
    if (mapped_ptr_ != nullptr) {
        invalidate(offset, bytes);
    }
}

// ============================================================================
// UploadedCmdBuffer
// ============================================================================

void UploadedCmdBuffer::update_gdma(const MultiCoreCmdBuffer& cmd_buf) {
    if (cmd_buf.num_cores() != num_cores) {
        throw std::invalid_argument("UploadedCmdBuffer::update_gdma core count mismatch");
    }
    for (uint32_t c = 0; c < num_cores; ++c) {
        const auto& g = cmd_buf.core(c).gdma_bytes();
        if (g.size() != single_group[c].gdma_cmd_bytes) {
            throw std::invalid_argument("UploadedCmdBuffer::update_gdma byte size mismatch");
        }
        if (repeat_groups == 1) {
            gdma[c].upload(g.data(), g.size(), 0);
        } else {
            std::vector<uint8_t> rep;
            rep.reserve(g.size() * static_cast<size_t>(repeat_groups));
            for (int r = 0; r < repeat_groups; ++r) {
                rep.insert(rep.end(), g.begin(), g.end());
            }
            gdma[c].upload(rep.data(), rep.size(), 0);
        }
    }
}

void UploadedCmdBuffer::fill_request(MultiFullnetRequest& req, int active_groups) const {
    req.num_cores = num_cores;
    if (!groups[0].empty()) {
        int total_g = static_cast<int>(groups[0].size());
        int ng = (active_groups < 0) ? total_g : active_groups;
        if (ng <= 0 || ng > total_g) {
            throw std::invalid_argument("UploadedCmdBuffer::fill_request invalid active_groups");
        }
        for (uint32_t c = 0; c < num_cores; ++c) {
            req.bdc_cmd_addrs[c] = bdc[c].device_addr();
            req.gdma_cmd_addrs[c] = gdma[c].device_addr();
            req.cmd_groups[c].assign(groups[c].begin(), groups[c].begin() + ng);
        }
        return;
    }
    int ng = (active_groups < 0) ? repeat_groups : active_groups;
    if (ng <= 0 || ng > repeat_groups) {
        throw std::invalid_argument("UploadedCmdBuffer::fill_request invalid active_groups");
    }
    for (uint32_t c = 0; c < num_cores; ++c) {
        req.bdc_cmd_addrs[c] = bdc[c].device_addr();
        req.gdma_cmd_addrs[c] = gdma[c].device_addr();
        req.cmd_groups[c].assign(static_cast<size_t>(ng), single_group[c]);
    }
}

// ============================================================================
// BareRuntime
// ============================================================================

BareRuntime::BareRuntime(int dev_id, const std::string& fw_path, const CoreTopology& topo)
    : topo_(topo), dev_id_(dev_id), device_(std::make_shared<RuntimeDevice>()) {
    validate_core_topology(topo_);

    bm_handle_t h = nullptr;
    bm_status_t st = bm_dev_request(&h, dev_id);
    if (st != BM_SUCCESS || h == nullptr) {
        throw std::runtime_error("bm_dev_request(" + std::to_string(dev_id) +
                                 ") failed: status=" + std::to_string(st));
    }
    device_->handle = h;
    device_->dev_id = dev_id;
    device_->sync_core_start = static_cast<int>(topo_.core_start);

    struct bm_misc_info misc{};
    if (bm_get_misc_info(h, &misc) == BM_SUCCESS) {
        mode_ = (misc.pcie_soc_mode == 0) ? DeviceMode::PcieEp : DeviceMode::Soc;
        chip_id_ = misc.chipid;
        domain_bdf_ = misc.domain_bdf;
        device_->supports_mmap = (mode_ != DeviceMode::PcieEp);
    }

    // Discover available ION heaps (e.g. SoC heap 0 = TPU + heap 1 = VPP) and
    // resolve optional CV84X6_ION_HEAP_MASK override.
    unsigned int n_heaps = 0;
    if (bm_get_gmem_total_heap_num(h, &n_heaps) == BM_SUCCESS && n_heaps > 0) {
        total_heaps_ = std::min<uint32_t>(n_heaps, 31u);
    } else {
        total_heaps_ = 1u;
    }
    const uint32_t valid_mask = (total_heaps_ >= 31u) ? 0x7FFFFFFFu : ((1u << total_heaps_) - 1u);
    const auto env_mask = parse_ion_heap_mask_env();
    if (env_mask.has_value()) {
        explicit_heap_mask_ = true;
        ion_heap_mask_ = (*env_mask) & valid_mask;
        if (ion_heap_mask_ == 0u) {
            throw std::invalid_argument("CV84X6_ION_HEAP_MASK=" + std::to_string(*env_mask) +
                                        " selects no valid heap (total_heaps=" +
                                        std::to_string(total_heaps_) + ")");
        }
    } else {
        explicit_heap_mask_ = false;
        ion_heap_mask_ = valid_mask;
    }

    // Bind physical core affinity [core_start, core_start + num_cores) BEFORE d2d warmup
    // so even single-core d2d warmup executes strictly inside the assigned core slice and
    // never disturbs concurrent CV/BModel processes on other cores.
    st = bm_set_core_affinity(h, static_cast<int>(topo_.core_start),
                              static_cast<int>(topo_.num_cores));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_set_core_affinity(" + std::to_string(topo_.core_start) +
                                 ", " + std::to_string(topo_.num_cores) +
                                 ") failed: status=" + std::to_string(st));
    }

    // Safe firmware key-table initialization via official d2d path.
    // NEVER call tpu_kernel_load_module_file or tpu_kernel_unload_module on libfirmware_core.so!
    {
        IonBuffer tmp0 = alloc_ion(4096);
        IonBuffer tmp1 = alloc_ion(4096);
        st = bm_memcpy_d2d_byte_u64(h, as_bm_mem(tmp1.mem_storage_), 0,
                                    as_bm_mem(tmp0.mem_storage_), 0, 64);
        if (st == BM_SUCCESS) {
            st = bm_thread_sync_from_core(h, static_cast<int>(topo_.core_start));
        }
        if (st != BM_SUCCESS) {
            throw std::runtime_error("Safe d2d warmup failed: status=" + std::to_string(st));
        }
    }

    static constexpr const char kFwKey[] = "libfirmware_core.so";
    static constexpr size_t kFwKeyLen = sizeof(kFwKey) - 1; // 19
    static_assert(kFwKeyLen == 19, "libfirmware_core.so key length must be 19");

    tpu_kernel_module_t mod =
        tpu_kernel_load_module_file_key(h, fw_path.c_str(), kFwKey, kFwKeyLen);
    if (mod == nullptr) {
        throw std::runtime_error("tpu_kernel_load_module_file_key failed for: " + fw_path);
    }
    device_->module = mod;

    tpu_kernel_function_t fn = tpu_kernel_get_function(h, mod, "sg_api_multi_fullnet");
    if (fn <= 0) {
        throw std::runtime_error("tpu_kernel_get_function(sg_api_multi_fullnet) failed");
    }
    func_id_ = static_cast<int32_t>(fn);
    device_->init_sim_slice_hooks();
    device_->slab_pool_ready = true;
}

BareRuntime::~BareRuntime() {
    if (device_) {
        (void)device_->sync_if_inflight_checked();
    }
}

IonBuffer BareRuntime::alloc_ion(size_t bytes) {
    return alloc_ion_with_mask(bytes, ion_heap_mask_);
}

IonBuffer BareRuntime::alloc_ion_with_mask(size_t bytes, uint32_t heap_mask) {
    if (bytes == 0) {
        throw std::invalid_argument("alloc_ion size must be > 0");
    }
    // Align allocation to 4096 bytes for safe DMA access (full 64-bit size for > 4 GiB KV/weight buffers!)
    if (bytes > std::numeric_limits<size_t>::max() - 4095u) {
        throw std::overflow_error("alloc_ion aligned size overflow");
    }
    const size_t alloc_sz = align_up_sz(bytes, 4096u);
    const uint32_t valid_mask = (total_heaps_ >= 31u) ? 0x7FFFFFFFu : ((1u << total_heaps_) - 1u);
    const uint32_t eff_mask = (heap_mask == 0u ? ion_heap_mask_ : heap_mask) & valid_mask;
    if (eff_mask == 0u) {
        throw std::invalid_argument("alloc_ion_with_mask: empty effective heap mask");
    }

    if (!device_->supports_mmap && device_->slab_pool_ready && alloc_sz <= kIonSlabMaxAllocBytes) {
        // Fast path: carve a 4 KiB-aligned slice from an existing slab chunk matching eff_mask
        // (preferring lowest heap_id first, then best-fit free range).
        {
            std::lock_guard<std::mutex> lk(device_->slab_mu);
            std::shared_ptr<IonSlabChunk> best_chunk;
            size_t best_range_idx = 0;
            size_t best_range_sz = std::numeric_limits<size_t>::max();
            int best_heap = std::numeric_limits<int>::max();

            for (const auto& chunk : device_->slab_chunks) {
                if (!chunk || chunk->capacity < alloc_sz) continue;
                const uint32_t hbit = (chunk->heap_id >= 0 && chunk->heap_id < 31)
                                          ? (1u << static_cast<uint32_t>(chunk->heap_id))
                                          : 0u;
                if ((eff_mask & hbit) == 0u) continue;
                if (chunk->heap_id > best_heap) continue;
                for (size_t i = 0; i < chunk->free_ranges.size(); ++i) {
                    const auto& r = chunk->free_ranges[i];
                    if (r.size < alloc_sz) continue;
                    if (chunk->heap_id < best_heap || r.size < best_range_sz) {
                        best_chunk = chunk;
                        best_range_idx = i;
                        best_range_sz = r.size;
                        best_heap = chunk->heap_id;
                    }
                }
            }

            if (best_chunk) {
                // Pre-reserve free_ranges and quarantined_ranges BEFORE mutating chunk state
                // so future noexcept release/quarantine never allocates or calls std::terminate.
                const size_t next_live = best_chunk->live_slices + 1u;
                const size_t req_free_cap = best_chunk->free_ranges.size() + next_live + 2u;
                const size_t req_quar_cap = best_chunk->quarantined_ranges.size() + next_live + 2u;
                if (best_chunk->free_ranges.capacity() < req_free_cap) {
                    best_chunk->free_ranges.reserve(req_free_cap);
                }
                if (best_chunk->quarantined_ranges.capacity() < req_quar_cap) {
                    best_chunk->quarantined_ranges.reserve(req_quar_cap);
                }

                auto& r = best_chunk->free_ranges[best_range_idx];
                const size_t slice_off = r.offset;
                if (r.size == alloc_sz) {
                    best_chunk->free_ranges.erase(best_chunk->free_ranges.begin() +
                                                  static_cast<std::ptrdiff_t>(best_range_idx));
                } else {
                    r.offset += alloc_sz;
                    r.size -= alloc_sz;
                }
                best_chunk->used_bytes += alloc_sz;
                best_chunk->live_slices = next_live;

                IonBuffer buf;
                buf.device_ = device_;
                buf.slab_chunk_ = best_chunk;
                buf.slab_offset_ = slice_off;
                buf.size_ = alloc_sz;
                buf.heap_id_ = best_chunk->heap_id;
                buf.dev_addr_ = best_chunk->base_addr + static_cast<uint64_t>(slice_off);
                std::memcpy(buf.mem_storage_, &best_chunk->mem, sizeof(best_chunk->mem));
                device_->notify_sim_slice_alloc(buf.dev_addr_, alloc_sz);
                return buf;
            }
        }

        // No existing slab chunk had space: allocate a fresh 32 MiB backing slab chunk.
        // On tight DDR where 32 MiB cannot be allocated, gracefully fall back to direct alloc_sz.
        struct RawIonGuard {
            bm_handle_t handle = nullptr;
            bm_device_mem_u64_t mem{};
            bool active = false;
            ~RawIonGuard() noexcept {
                if (active && handle) bm_free_device_u64(handle, mem);
            }
            void release() noexcept { active = false; }
        };

        bm_device_mem_u64_t slab_mem{};
        int slab_heap = 0;
        const bm_status_t slab_st = alloc_raw_ion(
            device_->handle, total_heaps_, ion_heap_mask_, explicit_heap_mask_,
            kIonSlabChunkBytes, heap_mask, slab_mem, slab_heap);
        if (slab_st == BM_SUCCESS) {
            RawIonGuard slab_guard{device_->handle, slab_mem, true};
            auto chunk = std::make_shared<IonSlabChunk>();
            chunk->mem = slab_mem;
            chunk->base_addr = static_cast<uint64_t>(bm_mem_get_device_addr_u64(slab_mem));
            chunk->capacity = kIonSlabChunkBytes;
            chunk->used_bytes = alloc_sz;
            chunk->live_slices = 1u;
            chunk->heap_id = slab_heap;
            chunk->free_ranges.reserve(4u);
            chunk->quarantined_ranges.reserve(4u);
            if (kIonSlabChunkBytes > alloc_sz) {
                chunk->free_ranges.push_back(IonSlabRange{alloc_sz, kIonSlabChunkBytes - alloc_sz});
            }
            {
                std::lock_guard<std::mutex> lk(device_->slab_mu);
                device_->slab_chunks.push_back(chunk);
            }
            slab_guard.release();

            IonBuffer buf;
            buf.device_ = device_;
            buf.slab_chunk_ = std::move(chunk);
            buf.slab_offset_ = 0;
            buf.size_ = alloc_sz;
            buf.heap_id_ = slab_heap;
            buf.dev_addr_ = static_cast<uint64_t>(bm_mem_get_device_addr_u64(slab_mem));
            std::memcpy(buf.mem_storage_, &slab_mem, sizeof(slab_mem));
            device_->notify_sim_slice_alloc(buf.dev_addr_, alloc_sz);
            return buf;
        }
    }

    struct StandaloneIonGuard {
        bm_handle_t handle = nullptr;
        bm_device_mem_u64_t mem{};
        bool active = false;
        ~StandaloneIonGuard() noexcept {
            if (active && handle) bm_free_device_u64(handle, mem);
        }
        void release() noexcept { active = false; }
    };

    IonBuffer buf;
    bm_device_mem_u64_t mem{};
    int chosen_heap = 0;
    const bm_status_t st = alloc_raw_ion(
        device_->handle, total_heaps_, ion_heap_mask_, explicit_heap_mask_,
        alloc_sz, heap_mask, mem, chosen_heap);
    if (st != BM_SUCCESS) {
        throw std::runtime_error("ION alloc (" + std::to_string(alloc_sz) +
                                 " B, heap_mask=" + std::to_string(heap_mask) +
                                 ") failed: status=" + std::to_string(st));
    }
    StandaloneIonGuard mem_guard{device_->handle, mem, true};
    {
        std::lock_guard<std::mutex> lk(device_->slab_mu);
        const size_t next_live = device_->live_standalone_allocs + 1u;
        const size_t req_cap = device_->quarantined_standalone.size() + next_live + 1u;
        if (device_->quarantined_standalone.capacity() < req_cap) {
            device_->quarantined_standalone.reserve(req_cap);
        }
        device_->live_standalone_allocs = next_live;
    }
    mem_guard.release();
    buf.device_ = device_;
    buf.size_ = alloc_sz;
    buf.heap_id_ = chosen_heap;
    buf.dev_addr_ = static_cast<uint64_t>(bm_mem_get_device_addr_u64(mem));
    std::memcpy(buf.mem_storage_, &mem, sizeof(mem));
    return buf;
}

UploadedCmdBuffer BareRuntime::upload_cmd_buffer(const MultiCoreCmdBuffer& cmd_buf,
                                                 int repeat_groups) {
    if (repeat_groups <= 0) {
        throw std::invalid_argument("repeat_groups must be > 0");
    }
    if (cmd_buf.num_cores() != topo_.num_cores) {
        throw std::invalid_argument("upload_cmd_buffer core count mismatch: cmd=" +
                                    std::to_string(cmd_buf.num_cores()) + " runtime=" +
                                    std::to_string(topo_.num_cores));
    }
    UploadedCmdBuffer up;
    up.num_cores = topo_.num_cores;
    up.repeat_groups = repeat_groups;
    for (uint32_t c = 0; c < topo_.num_cores; ++c) {
        const auto& bdc = cmd_buf.core(c).bdc_bytes();
        const auto& gdma = cmd_buf.core(c).gdma_bytes();
        up.single_group[c] = CmdGroupDesc{
            static_cast<int32_t>(cmd_buf.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd_buf.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(bdc.size()),
            static_cast<uint32_t>(gdma.size()),
        };

        if (repeat_groups == 1) {
            up.bdc[c] = alloc_ion(bdc.size());
            up.gdma[c] = alloc_ion(gdma.size());
            up.bdc[c].upload(bdc.data(), bdc.size());
            up.gdma[c].upload(gdma.data(), gdma.size());
            continue;
        }
        std::vector<uint8_t> bdc_rep;
        std::vector<uint8_t> gdma_rep;
        bdc_rep.reserve(bdc.size() * static_cast<size_t>(repeat_groups));
        gdma_rep.reserve(gdma.size() * static_cast<size_t>(repeat_groups));
        for (int r = 0; r < repeat_groups; ++r) {
            bdc_rep.insert(bdc_rep.end(), bdc.begin(), bdc.end());
            gdma_rep.insert(gdma_rep.end(), gdma.begin(), gdma.end());
        }
        up.bdc[c] = alloc_ion(bdc_rep.size());
        up.gdma[c] = alloc_ion(gdma_rep.size());
        up.bdc[c].upload(bdc_rep.data(), bdc_rep.size());
        up.gdma[c].upload(gdma_rep.data(), gdma_rep.size());
    }
    return up;
}

UploadedCmdBuffer BareRuntime::upload_cmd_groups(
    const std::vector<const MultiCoreCmdBuffer*>& cmd_list) {
    if (cmd_list.empty()) {
        throw std::invalid_argument("upload_cmd_groups: cmd_list cannot be empty");
    }
    for (const auto* cmd : cmd_list) {
        if (!cmd || cmd->num_cores() != topo_.num_cores) {
            throw std::invalid_argument("upload_cmd_groups core count mismatch with BareRuntime");
        }
    }
    UploadedCmdBuffer up;
    up.num_cores = topo_.num_cores;
    up.repeat_groups = static_cast<int>(cmd_list.size());
    for (uint32_t c = 0; c < topo_.num_cores; ++c) {
        size_t total_bdc = 0;
        size_t total_gdma = 0;
        up.groups[c].reserve(cmd_list.size());
        for (const auto* cmd : cmd_list) {
            const auto& bdc = cmd->core(c).bdc_bytes();
            const auto& gdma = cmd->core(c).gdma_bytes();
            up.groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd->core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd->core(c).gdma_cmd_count()),
                static_cast<uint32_t>(bdc.size()),
                static_cast<uint32_t>(gdma.size()),
            });
            total_bdc += bdc.size();
            total_gdma += gdma.size();
        }
        std::vector<uint8_t> bdc_cat;
        std::vector<uint8_t> gdma_cat;
        bdc_cat.reserve(total_bdc);
        gdma_cat.reserve(total_gdma);
        for (const auto* cmd : cmd_list) {
            const auto& bdc = cmd->core(c).bdc_bytes();
            const auto& gdma = cmd->core(c).gdma_bytes();
            bdc_cat.insert(bdc_cat.end(), bdc.begin(), bdc.end());
            gdma_cat.insert(gdma_cat.end(), gdma.begin(), gdma.end());
        }
        up.bdc[c] = alloc_ion(bdc_cat.size());
        up.gdma[c] = alloc_ion(gdma_cat.size());
        up.bdc[c].upload(bdc_cat.data(), bdc_cat.size());
        up.gdma[c].upload(gdma_cat.data(), gdma_cat.size());
    }
    return up;
}

void BareRuntime::prepare_launch(const MultiFullnetRequest& req, PreparedLaunch& out) const {
    if (req.num_cores != topo_.num_cores) {
        throw std::invalid_argument("prepare_launch MultiFullnetRequest num_cores mismatch: req=" +
                                    std::to_string(req.num_cores) + " runtime=" +
                                    std::to_string(topo_.num_cores));
    }
    out.num_cores = req.num_cores;
    build_multi_fullnet_payload_into(req, out.fullnet_payload);
    out.fullnet_per_core_sz = out.fullnet_payload.size() / req.num_cores;
}

void BareRuntime::launch_locked_async(int32_t fn_id, const void* args, size_t size) {
    // Waterline throttle: keep in-flight depth strictly < MBOX_DEPTH (16) to avoid driver sleep stalls.
    if (device_->inflight.load(std::memory_order_relaxed) >= kMaxInflight) {
        bm_status_t sst = bm_thread_sync_from_core(
            device_->handle, static_cast<int>(topo_.core_start));
        if (sst != BM_SUCCESS) {
            throw std::runtime_error("bm_thread_sync_from_core(" +
                                     std::to_string(topo_.core_start) +
                                     ") failed: status=" + std::to_string(sst));
        }
        device_->inflight.store(0u, std::memory_order_release);
        device_->reclaim_quarantined_noexcept();
    }
    bm_status_t st = tpu_kernel_launch_from_multi_cores(
        device_->handle,
        static_cast<tpu_kernel_function_t>(fn_id),
        const_cast<void*>(args),
        size,
        /*group_num=*/1,
        /*block_num=*/static_cast<int>(topo_.num_cores));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("tpu_kernel_launch_from_multi_cores failed: status=" +
                                 std::to_string(st));
    }
    device_->inflight.fetch_add(1u, std::memory_order_release);
}

void BareRuntime::launch_raw_async(int32_t fn_id, const void* args, size_t size) {
    if (args == nullptr || size == 0 || size > kMaxMultiFullnetPayloadBytes) {
        throw std::invalid_argument("Invalid TPU kernel launch payload size: " +
                                    std::to_string(size));
    }
    std::lock_guard<std::mutex> lk(device_->submit_mu);
    launch_locked_async(fn_id, args, size);
}

void BareRuntime::launch_async(const std::vector<uint8_t>& payload) {
    if (payload.empty() || payload.size() > kMaxMultiFullnetPayloadBytes) {
        throw std::invalid_argument("Invalid MULTI_FULLNET payload size: " +
                                    std::to_string(payload.size()));
    }
    launch_raw_async(func_id_, payload.data(), payload.size());
}

void BareRuntime::launch_async(const PreparedLaunch& prepared) {
    if (prepared.empty() || prepared.num_cores != topo_.num_cores) {
        throw std::invalid_argument("Invalid PreparedLaunch for current BareRuntime topology");
    }
    launch_raw_async(func_id_, prepared.fullnet_payload.data(), prepared.fullnet_payload.size());
}

void BareRuntime::launch_async(const MultiFullnetRequest& req) {
    if (req.num_cores != topo_.num_cores) {
        throw std::invalid_argument("launch_async MultiFullnetRequest num_cores mismatch: req=" +
                                    std::to_string(req.num_cores) + " runtime=" +
                                    std::to_string(topo_.num_cores));
    }
    // Zero-heap-allocation path: serialize directly into launch_scratch_ under submit_mu.
    std::lock_guard<std::mutex> lk(device_->submit_mu);
    build_multi_fullnet_payload_into(req, launch_scratch_);
    launch_locked_async(func_id_, launch_scratch_.data(), launch_scratch_.size());
}

void BareRuntime::sync() {
    std::lock_guard<std::mutex> lk(device_->submit_mu);
    bm_status_t st = bm_thread_sync_from_core(
        device_->handle, static_cast<int>(topo_.core_start));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_thread_sync_from_core(" + std::to_string(topo_.core_start) +
                                 ") failed: status=" + std::to_string(st));
    }
    device_->inflight.store(0u, std::memory_order_release);
    device_->reclaim_quarantined_noexcept();
}

void BareRuntime::sync_all() {
    // Never use global bm_thread_sync(0) on hot path; CV84X6 BMDEV_THREAD_SYNC_API
    // completes all in-flight APIs for this thread via core_start_.
    sync();
}

void BareRuntime::sync_if_inflight() {
    if (!has_inflight()) return;
    sync();
}

bool BareRuntime::has_inflight() const noexcept {
    return device_ && device_->inflight.load(std::memory_order_acquire) > 0u;
}

uint32_t BareRuntime::inflight_count() const noexcept {
    return device_ ? device_->inflight.load(std::memory_order_acquire) : 0u;
}

void BareRuntime::launch_sync(const PreparedLaunch& prepared) {
    launch_async(prepared);
    sync();
}

void BareRuntime::launch_sync(const MultiFullnetRequest& req) {
    launch_async(req);
    sync();
}

bool BareRuntime::query_ion_heaps(std::vector<IonHeapStat>& out_heaps) const {
    return query_handle_ion_heaps(device_->handle, ion_heap_mask_, out_heaps);
}

bool BareRuntime::query_ion_memory(size_t& free_bytes, size_t& total_bytes) const {
    std::vector<IonHeapStat> heaps;
    if (!query_ion_heaps(heaps)) {
        return false;
    }
    size_t sum_free = 0;
    size_t sum_total = 0;
    for (const auto& hp : heaps) {
        sum_free += hp.avail_bytes;
        sum_total += hp.total_bytes;
    }
    total_bytes = sum_total;
    free_bytes = sum_free;
    return true;
}

// ============================================================================
// DeviceLink & MultiDeviceGroup
// ============================================================================

void bf16_add_inplace(uint16_t* dst, const uint16_t* src, size_t n_elems) noexcept {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n_elems; i += 8u) {
        const uint16x8_t a16 = vld1q_u16(dst + i);
        const uint16x8_t b16 = vld1q_u16(src + i);
        const float32x4_t a_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a16), 16));
        const float32x4_t b_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b16), 16));
        const float32x4_t a_hi = vreinterpretq_f32_u32(vshll_high_n_u16(a16, 16));
        const float32x4_t b_hi = vreinterpretq_f32_u32(vshll_high_n_u16(b16, 16));
        const uint16x4_t r_lo = detail::round_bf16(vaddq_f32(a_lo, b_lo));
        const uint16x4_t r_hi = detail::round_bf16(vaddq_f32(a_hi, b_hi));
        vst1q_u16(dst + i, vcombine_u16(r_lo, r_hi));
    }
#endif
    for (; i < n_elems; ++i) {
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

namespace {

void bf16_add_into(uint16_t* dst, const uint16_t* a, const uint16_t* b, size_t n_elems) noexcept {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n_elems; i += 8u) {
        const uint16x8_t a16 = vld1q_u16(a + i);
        const uint16x8_t b16 = vld1q_u16(b + i);
        const float32x4_t a_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a16), 16));
        const float32x4_t b_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b16), 16));
        const float32x4_t a_hi = vreinterpretq_f32_u32(vshll_high_n_u16(a16, 16));
        const float32x4_t b_hi = vreinterpretq_f32_u32(vshll_high_n_u16(b16, 16));
        const uint16x4_t r_lo = detail::round_bf16(vaddq_f32(a_lo, b_lo));
        const uint16x4_t r_hi = detail::round_bf16(vaddq_f32(a_hi, b_hi));
        vst1q_u16(dst + i, vcombine_u16(r_lo, r_hi));
    }
#endif
    for (; i < n_elems; ++i) {
        dst[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
}

void validate_copy_bounds(const IonBuffer& dst, size_t dst_off,
                          const IonBuffer& src, size_t src_off,
                          size_t bytes) {
    if (!dst.valid() || !src.valid()) {
        throw std::runtime_error("DeviceLink::copy_d2d on invalid IonBuffer");
    }
    if (dst_off > dst.size() || bytes > dst.size() - dst_off ||
        src_off > src.size() || bytes > src.size() - src_off) {
        throw std::out_of_range("DeviceLink::copy_d2d range exceeds IonBuffer size");
    }
}

} // namespace

DeviceLink::DeviceLink(bool force_host_xfer) : force_host_xfer_(force_host_xfer) {}

TransferPath DeviceLink::copy_d2d(IonBuffer& dst, size_t dst_off,
                                  IonBuffer& src, size_t src_off,
                                  size_t bytes) {
    validate_copy_bounds(dst, dst_off, src, src_off, bytes);
    const TransferPath path = select_transfer_path(
        src.dev_id(), src.supports_mmap(), dst.dev_id(), dst.supports_mmap(), force_host_xfer());
    if (bytes == 0) return path;

    if (path == TransferPath::SameDeviceD2d) {
        dst.copy_from(src, dst_off, src_off, bytes);
        stats_.d2d_copies.fetch_add(1u, std::memory_order_relaxed);
        stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
        return TransferPath::SameDeviceD2d;
    }

    if (path == TransferPath::DirectMmapDma) {
        // Fast path: reuse mmap virtual address of whichever endpoint supports ION mmap
        // directly in the peer's bm_memcpy_s2d / bm_memcpy_d2s (zero Host bounce).
        if (src.supports_mmap()) {
            void* smap = src.map();
            if (smap != nullptr) {
                src.invalidate(src_off, bytes);
                dst.upload(static_cast<const uint8_t*>(smap) + src_off, bytes, dst_off);
                stats_.direct_copies.fetch_add(1u, std::memory_order_relaxed);
                stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
                return TransferPath::DirectMmapDma;
            }
        }
        if (dst.supports_mmap()) {
            void* dmap = dst.map();
            if (dmap != nullptr) {
                src.download(static_cast<uint8_t*>(dmap) + dst_off, bytes, src_off);
                dst.flush(dst_off, bytes);
                stats_.direct_copies.fetch_add(1u, std::memory_order_relaxed);
                stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
                return TransferPath::DirectMmapDma;
            }
        }
    }

    // Generic Host-staging path (pure 2x/Nx PCIe EP or CV84X6_FORCE_HOST_XFER=1).
    // Strictly bounded staging memory (<= 2x kStagingChunkBytes) to prevent Host RAM OOM.
    std::lock_guard<std::mutex> lk(staging_mu_);
    const size_t chunk = std::min(bytes, kStagingChunkBytes);
    if (staging_a_.size() < chunk) staging_a_.resize(chunk);
    if (bytes <= kStagingChunkBytes) {
        src.download(staging_a_.data(), bytes, src_off);
        dst.upload(staging_a_.data(), bytes, dst_off);
    } else {
        if (staging_b_.size() < chunk) staging_b_.resize(chunk);
        uint8_t* bufs[2] = {staging_a_.data(), staging_b_.data()};
        size_t cur_idx = 0;
        size_t first_len = std::min(chunk, bytes);
        src.download(bufs[cur_idx], first_len, src_off);
        size_t up_off = 0;
        size_t down_off = first_len;
        while (up_off < bytes) {
            const size_t up_len = std::min(chunk, bytes - up_off);
            const size_t next_idx = cur_idx ^ 1u;
            const size_t down_len = (down_off < bytes) ? std::min(chunk, bytes - down_off) : 0u;
            std::exception_ptr dl_err;
            std::thread dl_thr;
            if (down_len > 0) {
                dl_thr = std::thread([&]() {
                    try {
                        src.download(bufs[next_idx], down_len, src_off + down_off);
                    } catch (...) {
                        dl_err = std::current_exception();
                    }
                });
            }
            std::exception_ptr up_err;
            try {
                dst.upload(bufs[cur_idx], up_len, dst_off + up_off);
            } catch (...) {
                up_err = std::current_exception();
            }
            if (dl_thr.joinable()) dl_thr.join();
            if (up_err) std::rethrow_exception(up_err);
            if (dl_err) std::rethrow_exception(dl_err);
            up_off += up_len;
            down_off += down_len;
            cur_idx = next_idx;
        }
    }
    stats_.host_copies.fetch_add(1u, std::memory_order_relaxed);
    stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
    return TransferPath::HostStaging;
}

TransferPath DeviceLink::copy_d2d(IonBuffer& dst, size_t dst_off,
                                  const IonBuffer& src, size_t src_off,
                                  size_t bytes) {
    validate_copy_bounds(dst, dst_off, src, src_off, bytes);
    const bool src_has_mmap = src.supports_mmap() && src.mapped_ptr() != nullptr;
    const TransferPath path = select_transfer_path(
        src.dev_id(), src_has_mmap, dst.dev_id(), dst.supports_mmap(), force_host_xfer());
    if (bytes == 0) return path;

    if (path == TransferPath::SameDeviceD2d) {
        dst.copy_from(src, dst_off, src_off, bytes);
        stats_.d2d_copies.fetch_add(1u, std::memory_order_relaxed);
        stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
        return TransferPath::SameDeviceD2d;
    }

    if (path == TransferPath::DirectMmapDma) {
        if (src_has_mmap) {
            src.invalidate(src_off, bytes);
            dst.upload(static_cast<const uint8_t*>(src.mapped_ptr()) + src_off, bytes, dst_off);
            stats_.direct_copies.fetch_add(1u, std::memory_order_relaxed);
            stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
            return TransferPath::DirectMmapDma;
        }
        if (dst.supports_mmap()) {
            void* dmap = dst.map();
            if (dmap != nullptr) {
                src.download(static_cast<uint8_t*>(dmap) + dst_off, bytes, src_off);
                dst.flush(dst_off, bytes);
                stats_.direct_copies.fetch_add(1u, std::memory_order_relaxed);
                stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
                return TransferPath::DirectMmapDma;
            }
        }
    }

    std::lock_guard<std::mutex> lk(staging_mu_);
    const size_t chunk = std::min(bytes, kStagingChunkBytes);
    if (staging_a_.size() < chunk) staging_a_.resize(chunk);
    for (size_t done = 0; done < bytes; done += chunk) {
        const size_t cur = std::min(chunk, bytes - done);
        src.download(staging_a_.data(), cur, src_off + done);
        dst.upload(staging_a_.data(), cur, dst_off + done);
    }
    stats_.host_copies.fetch_add(1u, std::memory_order_relaxed);
    stats_.bytes_transferred.fetch_add(bytes, std::memory_order_relaxed);
    return TransferPath::HostStaging;
}

TransferPath DeviceLink::allreduce_bf16_sum(IonBuffer* const* bufs,
                                            const size_t* offs,
                                            size_t n_devs,
                                            size_t n_elems) {
    if (n_devs <= 1u || n_elems == 0u) return TransferPath::SameDeviceD2d;
    if (!bufs || !offs) {
        throw std::invalid_argument("DeviceLink::allreduce_bf16_sum null pointer argument");
    }
    if (n_elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
        throw std::overflow_error("DeviceLink::allreduce_bf16_sum byte count overflow");
    }
    const size_t total_bytes = n_elems * sizeof(uint16_t);
    for (size_t r = 0; r < n_devs; ++r) {
        if (!bufs[r] || !bufs[r]->valid()) {
            throw std::runtime_error("DeviceLink::allreduce_bf16_sum invalid IonBuffer at rank " +
                                     std::to_string(r));
        }
        if (offs[r] > bufs[r]->size() || total_bytes > bufs[r]->size() - offs[r]) {
            throw std::out_of_range("DeviceLink::allreduce_bf16_sum exceeds IonBuffer at rank " +
                                    std::to_string(r));
        }
    }

    std::lock_guard<std::mutex> lk(staging_mu_);

    // Reuse a persistent 4-worker pool for parallel NEON BF16 reduction on large Prefill payloads.
    static detail::WorkerPool ar_pool;
    auto parallel_bf16_add = [&](uint16_t* dst, const uint16_t* src, size_t n, bool in_place) {
        if (n >= 32768u) {
            ar_pool.parallel_for(n, 8192u, [&](size_t b, size_t e) {
                if (in_place) {
                    bf16_add_inplace(dst + b, src + b, e - b);
                } else {
                    bf16_add_into(dst + b, src + b, dst + b, e - b);
                }
            }, 4u);
        } else if (in_place) {
            bf16_add_inplace(dst, src, n);
        } else {
            bf16_add_into(dst, src, dst, n);
        }
    };

    // Fast path for N == 2 when one endpoint supports ION mmap and Host staging is not forced:
    // Single-shot DMA + 4-core NEON reduction up to 2 MiB (zero per-tile thread creation).
    constexpr size_t kFastDirectElems = 1048576u; // 2 MiB
    if (n_devs == 2u && !force_host_xfer() &&
        (bufs[0]->supports_mmap() || bufs[1]->supports_mmap())) {
        const size_t m_rank = bufs[0]->supports_mmap() ? 0u : 1u;
        const size_t p_rank = m_rank ^ 1u;
        void* m_ptr_raw = bufs[m_rank]->map();
        // Byte offsets need not be BF16-aligned. Stage those copies instead of
        // dereferencing an unaligned uint16_t pointer on the mapped endpoint.
        if (m_ptr_raw && (reinterpret_cast<uintptr_t>(m_ptr_raw) + offs[m_rank]) % alignof(uint16_t) == 0) {
            auto* m_base = reinterpret_cast<uint16_t*>(
                static_cast<uint8_t*>(m_ptr_raw) + offs[m_rank]);
            if (ar_staging_.size() < 2u) ar_staging_.resize(2u);
            const size_t tile = std::min(n_elems, kFastDirectElems);
            if (ar_staging_[0].size() < tile) ar_staging_[0].resize(tile);

            if (n_elems <= kFastDirectElems) {
                bufs[p_rank]->download(ar_staging_[0].data(), total_bytes, offs[p_rank]);
                bufs[m_rank]->invalidate(offs[m_rank], total_bytes);
                parallel_bf16_add(m_base, ar_staging_[0].data(), n_elems, m_rank == 0u);
                bufs[m_rank]->flush(offs[m_rank], total_bytes);
                bufs[p_rank]->upload(m_base, total_bytes, offs[p_rank]);
            } else {
                bufs[m_rank]->invalidate(offs[m_rank], total_bytes);
                for (size_t done = 0; done < n_elems; done += tile) {
                    const size_t cur_len = std::min(tile, n_elems - done);
                    const size_t cur_b = cur_len * sizeof(uint16_t);
                    const size_t byte_off = done * sizeof(uint16_t);
                    bufs[p_rank]->download(ar_staging_[0].data(), cur_b, offs[p_rank] + byte_off);
                    parallel_bf16_add(m_base + done, ar_staging_[0].data(), cur_len, m_rank == 0u);
                    bufs[m_rank]->flush(offs[m_rank] + byte_off, cur_b);
                    bufs[p_rank]->upload(m_base + done, cur_b, offs[p_rank] + byte_off);
                }
            }
            stats_.allreduces.fetch_add(1u, std::memory_order_relaxed);
            stats_.direct_copies.fetch_add(2u, std::memory_order_relaxed);
            stats_.bytes_transferred.fetch_add(total_bytes * 2u, std::memory_order_relaxed);
            return TransferPath::DirectMmapDma;
        }
    }

    // Generic N-device Host-staging AllReduce (pure 2x/Nx PCIe EP or CV84X6_FORCE_HOST_XFER=1).
    // Bounded per-tile staging + parallel d2s / deterministic rank-ordered sum / parallel s2d.
    if (ar_staging_.size() < n_devs) ar_staging_.resize(n_devs);
    const size_t tile = std::min(n_elems, kAllReduceChunkElems);
    for (size_t r = 0; r < n_devs; ++r) {
        if (ar_staging_[r].size() < tile) ar_staging_[r].resize(tile);
    }

    // Reuse the bookkeeping for both DMA phases and every tile. Rank 0 stays
    // on the caller. Even a partial thread start must join before unwinding.
    std::vector<std::exception_ptr> errors(n_devs);
    std::vector<std::thread> workers;
    workers.reserve(n_devs - 1u);
    auto transfer_all = [&](auto transfer) {
        auto invoke = [&](size_t rank) {
            try {
                transfer(rank);
            } catch (...) {
                errors[rank] = std::current_exception();
            }
        };
        workers.clear();
        try {
            for (size_t r = 1u; r < n_devs; ++r) workers.emplace_back(invoke, r);
            invoke(0);
        } catch (...) {
            errors[0] = std::current_exception();
        }
        for (auto& worker : workers) worker.join();
        for (const auto& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    };

    for (size_t off_e = 0; off_e < n_elems; off_e += tile) {
        const size_t cur_e = std::min(tile, n_elems - off_e);
        const size_t cur_b = cur_e * sizeof(uint16_t);
        const size_t byte_off = off_e * sizeof(uint16_t);

        transfer_all([&](size_t r) {
            bufs[r]->download(ar_staging_[r].data(), cur_b, offs[r] + byte_off);
        });

        // Deterministic left-to-right FP32-accumulated BF16 reduction (rank 0 + rank 1 + ... + rank N-1)
        for (size_t r = 1u; r < n_devs; ++r) {
            bf16_add_inplace(ar_staging_[0].data(), ar_staging_[r].data(), cur_e);
        }

        transfer_all([&](size_t r) {
            bufs[r]->upload(ar_staging_[0].data(), cur_b, offs[r] + byte_off);
        });
    }

    stats_.allreduces.fetch_add(1u, std::memory_order_relaxed);
    stats_.host_copies.fetch_add(n_devs * 2u, std::memory_order_relaxed);
    stats_.bytes_transferred.fetch_add(total_bytes * n_devs * 2u, std::memory_order_relaxed);
    return TransferPath::HostStaging;
}

namespace {

C2cTopologyStatus probe_c2c_topology(const std::vector<BareRuntime*>& runtimes,
                                     bool force_host_xfer) {
    C2cTopologyStatus out;
    C2cAllReduceMode mode = C2cAllReduceMode::Auto;
    try {
        mode = parse_c2c_allreduce_env();
    } catch (const std::exception& e) {
        out.reason = e.what();
        return out;
    }
    if (mode == C2cAllReduceMode::ForceOff) {
        out.reason = "disabled by CV84X6_C2C_ALLREDUCE=0";
        return out;
    }
    if (force_host_xfer) {
        out.reason = "disabled by CV84X6_FORCE_HOST_XFER=1";
        return out;
    }
    const size_t n_ranks = runtimes.size();
    if (n_ranks != 2u && n_ranks != 4u) {
        out.reason = "hardware C2C AllReduce requires 2 or 4 devices";
        return out;
    }
    std::vector<int> dev_ids;
    dev_ids.reserve(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!runtimes[r] || runtimes[r]->num_cores() != kCoreNum || runtimes[r]->core_start() != 0u) {
            out.reason = "hardware C2C AllReduce requires 4-core full-chip topology on all devices";
            return out;
        }
        dev_ids.push_back(runtimes[r]->dev_id());
    }
    if (dev_ids[0] < 0) {
        out.reason = "hardware C2C AllReduce requires non-negative device ids";
        return out;
    }
    for (size_t r = 1u; r < n_ranks; ++r) {
        if (dev_ids[r] != dev_ids[r - 1u] + 1) {
            out.reason = "hardware C2C AllReduce requires contiguous ascending device group";
            return out;
        }
    }

#if !defined(__linux__)
    out.reason = "hardware C2C probe only supported on Linux";
    return out;
#else
    const char* ini_dir_env = std::getenv("TPU_C2C_INI_DIR");
    const std::string ini_dir = (ini_dir_env && ini_dir_env[0] != '\0')
                                    ? std::string(ini_dir_env)
                                    : std::string("/etc/sophon/c2c");
    for (int d : dev_ids) {
        const std::string ini_path = ini_dir + "/chip" + std::to_string(d) + ".ini";
        if (::access(ini_path.c_str(), R_OK) != 0) {
            out.reason = "C2C topology INI files not readable in " + ini_dir;
            return out;
        }
    }

    // Dynamic backend plugins are loaded with RTLD_LOCAL by upstream llama.cpp, so
    // DT_NEEDED libbmlib.so.0 resides in a local scope invisible to dlsym(RTLD_DEFAULT).
    // Probe the already-loaded libbmlib handle first via RTLD_NOLOAD, then fall back
    // to RTLD_DEFAULT for statically linked binaries and host unit tests.
    struct DlHandleGuard {
        void* handle = nullptr;
        ~DlHandleGuard() {
            if (handle) ::dlclose(handle);
        }
    };
    DlHandleGuard dl;
    dl.handle = ::dlopen("libbmlib.so.0", RTLD_LAZY | RTLD_NOLOAD);
    if (!dl.handle) {
        dl.handle = ::dlopen("libbmlib.so", RTLD_LAZY | RTLD_NOLOAD);
    }
    void* scope = dl.handle ? dl.handle : RTLD_DEFAULT;

    using FnSetupTopology = int (*)();
    using FnGetTopologyV2 = int (*)(C2cPortInfoV2Abi**);
    FnSetupTopology fn_setup = nullptr;
    FnGetTopologyV2 fn_get_v2 = nullptr;
    void* sym_setup = ::dlsym(scope, "tpuRtSetupTopology");
    void* sym_get_v2 = ::dlsym(scope, "tpuRtGetTopologyV2");
    static_assert(sizeof(fn_setup) == sizeof(sym_setup), "function pointer size mismatch");
    static_assert(sizeof(fn_get_v2) == sizeof(sym_get_v2), "function pointer size mismatch");
    std::memcpy(&fn_setup, &sym_setup, sizeof(fn_setup));
    std::memcpy(&fn_get_v2, &sym_get_v2, sizeof(fn_get_v2));
    if (!fn_setup || !fn_get_v2) {
        out.reason = "tpuRt C2C symbols not found in loaded libbmlib";
        return out;
    }

    int total_devs = 0;
    if (bm_dev_getcount(&total_devs) != BM_SUCCESS ||
        total_devs < static_cast<int>(n_ranks) ||
        dev_ids.back() >= total_devs) {
        out.reason = "bm_dev_getcount returned insufficient devices for C2C";
        return out;
    }

    static std::mutex s_topo_mu;
    std::lock_guard<std::mutex> topo_lk(s_topo_mu);
    const int setup_st = fn_setup();
    if (setup_st != 0) {
        out.reason = "tpuRtSetupTopology returned status=" + std::to_string(setup_st);
        return out;
    }

    // Despite the `c2c_port_info_v2**` C prototype, libsophon forwards the argument directly
    // as the flat caller-allocated N x N matrix buffer pointer into the topology ioctl.
    const size_t stride = static_cast<size_t>(total_devs);
    std::vector<C2cPortInfoV2Abi> matrix(stride * stride);
    const int get_st = fn_get_v2(reinterpret_cast<C2cPortInfoV2Abi**>(matrix.data()));
    if (get_st != 0) {
        out.reason = "tpuRtGetTopologyV2 failed (status=" + std::to_string(get_st) + ")";
        return out;
    }

    return analyze_c2c_topology_matrix(matrix.data(), stride, dev_ids);
#endif
}

} // namespace

struct MultiDeviceGroup::WorkerState {
    // Only callers take submit_mu. Workers need mu to finish the active round.
    std::mutex submit_mu;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    uint64_t epoch = 0;
    size_t done_count = 0;
    bool stop = false;
    const std::function<void(size_t)>* active_fn = nullptr;
    std::vector<std::exception_ptr> exceptions;

    void worker_loop(size_t rank) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_start.wait(lk, [&] { return stop || epoch != seen; });
            if (stop) return;
            seen = epoch;
            const auto* fn = active_fn;
            lk.unlock();
            std::exception_ptr err;
            try {
                (*fn)(rank);
            } catch (...) {
                err = std::current_exception();
            }
            lk.lock();
            exceptions[rank] = std::move(err);
            if (++done_count + 1u == exceptions.size()) cv_done.notify_one();
        }
    }
};

MultiDeviceGroup::MultiDeviceGroup(std::vector<BareRuntime*> runtimes, bool force_host_xfer)
    : runtimes_(std::move(runtimes)),
      link_(force_host_xfer),
      state_(std::make_unique<WorkerState>()) {
    if (runtimes_.empty()) {
        throw std::invalid_argument("MultiDeviceGroup requires at least one BareRuntime");
    }
    for (BareRuntime* rt : runtimes_) {
        if (!rt) {
            throw std::invalid_argument("MultiDeviceGroup contains null BareRuntime");
        }
    }
    refresh_c2c_topology(force_host_xfer);
    state_->exceptions.resize(runtimes_.size());
    workers_.reserve(runtimes_.size() - 1u);
    try {
        for (size_t rank = 1u; rank < runtimes_.size(); ++rank) {
            workers_.emplace_back(&WorkerState::worker_loop, state_.get(), rank);
        }
    } catch (...) {
        // The group destructor won't run if a later thread fails to start.
        stop_workers();
        throw;
    }
}

MultiDeviceGroup::~MultiDeviceGroup() {
    stop_workers();
}

void MultiDeviceGroup::stop_workers() noexcept {
    {
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->stop = true;
    }
    state_->cv_start.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void MultiDeviceGroup::parallel_run(const std::function<void(size_t rank)>& fn) {
    if (runtimes_.size() == 1u) {
        fn(0u);
        return;
    }
    // One device group is shared by all backend instances. Keep the borrowed
    // callback and its results exclusive until the submitting caller consumes them.
    std::lock_guard<std::mutex> submission(state_->submit_mu);
    {
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->active_fn = &fn;
        state_->done_count = 0;
        std::fill(state_->exceptions.begin(), state_->exceptions.end(), std::exception_ptr{});
        ++state_->epoch;
    }
    state_->cv_start.notify_all();

    std::exception_ptr err0;
    try {
        fn(0u);
    } catch (...) {
        err0 = std::current_exception();
    }

    {
        std::unique_lock<std::mutex> lk(state_->mu);
        state_->cv_done.wait(lk, [&]() { return state_->done_count + 1u == runtimes_.size(); });
        state_->active_fn = nullptr;
        state_->exceptions[0] = err0;
    }

    for (auto& e : state_->exceptions) {
        if (e) std::rethrow_exception(e);
    }
}

void MultiDeviceGroup::refresh_c2c_topology(bool force_host_xfer) {
    c2c_status_ = probe_c2c_topology(runtimes_, force_host_xfer);
    const char* prof = std::getenv("CV84X6_TP_PROFILE");
    const bool log_prof = (prof && prof[0] != '\0' && std::strcmp(prof, "0") != 0);
    C2cAllReduceMode mode = C2cAllReduceMode::Auto;
    try {
        mode = parse_c2c_allreduce_env();
    } catch (...) {
    }
    if (c2c_status_.available && log_prof) {
        std::fprintf(stderr,
                     "[cv84x6-c2c] hardware C2C AllReduce active (chip_num=%u map_start=%u ports=%d/%d)\n",
                     c2c_status_.chip_num, c2c_status_.chip_map_start,
                     static_cast<int>(c2c_status_.port_0_to_1),
                     static_cast<int>(c2c_status_.port_1_to_0));
    } else if (!c2c_status_.available && (log_prof || mode == C2cAllReduceMode::ForceOn)) {
        std::fprintf(stderr,
                     "[cv84x6-c2c] hardware C2C AllReduce unavailable (%s); falling back to DeviceLink\n",
                     c2c_status_.reason.c_str());
    }
}

void MultiDeviceGroup::sync_all() {
    try {
        parallel_run([&](size_t r) { runtimes_[r]->sync_if_inflight(); });
        faulted_.store(false, std::memory_order_release);
    } catch (...) {
        faulted_.store(true, std::memory_order_release);
        throw;
    }
}

bool MultiDeviceGroup::sync_all_noexcept(std::string* first_error) noexcept {
    try {
        parallel_run([&](size_t r) { runtimes_[r]->sync_if_inflight(); });
        faulted_.store(false, std::memory_order_release);
        return true;
    } catch (const std::exception& e) {
        faulted_.store(true, std::memory_order_release);
        if (first_error) *first_error = e.what();
        return false;
    } catch (...) {
        faulted_.store(true, std::memory_order_release);
        if (first_error) *first_error = "unknown multi-device sync error";
        return false;
    }
}

} // namespace cv84x6
