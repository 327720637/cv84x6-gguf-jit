#include "cv84x6/runtime.hpp"

#include "bmlib_runtime.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

// Bare libbmlib multi-core launch, core affinity & per-core sync symbols (ZERO libbmrt dependency)
extern "C" bm_status_t tpu_kernel_launch_from_multi_cores(
    bm_handle_t handle, tpu_kernel_function_t function, void* args, size_t size,
    int group_num, int block_num);

extern "C" bm_status_t bm_thread_sync_from_core(bm_handle_t handle, int core_id);

extern "C" bm_status_t bm_set_core_affinity(bm_handle_t handle, int core_start, int core_num);

namespace cv84x6 {

static_assert(sizeof(bm_device_mem_u64_t) <= 64, "bm_device_mem_u64_t exceeds IonBuffer inline storage");

namespace {

inline bm_device_mem_u64_t& as_bm_mem(uint8_t storage[64]) {
    return *reinterpret_cast<bm_device_mem_u64_t*>(storage);
}

inline const bm_device_mem_u64_t& as_bm_mem(const uint8_t storage[64]) {
    return *reinterpret_cast<const bm_device_mem_u64_t*>(storage);
}

} // namespace

// ============================================================================
// IonBuffer
// ============================================================================

IonBuffer::~IonBuffer() {
    release();
}

IonBuffer::IonBuffer(IonBuffer&& other) noexcept
    : handle_(other.handle_), dev_addr_(other.dev_addr_), size_(other.size_),
      mapped_ptr_(other.mapped_ptr_) {
    std::memcpy(mem_storage_, other.mem_storage_, sizeof(mem_storage_));
    other.handle_ = nullptr;
    other.dev_addr_ = 0;
    other.size_ = 0;
    other.mapped_ptr_ = nullptr;
    std::memset(other.mem_storage_, 0, sizeof(mem_storage_));
}

IonBuffer& IonBuffer::operator=(IonBuffer&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = other.handle_;
        dev_addr_ = other.dev_addr_;
        size_ = other.size_;
        mapped_ptr_ = other.mapped_ptr_;
        std::memcpy(mem_storage_, other.mem_storage_, sizeof(mem_storage_));
        other.handle_ = nullptr;
        other.dev_addr_ = 0;
        other.size_ = 0;
        other.mapped_ptr_ = nullptr;
        std::memset(other.mem_storage_, 0, sizeof(mem_storage_));
    }
    return *this;
}

void IonBuffer::release() {
    unmap();
    if (handle_ != nullptr && size_ > 0) {
        bm_free_device_u64(static_cast<bm_handle_t>(handle_), as_bm_mem(mem_storage_));
    }
    handle_ = nullptr;
    dev_addr_ = 0;
    size_ = 0;
    mapped_ptr_ = nullptr;
    std::memset(mem_storage_, 0, sizeof(mem_storage_));
}

void* IonBuffer::map() {
    if (!valid()) return nullptr;
    if (mapped_ptr_ != nullptr) return mapped_ptr_;
    unsigned long long vaddr = 0;
    bm_device_mem_u64_t mem = as_bm_mem(mem_storage_);
    bm_status_t st = bm_mem_mmap_device_mem_u64(static_cast<bm_handle_t>(handle_), &mem, &vaddr);
    if (st != BM_SUCCESS || vaddr == 0) {
        return nullptr;
    }
    mapped_ptr_ = reinterpret_cast<void*>(static_cast<uintptr_t>(vaddr));
    return mapped_ptr_;
}

void IonBuffer::unmap() {
    if (mapped_ptr_ != nullptr && handle_ != nullptr && size_ > 0) {
        bm_mem_unmap_device_mem_u64(static_cast<bm_handle_t>(handle_), mapped_ptr_,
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
        static_cast<bm_handle_t>(handle_), &mem,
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
        static_cast<bm_handle_t>(handle_), &mem,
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
        static_cast<bm_handle_t>(handle_), as_bm_mem(mem_storage_),
        const_cast<void*>(src), static_cast<unsigned long long>(bytes),
        static_cast<unsigned long long>(dst_offset));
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
        static_cast<bm_handle_t>(handle_), dst, as_bm_mem(mem_storage_),
        static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(src_offset));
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
        static_cast<bm_handle_t>(handle_),
        as_bm_mem(mem_storage_), static_cast<unsigned long long>(dst_offset),
        as_bm_mem(src.mem_storage_), static_cast<unsigned long long>(src_offset),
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
        bm_status_t st = bm_memset_device(static_cast<bm_handle_t>(handle_), 0, slice);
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
    : topo_(topo) {
    validate_core_topology(topo_);

    bm_handle_t h = nullptr;
    bm_status_t st = bm_dev_request(&h, dev_id);
    if (st != BM_SUCCESS || h == nullptr) {
        throw std::runtime_error("bm_dev_request failed: status=" + std::to_string(st));
    }
    handle_ = h;

    // Bind physical core affinity [core_start, core_start + num_cores) BEFORE d2d warmup
    // so even single-core d2d warmup executes strictly inside the assigned core slice and
    // never disturbs concurrent CV/BModel processes on other cores.
    st = bm_set_core_affinity(h, static_cast<int>(topo_.core_start),
                              static_cast<int>(topo_.num_cores));
    if (st != BM_SUCCESS) {
        bm_dev_free(h);
        handle_ = nullptr;
        throw std::runtime_error("bm_set_core_affinity(" + std::to_string(topo_.core_start) +
                                 ", " + std::to_string(topo_.num_cores) +
                                 ") failed: status=" + std::to_string(st));
    }

    // Safe firmware key-table initialization via official d2d path (MYS-3626 discipline).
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
            bm_dev_free(h);
            handle_ = nullptr;
            throw std::runtime_error("Safe d2d warmup failed: status=" + std::to_string(st));
        }
    }

    static constexpr const char kFwKey[] = "libfirmware_core.so";
    static constexpr size_t kFwKeyLen = sizeof(kFwKey) - 1; // 19
    static_assert(kFwKeyLen == 19, "libfirmware_core.so key length must be 19");

    tpu_kernel_module_t mod =
        tpu_kernel_load_module_file_key(h, fw_path.c_str(), kFwKey, kFwKeyLen);
    if (mod == nullptr) {
        bm_dev_free(h);
        handle_ = nullptr;
        throw std::runtime_error("tpu_kernel_load_module_file_key failed for: " + fw_path);
    }
    module_ = mod;

    tpu_kernel_function_t fn = tpu_kernel_get_function(h, mod, "sg_api_multi_fullnet");
    if (fn <= 0) {
        tpu_kernel_free_module(h, mod);
        bm_dev_free(h);
        module_ = nullptr;
        handle_ = nullptr;
        throw std::runtime_error("tpu_kernel_get_function(sg_api_multi_fullnet) failed");
    }
    func_id_ = static_cast<int32_t>(fn);
}

BareRuntime::~BareRuntime() {
    if (handle_ != nullptr) {
        if (module_ != nullptr) {
            // ONLY call tpu_kernel_free_module (NEVER tpu_kernel_unload_module!)
            tpu_kernel_free_module(static_cast<bm_handle_t>(handle_),
                                   static_cast<tpu_kernel_module_t>(module_));
            module_ = nullptr;
        }
        bm_dev_free(static_cast<bm_handle_t>(handle_));
        handle_ = nullptr;
    }
}

IonBuffer BareRuntime::alloc_ion(size_t bytes) {
    if (bytes == 0) {
        throw std::invalid_argument("alloc_ion size must be > 0");
    }
    // Align allocation to 4096 bytes for safe DMA access (full 64-bit size for > 4 GiB KV/weight buffers!)
    size_t alloc_sz = align_up_sz(bytes, 4096u);
    IonBuffer buf;
    bm_device_mem_u64_t mem{};
    bm_status_t st = bm_malloc_device_byte_u64(static_cast<bm_handle_t>(handle_),
                                               &mem, static_cast<unsigned long long>(alloc_sz));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_malloc_device_byte_u64(" + std::to_string(alloc_sz) +
                                 ") failed: status=" + std::to_string(st));
    }
    buf.handle_ = handle_;
    buf.size_ = alloc_sz;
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

void BareRuntime::launch_async(const std::vector<uint8_t>& payload) {
    if (payload.empty() || payload.size() > kMaxMultiFullnetPayloadBytes) {
        throw std::invalid_argument("Invalid MULTI_FULLNET payload size: " +
                                    std::to_string(payload.size()));
    }
    bm_status_t st = tpu_kernel_launch_from_multi_cores(
        static_cast<bm_handle_t>(handle_),
        static_cast<tpu_kernel_function_t>(func_id_),
        const_cast<uint8_t*>(payload.data()),
        payload.size(),
        /*group_num=*/1,
        /*block_num=*/static_cast<int>(topo_.num_cores));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("tpu_kernel_launch_from_multi_cores failed: status=" +
                                 std::to_string(st));
    }
}

void BareRuntime::launch_async(const MultiFullnetRequest& req) {
    if (req.num_cores != topo_.num_cores) {
        throw std::invalid_argument("launch_async MultiFullnetRequest num_cores mismatch: req=" +
                                    std::to_string(req.num_cores) + " runtime=" +
                                    std::to_string(topo_.num_cores));
    }
    auto payload = build_multi_fullnet_payload(req);
    launch_async(payload);
}

void BareRuntime::sync() {
    bm_status_t st = bm_thread_sync_from_core(
        static_cast<bm_handle_t>(handle_), static_cast<int>(topo_.core_start));
    if (st != BM_SUCCESS) {
        throw std::runtime_error("bm_thread_sync_from_core(" + std::to_string(topo_.core_start) +
                                 ") failed: status=" + std::to_string(st));
    }
}

void BareRuntime::sync_all() {
    // Never use global bm_thread_sync(0) on hot path; CV84X6 BMDEV_THREAD_SYNC_API
    // completes all in-flight APIs for this thread via core_start_.
    sync();
}

void BareRuntime::launch_sync(const MultiFullnetRequest& req) {
    launch_async(req);
    sync();
}

bool BareRuntime::query_ion_memory(size_t& free_bytes, size_t& total_bytes) const {
    if (!handle_) return false;
    unsigned int n_heaps = 0;
    if (bm_get_gmem_total_heap_num(static_cast<bm_handle_t>(handle_), &n_heaps) != BM_SUCCESS ||
        n_heaps == 0) {
        return false;
    }
    bm_heap_stat_byte_t st{};
    if (bm_get_gmem_heap_stat_byte_by_id(static_cast<bm_handle_t>(handle_), &st, 0) != BM_SUCCESS) {
        return false;
    }
    total_bytes = static_cast<size_t>(st.mem_total);
    free_bytes = static_cast<size_t>(st.mem_avail);
    return true;
}

} // namespace cv84x6
