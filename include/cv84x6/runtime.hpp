#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cv84x6 {

// TPU coprocessor firmware msgfifo payload ceiling (observed in MYS-3626: 8192 B per 4-core call)
constexpr size_t kMaxMultiFullnetPayloadBytes = 8192;

struct TensorBinding {
    uint64_t user_addr = 0;      // Physical ION device address
    uint64_t compiled_addr = 0;  // Tagged address, e.g. make_tagged_addr(4, 0)
    uint32_t bytes = 0;
};

struct CmdGroupDesc {
    int32_t bdc_cmd_num = 0;
    int32_t gdma_cmd_num = 0;
    uint32_t bdc_cmd_bytes = 0;
    uint32_t gdma_cmd_bytes = 0;
};

struct MultiFullnetRequest {
    uint32_t num_cores = kCoreNum; // 1, 2, or 4 active cores
    std::vector<TensorBinding> inputs;
    std::vector<TensorBinding> outputs;
    std::array<uint64_t, kCoreNum> bdc_cmd_addrs = {0, 0, 0, 0};
    std::array<uint64_t, kCoreNum> gdma_cmd_addrs = {0, 0, 0, 0};
    std::array<std::vector<CmdGroupDesc>, kCoreNum> cmd_groups;
    uint64_t coeff_start_addr = 0;
    uint64_t neuron_start_addr = 0;
    uint64_t io_start_addr = 0;
    uint64_t io_mem_offset = 0;
};

// Pure C++17 wire serializer for CV84X6 sg_api_multi_fullnet (mirrors libsophon/tpu-runtime CV84X6.cpp).
// Header-inline so host unit tests can verify exact byte framing without libbmlib!
inline std::vector<uint8_t> build_multi_fullnet_payload(const MultiFullnetRequest& req) {
    if (!CoreTopology::is_supported_width(req.num_cores)) {
        throw std::invalid_argument("MultiFullnetRequest invalid num_cores: " +
                                    std::to_string(req.num_cores));
    }
    std::vector<uint8_t> merged;
    for (uint32_t c = 0; c < req.num_cores; ++c) {
        const auto& groups = req.cmd_groups[c];
        if (groups.empty()) {
            throw std::invalid_argument("MultiFullnetRequest core cmd_groups cannot be empty");
        }
        const size_t per_core_sz =
            sizeof(int32_t) + req.inputs.size() * (sizeof(uint64_t) * 2 + sizeof(uint32_t)) +
            sizeof(int32_t) + req.outputs.size() * (sizeof(uint64_t) * 2 + sizeof(uint32_t)) +
            sizeof(uint64_t) * 2 +
            sizeof(int32_t) + groups.size() * (sizeof(int32_t) * 2 + sizeof(uint32_t) * 2) +
            sizeof(uint64_t) * 4 +
            sizeof(uint32_t) + 2 * 12; // 2 CDMA descriptors (u32 num + u64 addr)

        std::vector<uint8_t> buf(per_core_sz, 0);
        uint8_t* p = buf.data();
        auto put_i32 = [&](int32_t v) { std::memcpy(p, &v, 4); p += 4; };
        auto put_u32 = [&](uint32_t v) { std::memcpy(p, &v, 4); p += 4; };
        auto put_u64 = [&](uint64_t v) { std::memcpy(p, &v, 8); p += 8; };

        put_i32(static_cast<int32_t>(req.inputs.size()));
        for (const auto& t : req.inputs) {
            put_u64(t.user_addr);
            put_u64(t.compiled_addr);
            put_u32(t.bytes);
        }

        put_i32(static_cast<int32_t>(req.outputs.size()));
        for (const auto& t : req.outputs) {
            put_u64(t.user_addr);
            put_u64(t.compiled_addr);
            put_u32(t.bytes);
        }

        put_u64(req.bdc_cmd_addrs[c]);
        put_u64(req.gdma_cmd_addrs[c]);
        put_i32(static_cast<int32_t>(groups.size()));
        for (const auto& g : groups) {
            put_i32(g.bdc_cmd_num);
            put_i32(g.gdma_cmd_num);
            put_u32(g.bdc_cmd_bytes);
            put_u32(g.gdma_cmd_bytes);
        }

        put_u64(req.coeff_start_addr);
        put_u64(req.neuron_start_addr);
        put_u64(req.io_start_addr);
        put_u64(req.io_mem_offset);

        // CDMA ports (0)
        put_u32(0);
        for (int k = 0; k < 2; ++k) {
            put_u32(0);
            put_u64(0ULL);
        }

        if (static_cast<size_t>(p - buf.data()) != per_core_sz) {
            throw std::logic_error("Internal error: multi_fullnet payload size mismatch");
        }
        merged.insert(merged.end(), buf.begin(), buf.end());
    }
    if (merged.size() > kMaxMultiFullnetPayloadBytes) {
        throw std::runtime_error("MULTI_FULLNET payload exceeds TPU coprocessor 8192B limit: " +
                                 std::to_string(merged.size()) + "B");
    }
    return merged;
}

// ============================================================================
// Bare libbmlib Runtime (EVB aarch64 — ZERO libbmrt.so, ZERO tpu-mlir)
// ============================================================================

class BareRuntime;

// RAII ION device memory buffer (guarantees 100% ION release on normal or exception exit)
class IonBuffer {
public:
    IonBuffer() = default;
    ~IonBuffer();

    IonBuffer(const IonBuffer&) = delete;
    IonBuffer& operator=(const IonBuffer&) = delete;
    IonBuffer(IonBuffer&& other) noexcept;
    IonBuffer& operator=(IonBuffer&& other) noexcept;

    void release();

    bool valid() const { return size_ > 0 && handle_ != nullptr; }
    uint64_t device_addr() const { return dev_addr_; }
    size_t size() const { return size_; }

    void upload(const void* src, size_t bytes, size_t dst_offset = 0);
    void download(void* dst, size_t bytes, size_t src_offset = 0) const;
    void copy_from(const IonBuffer& src, size_t dst_offset, size_t src_offset, size_t bytes);
    void zero();
    void zero_range(size_t offset, size_t bytes);

    // Cached ARM64 mmap + explicit cache coherency (zero-copy DMA on SoC ION buffers)
    void* map();
    void unmap();
    bool is_mapped() const { return mapped_ptr_ != nullptr; }
    void flush(size_t offset, size_t bytes);
    void invalidate(size_t offset, size_t bytes) const;

private:
    friend class BareRuntime;
    struct Impl;

    void* handle_ = nullptr; // opaque bm_handle_t
    uint64_t dev_addr_ = 0;
    size_t size_ = 0;
    void* mapped_ptr_ = nullptr;
    // Inline storage for bm_device_mem_t (32 bytes is more than enough on 64-bit Linux)
    alignas(8) uint8_t mem_storage_[64] = {};
};

// Uploaded 1/2/4-core command buffer residing in ION (supports 1 repeated group or N heterogeneous groups)
struct UploadedCmdBuffer {
    uint32_t num_cores = kCoreNum;
    std::array<IonBuffer, kCoreNum> bdc;
    std::array<IonBuffer, kCoreNum> gdma;
    std::array<CmdGroupDesc, kCoreNum> single_group;
    std::array<std::vector<CmdGroupDesc>, kCoreNum> groups;
    int repeat_groups = 1;

    // Re-upload patched GDMA streams (for zero-regeneration PatchTable weight swapping)
    void update_gdma(const MultiCoreCmdBuffer& cmd_buf);

    // Populate num_cores, bdc/gdma addresses and cmd_groups in a MultiFullnetRequest
    void fill_request(MultiFullnetRequest& req, int active_groups = -1) const;
};

class BareRuntime {
public:
    explicit BareRuntime(int dev_id = 0,
                         const std::string& fw_path =
                             "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so",
                         const CoreTopology& topo = parse_core_list_env());
    ~BareRuntime();

    BareRuntime(const BareRuntime&) = delete;
    BareRuntime& operator=(const BareRuntime&) = delete;

    const CoreTopology& topology() const { return topo_; }
    uint32_t num_cores() const { return topo_.num_cores; }
    uint32_t core_start() const { return topo_.core_start; }

    IonBuffer alloc_ion(size_t bytes);

    // Upload a finalized MultiCoreCmdBuffer into ION (optionally tiled repeat_groups times for benchmarking)
    UploadedCmdBuffer upload_cmd_buffer(const MultiCoreCmdBuffer& cmd_buf, int repeat_groups = 1);

    // Upload multiple heterogeneous finalized MultiCoreCmdBuffers concatenated as sequential cmd_groups
    // into ONE contiguous ION buffer per core (e.g., all 28 layers + output head in 1 MULTI_FULLNET!)
    UploadedCmdBuffer upload_cmd_groups(const std::vector<const MultiCoreCmdBuffer*>& cmd_list);

    // Launch sg_api_multi_fullnet across the configured physical core range [core_start, core_start + num_cores)
    void launch_async(const std::vector<uint8_t>& payload);
    void launch_async(const MultiFullnetRequest& req);
    void sync();
    void sync_all();
    void launch_sync(const MultiFullnetRequest& req);

    int32_t multi_fullnet_func_id() const { return func_id_; }
    bool query_ion_memory(size_t& free_bytes, size_t& total_bytes) const;

private:
    CoreTopology topo_;
    void* handle_ = nullptr; // bm_handle_t
    void* module_ = nullptr; // tpu_kernel_module_t
    int32_t func_id_ = 0;    // tpu_kernel_function_t
};

} // namespace cv84x6
