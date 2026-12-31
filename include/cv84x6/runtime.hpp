#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cv84x6 {

// TPU coprocessor firmware msgfifo payload ceiling (8192 B per 4-core call)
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

// Optional 16-byte SCCL multi-chip C2C header appended after io_mem_offset in
// sg_api_multi_fullnet payloads when chip_num >= 2 (triggers firmware tpu_sccl_init).
struct ScclInitInfo {
    uint32_t chip_num = 0;       // 0 = disabled; >= 2 = active multi-chip C2C
    uint32_t rank = 0;           // Logical rank in [0..chip_num - 1]
    uint32_t sccl_algo = 0;      // 0 = RING
    uint32_t chip_map_start = 0; // Starting physical device id of contiguous chip_map

    bool enabled() const noexcept { return chip_num >= 2u; }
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
    ScclInitInfo sccl{};
    std::array<uint64_t, 2> cdma_cmd_addrs = {0, 0};
    std::array<uint32_t, 2> cdma_cmd_nums = {0, 0};

    void reset_keep_capacity() noexcept {
        num_cores = kCoreNum;
        inputs.clear();
        outputs.clear();
        bdc_cmd_addrs.fill(0);
        gdma_cmd_addrs.fill(0);
        for (auto& g : cmd_groups) {
            g.clear();
        }
        coeff_start_addr = 0;
        neuron_start_addr = 0;
        io_start_addr = 0;
        io_mem_offset = 0;
        sccl = ScclInitInfo{};
        cdma_cmd_addrs.fill(0);
        cdma_cmd_nums.fill(0);
    }
};

// Pure C++17 single-pass zero-temp-vector wire serializer for CV84X6 sg_api_multi_fullnet.
// Header-inline so host unit tests can verify exact byte framing without libbmlib!
inline void build_multi_fullnet_payload_into(const MultiFullnetRequest& req,
                                             std::vector<uint8_t>& out) {
    if (!CoreTopology::is_supported_width(req.num_cores)) {
        throw std::invalid_argument("MultiFullnetRequest invalid num_cores: " +
                                    std::to_string(req.num_cores));
    }
    const bool has_sccl = req.sccl.enabled();
    if (has_sccl && req.sccl.rank >= req.sccl.chip_num) {
        throw std::invalid_argument("MultiFullnetRequest invalid SCCL rank " +
                                    std::to_string(req.sccl.rank) + " for chip_num " +
                                    std::to_string(req.sccl.chip_num));
    }
    if (req.cdma_cmd_nums[0] == 0u && req.cdma_cmd_nums[1] > 0u) {
        throw std::invalid_argument("MultiFullnetRequest CDMA port 1 set while port 0 is empty");
    }
    uint32_t active_cdma_ports = 0u;
    for (size_t k = 0; k < 2u; ++k) {
        if (req.cdma_cmd_nums[k] > 0u) {
            if ((req.cdma_cmd_addrs[k] & (kCmdAlignBytes - 1u)) != 0ULL) {
                throw std::invalid_argument("MultiFullnetRequest CDMA cmd addr must be 128B-aligned");
            }
            ++active_cdma_ports;
        }
    }
    if (active_cdma_ports > 0u && !has_sccl) {
        throw std::invalid_argument("MultiFullnetRequest CDMA descriptors require ScclInitInfo");
    }

    const size_t fixed_per_core =
        sizeof(int32_t) + req.inputs.size() * (sizeof(uint64_t) * 2 + sizeof(uint32_t)) +
        sizeof(int32_t) + req.outputs.size() * (sizeof(uint64_t) * 2 + sizeof(uint32_t)) +
        sizeof(uint64_t) * 2 +
        sizeof(int32_t) +
        sizeof(uint64_t) * 4 +
        (has_sccl ? (sizeof(uint32_t) * 4) : 0u) + // optional 16B SCCL init header
        sizeof(uint32_t) + 2 * 12; // 2 CDMA descriptors (u32 num + u64 addr)

    size_t total_sz = 0;
    for (uint32_t c = 0; c < req.num_cores; ++c) {
        const auto& groups = req.cmd_groups[c];
        if (groups.empty()) {
            throw std::invalid_argument("MultiFullnetRequest core cmd_groups cannot be empty");
        }
        total_sz += fixed_per_core + groups.size() * (sizeof(int32_t) * 2 + sizeof(uint32_t) * 2);
    }
    if (total_sz > kMaxMultiFullnetPayloadBytes) {
        throw std::runtime_error("MULTI_FULLNET payload exceeds TPU coprocessor 8192B limit: " +
                                 std::to_string(total_sz) + "B");
    }

    out.resize(total_sz);
    uint8_t* p = out.data();
    auto put_i32 = [&](int32_t v) { std::memcpy(p, &v, 4); p += 4; };
    auto put_u32 = [&](uint32_t v) { std::memcpy(p, &v, 4); p += 4; };
    auto put_u64 = [&](uint64_t v) { std::memcpy(p, &v, 8); p += 8; };

    for (uint32_t c = 0; c < req.num_cores; ++c) {
        const auto& groups = req.cmd_groups[c];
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

        if (has_sccl) {
            put_u32(req.sccl.chip_num);
            put_u32(req.sccl.rank);
            put_u32(req.sccl.sccl_algo);
            put_u32(req.sccl.chip_map_start);
        }

        // Only the last core (core num_cores - 1) carries active CDMA port descriptors.
        if (has_sccl && active_cdma_ports > 0u && (c + 1u == req.num_cores)) {
            put_u32(active_cdma_ports);
            for (size_t k = 0; k < 2u; ++k) {
                put_u32(req.cdma_cmd_nums[k]);
                put_u64(req.cdma_cmd_addrs[k]);
            }
        } else {
            put_u32(0u);
            for (int k = 0; k < 2; ++k) {
                put_u32(0u);
                put_u64(0ULL);
            }
        }
    }
    if (static_cast<size_t>(p - out.data()) != total_sz) {
        throw std::logic_error("Internal error: multi_fullnet payload size mismatch");
    }
}

inline std::vector<uint8_t> build_multi_fullnet_payload(const MultiFullnetRequest& req) {
    std::vector<uint8_t> merged;
    build_multi_fullnet_payload_into(req, merged);
    return merged;
}

// Reusable pre-encoded sg_api_multi_fullnet launch payload with O(1) in-place input address patching.
struct PreparedLaunch {
    uint32_t num_cores = 0;
    std::vector<uint8_t> fullnet_payload;
    size_t fullnet_per_core_sz = 0;

    void reset() noexcept {
        num_cores = 0;
        fullnet_payload.clear();
        fullnet_per_core_sz = 0;
    }

    bool empty() const noexcept {
        return fullnet_payload.empty();
    }

    bool patch_input_addr(int32_t input_idx, uint64_t new_addr) noexcept {
        if (input_idx < 0 || num_cores == 0 || fullnet_per_core_sz == 0) return false;
        const size_t rel = 4u + static_cast<size_t>(input_idx) * 20u;
        if (rel + sizeof(uint64_t) > fullnet_per_core_sz) return false;
        if (static_cast<size_t>(num_cores) * fullnet_per_core_sz > fullnet_payload.size()) return false;
        for (uint32_t c = 0; c < num_cores; ++c) {
            std::memcpy(fullnet_payload.data() + static_cast<size_t>(c) * fullnet_per_core_sz + rel,
                        &new_addr, sizeof(new_addr));
        }
        return true;
    }
};

// ============================================================================
// Multi-Device Discovery & Selection (SoC + PCIe EP)
// ============================================================================

enum class DeviceMode : uint8_t {
    Unknown = 0,
    Soc = 1,
    PcieEp = 2,
};

struct IonHeapStat {
    uint32_t heap_id = 0;
    size_t total_bytes = 0;
    size_t avail_bytes = 0;
};

struct DeviceInfo {
    int dev_id = 0;
    DeviceMode mode = DeviceMode::Unknown;
    uint32_t chip_id = 0;
    uint32_t core_count = kCoreNum;
    int domain_bdf = 0;
    size_t heap0_total_bytes = 0;
    size_t heap0_avail_bytes = 0;
    size_t total_ion_bytes = 0;
    size_t avail_ion_bytes = 0;
    std::vector<IonHeapStat> heaps;

    bool is_pcie_ep() const noexcept { return mode == DeviceMode::PcieEp; }
    bool supports_mmap() const noexcept { return mode != DeviceMode::PcieEp; }
    const char* mode_label() const noexcept {
        switch (mode) {
            case DeviceMode::Soc: return "SoC";
            case DeviceMode::PcieEp: return "PCIe EP";
            default: return "Unknown";
        }
    }
};

// Parse CV84X6_ION_HEAP_MASK string (decimal or 0x hex bitmask, e.g. "1", "2", "3", "0x3").
// Throws std::invalid_argument on malformed or zero mask.
inline uint32_t parse_ion_heap_mask(const std::string& raw) {
    size_t b = 0;
    size_t e = raw.size();
    auto is_ws = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
    while (b < e && is_ws(raw[b])) ++b;
    while (e > b && is_ws(raw[e - 1])) --e;
    if (b >= e) {
        throw std::invalid_argument("CV84X6_ION_HEAP_MASK cannot be empty");
    }
    const std::string trimmed = raw.substr(b, e - b);
    int base = 10;
    size_t idx = 0;
    if (trimmed.size() > 2 && trimmed[0] == '0' && (trimmed[1] == 'x' || trimmed[1] == 'X')) {
        base = 16;
        idx = 2;
    }
    if (idx >= trimmed.size()) {
        throw std::invalid_argument("Invalid CV84X6_ION_HEAP_MASK: '" + raw + "'");
    }
    uint64_t val = 0;
    for (; idx < trimmed.size(); ++idx) {
        const char ch = trimmed[idx];
        unsigned digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<unsigned>(ch - '0');
        } else if (base == 16 && ch >= 'a' && ch <= 'f') {
            digit = static_cast<unsigned>(10 + (ch - 'a'));
        } else if (base == 16 && ch >= 'A' && ch <= 'F') {
            digit = static_cast<unsigned>(10 + (ch - 'A'));
        } else {
            throw std::invalid_argument("Invalid CV84X6_ION_HEAP_MASK: '" + raw + "'");
        }
        val = val * static_cast<uint64_t>(base) + digit;
        if (val > 0x7FFFFFFFULL) {
            throw std::invalid_argument("CV84X6_ION_HEAP_MASK out of range: '" + raw + "'");
        }
    }
    if (val == 0) {
        throw std::invalid_argument("CV84X6_ION_HEAP_MASK cannot be 0");
    }
    return static_cast<uint32_t>(val);
}

inline std::optional<uint32_t> parse_ion_heap_mask_env() {
    const char* raw = std::getenv("CV84X6_ION_HEAP_MASK");
    if (!raw || raw[0] == '\0') return std::nullopt;
    return parse_ion_heap_mask(raw);
}

// Parse CV84X6_DEVICE_ID string (non-negative integer). Throws std::invalid_argument on malformed input.
inline int parse_device_id(const std::string& raw) {
    size_t b = 0;
    size_t e = raw.size();
    auto is_ws = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
    while (b < e && is_ws(raw[b])) ++b;
    while (e > b && is_ws(raw[e - 1])) --e;
    if (b >= e) {
        throw std::invalid_argument("CV84X6_DEVICE_ID cannot be empty");
    }
    int val = 0;
    for (size_t i = b; i < e; ++i) {
        const char ch = raw[i];
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument("Invalid CV84X6_DEVICE_ID: '" + raw +
                                        "' (expected non-negative integer)");
        }
        const int digit = ch - '0';
        if (val > 1000000) {
            throw std::invalid_argument("CV84X6_DEVICE_ID out of range: '" + raw + "'");
        }
        val = val * 10 + digit;
    }
    return val;
}

inline std::optional<int> parse_device_id_env() {
    const char* raw = std::getenv("CV84X6_DEVICE_ID");
    if (!raw || raw[0] == '\0') return std::nullopt;
    return parse_device_id(raw);
}

// Select physical device indices from a host with `total_devices` devices.
// Throws std::invalid_argument if `override_id` is out of [0, total_devices).
inline std::vector<int> select_device_indices(int total_devices, std::optional<int> override_id) {
    if (total_devices <= 0) {
        if (override_id.has_value()) {
            throw std::invalid_argument("CV84X6_DEVICE_ID=" + std::to_string(*override_id) +
                                        " requested, but no CV84X6 devices detected");
        }
        return {};
    }
    if (override_id.has_value()) {
        if (*override_id < 0 || *override_id >= total_devices) {
            throw std::invalid_argument("CV84X6_DEVICE_ID=" + std::to_string(*override_id) +
                                        " out of range [0.." + std::to_string(total_devices - 1) + "]");
        }
        return {*override_id};
    }
    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(total_devices));
    for (int i = 0; i < total_devices; ++i) ids.push_back(i);
    return ids;
}

inline std::string format_detected_device_ids(const std::vector<DeviceInfo>& detected) {
    std::string out;
    for (size_t i = 0; i < detected.size(); ++i) {
        if (i > 0u) out += ",";
        out += std::to_string(detected[i].dev_id);
    }
    return out;
}

// Select indices into `detected` by matching physical `DeviceInfo.dev_id` (handles gaps when
// an earlier physical device failed to open). Throws std::invalid_argument if requested ID is absent.
inline std::vector<size_t> select_device_indices(const std::vector<DeviceInfo>& detected,
                                                 std::optional<int> override_id) {
    if (detected.empty()) {
        if (override_id.has_value()) {
            throw std::invalid_argument("CV84X6_DEVICE_ID=" + std::to_string(*override_id) +
                                        " requested, but no CV84X6 devices detected");
        }
        return {};
    }
    if (override_id.has_value()) {
        for (size_t i = 0; i < detected.size(); ++i) {
            if (detected[i].dev_id == *override_id) {
                return {i};
            }
        }
        throw std::invalid_argument("CV84X6_DEVICE_ID=" + std::to_string(*override_id) +
                                    " is unavailable (detected physical device IDs: [" +
                                    format_detected_device_ids(detected) + "])");
    }
    std::vector<size_t> idxs;
    idxs.reserve(detected.size());
    for (size_t i = 0; i < detected.size(); ++i) idxs.push_back(i);
    return idxs;
}

// Enumerate all physical CV84X6 devices (lightweight probe: no firmware load, no ION allocation).
std::vector<DeviceInfo> enumerate_devices();

// Lightweight per-heap and aggregate ION memory queries without initializing firmware.
bool query_device_ion_heaps(int dev_id, std::vector<IonHeapStat>& out_heaps);
bool query_device_ion_memory(int dev_id, size_t& free_bytes, size_t& total_bytes);

// ============================================================================
// Topology-Agnostic Multi-Device Interconnect & Scheduling Helpers
// (Compatible with SoC + PCIe EP, 2x PCIe EP, and Nx PCIe EP clusters)
// ============================================================================

enum class TransferPath : uint8_t {
    SameDeviceD2d = 0, // src_dev == dst_dev -> hardware bm_memcpy_d2d_byte_u64
    DirectMmapDma = 1, // cross-device, >=1 endpoint supports ION mmap -> zero Host bounce
    HostStaging   = 2, // cross-device, neither supports mmap (2x/Nx EP) or forced Host staging
};

inline bool force_host_xfer_env() noexcept {
    const char* v = std::getenv("CV84X6_FORCE_HOST_XFER");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

enum class C2cAllReduceMode : uint8_t {
    Auto = 0,     // Enable hardware C2C when 2-chip 4-core bidirectional C2C link is ready
    ForceOn = 1,  // Request hardware C2C (still safely falls back if topology is unavailable)
    ForceOff = 2, // Disable hardware C2C; force DeviceLink CPU/DMA AllReduce
};

inline C2cAllReduceMode parse_c2c_allreduce_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "auto") return C2cAllReduceMode::Auto;
    if (s == "1" || s == "on" || s == "true") return C2cAllReduceMode::ForceOn;
    if (s == "0" || s == "off" || s == "false") return C2cAllReduceMode::ForceOff;
    throw std::invalid_argument("Invalid CV84X6_C2C_ALLREDUCE: '" + raw +
                                "' (expected auto|1|0)");
}

inline C2cAllReduceMode parse_c2c_allreduce_env() {
    const char* raw = std::getenv("CV84X6_C2C_ALLREDUCE");
    if (!raw || raw[0] == '\0') return C2cAllReduceMode::Auto;
    return parse_c2c_allreduce_mode(raw);
}

// Exact 24-byte C2C topology matrix entry matching libsophon c2c_port_info_v2.
struct C2cPortInfoV2Abi {
    uint32_t chip_num = 0;
    uint32_t pcie_link_num = 0;
    uint16_t src_device_id[2] = {0, 0};
    uint16_t dst_device_id[2] = {0, 0};
    uint8_t  src_pcie_id[2]   = {0, 0};
    uint8_t  dst_pcie_id[2]   = {0, 0};
    int8_t   send_port[2]     = {-1, -1};
    int8_t   recv_port[2]     = {-1, -1};
};
static_assert(sizeof(C2cPortInfoV2Abi) == 24, "c2c_port_info_v2 ABI must be 24 bytes");

enum class C2cTopologyKind : uint8_t {
    None        = 0,
    DualDirect  = 1, // 2-chip direct bidirectional C2C link
    QuadSwitch  = 2, // 4-chip PCIe Gen4 Switch all-to-all 1-hop fabric
    QuadCascade = 3, // 4-chip linear daisy-chain/cascade (0 <-> 1 <-> 2 <-> 3)
    Ring        = 4, // 4-chip bidirectional ring (0 <-> 1 <-> 2 <-> 3 <-> 0)
};

// Runtime status of hardware C2C topology discovery (via dlsym on libbmlib.so.0).
struct C2cTopologyStatus {
    bool available = false;
    uint32_t chip_num = 0;
    uint32_t chip_map_start = 0;
    int8_t port_0_to_1 = -1;
    int8_t port_1_to_0 = -1;
    C2cTopologyKind topology_kind = C2cTopologyKind::None;
    std::array<int8_t, 4> ring_next_port = {-1, -1, -1, -1};
    std::array<int8_t, 4> ring_prev_port = {-1, -1, -1, -1};
    std::array<std::array<uint8_t, 4>, 4> hop_matrix = {{
        {0xFFu, 0xFFu, 0xFFu, 0xFFu},
        {0xFFu, 0xFFu, 0xFFu, 0xFFu},
        {0xFFu, 0xFFu, 0xFFu, 0xFFu},
        {0xFFu, 0xFFu, 0xFFu, 0xFFu},
    }};
    uint32_t max_hops = 0;
    uint32_t direct_link_count = 0;
    std::string reason;
};

// Pure host-testable N-rank (N=2 or N=4) C2C topology matrix classifier.
inline C2cTopologyStatus analyze_c2c_topology_matrix(const C2cPortInfoV2Abi* matrix,
                                                     size_t total_devs,
                                                     const std::vector<int>& dev_ids) {
    C2cTopologyStatus out;
    const size_t n = dev_ids.size();
    if (!matrix || (n != 2u && n != 4u)) {
        out.reason = "hardware C2C topology analysis requires 2 or 4 devices";
        return out;
    }
    if (total_devs < n) {
        out.reason = "topology matrix stride smaller than device group";
        return out;
    }
    for (size_t r = 0; r < n; ++r) {
        if (dev_ids[r] < 0 || static_cast<size_t>(dev_ids[r]) >= total_devs) {
            out.reason = "device id out of topology matrix bounds";
            return out;
        }
        if (r > 0u && dev_ids[r] != dev_ids[r - 1u] + 1) {
            out.reason = "hardware C2C requires contiguous ascending device ids";
            return out;
        }
    }

    auto valid_link = [&](size_t ri, size_t rj) -> bool {
        if (ri == rj) return false;
        const size_t di = static_cast<size_t>(dev_ids[ri]);
        const size_t dj = static_cast<size_t>(dev_ids[rj]);
        const auto& cell = matrix[di * total_devs + dj];
        return cell.pcie_link_num > 0u && cell.pcie_link_num <= 2u &&
               cell.send_port[0] >= 0 && cell.recv_port[0] >= 0;
    };
    auto send_port_of = [&](size_t ri, size_t rj) -> int8_t {
        const size_t di = static_cast<size_t>(dev_ids[ri]);
        const size_t dj = static_cast<size_t>(dev_ids[rj]);
        return matrix[di * total_devs + dj].send_port[0];
    };

    // Build direct adjacency and shortest-path hop matrix (Floyd-Warshall on <= 4 nodes).
    constexpr uint8_t kInfHop = 0xFFu;
    uint32_t direct_links = 0u;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                out.hop_matrix[i][j] = 0u;
            } else if (valid_link(i, j)) {
                out.hop_matrix[i][j] = 1u;
                ++direct_links;
            } else {
                out.hop_matrix[i][j] = kInfHop;
            }
        }
    }
    for (size_t k = 0; k < n; ++k) {
        for (size_t i = 0; i < n; ++i) {
            if (out.hop_matrix[i][k] == kInfHop) continue;
            for (size_t j = 0; j < n; ++j) {
                if (out.hop_matrix[k][j] == kInfHop) continue;
                const uint32_t cand = static_cast<uint32_t>(out.hop_matrix[i][k]) +
                                      static_cast<uint32_t>(out.hop_matrix[k][j]);
                if (cand < static_cast<uint32_t>(out.hop_matrix[i][j])) {
                    out.hop_matrix[i][j] = static_cast<uint8_t>(cand);
                }
            }
        }
    }

    uint32_t max_h = 0u;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (out.hop_matrix[i][j] == kInfHop) {
                out.reason = "bidirectional C2C link unavailable between dev " +
                             std::to_string(dev_ids[i]) + " and dev " + std::to_string(dev_ids[j]);
                return out;
            }
            if (out.hop_matrix[i][j] > max_h) max_h = out.hop_matrix[i][j];
        }
    }

    out.direct_link_count = direct_links;
    out.max_hops = max_h;
    out.chip_num = static_cast<uint32_t>(n);
    out.chip_map_start = static_cast<uint32_t>(dev_ids[0]);

    if (n == 2u) {
        out.topology_kind = C2cTopologyKind::DualDirect;
        out.port_0_to_1 = send_port_of(0u, 1u);
        out.port_1_to_0 = send_port_of(1u, 0u);
        out.ring_next_port[0] = out.port_0_to_1;
        out.ring_next_port[1] = out.port_1_to_0;
        out.ring_prev_port[0] = out.port_0_to_1;
        out.ring_prev_port[1] = out.port_1_to_0;
        out.available = true;
        out.reason = "ready";
        return out;
    }

    // N == 4 classification: QuadSwitch (all-to-all 1-hop) vs Ring (0<->1<->2<->3<->0)
    // vs QuadCascade (linear chain 0<->1<->2<->3).
    bool ring_ok = true;
    for (size_t r = 0; r < 4u; ++r) {
        const size_t nxt = (r + 1u) & 3u;
        const size_t prv = (r + 3u) & 3u;
        if (!valid_link(r, nxt) || !valid_link(r, prv)) {
            ring_ok = false;
            break;
        }
    }
    bool cascade_ok = true;
    for (size_t r = 0; r < 3u; ++r) {
        if (!valid_link(r, r + 1u) || !valid_link(r + 1u, r)) {
            cascade_ok = false;
            break;
        }
    }

    if (direct_links == 12u && max_h == 1u) {
        out.topology_kind = C2cTopologyKind::QuadSwitch;
        for (size_t r = 0; r < 4u; ++r) {
            out.ring_next_port[r] = send_port_of(r, (r + 1u) & 3u);
            out.ring_prev_port[r] = send_port_of(r, (r + 3u) & 3u);
        }
    } else if (ring_ok) {
        out.topology_kind = C2cTopologyKind::Ring;
        for (size_t r = 0; r < 4u; ++r) {
            out.ring_next_port[r] = send_port_of(r, (r + 1u) & 3u);
            out.ring_prev_port[r] = send_port_of(r, (r + 3u) & 3u);
        }
    } else if (cascade_ok) {
        out.topology_kind = C2cTopologyKind::QuadCascade;
        for (size_t r = 0; r < 4u; ++r) {
            out.ring_next_port[r] = (r < 3u) ? send_port_of(r, r + 1u) : int8_t{-1};
            out.ring_prev_port[r] = (r > 0u) ? send_port_of(r, r - 1u) : int8_t{-1};
        }
    } else {
        out.reason = "unsupported 4-chip C2C link layout";
        return out;
    }

    if (valid_link(0u, 1u)) out.port_0_to_1 = send_port_of(0u, 1u);
    if (valid_link(1u, 0u)) out.port_1_to_0 = send_port_of(1u, 0u);
    out.available = true;
    out.reason = "ready";
    return out;
}

inline TransferPath select_transfer_path(int src_dev, bool src_mmap,
                                         int dst_dev, bool dst_mmap,
                                         bool force_host_staging) noexcept {
    if (src_dev == dst_dev) {
        return TransferPath::SameDeviceD2d;
    }
    if (!force_host_staging && (src_mmap || dst_mmap)) {
        return TransferPath::DirectMmapDma;
    }
    return TransferPath::HostStaging;
}

enum class MultiChipMode : uint8_t {
    None = 0, // Expose physical devices individually (CV84X6:0, CV84X6:1, ...)
    Auto = 1, // Unified virtual device: adaptive PP/TP/DP cooperative dispatch
    Pp   = 2, // Unified virtual device: micro-batched Pipeline Parallelism (PP=N)
    Tp   = 3, // Unified virtual device: native Tensor Parallelism (TP=N)
};

inline MultiChipMode parse_multi_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "none" || s == "off" || s == "0") return MultiChipMode::None;
    if (s == "auto") return MultiChipMode::Auto;
    if (s == "pp" || s == "pipeline") return MultiChipMode::Pp;
    if (s == "tp" || s == "tensor") return MultiChipMode::Tp;
    throw std::invalid_argument("Invalid CV84X6_MULTI_MODE: '" + raw +
                                "' (expected none|auto|pp|tp)");
}

inline MultiChipMode parse_multi_mode_env() {
    const char* raw = std::getenv("CV84X6_MULTI_MODE");
    if (!raw || raw[0] == '\0') return MultiChipMode::None;
    return parse_multi_mode(raw);
}

// Parse comma-separated physical device IDs without assuming dense [0..N-1] numbering.
inline std::vector<int> parse_multi_device_ids(const std::string& raw) {
    std::vector<int> ids;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t comma = raw.find(',', pos);
        if (comma == std::string::npos) comma = raw.size();
        const int id = parse_device_id(raw.substr(pos, comma - pos));
        for (int prev : ids) {
            if (prev == id) {
                throw std::invalid_argument("Duplicate device id in CV84X6_MULTI_DEVICES: " +
                                            std::to_string(id));
            }
        }
        ids.push_back(id);
        pos = (comma < raw.size()) ? (comma + 1u) : raw.size();
    }
    if (ids.empty()) {
        throw std::invalid_argument("CV84X6_MULTI_DEVICES cannot be empty");
    }
    return ids;
}

// Parse comma-separated physical device list (e.g. "0,1" or "0,1,2,3").
inline std::vector<int> parse_multi_devices(const std::string& raw, int total_devices) {
    std::vector<int> ids = parse_multi_device_ids(raw);
    for (int id : ids) {
        if (total_devices <= 0 || id < 0 || id >= total_devices) {
            throw std::invalid_argument("CV84X6_MULTI_DEVICES id=" + std::to_string(id) +
                                        " out of range [0.." + std::to_string(std::max(0, total_devices - 1)) + "]");
        }
    }
    return ids;
}

inline std::vector<int> select_multi_device_indices(int total_devices,
                                                    const std::optional<std::string>& multi_devs_raw) {
    if (multi_devs_raw.has_value()) {
        return parse_multi_devices(*multi_devs_raw, total_devices);
    }
    std::vector<int> ids;
    if (total_devices > 0) {
        ids.reserve(static_cast<size_t>(total_devices));
        for (int i = 0; i < total_devices; ++i) ids.push_back(i);
    }
    return ids;
}

// Select indices into `detected` matching physical `DeviceInfo.dev_id`, preserving user order
// (e.g. reverse PP order "3,2"). Throws std::invalid_argument if any requested physical ID is missing.
inline std::vector<size_t> select_multi_device_indices(const std::vector<DeviceInfo>& detected,
                                                       const std::optional<std::string>& multi_devs_raw) {
    if (!multi_devs_raw.has_value()) {
        std::vector<size_t> idxs;
        idxs.reserve(detected.size());
        for (size_t i = 0; i < detected.size(); ++i) idxs.push_back(i);
        return idxs;
    }
    const std::vector<int> req_ids = parse_multi_device_ids(*multi_devs_raw);
    std::vector<size_t> idxs;
    idxs.reserve(req_ids.size());
    for (int id : req_ids) {
        bool found = false;
        for (size_t i = 0; i < detected.size(); ++i) {
            if (detected[i].dev_id == id) {
                idxs.push_back(i);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::invalid_argument("CV84X6_MULTI_DEVICES physical device id=" +
                                        std::to_string(id) + " is unavailable (detected physical device IDs: [" +
                                        format_detected_device_ids(detected) + "])");
        }
    }
    return idxs;
}

// Strictly validate an explicit CV84X6_PP_SPLIT specification (comma/colon-separated positive
// integers whose item count equals n_devs and whose sum equals n_layers). Throws std::invalid_argument
// with a diagnostic message on any format, count, zero-value, or layer-sum violation.
inline std::vector<size_t> parse_pp_layer_split_strict(const std::string& raw,
                                                       size_t n_layers,
                                                       size_t n_devs) {
    if (n_devs == 0 || n_layers == 0) {
        throw std::invalid_argument("CV84X6_PP_SPLIT='" + raw +
                                    "' cannot be applied with n_layers=" + std::to_string(n_layers) +
                                    " n_devs=" + std::to_string(n_devs));
    }
    std::vector<size_t> counts;
    size_t pos = 0;
    size_t sum = 0;
    while (pos <= raw.size()) {
        size_t comma = raw.find_first_of(",:", pos);
        const bool has_sep = (comma != std::string::npos);
        if (!has_sep) comma = raw.size();
        size_t b = pos, e = comma;
        while (b < e && (raw[b] == ' ' || raw[b] == '\t')) ++b;
        while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
        if (b >= e) {
            throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                        "': empty segment");
        }
        size_t val = 0;
        for (size_t i = b; i < e; ++i) {
            if (raw[i] < '0' || raw[i] > '9') {
                throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                            "': non-numeric token");
            }
            const size_t digit = static_cast<size_t>(raw[i] - '0');
            if (val > (std::numeric_limits<size_t>::max() - digit) / 10u) {
                throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                            "': integer overflow");
            }
            val = val * 10u + digit;
        }
        if (val == 0u) {
            throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                        "': each stage must have at least 1 layer");
        }
        counts.push_back(val);
        if (sum > std::numeric_limits<size_t>::max() - val) {
            throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                        "': layer sum overflow");
        }
        sum += val;
        if (!has_sep) break;
        pos = comma + 1u;
    }
    if (counts.size() != n_devs) {
        throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                    "': expected " + std::to_string(n_devs) +
                                    " stage entries, got " + std::to_string(counts.size()));
    }
    if (sum != n_layers) {
        throw std::invalid_argument("Invalid CV84X6_PP_SPLIT='" + raw +
                                    "': stage layer sum " + std::to_string(sum) +
                                    " does not equal model n_layers=" + std::to_string(n_layers));
    }
    return counts;
}

// Parse optional CV84X6_PP_SPLIT override (comma-separated positive integers summing to n_layers,
// e.g. "21,19" for 40 layers on 2 chips). Returns empty vector if unset or invalid.
inline std::vector<size_t> parse_pp_layer_split_str(const std::string& raw,
                                                    size_t n_layers,
                                                    size_t n_devs) {
    if (raw.empty() || n_devs == 0 || n_layers == 0) return {};
    try {
        return parse_pp_layer_split_strict(raw, n_layers, n_devs);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

inline std::vector<size_t> parse_pp_layer_split_env(size_t n_layers, size_t n_devs) {
    const char* raw = std::getenv("CV84X6_PP_SPLIT");
    if (!raw || raw[0] == '\0') return {};
    return parse_pp_layer_split_str(raw, n_layers, n_devs);
}

// Compute balanced layer counts per pipeline stage for N devices.
// When CV84X6_PP_SPLIT is explicitly set (non-empty), strictly validates it and throws
// std::invalid_argument on mismatch instead of silently falling back to auto-split.
// Otherwise heterogeneous SoC + PCIe EP slightly favors SoC to eliminate straggler bubbles
// while homogeneous Nx PCIe EP splits evenly.
inline std::vector<size_t> compute_weighted_layer_split(size_t n_layers,
                                                        const std::vector<DeviceMode>& modes) {
    const size_t n_devs = modes.size();
    if (n_devs == 0) return {};
    const char* env_split = std::getenv("CV84X6_PP_SPLIT");
    if (env_split && env_split[0] != '\0' && n_layers > 0) {
        return parse_pp_layer_split_strict(env_split, n_layers, n_devs);
    }
    if (n_devs == 1) return {n_layers};

    bool has_soc = false;
    bool has_ep = false;
    for (DeviceMode m : modes) {
        if (m == DeviceMode::Soc) has_soc = true;
        else if (m == DeviceMode::PcieEp) has_ep = true;
    }

    std::vector<double> weights(n_devs, 1.0);
    if (has_soc && has_ep) {
        for (size_t i = 0; i < n_devs; ++i) {
            weights[i] = (modes[i] == DeviceMode::Soc) ? 1.01 : 1.0;
        }
    }
    double sum_w = 0.0;
    for (double w : weights) sum_w += w;

    std::vector<size_t> counts(n_devs, 0);
    size_t assigned = 0;
    for (size_t i = 0; i < n_devs; ++i) {
        if (i + 1u == n_devs) {
            counts[i] = (n_layers > assigned) ? (n_layers - assigned) : 0u;
        } else {
            double exact = static_cast<double>(n_layers) * (weights[i] / sum_w);
            size_t c = static_cast<size_t>(exact + 0.5);
            const size_t remaining_devs = n_devs - i - 1u;
            if (n_layers >= n_devs) {
                if (c < 1u) c = 1u;
                if (assigned + c > n_layers - remaining_devs) {
                    c = n_layers - remaining_devs - assigned;
                }
            } else if (assigned + c > n_layers) {
                c = n_layers - assigned;
            }
            counts[i] = c;
            assigned += c;
        }
    }
    return counts;
}

// ============================================================================
// Bare libbmlib Runtime (EVB aarch64 — ZERO libbmrt.so, ZERO tpu-mlir)
// ============================================================================

class BareRuntime;
struct RuntimeDevice;
struct IonSlabChunk;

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

    bool valid() const { return size_ > 0 && device_ != nullptr; }
    uint64_t device_addr() const { return dev_addr_; }
    size_t size() const { return size_; }
    int heap_id() const noexcept { return heap_id_; }
    int dev_id() const noexcept;
    bool supports_mmap() const noexcept;
    void* mapped_ptr() const noexcept { return mapped_ptr_; }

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
    // A mapped or moved buffer may outlive the runtime that allocated it.
    std::shared_ptr<RuntimeDevice> device_;
    std::shared_ptr<IonSlabChunk> slab_chunk_;
    size_t slab_offset_ = 0;
    uint64_t dev_addr_ = 0;
    size_t size_ = 0;
    int heap_id_ = 0;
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
    // Strictly below hardware MBOX_DEPTH (16) to avoid kernel driver usleep_range(200, 400) stalls
    static constexpr uint32_t kMaxInflight = 8;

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
    int dev_id() const noexcept { return dev_id_; }
    DeviceMode device_mode() const noexcept { return mode_; }
    bool is_pcie_ep() const noexcept { return mode_ == DeviceMode::PcieEp; }
    bool supports_mmap() const noexcept { return mode_ != DeviceMode::PcieEp; }
    uint32_t chip_id() const noexcept { return chip_id_; }
    int domain_bdf() const noexcept { return domain_bdf_; }

    IonBuffer alloc_ion(size_t bytes);
    IonBuffer alloc_ion_with_mask(size_t bytes, uint32_t heap_mask);
    uint32_t ion_heap_mask() const noexcept { return ion_heap_mask_; }
    uint32_t total_ion_heaps() const noexcept { return total_heaps_; }

    // Upload a finalized MultiCoreCmdBuffer into ION (optionally tiled repeat_groups times for benchmarking)
    UploadedCmdBuffer upload_cmd_buffer(const MultiCoreCmdBuffer& cmd_buf, int repeat_groups = 1);

    // Upload multiple heterogeneous finalized MultiCoreCmdBuffers concatenated as sequential cmd_groups
    // into ONE contiguous ION buffer per core (e.g., all 28 layers + output head in 1 MULTI_FULLNET!)
    UploadedCmdBuffer upload_cmd_groups(const std::vector<const MultiCoreCmdBuffer*>& cmd_list);

    // Pre-encode a request into a reusable zero-allocation PreparedLaunch
    void prepare_launch(const MultiFullnetRequest& req, PreparedLaunch& out) const;

    // Launch across the configured physical core range [core_start, core_start + num_cores).
    void launch_async(const std::vector<uint8_t>& payload);
    void launch_async(const PreparedLaunch& prepared);
    void launch_async(const MultiFullnetRequest& req);
    void sync();
    void sync_all();
    void sync_if_inflight();
    void launch_sync(const PreparedLaunch& prepared);
    void launch_sync(const MultiFullnetRequest& req);

    bool has_inflight() const noexcept;
    uint32_t inflight_count() const noexcept;
    int32_t multi_fullnet_func_id() const { return func_id_; }
    bool query_ion_heaps(std::vector<IonHeapStat>& out_heaps) const;
    bool query_ion_memory(size_t& free_bytes, size_t& total_bytes) const;

private:
    void launch_locked_async(int32_t fn_id, const void* args, size_t size);
    void launch_raw_async(int32_t fn_id, const void* args, size_t size);

    CoreTopology topo_;
    int dev_id_ = 0;
    DeviceMode mode_ = DeviceMode::Unknown;
    uint32_t chip_id_ = 0;
    int domain_bdf_ = 0;
    uint32_t total_heaps_ = 1u;
    uint32_t ion_heap_mask_ = 1u;
    bool explicit_heap_mask_ = false;
    std::shared_ptr<RuntimeDevice> device_;
    int32_t func_id_ = 0;               // sg_api_multi_fullnet
    std::vector<uint8_t> launch_scratch_; // Reused serialization buffer (protected by device_->submit_mu)
};

// RAII exception-safety guard: drains in-flight async launches on stack unwind.
class AsyncScopeGuard {
public:
    explicit AsyncScopeGuard(BareRuntime& rt) noexcept : rt_(&rt) {}
    ~AsyncScopeGuard() {
        if (rt_ && !dismissed_) {
            try {
                rt_->sync_if_inflight();
            } catch (...) {
            }
        }
    }
    AsyncScopeGuard(const AsyncScopeGuard&) = delete;
    AsyncScopeGuard& operator=(const AsyncScopeGuard&) = delete;

    void dismiss() noexcept { dismissed_ = true; }

private:
    BareRuntime* rt_ = nullptr;
    bool dismissed_ = false;
};

// ============================================================================
// DeviceLink & MultiDeviceGroup (Topology-Agnostic N-Chip Interconnect)
// ============================================================================

struct DeviceLinkStats {
    std::atomic<uint64_t> direct_copies{0};
    std::atomic<uint64_t> host_copies{0};
    std::atomic<uint64_t> d2d_copies{0};
    std::atomic<uint64_t> allreduces{0};
    std::atomic<uint64_t> bytes_transferred{0};
};

// Pure C++17 BF16 elementwise accumulation helper (exact FP32 sum + RNE BF16 rounding; NEON on aarch64).
void bf16_add_inplace(uint16_t* dst, const uint16_t* src, size_t n_elems) noexcept;

// Topology-agnostic cross-device transfer & AllReduce link (NEVER calls bm_memcpy_p2p / bm_memcpy_c2c).
// Automatically selects zero-copy mmap<->DMA when either endpoint supports ION mmap, and falls back
// to bounded double-buffered Host staging for pure 2x/Nx PCIe EP or when CV84X6_FORCE_HOST_XFER=1.
class DeviceLink {
public:
    static constexpr size_t kStagingChunkBytes = 2ULL * 1024ULL * 1024ULL;
    static constexpr size_t kAllReduceChunkElems = 128ULL * 1024ULL; // 256 KiB BF16 per pipeline tile

    explicit DeviceLink(bool force_host_xfer = force_host_xfer_env());
    ~DeviceLink() = default;

    DeviceLink(const DeviceLink&) = delete;
    DeviceLink& operator=(const DeviceLink&) = delete;

    // PP workers can still be transferring the previous batch when the caller
    // refreshes this independent policy bit. It publishes no buffer state.
    bool force_host_xfer() const noexcept { return force_host_xfer_.load(std::memory_order_relaxed); }
    void set_force_host_xfer(bool force) noexcept { force_host_xfer_.store(force, std::memory_order_relaxed); }

    TransferPath copy_d2d(IonBuffer& dst, size_t dst_off,
                          IonBuffer& src, size_t src_off,
                          size_t bytes);
    TransferPath copy_d2d(IonBuffer& dst, size_t dst_off,
                          const IonBuffer& src, size_t src_off,
                          size_t bytes);

    // Deterministic BF16 AllReduce (Sum in FP32, RNE to BF16) across N >= 2 devices.
    // After return, every bufs[r] at offs[r] holds identical sum_{i=0..N-1} input[i].
    TransferPath allreduce_bf16_sum(IonBuffer* const* bufs,
                                    const size_t* offs,
                                    size_t n_devs,
                                    size_t n_elems);

    const DeviceLinkStats& stats() const noexcept { return stats_; }

private:
    std::atomic<bool> force_host_xfer_{false};
    std::mutex staging_mu_;
    std::vector<uint8_t> staging_a_;
    std::vector<uint8_t> staging_b_;
    std::vector<std::vector<uint16_t>> ar_staging_;
    DeviceLinkStats stats_;
};

// RAII N-device concurrent execution group with low-latency persistent worker threads.
// Rank 0 runs on the calling thread; ranks 1..N-1 run on dedicated worker threads.
class MultiDeviceGroup {
public:
    explicit MultiDeviceGroup(std::vector<BareRuntime*> runtimes,
                              bool force_host_xfer = force_host_xfer_env());
    ~MultiDeviceGroup();

    MultiDeviceGroup(const MultiDeviceGroup&) = delete;
    MultiDeviceGroup& operator=(const MultiDeviceGroup&) = delete;

    size_t size() const noexcept { return runtimes_.size(); }
    BareRuntime* runtime(size_t rank) const { return runtimes_.at(rank); }
    DeviceLink& link() noexcept { return link_; }
    const DeviceLink& link() const noexcept { return link_; }

    // Hardware C2C AllReduce availability (probed lazily via dlsym on libbmlib.so.0).
    bool c2c_allreduce_ready() const noexcept { return c2c_status_.available; }
    const C2cTopologyStatus& c2c_status() const noexcept { return c2c_status_; }
    ScclInitInfo sccl_info(size_t rank) const noexcept {
        if (!c2c_status_.available || rank >= c2c_status_.chip_num) return ScclInitInfo{};
        ScclInitInfo info;
        info.chip_num = c2c_status_.chip_num;
        info.rank = static_cast<uint32_t>(rank);
        info.sccl_algo = (c2c_status_.topology_kind == C2cTopologyKind::QuadCascade) ? 1u : 0u;
        info.chip_map_start = c2c_status_.chip_map_start;
        return info;
    }
    void refresh_c2c_topology(bool force_host_xfer);

    // Execute fn(rank) simultaneously across all ranks [0..N-1].
    // Multi-rank groups serialize submissions. Each round joins all ranks
    // before rethrowing the first exception in rank order.
    // A callback must not submit recursively to this group.
    void parallel_run(const std::function<void(size_t rank)>& fn);

    // Drain in-flight work on all devices in parallel; rethrows the first error after all ranks complete.
    void sync_all();

    // Non-throwing variant for C ABI boundaries (e.g. void backend synchronize callbacks).
    // Attempts to sync every rank, updates group fault state, and returns true iff all ranks succeeded.
    bool sync_all_noexcept(std::string* first_error = nullptr) noexcept;

    bool faulted() const noexcept { return faulted_.load(std::memory_order_acquire); }
    void clear_fault() noexcept { faulted_.store(false, std::memory_order_release); }

private:
    struct WorkerState;
    void stop_workers() noexcept;

    std::vector<BareRuntime*> runtimes_;
    DeviceLink link_;
    C2cTopologyStatus c2c_status_;
    std::atomic<bool> faulted_{false};
    std::unique_ptr<WorkerState> state_;
    std::vector<std::thread> workers_;
};

} // namespace cv84x6
