#include "sim_topology.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__linux__) || defined(__unix__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cv84x6::sim {

namespace {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

// Per-tier virtual ION capacities (TPU heap 0 + VPP heap 1) matching real CV84X6 memory_edit profiles.
void heap_sizes_for_tier(SimMemTier tier, bool is_soc,
                         uint64_t& out_heap0, uint64_t& out_heap1) noexcept {
    if (!is_soc) {
        // PCIe EP exposes TPU ION heap 0 + secondary VPP heap 1 matching board DDR tier.
        switch (tier) {
            case SimMemTier::Mem16G:
                out_heap0 = 12ULL * kGiB;
                out_heap1 = 2ULL * kGiB;
                return;
            case SimMemTier::Mem32G:
                out_heap0 = 24ULL * kGiB - 256ULL * kMiB; // 24320 MiB typical EP heap0
                out_heap1 = 4ULL * kGiB;
                return;
            case SimMemTier::Mem64G:
                out_heap0 = 50ULL * kGiB;
                out_heap1 = 8ULL * kGiB;
                return;
        }
    }
    switch (tier) {
        case SimMemTier::Mem16G:
            out_heap0 = 12ULL * kGiB;
            out_heap1 = 2ULL * kGiB;
            return;
        case SimMemTier::Mem32G:
            out_heap0 = 24ULL * kGiB; // Matches real 32GB CV84X6 EVB TPU ION heap0 (24320-24576 MiB)
            out_heap1 = 4ULL * kGiB;  // Matches VPP ION heap1 (4094 MiB)
            return;
        case SimMemTier::Mem64G:
            out_heap0 = 50ULL * kGiB; // Matches 64GB EVB memory_edit (51200 MiB TPU + 8190 MiB VPP)
            out_heap1 = 8ULL * kGiB;
            return;
    }
    out_heap0 = 24ULL * kGiB;
    out_heap1 = 4ULL * kGiB;
}

VirtualDeviceSpec make_device_spec(int dev_id, bool is_soc, SimMemTier tier, int bdf) {
    VirtualDeviceSpec spec;
    spec.dev_id = dev_id;
    spec.is_soc = is_soc;
    spec.chip_id = 0x1688u;
    spec.core_count = 4u;
    spec.domain_bdf = bdf;

    uint64_t h0 = 0, h1 = 0;
    heap_sizes_for_tier(tier, is_soc, h0, h1);

    // Distinct 64-bit physical address windows per heap (256B-aligned, matching CV84X6 >4 GiB DDR space).
    // Keep offsets strictly below 40-bit tag offset ceiling (1 TiB).
    const uint64_t heap0_base = 0x100000000ULL; // 4 GiB base
    const uint64_t heap1_base = 0x2000000000ULL; // 128 GiB base
    spec.heaps.push_back(VirtualHeapSpec{0u, heap0_base, h0});
    if (h1 > 0) {
        spec.heaps.push_back(VirtualHeapSpec{1u, heap1_base, h1});
    }
    return spec;
}

} // namespace

bool SimTopologyConfig::any_c2c_enabled() const noexcept {
    for (const auto& entry : c2c_matrix) {
        if (entry.pcie_link_num > 0u && entry.send_port[0] >= 0 && entry.recv_port[0] >= 0) {
            return true;
        }
    }
    return false;
}

SimTopologyConfig build_topology_config(SimTopoKind kind, SimMemTier tier, bool dual_all_ep) {
    SimTopologyConfig cfg;
    cfg.kind = kind;
    cfg.mem_tier = tier;
    cfg.dual_all_ep = dual_all_ep;

    switch (kind) {
        case SimTopoKind::SingleSoc:
            cfg.devices.push_back(make_device_spec(0, /*is_soc=*/true, tier, /*bdf=*/0x0000));
            break;
        case SimTopoKind::SingleEp:
            cfg.devices.push_back(make_device_spec(0, /*is_soc=*/false, tier, /*bdf=*/0x0100));
            break;
        case SimTopoKind::DualC2c:
        case SimTopoKind::DualPcie:
            cfg.devices.push_back(make_device_spec(0, /*is_soc=*/!dual_all_ep, tier,
                                                   dual_all_ep ? 0x0100 : 0x0000));
            cfg.devices.push_back(make_device_spec(1, /*is_soc=*/false, tier, 0x0200));
            break;
        case SimTopoKind::DualPcieSw:
            cfg.devices.push_back(make_device_spec(0, /*is_soc=*/false, tier, 0x0100));
            cfg.devices.push_back(make_device_spec(1, /*is_soc=*/false, tier, 0x0200));
            break;
        case SimTopoKind::QuadPcieSw:
        case SimTopoKind::QuadPcieCascade:
            for (int d = 0; d < 4; ++d) {
                cfg.devices.push_back(make_device_spec(d, /*is_soc=*/false, tier,
                                                       (d + 1) * 0x0100));
            }
            break;
    }

    const size_t n = cfg.devices.size();
    cfg.c2c_matrix.assign(n * n, SimC2cPortInfoV2Abi{});
    cfg.routes.resize(n * n);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            auto& entry = cfg.c2c_matrix[i * n + j];
            entry.chip_num = static_cast<uint32_t>(n);
            entry.pcie_link_num = 0u;
            entry.src_device_id[0] = static_cast<uint16_t>(i);
            entry.dst_device_id[0] = static_cast<uint16_t>(j);
            entry.send_port[0] = -1;
            entry.recv_port[0] = -1;
            entry.send_port[1] = -1;
            entry.recv_port[1] = -1;

            auto& rt = cfg.routes[i * n + j];
            rt.src_dev = static_cast<int>(i);
            rt.dst_dev = static_cast<int>(j);
            rt.has_c2c = false;
            rt.hop_count = 0u;
            rt.send_port = -1;
            rt.recv_port = -1;

            if (i == j) continue;

            if (kind == SimTopoKind::DualC2c) {
                const auto hw_mat = build_dual_c2c_topology_matrix();
                const auto& hw_e = hw_mat[i * 2u + j];
                entry.pcie_link_num = 1u;
                entry.src_pcie_id[0] = hw_e.src_pcie_id[0];
                entry.dst_pcie_id[0] = hw_e.dst_pcie_id[0];
                entry.send_port[0] = hw_e.send_port[0];
                entry.recv_port[0] = hw_e.recv_port[0];
                rt.has_c2c = true;
                rt.hop_count = 1u;
                rt.send_port = hw_e.send_port[0];
                rt.recv_port = hw_e.recv_port[0];
                rt.path_hops.push_back(0);
            } else if (kind == SimTopoKind::DualPcie) {
                // No hardware C2C link; transfers traverse PCIe/Host path (1 hop).
                rt.has_c2c = false;
                rt.hop_count = 1u;
                rt.path_hops.push_back(0);
            } else if (kind == SimTopoKind::DualPcieSw) {
                // 2-chip PCIe Gen4 x4 Switch topology (2x pure EP, BAR4 P2P forwarding):
                // Matches sim/hw_profile.hpp build_dual_pcie_sw_topology_matrix() verbatim
                // (src_pcie_id=0, dst_pcie_id=0, chip0->1 port 0/0, chip1->0 port 1/1).
                const auto hw_mat = build_dual_pcie_sw_topology_matrix();
                const auto& hw_e = hw_mat[i * 2u + j];
                entry.pcie_link_num = 1u;
                entry.src_pcie_id[0] = hw_e.src_pcie_id[0];
                entry.dst_pcie_id[0] = hw_e.dst_pcie_id[0];
                entry.send_port[0] = hw_e.send_port[0];
                entry.recv_port[0] = hw_e.recv_port[0];
                rt.has_c2c = true;
                rt.hop_count = 1u;
                rt.send_port = hw_e.send_port[0];
                rt.recv_port = hw_e.recv_port[0];
                rt.path_hops.push_back(static_cast<int>(i));
                rt.path_hops.push_back(static_cast<int>(j));
            } else if (kind == SimTopoKind::QuadPcieSw) {
                // 4-chip PCIe Gen4 Switch star topology: every pair (i != j) connects
                // through the central Switch in 1 logical hop; C2C matrix matches
                // sim/hw_profile.hpp build_quad_pcie_sw_topology_matrix().
                const auto hw_mat = build_quad_pcie_sw_topology_matrix();
                const auto& hw_e = hw_mat[i * 4u + j];
                entry.pcie_link_num = 1u;
                entry.src_pcie_id[0] = hw_e.src_pcie_id[0];
                entry.dst_pcie_id[0] = hw_e.dst_pcie_id[0];
                entry.send_port[0] = hw_e.send_port[0];
                entry.recv_port[0] = hw_e.recv_port[0];
                rt.has_c2c = true;
                rt.hop_count = 1u;
                rt.send_port = hw_e.send_port[0];
                rt.recv_port = hw_e.recv_port[0];
                // Path traverses EP_i uplink (link i) and EP_j downlink (link j) + shared switch fabric
                rt.path_hops.push_back(static_cast<int>(i));
                rt.path_hops.push_back(static_cast<int>(j));
            } else if (kind == SimTopoKind::QuadPcieCascade) {
                // Daisy-chain cascade: Chip0 <-> Chip1 <-> Chip2 <-> Chip3 (ZERO 3<->0 link).
                // Adjacent chips (|i - j| == 1) match sim/hw_profile.hpp cascade matrix.
                const auto hw_mat = build_quad_pcie_cascade_topology_matrix();
                const auto& hw_e = hw_mat[i * 4u + j];
                const size_t lo = std::min(i, j);
                const size_t hi = std::max(i, j);
                const size_t hops = hi - lo;
                rt.hop_count = static_cast<uint32_t>(hops);
                for (size_t k = lo; k < hi; ++k) {
                    rt.path_hops.push_back(static_cast<int>(k));
                }
                if (hops == 1u) {
                    entry.pcie_link_num = 1u;
                    entry.src_pcie_id[0] = hw_e.src_pcie_id[0];
                    entry.dst_pcie_id[0] = hw_e.dst_pcie_id[0];
                    entry.send_port[0] = hw_e.send_port[0];
                    entry.recv_port[0] = hw_e.recv_port[0];
                    rt.has_c2c = true;
                    rt.send_port = hw_e.send_port[0];
                    rt.recv_port = hw_e.recv_port[0];
                } else {
                    // Multi-hop indirect route (no single-hop direct port; routed via intermediate hops)
                    entry.pcie_link_num = 0u;
                    entry.src_pcie_id[0] = static_cast<uint8_t>(i);
                    entry.dst_pcie_id[0] = static_cast<uint8_t>(j);
                    rt.has_c2c = false;
                }
            }
        }
    }

    return cfg;
}

namespace {

bool parse_optional_heap_mib_env(const char* name, bool allow_zero, uint64_t& out_bytes) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(raw, &end, 10);
    if (errno != 0 || !end || *end != '\0' || (!allow_zero && mib == 0ULL) || mib > 262144ULL) {
        throw std::invalid_argument(std::string("Invalid ") + name + ": '" + raw + "'");
    }
    out_bytes = static_cast<uint64_t>(mib) * kMiB;
    return true;
}

} // namespace

SimTopologyConfig build_topology_from_env() {
    const char* raw_topo = std::getenv("CV84X6_SIM_TOPO");
    const char* raw_tier = std::getenv("CV84X6_SIM_MEM_TIER");
    const char* raw_dual_ep = std::getenv("CV84X6_SIM_DUAL_EP");
    const SimTopoKind kind = raw_topo ? parse_topo_kind(raw_topo) : SimTopoKind::SingleSoc;
    const SimMemTier tier = raw_tier ? parse_mem_tier(raw_tier) : SimMemTier::Mem32G;
    const bool dual_ep = (raw_dual_ep && raw_dual_ep[0] != '\0' && std::strcmp(raw_dual_ep, "0") != 0);
    SimTopologyConfig cfg = build_topology_config(kind, tier, dual_ep);

    uint64_t h0_override = 0;
    uint64_t h1_override = 0;
    const bool has_h0 = parse_optional_heap_mib_env("CV84X6_SIM_HEAP0_MIB", /*allow_zero=*/false, h0_override);
    const bool has_h1 = parse_optional_heap_mib_env("CV84X6_SIM_HEAP1_MIB", /*allow_zero=*/true, h1_override);
    if (has_h0 || has_h1) {
        constexpr uint64_t kHeap0Base = 0x100000000ULL;
        constexpr uint64_t kHeap1Base = 0x2000000000ULL;
        for (auto& dev : cfg.devices) {
            if (has_h0 && !dev.heaps.empty()) {
                dev.heaps[0].total_bytes = h0_override;
            }
            if (has_h1) {
                auto it = std::find_if(dev.heaps.begin(), dev.heaps.end(),
                                       [](const VirtualHeapSpec& h) { return h.heap_id == 1u; });
                if (h1_override == 0ULL) {
                    if (it != dev.heaps.end()) dev.heaps.erase(it);
                } else if (it != dev.heaps.end()) {
                    it->total_bytes = h1_override;
                } else {
                    const uint64_t base1 = (dev.heaps.empty() || dev.heaps[0].base_phys_addr + dev.heaps[0].total_bytes <= kHeap1Base)
                                               ? kHeap1Base
                                               : (kHeap0Base + dev.heaps[0].total_bytes + kGiB);
                    dev.heaps.push_back(VirtualHeapSpec{1u, base1, h1_override});
                }
            }
        }
    }
    return cfg;
}

VirtualC2cIniDir::~VirtualC2cIniDir() {
    cleanup();
}

bool VirtualC2cIniDir::setup(const SimTopologyConfig& topo, bool force_override) {
    cleanup();
    if (!topo.any_c2c_enabled()) {
        return false;
    }
#if defined(__linux__) || defined(__unix__)
    const char* existing = std::getenv("TPU_C2C_INI_DIR");
    if (!force_override && existing && existing[0] != '\0') {
        bool complete = true;
        for (size_t i = 0; i < topo.num_devices(); ++i) {
            const std::string probe = std::string(existing) + "/chip" + std::to_string(i) + ".ini";
            if (::access(probe.c_str(), R_OK) != 0) complete = false;
        }
        if (complete) return true;
    }

    const char* tmp_base = std::getenv("TMPDIR");
    std::string tmpl = (tmp_base && tmp_base[0] != '\0') ? std::string(tmp_base) : std::string("/tmp");
    if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "cv84x6-sim-c2c-XXXXXX";

    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* created = ::mkdtemp(buf.data());
    if (!created) {
        return false;
    }
    dir_path_ = created;
    owner_pid_ = ::getpid();

    const size_t n = topo.num_devices();
    for (size_t i = 0; i < n; ++i) {
        const std::string ini_path = dir_path_ + "/chip" + std::to_string(i) + ".ini";
        std::ofstream ofs(ini_path);
        ofs << "[chip]\n";
        ofs << "device_id = " << i << "\n";
        ofs << "topology = " << topo_name(topo.kind) << "\n";
        ofs << "chip_num = " << n << "\n";
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const auto& e = topo.c2c_entry(i, j);
            if (e.pcie_link_num > 0u) {
                ofs << "link_" << j << "_send_port = " << static_cast<int>(e.send_port[0]) << "\n";
                ofs << "link_" << j << "_recv_port = " << static_cast<int>(e.recv_port[0]) << "\n";
            }
        }
        ofs.close();
        if (!ofs) {
            cleanup();
            return false;
        }
    }

    if (existing) {
        had_prev_env_ = true;
        prev_env_ = existing;
    } else {
        had_prev_env_ = false;
        prev_env_.clear();
    }
    if (::setenv("TPU_C2C_INI_DIR", dir_path_.c_str(), 1) != 0) {
        cleanup();
        return false;
    }
    set_env_ = true;
    return true;
#else
    (void)topo;
    (void)force_override;
    return false;
#endif
}

void VirtualC2cIniDir::cleanup() noexcept {
#if defined(__linux__) || defined(__unix__)
    const char* current = std::getenv("TPU_C2C_INI_DIR");
    if (set_env_ && current && dir_path_ == current) {
        if (had_prev_env_) {
            ::setenv("TPU_C2C_INI_DIR", prev_env_.c_str(), 1);
        } else {
            ::unsetenv("TPU_C2C_INI_DIR");
        }
    }
    set_env_ = false;
    // A forked child inherits this object but does not own the parent's files.
    if (!dir_path_.empty() && owner_pid_ == ::getpid()) {
        for (int i = 0; i < 16; ++i) {
            const std::string p = dir_path_ + "/chip" + std::to_string(i) + ".ini";
            ::unlink(p.c_str());
        }
        ::rmdir(dir_path_.c_str());
    }
    dir_path_.clear();
#endif
}

} // namespace cv84x6::sim
