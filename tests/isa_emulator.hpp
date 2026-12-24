#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"
#include "isa_verifier.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6 {

// Pure C++17 open-source functional ISA emulator for CV84X6 binary command streams (G3).
//   - Zero hardware, zero proprietary SDK dependencies.
//   - Pre-fills virtual ION regions and per-core 16-lane x 256 KiB LMEM with quiet NaN poison
//     (0x7FC0 in BF16 / 0x7FC07FC0 in FP32) to catch uninitialized memory reads.
//   - Enforces strict bounds checking on every DDR and LMEM load/store.
//   - Executes exact interlocked multi-core BDC + GDMA + MsgSync semantics across 1/2/4 cores.

constexpr uint16_t kEmuPoisonBf16 = 0x7FC0u;      // Quiet NaN in BF16
constexpr uint32_t kEmuPoisonU32 = 0x7FC07FC0u;   // Quiet NaN in both FP32 and packed BF16

struct EmuRegion {
    uint8_t tag = 0;
    uint64_t base_offset = 0; // Optional offset bias (normally 0)
    std::vector<uint8_t> data;
    bool writable = true;
};

struct EmuStats {
    uint64_t bdc_executed = 0;
    uint64_t gdma_executed = 0;
    uint64_t msg_sync_barriers = 0;
    uint64_t dma_bytes_read = 0;
    uint64_t dma_bytes_written = 0;
    uint64_t scheduler_ticks = 0;
};

struct EmuResult {
    bool ok = false;
    std::string error;
    EmuStats stats;
};

class IsaEmulator {
public:
    IsaEmulator() = default;

    // Allocate a virtual ION/DDR region bound to 5-bit `tag` (1..29), pre-filled with NaN poison.
    // `size_bytes` is rounded up to 256B internally for realistic ION granularity.
    uint8_t* alloc_region(uint8_t tag, size_t size_bytes, bool writable = true,
                          bool poison_nan = true);

    // Attach an alias tag pointing to an offset inside an already-allocated region's data
    // (models CV84X6 Tag base shifting, e.g. kTagKvKWrite shifted by +pos*head_dim*2).
    void bind_alias_region(uint8_t alias_tag, uint8_t backing_tag, uint64_t byte_offset,
                           size_t size_bytes, bool writable = true);

    // Clear all regions and aliases.
    void clear_regions();

    // Access region bytes for uploading test inputs or reading back emulated outputs.
    uint8_t* region_data(uint8_t tag);
    const uint8_t* region_data(uint8_t tag) const;
    size_t region_size(uint8_t tag) const;

    // Copy typed host vector into / out of a region at byte_offset.
    void write_region(uint8_t tag, uint64_t byte_offset, const void* src, size_t bytes);
    void read_region(uint8_t tag, uint64_t byte_offset, void* dst, size_t bytes) const;

    // Execute a finalized MultiCoreCmdBuffer across its configured 1/2/4 cores.
    // Optionally poisons all per-core LMEM (16 lanes x 256 KiB) with NaN before launch.
    EmuResult execute(const MultiCoreCmdBuffer& cmd_buf, bool poison_lmem = true);

    // Execute a sequence of finalized MultiCoreCmdBuffers (multi-cmd_group chain),
    // poisoning LMEM before each group to catch cross-group stale-LMEM leaks.
    EmuResult execute_groups(const std::vector<const MultiCoreCmdBuffer*>& groups,
                             bool poison_lmem = true);

    // Execute a synchronized 2-rank (2-chip) 9-engine (4x BDC + 4x GDMA + CDMA + 1 MiB L2 SRAM)
    // hardware C2C AllReduce program across two independent IsaEmulator instances.
    static EmuResult execute_dual_rank_c2c(IsaEmulator& rank0,
                                           IsaEmulator& rank1,
                                           const MultiCoreCmdBuffer& cmd0,
                                           const MultiCoreCmdBuffer& cmd1,
                                           bool poison_lmem = true);

private:
    struct AliasBinding {
        uint8_t backing_tag = 0;
        uint64_t base_offset = 0;
        size_t size = 0;
        bool writable = true;
    };

    bool resolve_ddr(uint8_t tag, uint64_t offset, size_t bytes, bool is_write,
                     uint8_t*& out_ptr, std::string& err);
    bool exec_gdma_op_impl(const DecodedGdma& cmd, void* lmem_ptr,
                           std::vector<uint8_t>* l2_sram, EmuStats& stats, std::string& err);

    std::unordered_map<uint8_t, EmuRegion> regions_;
    std::unordered_map<uint8_t, AliasBinding> aliases_;
};

} // namespace cv84x6
