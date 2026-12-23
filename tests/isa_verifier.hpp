#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cv84x6 {

// Decoded view of any single CV84X6 binary BDC (TIU) or GDMA descriptor.
// Used by both the offline static auditor (G2) and the software ISA emulator (G3).

enum class BdcKind : uint8_t {
    Unknown = 0,
    Mm2,     // tsk_typ = 2  (32B)
    Ar,      // tsk_typ = 3  (64B)
    RqDq,    // tsk_typ = 4  (48B)
    CwBc,    // tsk_typ = 5  (32B)
    Sfu,     // tsk_typ = 9  (64B)
    Reduce,  // tsk_typ = 11 (48B)
    Cmp,     // tsk_typ = 13 (64B)
    Sys,     // tsk_typ = 15 (16B)
};

enum class GdmaKind : uint8_t {
    Unknown = 0,
    Tensor,  // cmd_type = 0 (96B)
    Matrix,  // cmd_type = 1 (96B)
    General, // cmd_type = 3 (96B)
    Sys,     // cmd_type = 6 (16B)
    Gather,  // cmd_type = 7 (96B)
};

enum class CdmaKind : uint8_t {
    Unknown = 0,
    Send,    // cmd_type = 0 (48B)
    Recv,    // cmd_type = 4 (48B)
    Sys,     // cmd_type = 7 (16B)
};

struct DecodedBdc {
    BdcKind kind = BdcKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;       // 1-based command ID in stream
    uint32_t dep_raw = 0;
    bool dep_enable = false;
    uint32_t dep_id = 0;
    uint8_t tsk_typ = 0;
    uint8_t tsk_eu_typ = 0;

    // Populated variant fields
    Mm2Desc mm2{};
    ArDesc ar{};
    RqDqDesc rq_dq{};
    CwBcDesc cw_bc{};
    SfuDesc sfu{};
    ReduceDesc reduce{};
    CmpDesc cmp{};
    TiuSysDesc sys{};
};

struct DecodedGdma {
    GdmaKind kind = GdmaKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;       // 1-based command ID in stream
    uint32_t dep_raw = 0;
    bool dep_enable = false;
    uint32_t dep_id = 0;
    uint8_t cmd_type = 0;
    uint8_t sp_func = 0;

    // Populated variant fields
    DmaTensorDesc tensor{};
    DmaMatrixDesc matrix{};
    DmaGeneralDesc general{};
    DmaGatherDesc gather{};
    DmaSysDesc sys{};
};

struct DecodedCdma {
    CdmaKind kind = CdmaKind::Unknown;
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    uint32_t cmd_id = 0;
    uint8_t cmd_type = 0;
    uint8_t sp_func = 0;

    CdmaSendDesc send{};
    CdmaRecvDesc recv{};
    CdmaSysDesc sys{};
};

// Decode full BDC / GDMA / CDMA streams into structured descriptors.
// Returns false and populates err on any malformed opcode, truncation, or bad trailer.
bool decode_bdc_stream(const uint8_t* data, size_t size,
                       std::vector<DecodedBdc>& out, std::string* err = nullptr);
bool decode_gdma_stream(const uint8_t* data, size_t size,
                        std::vector<DecodedGdma>& out, std::string* err = nullptr);
bool decode_cdma_stream(const uint8_t* data, size_t size,
                        std::vector<DecodedCdma>& out, std::string* err = nullptr);

struct VerifyOptions {
    bool check_alignment = true;      // Gate 1: TPU coprocessor 256B Tag base alignment
    bool check_lmem_bounds = true;    // Gate 2: LMEM 256 KiB / lane capacity & no wraparound
    bool check_msg_sync = true;       // Gate 3: 1/2/4-core MsgSync slot isolation & deadlock freedom
    bool check_patch_table = true;    // Gate 4: 45-bit PatchTable offsets & Tag preservation
    bool check_dep_deadlock = true;   // Intra-core BDC<->GDMA cmd_id_dep reachability
    bool strict_bindings = false;     // Require every DDR tag referenced by GDMA to exist in bindings
};

struct VerifyReport {
    bool ok = false;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    uint32_t total_bdc_cmds = 0;
    uint32_t total_gdma_cmds = 0;
    uint32_t total_cdma_cmds = 0;
    uint32_t total_msg_sync_ops = 0;
    uint32_t total_patch_slots = 0;
    uint32_t peak_lmem_bytes_per_lane = 0;
    std::array<uint32_t, kCoreNum> core_peak_lmem = {0, 0, 0, 0};
    std::vector<std::string> errors;

    std::string summary() const;
};

// Static offline audit of a finalized MultiCoreCmdBuffer and optional TensorBindings.
VerifyReport verify_cmd_buffer(const MultiCoreCmdBuffer& cmd_buf,
                               const std::vector<TensorBinding>& bindings = {},
                               const VerifyOptions& opts = {});

// Convenience overload auditing a MultiFullnetRequest's bindings + payload ceiling as well.
VerifyReport verify_multi_fullnet(const MultiCoreCmdBuffer& cmd_buf,
                                  const MultiFullnetRequest& req,
                                  const VerifyOptions& opts = {});

// Helper: compute exact element byte width for TIU / DMA formats.
uint32_t tiu_prec_bits(TiuPrec p);
uint32_t dma_format_bits(DmaFormat f);

} // namespace cv84x6
