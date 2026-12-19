#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/types.hpp"

#include <cstdint>

namespace cv84x6 {

struct Dq2MatMulConfig {
    uint32_t M = 1;               // Batch / sequence tokens (>= 1)
    uint32_t K = 1024;            // Input hidden dim (multiple of group_size)
    uint32_t N = 1024;            // Output dim (>= 1)
    uint32_t group_size = 32;     // 32 / 64 / 128 / 256 (for W6, each u32 holds 2 packed BF16 g=16 scales)
    uint32_t weight_bits = 4;     // 4 (W4), 5 (compact Q5_K), 6 (compact Q6_K), or 8 (W8)
    bool weight_signed = false;   // false = uint4/uint8 (standard dq2)

    // Tagged DDR addressing (defaults to Weight-as-Input Tags 4..7)
    uint8_t tag_input = 4;
    uint8_t tag_output = 5;
    uint8_t tag_scale_zp = 6;
    uint8_t tag_weight = 7;

    uint64_t offset_input = 0;
    uint64_t offset_output = 0;
    uint64_t offset_scale_zp = 0;
    uint64_t offset_weight = 0;

    // Optional slot ID recorded in PatchTable (useful when chaining multiple ops)
    uint32_t patch_slot_id = 0;

    // Optional override of tile sizes (0 = auto-select optimal LMEM double-buffered tiling)
    uint32_t force_tm = 0;
    uint32_t force_tk = 0;
    uint32_t force_tn = 0;

    // Barrier message IDs (default 0x18 start, 0x18 end — matches hardware convention)
    bool emit_barriers = true;
    uint16_t start_msg_id = 0x18;
    uint16_t end_msg_id = 0x18;
};

struct Dq2MatMulTilingInfo {
    uint32_t tm = 0;
    uint32_t tk = 0;
    uint32_t tn = 0;
    bool use_decode_transpose_path = false; // M == 1: W_dq @ X^T + wc_ts
    bool preload_all_scale_zp = false;
    uint32_t peak_lmem_bytes_per_lane = 0;
    uint32_t core_n_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t core_n_len[kCoreNum] = {0, 0, 0, 0};
};

// Compute optimal 4-core LMEM double-buffered tiling for any (M, K, N)
Dq2MatMulTilingInfo plan_dq2_matmul_tiling(const Dq2MatMulConfig& cfg);

// Emit a complete 4-core dq2 W4/W8 BF16 MatMul into an existing MultiCoreCmdBuffer
// (does NOT call finalize(), so Phase 2 can chain multiple ops into a single cmd_group!)
Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg);

// Convenience helper: generate and finalize a standalone 4-core MultiCoreCmdBuffer
MultiCoreCmdBuffer jit_dq2_matmul_4core(const Dq2MatMulConfig& cfg,
                                        Dq2MatMulTilingInfo* out_tiling = nullptr);

} // namespace cv84x6
