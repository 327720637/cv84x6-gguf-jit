#pragma once

#include "cv84x6/bitpack.hpp"
#include "cv84x6/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cv84x6 {

// Bit 20 of cmd_id_dep enables hardware engine-to-engine dependency interlocking
// on normal TIU and GDMA ops (SYS/sDMA_sys send/wait use raw dep id without bit 20).
constexpr uint32_t kCmdIdDepEnable = 1u << 20;

inline constexpr uint32_t make_op_dep(uint32_t other_engine_id) {
    return kCmdIdDepEnable | (other_engine_id & 0xFFFFFu);
}

// ============================================================================
// CV84X6 ISA Enums (from target_cv84x6/regdef.py & opdef.py)
// ============================================================================

enum class TiuPrec : uint8_t {
    Int8 = 0,     // INT8 / UINT8 (sign controlled by opt_*_sign)
    Bf16 = 1,     // CV84X6 hardware 16-bit float (BF16 in standard mode)
    Fp32 = 2,
    Int16 = 3,
    Int32 = 4,
    Fp4 = 5,
    Int4 = 6,     // INT4 / UINT4
    Fp8 = 7,
};

enum class DmaFormat : uint8_t {
    Int8 = 0,     // 1B (INT8 / UINT8 / packed INT4 bytes)
    Fp16 = 1,     // 2B FP16
    Fp32 = 2,     // 4B FP32
    Int16 = 3,    // 2B INT16 / UINT16
    Int32 = 4,    // 4B INT32 / UINT32 (used for dq2 scale_zp u32)
    Bf16 = 5,     // 2B BF16
    Int4 = 6,     // 4-bit
    Fp8 = 7,      // 1B FP8
};

enum class DmaSpFunc : uint8_t {
    None = 0,
    Transpose = 1,
    Broadcast = 3,
    Distribute = 4,
};

enum class DmaSysSpFunc : uint8_t {
    ChainEnd = 0,
    Nop = 1,
    SysTrWr = 2,
    SendMsg = 3,
    WaitMsg = 4,
};

// CV84X6 On-Chip L2 SRAM physical address (untagged h13 = 0) & size (1 MiB)
constexpr uint64_t kL2SramBaseAddr = 0x26d20000ULL;
constexpr uint64_t kL2SramSizeBytes = 0x100000ULL;

// Reserved 4-core MsgSync slots strictly within [0x18..0x2F] (< 48, zero collision):
//   [0x18..0x29] (18 slots): normal 8-engine (4-core BDC+GDMA) barriers
//   [0x2A..0x2B] ( 2 slots): 4-engine GDMA-only barriers for C2C L2 SRAM staging
//   [0x2C..0x2F] ( 4 slots): 2-engine Core 3 GDMA <-> CDMA handshakes (2 alternating pairs)
constexpr uint16_t kC2cGdmaBarrierBase = 0x2Au;
constexpr uint16_t kC2cCdmaSyncBase = 0x2Cu;

enum class CdmaReduceOp : uint8_t {
    Nop = 0,
    Mul = 1,
    Max = 2,
    Min = 3,
    Add = 4,
};

enum class CdmaSysSpFunc : uint8_t {
    ChainEnd = 0,
    Nop = 1,
    TxSendMsg = 3,
    TxWaitMsg = 4,
};

enum class SysEuType : uint8_t {
    Spb = 1,
    SendMsg = 8,
    WaitMsg = 9,
    RandSeed = 13,
    End = 31,
};

enum class RqDqEuType : uint8_t {
    Rq0 = 0,
    Rq1 = 1,
    Dq0 = 3,
    Dq1 = 4,
    Dq2 = 5,
    Qt0 = 6,
};

enum class Mm2EuType : uint8_t {
    NN = 4,
    NT = 5,
    TT = 6,
    Tf32 = 7,
};

enum class CwBcEuType : uint8_t {
    CwTs = 0,
    WcTs = 1,
    LCopy = 2,
    LBc = 3,
    SBc = 4,
    SDistribute = 5,
};

enum class ArEuType : uint8_t {
    Mul = 0,
    Not = 1,
    Add = 2,
    Sub = 3,
    Max = 4,
    Min = 5,
    LogicShift = 6,
    And = 7,
    Or = 8,
    Xor = 9,
    SelectGt = 10,
    SelectEq = 11,
    Div = 12,
    SelectLt = 13,
    Cast = 14,
    AddSatu = 15,
    SubSatu = 16,
    Clamp = 17,
    Mac = 18,
    Copy = 19,
    MulSatu = 20,
    ArithShift = 21,
    RotateShift = 22,
    MulDhr = 23,
    Abs = 26,
    FsubAbs = 27,
    CopyMb = 28,
    GetFirstOne = 29,
    GetFirstZero = 30,
    FuseMulCast = 31,
};

enum class SfuEuType : uint8_t {
    Taylor4x = 12,
    Taylor = 13,
    Normalize = 15,
    Rsqrt = 17,
};

enum class ReduceEuType : uint8_t {
    Max = 0,
    AbsMax = 1,
    Min = 2,
    Sum = 3,
    PowerSum = 4,
};

enum class CmpEuType : uint8_t {
    GtAndSg = 22,
    Sg = 23,
    Se = 24,
    LtAndSl = 25,
    Sl = 26,
};

enum class ShortStride : uint8_t {
    AlignEu = 0,
    Compact = 1,
    Offset = 2,
    UserStride = 3,
    AlignLine = 4,
    T4 = 5,
    T5 = 6,
};

// ============================================================================
// Hardware Descriptors (Exact bitfield layouts from target_cv84x6/regdef.py)
// ============================================================================

// 1. DMA_tensor (96 bytes = 768 bits)
struct DmaTensorDesc {
    static constexpr size_t kSize = 96;
    static constexpr size_t kSrcAddrBitOffset = 512; // byte 0x40, 45 bits (l32 + h13)
    static constexpr size_t kDstAddrBitOffset = 576; // byte 0x48, 45 bits (l32 + h13)

    uint8_t intr_en = 0;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 0;
    uint8_t cmd_short = 0;
    uint8_t cmd_type = 0; // DMA_tensor opcode = 0
    DmaSpFunc sp_func = DmaSpFunc::None;
    uint8_t fill_constant_en = 0;
    DmaFormat src_data_format = DmaFormat::Int8;
    uint32_t cmd_id_dep = 0; // 21-bit (bit 20 = enable)
    uint8_t break_point = 0;
    uint32_t constant_value = 0;

    uint32_t src_nstride = 0;
    uint32_t src_cstride = 0;
    uint32_t src_hstride = 0;
    uint32_t src_wstride = 1;

    uint32_t dst_nstride = 0;
    uint32_t dst_cstride = 0;
    uint32_t dst_hstride = 0;
    uint32_t dst_wstride = 1;

    uint16_t src_nsize = 1;
    uint16_t src_csize = 1;
    uint16_t src_hsize = 1;
    uint16_t src_wsize = 1;

    uint16_t dst_nsize = 1;
    uint16_t dst_csize = 1;
    uint16_t dst_hsize = 1;
    uint16_t dst_wsize = 1;

    uint64_t src_addr = 0; // 45-bit tagged address
    uint64_t dst_addr = 0; // 45-bit tagged address

    uint8_t reduce_enable = 0;
    uint8_t reduce_opcode = 0;
    uint8_t reduce_op_sum = 0;
    uint16_t scale_const_val = 0;

    uint32_t default_lanemask1 = 0xFFFFFFFFu;
    uint32_t default_lanemask2 = 0xFFFFFFFFu;

    std::array<uint8_t, kSize> encode() const;
};

// 2. DMA_matrix (96 bytes = 768 bits)
struct DmaMatrixDesc {
    static constexpr size_t kSize = 96;
    static constexpr size_t kSrcAddrBitOffset = 512;
    static constexpr size_t kDstAddrBitOffset = 576;

    uint8_t intr_en = 0;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 0;
    uint8_t cmd_short = 0;
    uint8_t cmd_type = 1; // DMA_matrix opcode = 1
    uint8_t sp_func = 0;  // 0: normal, 1: transpose
    uint8_t fill_constant_en = 0;
    DmaFormat src_data_format = DmaFormat::Bf16;
    uint32_t cmd_id_dep = 0;
    uint8_t break_point = 0;
    uint32_t constant_value = 0;

    uint32_t src_nstride = 0;
    uint32_t src_cstride = 0;
    uint32_t src_hstride = 0;
    uint32_t src_wstride = 1;

    uint32_t dst_nstride = 0;
    uint32_t dst_cstride = 0;
    uint32_t dst_hstride = 0;
    uint32_t dst_wstride = 1;

    uint16_t src_nsize = 1;
    uint16_t src_csize = 1;
    uint16_t src_hsize = 1;
    uint16_t src_wsize = 1;

    uint16_t dst_nsize = 1;
    uint16_t dst_csize = 1;
    uint16_t dst_hsize = 1;
    uint16_t dst_wsize = 1;

    uint64_t src_addr = 0;
    uint64_t dst_addr = 0;

    uint32_t default_lanemask1 = 0xFFFFFFFFu;
    uint32_t default_lanemask2 = 0xFFFFFFFFu;

    std::array<uint8_t, kSize> encode() const;
};

// 2b. DMA_gather (96 bytes = 768 bits) — hardware indirect gather along H (cmd_type = 7)
struct DmaGatherDesc {
    static constexpr size_t kSize = 96;
    static constexpr size_t kSrcAddrBitOffset = 512;
    static constexpr size_t kDstAddrBitOffset = 576;
    static constexpr size_t kIndexAddrBitOffset = 640;

    uint8_t intr_en = 0;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 0;
    uint8_t cmd_short = 0;
    uint8_t cmd_type = 7;          // DMA_gather opcode = 0x7
    uint8_t sp_func = 0;           // 0 = gdma.gather
    uint8_t fill_constant_en = 0;  // 1 = fill constant_value for out-of-range index
    DmaFormat src_data_format = DmaFormat::Int32;
    uint32_t cmd_id_dep = 0;       // 21-bit (bit 20 = enable)
    uint8_t break_point = 0;
    uint32_t constant_value = 0;

    uint32_t src_cstride = 0;      // in elements
    uint16_t src_hstride = 0;      // in elements (16-bit hardware field, <= 65535)
    uint32_t dst_cstride = 0;      // in elements
    uint16_t dst_hstride = 0;      // in elements (16-bit hardware field, <= 65535)
    uint32_t index_cstride = 0;    // in uint32 elements
    uint32_t start_point = 0;      // index base offset

    uint32_t src_csize = 1;        // 32-bit split: l16 @ 336, h16 @ 176
    uint32_t src_hsize = 1;        // 32-bit @ 352
    uint16_t src_wsize = 1;        // 16-bit @ 384

    uint32_t dst_csize = 1;        // 32-bit split: l16 @ 400, h16 @ 240
    uint32_t dst_hsize = 1;        // 32-bit @ 416
    uint16_t dst_wsize = 1;        // 16-bit @ 448

    uint32_t index_csize = 1;      // 32-bit split: l16 @ 464, h16 @ 320
    uint32_t index_hsize = 1;      // 32-bit @ 480

    uint64_t src_addr = 0;         // 45-bit tagged address @ 512
    uint64_t dst_addr = 0;         // 45-bit tagged address @ 576
    uint64_t index_addr = 0;       // 45-bit tagged address @ 640

    uint32_t default_lanemask1 = 0xFFFFFFFFu;
    uint32_t default_lanemask2 = 0xFFFFFFFFu;

    std::array<uint8_t, kSize> encode() const;
};

// 2c. DMA_general (96 bytes = 768 bits) — 1D DDR <-> L2 SRAM bulk copy (cmd_type = 3)
struct DmaGeneralDesc {
    static constexpr size_t kSize = 96;
    static constexpr size_t kSrcAddrBitOffset = 512;
    static constexpr size_t kDstAddrBitOffset = 576;

    uint8_t intr_en = 0;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 0;
    uint8_t cmd_short = 0;
    uint8_t cmd_type = 3; // DMA_general opcode = 3
    uint8_t sp_func = 0;
    uint8_t fill_constant_en = 0;
    DmaFormat src_data_format = DmaFormat::Bf16;
    uint32_t cmd_id_dep = 0; // 21-bit (bit 20 = enable)
    uint8_t break_point = 0;
    uint32_t constant_value = 0;

    uint16_t src_nsize = 1;
    uint16_t src_csize = 1;
    uint16_t src_hsize = 1;
    uint32_t src_wsize = 1; // 32-bit element count (l16 @ 432, h16 @ 496)

    uint64_t src_addr = 0; // 45-bit tagged DDR or untagged L2 SRAM address
    uint64_t dst_addr = 0; // 45-bit tagged DDR or untagged L2 SRAM address

    uint32_t default_lanemask1 = 0xFFFFFFFFu;
    uint32_t default_lanemask2 = 0xFFFFFFFFu;

    std::array<uint8_t, kSize> encode() const;
};

// 2d. CDMA_send (48 bytes = 384 bits) — 1D contiguous C2C transmit (cmd_type = 0)
struct CdmaSendDesc {
    static constexpr size_t kSize = 48;

    uint8_t intr_en = 1;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 1;
    uint8_t cmd_type = 0;
    DmaFormat src_data_format = DmaFormat::Bf16;
    uint8_t psum_op = 1; // 1 = rd+wr partial sum
    uint32_t n_elems = 0;
    uint64_t src_addr = 0; // 45-bit tagged DDR address

    std::array<uint8_t, kSize> encode() const;
};

// 2e. CDMA_receive (48 bytes = 384 bits) — 1D C2C receive with hardware reduction (cmd_type = 4)
// Hardware note: CV84X6 encodes dst_data_format at bits [14..11] (fmt << 11).
struct CdmaRecvDesc {
    static constexpr size_t kSize = 48;

    uint8_t intr_en = 0;
    uint8_t stride_enable = 1;
    uint8_t nchw_copy = 0;
    uint8_t cmd_type = 4;
    DmaFormat dst_data_format = DmaFormat::Bf16;
    CdmaReduceOp reduce_op = CdmaReduceOp::Add;
    uint32_t n_elems = 0;
    uint64_t dst_addr = kL2SramBaseAddr; // 45-bit untagged L2 SRAM or tagged DDR address

    std::array<uint8_t, kSize> encode() const;
};

// 2f. sCDMA_sys (16 bytes = 128 bits) — CDMA nop / msg sync / chain_end (cmd_type = 7)
struct CdmaSysDesc {
    static constexpr size_t kSize = 16;

    uint8_t break_point = 0;
    uint8_t cmd_type = 7;
    CdmaSysSpFunc sp_func = CdmaSysSpFunc::Nop;
    uint8_t msg_id = 0;
    uint8_t msg_cnt = 0;

    static CdmaSysDesc nop();
    static CdmaSysDesc tx_send_msg(uint8_t msg_id, uint8_t cnt);
    static CdmaSysDesc tx_wait_msg(uint8_t msg_id, uint8_t cnt);
    static CdmaSysDesc chain_end();

    std::array<uint8_t, kSize> encode() const;
};

// 3. sDMA_sys (16 bytes = 128 bits)
struct DmaSysDesc {
    static constexpr size_t kSize = 16;

    uint8_t intr_en = 0;
    uint8_t stride_enable = 0;
    uint8_t nchw_copy = 0;
    uint8_t cmd_short = 1;
    uint8_t cmd_type = 6; // sDMA_sys opcode = 6
    DmaSysSpFunc sp_func = DmaSysSpFunc::ChainEnd;
    uint8_t fill_constant_en = 0;
    uint8_t src_data_format = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t break_point = 0;
    uint32_t constant_value = 0;

    static DmaSysDesc send_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_bdc_id);
    static DmaSysDesc wait_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_bdc_id);
    static DmaSysDesc chain_end(uint32_t dep_bdc_id = 0);

    std::array<uint8_t, kSize> encode() const;
};

// 4. sRQ_sDQ (48 bytes = 384 bits) — covers dq2 (tsk_eu_typ = 5)
struct RqDqDesc {
    static constexpr size_t kSize = 48;

    uint8_t cmd_short = 1;
    uint8_t sym_range = 0;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0; // 23-bit
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 4; // RQ&DQ opcode = 4
    RqDqEuType tsk_eu_typ = RqDqEuType::Dq2;
    uint8_t opt_opd0_sign = 0;
    uint8_t opt_res0_sign = 1;
    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    uint8_t short_opd0_str = 0;
    uint8_t pwr_step = 0;
    uint8_t opt_opd1_const = 0;
    TiuPrec opt_opd0_prec = TiuPrec::Int4;
    uint8_t opd2_n_str = 0; // For dq2: log2(gsize) - 5 (0=32, 1=64, 2=128, 3=256)
    uint32_t res0_addr = 0; // 26-bit LMEM offset
    uint32_t opd0_addr = 0; // 27-bit LMEM offset
    uint8_t intr_en = 0;

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;

    uint32_t opd1_addr = 0; // LMEM offset of scale_zp (u32 packed [scale_bf16:16, zp_bf16:16])
    uint32_t opd2_addr = 0;
    uint32_t res1_addr = 0;

    // Helper for dq2 group dequant: gsize in {32, 64, 128, 256}
    static uint8_t encode_dq2_gsize(uint32_t gsize);

    std::array<uint8_t, kSize> encode() const;
};

// 5. sMM2 (32 bytes = 256 bits) — BF16/FP16 matrix multiply
struct Mm2Desc {
    static constexpr size_t kSize = 32;

    uint8_t cmd_short = 1;
    uint8_t sym_range = 0;
    uint8_t opt_opd4_const = 0;
    uint8_t opt_opd5_const = 1;
    uint8_t opt_relu = 0;
    uint8_t opt_rq = 0;
    TiuPrec opt_opd2_prec = TiuPrec::Fp32;
    TiuPrec opt_opd1_prec = TiuPrec::Bf16;
    uint8_t opt_opd2_sign = 0;
    uint8_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 2; // MM2 opcode = 2
    Mm2EuType tsk_eu_typ = Mm2EuType::NT;
    uint8_t opt_opd0_sign = 1;
    uint8_t opt_opd1_sign = 1;
    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    uint8_t opt_res0_sign = 1;
    uint8_t opd2_n_str = 0;
    uint8_t pwr_step = 0;
    uint8_t opt_opd2_const = 1; // 1 = no bias (const 0)

    uint16_t res0_c = 1;
    uint16_t res0_w = 1;
    uint16_t opd1_c = 1;
    uint16_t opd1_w = 1;

    TiuPrec opt_opd0_prec = TiuPrec::Bf16;
    uint8_t opt_opd0_const = 0;
    uint8_t opt_opd1_const = 0;
    uint8_t opt_res_add = 0; // 1 = accumulate into res0_addr
    uint32_t res0_addr = 0;  // 25-bit LMEM offset
    uint8_t intr_en = 0;

    uint32_t opd0_addr = 0;
    uint32_t opd1_addr = 0;
    uint32_t opd2_addr = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 6. sCW_sBC (32 bytes = 256 bits) — CW/WC transpose & lane/static broadcast
struct CwBcDesc {
    static constexpr size_t kSize = 32;

    uint8_t cmd_short = 1;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 5; // CW&BC opcode = 5
    CwBcEuType tsk_eu_typ = CwBcEuType::WcTs;
    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;
    uint16_t opd0_c = 1;
    uint16_t opd0_w = 1;

    uint32_t res0_addr = 0;
    uint32_t opd0_addr = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 7. sAR (64 bytes = 512 bits) — Add/Mul/Sub/Shift/Bitwise/Cast/etc.
struct ArDesc {
    static constexpr size_t kSize = 64;

    uint8_t cmd_short = 1;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 3; // AR opcode = 3
    ArEuType tsk_eu_typ = ArEuType::Add;
    uint8_t opt_opd0_const = 0;
    uint8_t opt_opd1_const = 0;
    uint8_t opt_opd2_const = 0;
    uint8_t tsk_opd_num = 2;
    uint8_t sym_range = 0;
    uint8_t opt_res0_sign = 1;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;

    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    TiuPrec opt_opd0_prec = TiuPrec::Bf16;
    TiuPrec opt_opd1_prec = TiuPrec::Bf16;
    TiuPrec opt_opd2_prec = TiuPrec::Int8;
    uint8_t opt_opd0_sign = 1;
    uint8_t opt_opd1_sign = 1;
    ShortStride short_res0_str = ShortStride::AlignEu;
    ShortStride short_opd0_str = ShortStride::AlignEu;
    ShortStride short_opd1_str = ShortStride::AlignEu;
    uint8_t opd2_n_str = 0;

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;

    uint32_t res0_addr = 0;
    uint32_t opd0_addr = 0;
    uint32_t opd1_addr = 0;
    uint32_t opd2_addr = 0;

    uint32_t res0_n_str = 0; // 18-bit
    uint32_t res0_c_str = 0;
    uint32_t opd0_n_str = 0;
    uint32_t opd0_c_str = 0;
    uint32_t opd1_n_str = 0;
    uint32_t opd1_c_str = 0;
    uint32_t res0_h_str = 0;
    uint32_t res0_w_str = 0;
    uint32_t opd0_h_str = 0;
    uint8_t opt_opd2_sign = 0;
    uint32_t opd0_w_str = 0;
    uint32_t opd1_h_str = 0;
    uint32_t opd1_w_str = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 8. sSFU (64 bytes = 512 bits) — RSQRT / Taylor (Exp) / Normalize
struct SfuDesc {
    static constexpr size_t kSize = 64;

    uint8_t cmd_short = 1;
    uint8_t sym_range = 0;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 9; // SFU opcode = 9
    SfuEuType tsk_eu_typ = SfuEuType::Rsqrt;
    uint8_t opt_res0_sign = 1;
    uint8_t opt_opd0_sign = 1;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;

    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    TiuPrec opt_opd0_prec = TiuPrec::Bf16;
    uint8_t opd2_n_str = 0; // For RSQRT: rsqrt_n - 1 (iterations)
    uint8_t short_opd1_str = 0;
    uint8_t opt_opd1_const = 0;

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;
    uint16_t opd1_n = 0; // Taylor table length

    uint32_t res0_addr = 0;
    uint32_t opd0_addr = 0;
    uint32_t opd1_addr = 0;
    uint32_t res1_addr = 0;
    uint32_t opd2_addr = 0;

    uint16_t opd1_n_str = 0;
    uint16_t opd1_c_str = 0;
    uint16_t opd1_h_str = 0;
    uint16_t opd1_w_str = 0;

    uint32_t opd3_addr = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 9. sREDUCE (48 bytes = 384 bits) — Max/AbsMax/Min/Sum/PowerSum
struct ReduceDesc {
    static constexpr size_t kSize = 48;

    uint8_t cmd_short = 1;
    uint8_t sym_range = 0;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 11; // REDUCE opcode = 11
    ReduceEuType tsk_eu_typ = ReduceEuType::Sum;
    uint8_t opt_res0_sign = 1;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;
    uint8_t opt_relu = 0;
    uint8_t opt_opd0_sign = 1;
    TiuPrec opt_res0_prec = TiuPrec::Bf16;
    TiuPrec opt_opd0_prec = TiuPrec::Bf16;
    uint8_t opt_opd0_const = 0;
    ShortStride short_res0_str = ShortStride::AlignEu;
    ShortStride short_opd0_str = ShortStride::AlignEu;
    uint64_t tsk_lane_num = 0xFFFFULL; // Active lane bitmask

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;

    uint16_t opd0_n = 1;
    uint16_t opd0_c = 1;
    uint16_t opd0_h = 1;
    uint16_t opd0_w = 1;

    uint32_t res0_addr = 0;
    uint32_t opd0_addr = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 9b. sCMP (64 bytes = 512 bits) — Compare & Select (CMP_SE/SG/SL, tsk_typ = 13)
struct CmpDesc {
    static constexpr size_t kSize = 64;

    uint8_t cmd_short = 1;
    uint8_t sym_range = 0;
    uint16_t op_code = 0;
    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 13; // CMP opcode = 13
    CmpEuType tsk_eu_typ = CmpEuType::Se;
    uint8_t opt_opd0_const = 0;
    uint8_t opt_opd1_const = 0;
    uint8_t opt_opd2_const = 0;
    uint8_t opt_opd3_const = 0;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;

    TiuPrec opt_opd0_prec = TiuPrec::Fp32;
    TiuPrec opt_opd2_prec = TiuPrec::Int32;
    ShortStride short_opd0_str = ShortStride::AlignEu;
    ShortStride short_opd1_str = ShortStride::AlignEu;
    uint8_t opt_opd2_sign = 1;
    uint8_t opt_opd0_sign = 1;

    uint16_t res0_n = 1;
    uint16_t res0_c = 1;
    uint16_t res0_h = 1;
    uint16_t res0_w = 1;

    uint32_t res0_addr = 0;
    uint32_t res1_addr = 0;
    uint32_t opd0_addr = 0;
    uint32_t opd1_addr = 0;
    uint32_t opd2_addr = 0;
    uint32_t opd3_addr = 0;

    uint16_t opd1_n_str = 0;
    uint16_t opd1_c_str = 0;
    uint16_t opd1_h_str = 0;
    uint16_t opd1_w_str = 0;

    std::array<uint8_t, kSize> encode() const;
};

// 10. SYS (16 bytes = 128 bits) — send_msg / wait_msg / end
struct TiuSysDesc {
    static constexpr size_t kSize = 16;

    uint32_t cmd_id_dep = 0;
    uint8_t dbg_mode = 0;
    uint8_t tsk_typ = 15; // SYS opcode = 15
    SysEuType tsk_eu_typ = SysEuType::End;
    uint8_t reg_vld = 0;
    uint8_t reg_idx = 0;
    uint8_t pwr_step = 0;
    uint8_t intr_en = 0;
    uint64_t imm = 0;

    static TiuSysDesc send_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_gdma_id);
    static TiuSysDesc wait_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_gdma_id);
    static TiuSysDesc end(uint32_t dep_gdma_id = 0);

    std::array<uint8_t, kSize> encode() const;
};

// ============================================================================
// PatchTable & Multi-Core Command Stream Builder
// ============================================================================

enum class PatchRole : uint8_t {
    None = 0,
    Input,
    Output,
    Weight,
    ScaleZp,
    Bias,
    KvCacheK,
    KvCacheV,
    Neuron,
    Custom,
};

struct PatchSlot {
    uint8_t core_id = 0;
    uint32_t gdma_byte_offset = 0; // Byte offset of DMA_tensor/DMA_matrix in core's gdma_buf
    bool is_dst = false;           // false = src_addr (bit 512), true = dst_addr (bit 576)
    PatchRole role = PatchRole::None;
    uint32_t slot_id = 0;          // User-defined sub-slot (e.g. tensor/layer ID)
    uint64_t base_addr45 = 0;      // Original 45-bit tagged address at generation time
};

struct CoreCmdReloc {
    uint32_t gdma_byte_off = 0; // Byte offset of 96B DMA_tensor/DMA_matrix in template gdma_bytes
    uint8_t base_kind = 0;      // Index into caller's tags[] / bases[] arrays
    uint8_t address_word = 0;   // 0 = src (+64), 1 = dst (+72), 2 = gather indices (+80)
    uint64_t rel_off = 0;       // Byte offset relative to the base
};

struct CoreCmdTemplate {
    std::vector<uint8_t> bdc_bytes;
    std::vector<uint8_t> gdma_bytes;
    uint32_t bdc_count = 0;
    uint32_t gdma_count = 0;
    std::vector<uint32_t> bdc_dep_offs;  // Byte offsets of BDC cmds whose dep_enable == 1
    std::vector<uint32_t> gdma_dep_offs; // Byte offsets of GDMA cmds whose dep_enable == 1
    std::vector<CoreCmdReloc> relocs;
};

// Pre-extracted unfinalized per-core instruction slice that can be appended
// bit-for-bit into a growing CoreCmdStream (shifting normal op deps, zero-dep
// ops, and TiuSys/DmaSys MsgSync deps by current base_gdma_id / base_bdc_id).
struct AppendableCoreTemplate {
    std::vector<uint8_t> bdc_bytes;
    std::vector<uint8_t> gdma_bytes;
    uint32_t bdc_count = 0;
    uint32_t gdma_count = 0;
    std::vector<uint32_t> bdc_dep_offs;      // Normal BDC ops with dep_enable == 1
    std::vector<uint32_t> bdc_zero_dep_offs; // Normal BDC ops with cmd_id_dep == 0
    std::vector<uint32_t> bdc_sys_dep_offs;  // TiuSys SendMsg/WaitMsg (20-bit dep, no enable bit)
    std::vector<uint32_t> gdma_dep_offs;     // Normal GDMA ops with dep_enable == 1
    std::vector<uint32_t> gdma_zero_dep_offs;// Normal GDMA ops with cmd_id_dep == 0
    std::vector<uint32_t> gdma_sys_dep_offs; // DmaSys SendMsg/WaitMsg (20-bit dep, no enable bit)
};

class CoreCmdStream {
public:
    explicit CoreCmdStream(uint8_t core_id = 0) : core_id_(core_id) {}

    // Enable recording per-command byte offsets (only needed when building a CoreCmdTemplate)
    void set_record_cmd_offsets(bool en) { record_cmd_offsets_ = en; }
    const std::vector<uint32_t>& bdc_cmd_offsets() const { return bdc_cmd_offsets_; }
    const std::vector<uint32_t>& gdma_cmd_offsets() const { return gdma_cmd_offsets_; }

    // Reset stream counters & lengths while retaining allocated buffer capacity
    void reset() {
        bdc_id_ = 0;
        gdma_id_ = 0;
        in_parallel_ = false;
        par_start_bdc_id_ = 0;
        par_start_gdma_id_ = 0;
        finalized_ = false;
        if (ext_bdc_ != nullptr) {
            ext_bdc_len_ = 0;
            ext_gdma_len_ = 0;
        } else {
            bdc_buf_.clear();
            gdma_buf_.clear();
        }
        bdc_cmd_offsets_.clear();
        gdma_cmd_offsets_.clear();
        patch_slots_.clear();
    }

    // Bind external pre-allocated buffers (e.g., cached mmap ION) for zero-copy assembly.
    // Call unbind_external_buffers() before reusing this stream in heap vector mode.
    void bind_external_buffers(uint8_t* bdc_ptr, size_t bdc_cap,
                               uint8_t* gdma_ptr, size_t gdma_cap) {
        ext_bdc_ = bdc_ptr;
        ext_bdc_cap_ = bdc_cap;
        ext_bdc_len_ = 0;
        ext_gdma_ = gdma_ptr;
        ext_gdma_cap_ = gdma_cap;
        ext_gdma_len_ = 0;
        bdc_id_ = 0;
        gdma_id_ = 0;
        in_parallel_ = false;
        par_start_bdc_id_ = 0;
        par_start_gdma_id_ = 0;
        finalized_ = false;
        bdc_cmd_offsets_.clear();
        gdma_cmd_offsets_.clear();
        patch_slots_.clear();
    }

    void unbind_external_buffers() {
        ext_bdc_ = nullptr;
        ext_bdc_cap_ = 0;
        ext_bdc_len_ = 0;
        ext_gdma_ = nullptr;
        ext_gdma_cap_ = 0;
        ext_gdma_len_ = 0;
    }

    bool has_external_buffers() const { return ext_bdc_ != nullptr; }
    const uint8_t* bdc_data() const { return ext_bdc_ ? ext_bdc_ : bdc_buf_.data(); }
    size_t bdc_size() const { return ext_bdc_ ? ext_bdc_len_ : bdc_buf_.size(); }
    const uint8_t* gdma_data() const { return ext_gdma_ ? ext_gdma_ : gdma_buf_.data(); }
    size_t gdma_size() const { return ext_gdma_ ? ext_gdma_len_ : gdma_buf_.size(); }

    // Pre-reserve byte buffers to avoid reallocations when assembling large multi-bucket streams
    void reserve_bytes(size_t bdc_cap, size_t gdma_cap) {
        if (ext_bdc_ != nullptr) return;
        bdc_buf_.reserve(bdc_cap);
        gdma_buf_.reserve(gdma_cap);
    }

    // Fast bit-exact append of a pre-encoded CoreCmdTemplate with cmd_id_dep & address relocation
    void append_template(const CoreCmdTemplate& tpl,
                         const uint8_t* tags,
                         const uint64_t* bases);

    // Extract an unfinalized AppendableCoreTemplate (requires set_record_cmd_offsets(true)).
    AppendableCoreTemplate extract_appendable_template() const;

    // Fast bit-exact append of an AppendableCoreTemplate; returns pointer to the
    // newly appended GDMA bytes (for LayerBindings::apply address relocation).
    uint8_t* append_appendable_template(const AppendableCoreTemplate& tpl);

    // Fast raw emit of a pre-encoded BDC/GDMA descriptor, auto-stamping current cmd_id_dep
    void emit_raw_bdc_dep(const uint8_t* bytes, size_t size) {
        uint8_t* dst = alloc_bdc_bytes(size);
        std::memcpy(dst, bytes, size);
        uint64_t w = 0;
        std::memcpy(&w, dst, sizeof(w));
        const uint64_t dep = static_cast<uint64_t>(make_op_dep(current_gdma_dep_for_bdc()));
        w = (w & ~(0x7FFFFFULL << 17)) | (dep << 17);
        std::memcpy(dst, &w, sizeof(w));
        bdc_id_++;
    }
    // Fast raw emit of a pre-encoded multi-command BDC block where every command shares current_gdma_dep_for_bdc()
    void emit_raw_bdc_block_dep(const uint8_t* bytes, size_t size,
                                const std::vector<uint32_t>& cmd_offsets) {
        if (size == 0) return;
        uint8_t* dst = alloc_bdc_bytes(size);
        std::memcpy(dst, bytes, size);
        const uint64_t dep = static_cast<uint64_t>(make_op_dep(current_gdma_dep_for_bdc()));
        constexpr uint64_t kMask = 0x7FFFFFULL << 17;
        for (uint32_t off : cmd_offsets) {
            uint64_t w = 0;
            std::memcpy(&w, dst + off, sizeof(w));
            w = (w & ~kMask) | (dep << 17);
            std::memcpy(dst + off, &w, sizeof(w));
        }
        bdc_id_ += static_cast<uint32_t>(cmd_offsets.size());
    }
    void emit_raw_gdma_dep(const uint8_t* bytes, size_t size) {
        uint8_t* dst = alloc_gdma_bytes(size);
        std::memcpy(dst, bytes, size);
        uint32_t w = 0;
        std::memcpy(&w, dst + 8u, sizeof(w));
        w = (w & ~0x1FFFFFu) | make_op_dep(current_bdc_dep_for_gdma());
        std::memcpy(dst + 8u, &w, sizeof(w));
        gdma_id_++;
    }

    // Parallel block: BDC and GDMA ops emitted between parallel_begin() and parallel_end()
    // depend only on the pre-block command IDs, allowing hardware overlap!
    void parallel_begin();
    void parallel_end();

    // Emit BDC (TIU) descriptors (auto-sets cmd_id_dep unless keep_dep == true)
    uint32_t emit_rq_dq(RqDqDesc desc, bool keep_dep = false);
    uint32_t emit_mm2(Mm2Desc desc, bool keep_dep = false);
    uint32_t emit_cw_bc(CwBcDesc desc, bool keep_dep = false);
    uint32_t emit_ar(ArDesc desc, bool keep_dep = false);
    uint32_t emit_sfu(SfuDesc desc, bool keep_dep = false);
    uint32_t emit_reduce(ReduceDesc desc, bool keep_dep = false);
    uint32_t emit_cmp(CmpDesc desc, bool keep_dep = false);
    uint32_t emit_tiu_sys(TiuSysDesc desc);

    // Emit GDMA descriptors (auto-sets cmd_id_dep and records optional PatchSlots)
    uint32_t emit_dma_tensor(DmaTensorDesc desc,
                             PatchRole src_role = PatchRole::None,
                             PatchRole dst_role = PatchRole::None,
                             uint32_t slot_id = 0,
                             bool keep_dep = false);
    uint32_t emit_dma_matrix(DmaMatrixDesc desc,
                             PatchRole src_role = PatchRole::None,
                             PatchRole dst_role = PatchRole::None,
                             uint32_t slot_id = 0,
                             bool keep_dep = false);
    uint32_t emit_dma_gather(DmaGatherDesc desc,
                             PatchRole src_role = PatchRole::None,
                             PatchRole dst_role = PatchRole::None,
                             uint32_t slot_id = 0,
                             bool keep_dep = false);
    uint32_t emit_dma_general(DmaGeneralDesc desc,
                              PatchRole src_role = PatchRole::None,
                              PatchRole dst_role = PatchRole::None,
                              uint32_t slot_id = 0,
                              bool keep_dep = false);
    uint32_t emit_dma_sys(DmaSysDesc desc);

    // Emit synchronized send_msg + wait_msg pair on both BDC and GDMA engines
    void emit_msg_sync(uint16_t msg_id, uint8_t total_engines);

    // Emit GDMA-only send_msg + wait_msg pair depending on current bdc_id_
    void emit_gdma_msg_sync(uint16_t msg_id, uint8_t total_engines);

    // Emit SYS end + sDMA_sys chain_end and zero-pad buffers to kCmdAlignBytes (128B)
    void finalize();

    uint8_t core_id() const { return core_id_; }
    uint32_t bdc_cmd_count() const { return bdc_id_; }
    uint32_t gdma_cmd_count() const { return gdma_id_; }
    const std::vector<uint8_t>& bdc_bytes() const { return bdc_buf_; }
    const std::vector<uint8_t>& gdma_bytes() const { return gdma_buf_; }
    std::vector<uint8_t>& mutable_gdma_bytes() { return gdma_buf_; }
    const std::vector<PatchSlot>& patch_slots() const { return patch_slots_; }

private:
    uint8_t* alloc_bdc_bytes(size_t n);
    uint8_t* alloc_gdma_bytes(size_t n);

    template <size_t N>
    void append_bdc(const std::array<uint8_t, N>& bytes) {
        if (record_cmd_offsets_) {
            bdc_cmd_offsets_.push_back(static_cast<uint32_t>(bdc_size()));
        }
        uint8_t* dst = alloc_bdc_bytes(N);
        std::memcpy(dst, bytes.data(), N);
        bdc_id_++;
    }
    template <size_t N>
    void append_gdma(const std::array<uint8_t, N>& bytes) {
        if (record_cmd_offsets_) {
            gdma_cmd_offsets_.push_back(static_cast<uint32_t>(gdma_size()));
        }
        uint8_t* dst = alloc_gdma_bytes(N);
        std::memcpy(dst, bytes.data(), N);
        gdma_id_++;
    }

    uint32_t current_bdc_dep_for_gdma() const {
        return in_parallel_ ? par_start_bdc_id_ : bdc_id_;
    }
    uint32_t current_gdma_dep_for_bdc() const {
        return in_parallel_ ? par_start_gdma_id_ : gdma_id_;
    }

    uint8_t core_id_ = 0;
    uint32_t bdc_id_ = 0;
    uint32_t gdma_id_ = 0;
    bool in_parallel_ = false;
    uint32_t par_start_bdc_id_ = 0;
    uint32_t par_start_gdma_id_ = 0;
    bool finalized_ = false;
    bool record_cmd_offsets_ = false;

    uint8_t* ext_bdc_ = nullptr;
    size_t ext_bdc_cap_ = 0;
    size_t ext_bdc_len_ = 0;
    uint8_t* ext_gdma_ = nullptr;
    size_t ext_gdma_cap_ = 0;
    size_t ext_gdma_len_ = 0;

    std::vector<uint8_t> bdc_buf_;
    std::vector<uint8_t> gdma_buf_;
    std::vector<uint32_t> bdc_cmd_offsets_;
    std::vector<uint32_t> gdma_cmd_offsets_;
    std::vector<PatchSlot> patch_slots_;
};

// Per-chip CDMA port-0 command stream (used for 2-chip hardware C2C AllReduce)
class CdmaCmdStream {
public:
    void reset() {
        buf_.clear();
        cmd_count_ = 0;
        finalized_ = false;
    }

    bool empty() const noexcept { return cmd_count_ == 0 && buf_.empty(); }
    bool finalized() const noexcept { return finalized_; }
    uint32_t cmd_count() const noexcept { return cmd_count_; }
    const uint8_t* data() const noexcept { return buf_.data(); }
    size_t size() const noexcept { return buf_.size(); }
    const std::vector<uint8_t>& bytes() const noexcept { return buf_; }

    uint32_t emit_sys(CdmaSysDesc desc);
    uint32_t emit_nop() { return emit_sys(CdmaSysDesc::nop()); }
    uint32_t emit_tx_send_msg(uint8_t msg_id, uint8_t cnt) {
        return emit_sys(CdmaSysDesc::tx_send_msg(msg_id, cnt));
    }
    uint32_t emit_tx_wait_msg(uint8_t msg_id, uint8_t cnt) {
        return emit_sys(CdmaSysDesc::tx_wait_msg(msg_id, cnt));
    }
    uint32_t emit_send(const CdmaSendDesc& desc);
    uint32_t emit_recv(const CdmaRecvDesc& desc);

    // Append raw unfinalized CDMA descriptors from another stream.
    void append_raw(const CdmaCmdStream& src) {
        assert(!finalized_ && !src.finalized_);
        if (src.empty()) return;
        const size_t off = buf_.size();
        buf_.resize(off + src.buf_.size());
        std::memcpy(buf_.data() + off, src.buf_.data(), src.buf_.size());
        cmd_count_ += src.cmd_count_;
    }

    // Emit sCDMA_sys::chain_end and zero-pad to kCmdAlignBytes (128B)
    void finalize();

private:
    template <size_t N>
    void append(const std::array<uint8_t, N>& bytes) {
        const size_t off = buf_.size();
        buf_.resize(off + N);
        std::memcpy(buf_.data() + off, bytes.data(), N);
        ++cmd_count_;
    }

    std::vector<uint8_t> buf_;
    uint32_t cmd_count_ = 0;
    bool finalized_ = false;
};

// Sentinel for patch_addresses(): preserve each descriptor's existing 5-bit tag
// while adding offset_delta to its 40-bit offset (used for per-stream KV tags).
constexpr uint8_t kKeepExistingTag = 0xFF;

// Multi-Core Command Buffer (1, 2, or 4 active cores) + unified PatchTable
class MultiCoreCmdBuffer {
public:
    explicit MultiCoreCmdBuffer(uint32_t num_cores = kCoreNum, uint32_t core_start = 0);
    explicit MultiCoreCmdBuffer(const CoreTopology& topo);

    uint32_t num_cores() const { return topo_.num_cores; }
    uint32_t core_start() const { return topo_.core_start; }
    const CoreTopology& topology() const { return topo_; }
    uint8_t total_engines() const { return topo_.total_engines(); }

    // Map a logical barrier msg_id into the hardware-safe per-core-group MsgSync window.
    // On CV84X6, firmware sg_api_multi_fullnet programs hardware base_msg_id = core_start * 48
    // on TIU (0x24410154) and GDMA (0x24511268), giving each physical core a 48-slot slice.
    //   - 4-core: [0x18..0x2F] (24 slots, strictly < 48)
    //   - 2-core: [0x1A..0x2F] (22 slots, strictly < 48 AND disjoint from tpu-mlir's 0x18..0x19)
    //   - 1-core: unused (emit_all_cores_barrier emits 0 MsgSync instructions)
    uint16_t map_msg_id(uint16_t raw_msg_id) const;

    CoreCmdStream& core(uint32_t c) { return cores_[c]; }
    const CoreCmdStream& core(uint32_t c) const { return cores_[c]; }

    CdmaCmdStream& cdma() { return cdma_; }
    const CdmaCmdStream& cdma() const { return cdma_; }
    bool has_cdma() const noexcept { return !cdma_.empty(); }

    void reset() {
        for (uint32_t c = 0; c < topo_.num_cores; ++c) cores_[c].reset();
        cdma_.reset();
        patch_table_.clear();
        finalized_ = false;
    }

    // Emit cross-core hardware MsgSync barrier across all active cores.
    //   - num_cores == 1: no-op (zero global MsgSync slots touched; intra-core cmd_id_dep orders BDC<->GDMA)
    //   - num_cores == 2: 4-engine MsgSync using mapped msg_id in [0x1A..0x2F]
    //   - num_cores == 4: 8-engine MsgSync using mapped msg_id in [0x18..0x29]
    void emit_all_cores_barrier(uint16_t msg_id);

    // Emit GDMA-only cross-core MsgSync barrier (cnt = num_cores, using explicit msg_id).
    void emit_gdma_only_barrier(uint16_t msg_id);

    // Finalize all active cores (and CDMA stream if populated) and aggregate patch table
    void finalize();

    const std::vector<PatchSlot>& patch_table() const { return patch_table_; }

    // In-place patch all GDMA descriptors matching (role, slot_id_filter).
    // Replaces each slot's 45-bit address with:
    //   make_tagged_addr(new_tag, extract_offset(slot.base_addr45) + offset_delta)
    // Returns number of descriptors patched.
    size_t patch_addresses(PatchRole role, uint8_t new_tag, uint64_t offset_delta,
                           int32_t slot_id_filter = -1);

    // Read a 45-bit tagged address from a recorded patch slot (for verification/debugging)
    uint64_t read_patched_addr(const PatchSlot& slot) const;

private:
    CoreTopology topo_;
    std::array<CoreCmdStream, kCoreNum> cores_;
    CdmaCmdStream cdma_;
    std::vector<PatchSlot> patch_table_;
    bool finalized_ = false;
};

// Emit an in-graph 2-chip hardware C2C BF16 AllReduce (Sum) directly into a 4-core
// MultiCoreCmdBuffer + its CDMA stream. Automatically tiles tensors > 512 KiB through
// CV84X6's 1 MiB on-chip L2 SRAM (0x26d20000). Requires num_cores == 4, core_start == 0.
void emit_c2c_allreduce_bf16_2chip(MultiCoreCmdBuffer& cmd,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier = false);

// Emit a bit-exact 2-chip hardware C2C broadcast (Rank 0 DDR -> Rank 1 DDR, n_bytes must be even).
// Uses CDMA Nop transfer into L2 SRAM + Core 3 (or 4-core) L2->DDR copy on Rank 1 only.
// Rank 0's DDR buffer is untouched; Rank 1 receives an exact byte copy without host PCIe upload.
void emit_c2c_broadcast_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t ddr_tag,
                              uint64_t off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier = false);

// Emit a bit-exact unidirectional 2-chip hardware C2C transfer (Rank 0 src_tag:src_off ->
// Rank 1 dst_tag:dst_off, n_bytes must be even). Uses 512 KiB x 2 L2 SRAM ping-pong for
// n_bytes > 512 KiB and single-core Core 3 L2->DDR drain for <= 16 KiB decode handoffs.
void emit_c2c_send_recv_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t src_tag,
                              uint64_t src_off,
                              uint8_t dst_tag,
                              uint64_t dst_off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier = false);

// Scoped selector for MoE worker pool slot (allows concurrent PP stages on multi-chip hosts
// to compile and route MoE layers on disjoint 4-thread pools without mutex contention).
class MoeWorkerPoolSlotGuard {
public:
    explicit MoeWorkerPoolSlotGuard(uint32_t slot, bool enable_split = true) noexcept;
    ~MoeWorkerPoolSlotGuard() noexcept;
    MoeWorkerPoolSlotGuard(const MoeWorkerPoolSlotGuard&) = delete;
    MoeWorkerPoolSlotGuard& operator=(const MoeWorkerPoolSlotGuard&) = delete;
private:
    uint32_t prev_slot_ = 0;
    bool prev_split_ = false;
};

int current_worker_pool_slot() noexcept;

// Emit a bit-exact 2-chip hardware C2C half-exchange for a contiguous [2 * half_elems] FP32 vector:
//   Rank 0 sends [base_off, half_elems] -> Rank 1 stores at [base_off, half_elems]
//   Rank 1 sends [base_off + half_elems*4, half_elems] -> Rank 0 stores at [base_off + half_elems*4, half_elems]
// After completion, both ranks hold the identical full [2 * half_elems] FP32 vector in DDR.
void emit_c2c_exchange_halves_f32_2chip(MultiCoreCmdBuffer& cmd,
                                        uint32_t rank,
                                        uint8_t ddr_tag,
                                        uint64_t base_off,
                                        uint32_t half_elems,
                                        uint16_t& msg,
                                        uint32_t& c2c_seq,
                                        bool skip_start_barrier = false);

// Hardware 20-bit cmd_id / cmd_id_dep ceiling per engine per launch (1,048,575).
constexpr uint32_t kMaxHardwareCmdId = 0xFFFFFu;

// Pure-topology C2C Prefill (M > 8) layer-chunking & token-cap policy constants:
//   - Decode (M <= 8) ALWAYS remains 1-launch fused all-layers (zero extra launch overhead).
//   - Prefill (M > 8) splits into consecutive C2C segments bounded by both layer count and
//     per-core BDC/GDMA/CDMA command watermarks strictly below the 20-bit hardware limit.
constexpr uint32_t kC2cPrefillDecodeThresholdM = 8u;
constexpr uint32_t kDefaultC2cPrefillChunkLayers = 16u;
constexpr uint32_t kDefaultC2cPrefillMaxCmdsPerCore = 350000u;
constexpr uint32_t kDefaultC2cPrefillMaxCdmaCmds = 4096u;
constexpr size_t kC2cDeepModelMinLayers = 48u;

struct C2cPrefillChunkPolicy {
    bool enabled = false;
    uint32_t max_layers_per_seg = 0;
    uint32_t max_cmds_per_core = kDefaultC2cPrefillMaxCmdsPerCore;
    uint32_t max_cdma_cmds = kDefaultC2cPrefillMaxCdmaCmds;
};

// Resolve C2C Prefill layer-chunking policy from pure topology parameters.
// Guarantees enabled == false whenever M <= 8 (Decode) or n_layers <= 1.
C2cPrefillChunkPolicy resolve_c2c_prefill_chunk_policy(uint32_t M,
                                                       size_t n_layers,
                                                       int env_chunk_layers = 0);

// Decide whether to flush the current C2C Prefill segment after emitting `seg_layers` layers
// (while more layers remain). Always returns false when !policy.enabled or seg_layers == 0.
bool should_flush_c2c_prefill_segment(const MultiCoreCmdBuffer& cmd,
                                      uint32_t seg_layers,
                                      const C2cPrefillChunkPolicy& policy);

// Pure-topology adaptive token cap (ab_half_cap) for C2C Prefill chunks:
//   - Single stream (streams <= 1): keeps full 512-token cap for peak pp512/pp2048 throughput.
//   - Multi-stream deep networks (streams > 1 && n_layers >= 48): narrows cap to <= 256 tokens
//     (aligned down to a multiple of streams) to halve L2 SRAM AllReduce tiles & neuron_ion peak.
//   - Optional explicit env_cap (>= 32) overrides the default cap within [32, 512].
uint32_t choose_c2c_prefill_token_cap(uint32_t M,
                                      uint32_t streams,
                                      size_t n_layers,
                                      int env_cap = 0);

} // namespace cv84x6
