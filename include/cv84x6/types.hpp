#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cv84x6 {

// CV84X6 (BM1684X2) Hardware Architecture Constants
constexpr uint32_t kCoreNum = 4;
constexpr uint32_t kNpuNum = 16;          // 16 NPU lanes per core
constexpr uint32_t kBankNum = 16;         // 16 SRAM banks per lane
constexpr uint32_t kLaneSize = 256 * 1024; // 256 KiB per lane
constexpr uint32_t kBankSize = kLaneSize / kBankNum; // 16 KiB per bank
constexpr uint32_t kLmemSize = kLaneSize * kNpuNum;  // 4 MiB total LMEM per core
constexpr uint32_t kEuBytes = 32;         // 32 bytes EU alignment per lane
constexpr uint32_t kCmdAlignBytes = 128;  // 128-byte cmd_group buffer alignment

// CV84X6 45-bit global/local address Tag space (bits [44:40])
constexpr uint64_t kTagShift = 40;
constexpr uint64_t kAddrMask40 = (1ULL << 40) - 1;
constexpr uint64_t kAddrMask45 = (1ULL << 45) - 1;

constexpr uint8_t kTagCoeff = 1;
constexpr uint8_t kTagNeuron = 2;
constexpr uint8_t kTagUserStart = 4;
constexpr uint8_t kTagUserEnd = 29;
constexpr uint8_t kTagL2Sram = 30;
constexpr uint8_t kTagLocalMem = 31;

inline constexpr uint64_t make_tagged_addr(uint8_t tag, uint64_t offset) {
    return (static_cast<uint64_t>(tag & 0x1Fu) << kTagShift) | (offset & kAddrMask40);
}

inline constexpr uint8_t extract_tag(uint64_t addr45) {
    return static_cast<uint8_t>((addr45 >> kTagShift) & 0x1Fu);
}

inline constexpr uint64_t extract_offset(uint64_t addr45) {
    return addr45 & kAddrMask40;
}

inline constexpr uint64_t make_lmem_dma_addr(uint32_t local_offset) {
    return make_tagged_addr(kTagLocalMem, static_cast<uint64_t>(local_offset));
}

inline constexpr uint32_t div_up(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

inline constexpr uint32_t align_up(uint32_t a, uint32_t align) {
    return ((a + align - 1) / align) * align;
}

inline constexpr size_t align_up_sz(size_t a, size_t align) {
    return ((a + align - 1) / align) * align;
}

// IEEE-754 float32 <-> BF16 (round-to-nearest-even)
inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Handle NaN cleanly
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// IEEE-754 float16 -> float32 (exact, handles normals, subnormals, inf, NaN)
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal fp16 -> normalized fp32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        if (((u >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant & 0x00001000u);
    uint32_t result = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (round_bit && ((mant & 0x00000FFFu) || (result & 1u))) {
        result += 1;
    }
    return static_cast<uint16_t>(sign | result);
}

// Pack CV84X6 dq2 (zp_bf16 in [15:0], scale_bf16 in [31:16])
inline uint32_t pack_dq2_scale_zp(uint16_t scale_bf16, uint16_t zp_bf16) {
    return (static_cast<uint32_t>(scale_bf16) << 16) | static_cast<uint32_t>(zp_bf16);
}

} // namespace cv84x6
