#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace cv84x6 {

// CV84X6 (BM1684X2) Hardware Architecture Constants
constexpr uint32_t kCoreNum = 4;
constexpr uint32_t kMaxCoreNum = kCoreNum;
constexpr uint32_t kNpuNum = 16;          // 16 NPU lanes per core
constexpr uint32_t kBankNum = 16;         // 16 SRAM banks per lane
constexpr uint32_t kLaneSize = 256 * 1024; // 256 KiB per lane
constexpr uint32_t kBankSize = kLaneSize / kBankNum; // 16 KiB per bank
constexpr uint32_t kLmemSize = kLaneSize * kNpuNum;  // 4 MiB total LMEM per core
constexpr uint32_t kEuBytes = 32;         // 32 bytes EU alignment per lane
constexpr uint32_t kCmdAlignBytes = 128;  // 128-byte cmd_group buffer alignment

// CV84X6 runtime core topology (supports 1 / 2 / 4 contiguous physical cores in [0..3])
// Matches bmlib_runtime.h: bm_set_core_affinity(handle, core_start, core_num).
struct CoreTopology {
    uint32_t core_start = 0;       // First physical core ID in [0..3]
    uint32_t num_cores = kCoreNum; // Active core width: 1, 2, or 4
    bool explicit_binding = false; // True when configured via CV84X6_CORE_LIST / explicit list

    static constexpr bool is_supported_width(uint32_t n) {
        return n == 1u || n == 2u || n == 4u;
    }

    constexpr bool valid() const {
        return is_supported_width(num_cores) && (core_start + num_cores <= kMaxCoreNum);
    }

    constexpr uint8_t total_engines() const {
        return static_cast<uint8_t>(num_cores * 2u);
    }

    // Hardware base_msg_id programmed by TPU coprocessor firmware (libfirmware_core.so:
    // tpu_core_context_setup -> sg_api_multi_fullnet -> tpu_set_base_msg_id).
    // Each physical core owns a 48-slot slice of the global MsgSync table.
    constexpr uint16_t hw_base_msg_id() const {
        return static_cast<uint16_t>(core_start * 48u);
    }

    std::string to_string() const {
        std::string s = "[";
        for (uint32_t i = 0; i < num_cores; ++i) {
            if (i > 0) s += ",";
            s += std::to_string(core_start + i);
        }
        s += "]";
        return s;
    }

    bool operator==(const CoreTopology& o) const {
        return core_start == o.core_start && num_cores == o.num_cores &&
               explicit_binding == o.explicit_binding;
    }
    bool operator!=(const CoreTopology& o) const { return !(*this == o); }
};

inline void validate_core_topology(const CoreTopology& topo) {
    if (!topo.valid()) {
        throw std::invalid_argument(
            "Invalid CV84X6 core topology: core_start=" + std::to_string(topo.core_start) +
            ", num_cores=" + std::to_string(topo.num_cores) +
            " (supported widths: 1/2/4 contiguous within 0..3)");
    }
}

// Parse CV84X6_CORE_LIST specification (e.g. "3", "0", "0,1", "2,3", "0,1,2,3", "[2,3]").
// Enforces strictly ascending, duplicate-free contiguous range of width 1, 2, or 4 in [0..3].
// Throws std::invalid_argument on any malformed or unsupported specification (never degrades).
inline CoreTopology parse_core_list(const std::string& raw) {
    auto is_ws = [](char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && is_ws(raw[b])) ++b;
    while (e > b && is_ws(raw[e - 1])) --e;
    if (b >= e) {
        throw std::invalid_argument("CV84X6_CORE_LIST cannot be empty");
    }

    bool has_lbr = (raw[b] == '[');
    bool has_rbr = (raw[e - 1] == ']');
    if (has_lbr != has_rbr) {
        throw std::invalid_argument("Invalid CV84X6_CORE_LIST (unbalanced brackets): '" + raw + "'");
    }
    if (has_lbr) {
        ++b;
        --e;
        while (b < e && is_ws(raw[b])) ++b;
        while (e > b && is_ws(raw[e - 1])) --e;
        if (b >= e) {
            throw std::invalid_argument("CV84X6_CORE_LIST cannot be empty: '" + raw + "'");
        }
    }

    std::vector<uint32_t> ids;
    size_t pos = b;
    while (pos < e) {
        size_t comma = raw.find(',', pos);
        if (comma == std::string::npos || comma > e) comma = e;
        size_t tb = pos;
        size_t te = comma;
        while (tb < te && is_ws(raw[tb])) ++tb;
        while (te > tb && is_ws(raw[te - 1])) --te;
        if (tb >= te) {
            throw std::invalid_argument("Invalid CV84X6_CORE_LIST (empty token): '" + raw + "'");
        }
        uint32_t val = 0;
        for (size_t k = tb; k < te; ++k) {
            char ch = raw[k];
            if (ch < '0' || ch > '9') {
                throw std::invalid_argument("Invalid CV84X6_CORE_LIST (non-digit token): '" + raw + "'");
            }
            val = val * 10u + static_cast<uint32_t>(ch - '0');
            if (val >= kMaxCoreNum) {
                throw std::invalid_argument("Invalid CV84X6_CORE_LIST (core ID out of range 0..3): '" + raw + "'");
            }
        }
        ids.push_back(val);
        if (comma == e) break;
        pos = comma + 1;
        if (pos == e) {
            throw std::invalid_argument("Invalid CV84X6_CORE_LIST (trailing comma): '" + raw + "'");
        }
    }

    if (!CoreTopology::is_supported_width(static_cast<uint32_t>(ids.size()))) {
        throw std::invalid_argument(
            "Invalid CV84X6_CORE_LIST (core count " + std::to_string(ids.size()) +
            " unsupported; must be 1, 2, or 4): '" + raw + "'");
    }
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] != ids[i - 1] + 1u) {
            throw std::invalid_argument(
                "Invalid CV84X6_CORE_LIST (cores must be strictly ascending contiguous without duplicates): '" +
                raw + "'");
        }
    }

    CoreTopology topo;
    topo.core_start = ids[0];
    topo.num_cores = static_cast<uint32_t>(ids.size());
    topo.explicit_binding = true;
    validate_core_topology(topo);
    return topo;
}

inline CoreTopology parse_core_list_env(const char* env_name = "CV84X6_CORE_LIST") {
    const char* val = std::getenv(env_name);
    if (val == nullptr) {
        return CoreTopology{0u, kCoreNum, false};
    }
    return parse_core_list(std::string(val));
}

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
