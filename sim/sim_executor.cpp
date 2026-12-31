#include "sim_executor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <thread>

namespace cv84x6::sim {

namespace {

// Keep wire decoding lossless. Reject unsupported operations once on a
// cache miss so timing-only execution cannot silently accept them either.
bool supported(const SimDecodedBdc& op) {
    switch (op.kind) {
        case SimBdcKind::Sys:
            return op.sys.tsk_eu_typ == SysEuType::End ||
                   ((op.sys.tsk_eu_typ == SysEuType::SendMsg || op.sys.tsk_eu_typ == SysEuType::WaitMsg) &&
                    ((op.sys.imm >> 16) & 0x7fu));
        case SimBdcKind::Mm2:
            return op.mm2.tsk_eu_typ >= Mm2EuType::NN && op.mm2.tsk_eu_typ <= Mm2EuType::TT;
        case SimBdcKind::RqDq:
            return op.rq_dq.tsk_eu_typ == RqDqEuType::Dq2;
        case SimBdcKind::CwBc:
            return op.cw_bc.tsk_eu_typ <= CwBcEuType::SBc;
        case SimBdcKind::Reduce:
            return op.reduce.tsk_eu_typ <= ReduceEuType::PowerSum &&
                   op.reduce.tsk_lane_num == ((uint64_t{1} << kNpuNum) - 1) && !op.reduce.opt_opd0_const;
        case SimBdcKind::Sfu:
            return op.sfu.tsk_eu_typ == SfuEuType::Taylor || op.sfu.tsk_eu_typ == SfuEuType::Taylor4x ||
                   op.sfu.tsk_eu_typ == SfuEuType::Rsqrt || op.sfu.tsk_eu_typ == SfuEuType::Normalize;
        case SimBdcKind::Cmp:
            return op.cmp.tsk_eu_typ >= CmpEuType::GtAndSg && op.cmp.tsk_eu_typ <= CmpEuType::Sl;
        case SimBdcKind::Ar: {
            const auto eu = op.ar.tsk_eu_typ;
            return eu <= ArEuType::Xor || eu == ArEuType::Div ||
                   (eu >= ArEuType::Cast && eu <= ArEuType::ArithShift) ||
                   eu == ArEuType::Abs || eu == ArEuType::FsubAbs || eu == ArEuType::FuseMulCast;
        }
        default: return false;
    }
}

bool supported(const SimDecodedGdma& op) {
    auto regular = [](const auto& d) {
        return static_cast<uint8_t>(d.sp_func) == 0 && d.src_data_format <= DmaFormat::Fp8 &&
               d.src_data_format != DmaFormat::Int4 &&
               d.default_lanemask1 == UINT32_MAX && d.default_lanemask2 == UINT32_MAX;
    };
    switch (op.kind) {
        case SimGdmaKind::Sys:
            return op.sys.sp_func == DmaSysSpFunc::ChainEnd || op.sys.sp_func == DmaSysSpFunc::Nop ||
                   ((op.sys.sp_func == DmaSysSpFunc::SendMsg || op.sys.sp_func == DmaSysSpFunc::WaitMsg) &&
                    ((op.sys.constant_value >> 16) & 0x7fu));
        case SimGdmaKind::Tensor: return regular(op.tensor) && !op.tensor.reduce_enable;
        case SimGdmaKind::Matrix: return regular(op.matrix);
        case SimGdmaKind::General: return regular(op.general);
        case SimGdmaKind::Gather: return regular(op.gather);
        default: return false;
    }
}

} // namespace

template<class T, class Decoder>
std::shared_ptr<const std::vector<T>> SimStreamCache::lookup(
    Cache<T>& cache, Decoder decode, const VirtualIonPool& ion, uint64_t address,
    uint32_t bytes, std::string& err, bool* dynamic) {
    if (dynamic) *dynamic = false;
    uint8_t* ptr = nullptr;
    uint64_t gen, base, id;
    if (!ion.resolve(address, bytes, false, ptr, &gen, err, &base, &id)) return nullptr;

    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cache.find(address);
    const bool same_alloc = it != cache.end() && it->second.allocation_id == id;
    if (same_alloc && it->second.generation == gen && it->second.bytes == bytes) {
        return it->second.commands;
    }
    auto decoded = std::make_shared<std::vector<T>>();
    if (!decode(ptr, bytes, *decoded, &err)) return nullptr;
    for (const auto& op : *decoded) {
        if (!supported(op)) {
            err = "Unsupported operation or flags at byte " + std::to_string(op.byte_offset);
            return nullptr;
        }
    }
    if (dynamic) *dynamic = same_alloc && it->second.generation != gen;
    if (it == cache.end() && cache.size() >= 4096u) cache.clear();
    cache[address] = {id, gen, bytes, decoded};
    return decoded;
}

std::shared_ptr<const std::vector<SimDecodedBdc>> SimStreamCache::get_or_decode_bdc(
    const VirtualIonPool& ion, uint64_t phys_addr, uint32_t byte_size, std::string& err,
    bool* out_is_dynamic_recompile) {
    return lookup(bdc_cache_, decode_sim_bdc_stream, ion, phys_addr, byte_size, err, out_is_dynamic_recompile);
}

std::shared_ptr<const std::vector<SimDecodedGdma>> SimStreamCache::get_or_decode_gdma(
    const VirtualIonPool& ion, uint64_t phys_addr, uint32_t byte_size, std::string& err,
    bool* out_is_dynamic_recompile) {
    return lookup(gdma_cache_, decode_sim_gdma_stream, ion, phys_addr, byte_size, err, out_is_dynamic_recompile);
}

void SimStreamCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    bdc_cache_.clear();
    gdma_cache_.clear();
}

namespace {

inline uint32_t eu_elems_for_bits(uint32_t bits) noexcept {
    return (kEuBytes * 8u) / bits;
}

// Byte-addressed SRAM and ION operands need not have host scalar alignment.
template<class T>
inline T load_scalar(const uint8_t* base, size_t i) noexcept {
    T v;
    std::memcpy(&v, base + i * sizeof(T), sizeof(T));
    return v;
}

template<class T>
inline void store_scalar(uint8_t* base, size_t i, T value) noexcept {
    std::memcpy(base + i * sizeof(T), &value, sizeof(T));
}

bool fits_lmem(uint64_t elements, uint32_t bits) {
    return elements && elements <= uint64_t{kLmemSize} * 8 / bits;
}

template<class D>
bool valid_result(const D& d, uint32_t bits, std::string& err) {
    if (d.res0_addr >= kLmemSize ||
        !fits_lmem(uint64_t{d.res0_n} * d.res0_c * d.res0_h * d.res0_w, bits)) {
        err = "Invalid TIU output shape or LMEM address";
        return false;
    }
    return true;
}

bool supported_stride(ShortStride mode) {
    return mode == ShortStride::AlignEu || mode == ShortStride::Compact || mode == ShortStride::UserStride;
}

struct CoreLmem {
    std::vector<uint8_t> mem;
    CoreLmem() : mem(kLmemSize, 0) {}

    void poison() noexcept {
        fill_sim_nan_poison(mem.data(), mem.size());
    }

    bool access(uint32_t lane, uint64_t lane_byte_off, size_t bytes,
                uint8_t*& ptr, std::string& err) {
        if (lane >= kNpuNum) {
            err = "LMEM lane OOB: lane=" + std::to_string(lane);
            return false;
        }
        if (lane_byte_off > kLaneSize || bytes > kLaneSize - lane_byte_off) {
            std::ostringstream oss;
            oss << "LMEM OOB: lane=" << lane << " off=" << lane_byte_off
                << " bytes=" << bytes << " > kLaneSize(" << kLaneSize << ")";
            err = oss.str();
            return false;
        }
        ptr = mem.data() + static_cast<size_t>(lane) * kLaneSize + static_cast<size_t>(lane_byte_off);
        return true;
    }

    bool read_elem_bits(uint32_t local_addr, uint64_t c_idx, uint64_t elem_off_in_lane,
                        uint32_t bits, uint32_t& out_raw, std::string& err) {
        if (local_addr >= kLmemSize) {
            err = "LMEM local_addr OOB: " + std::to_string(local_addr);
            return false;
        }
        const uint32_t start_lane = local_addr / kLaneSize;
        const uint64_t lane_off = local_addr % kLaneSize;
        const uint32_t lane = static_cast<uint32_t>((start_lane + c_idx) % kNpuNum);
        if (bits == 4u) {
            const uint64_t byte_off = lane_off + (elem_off_in_lane >> 1);
            uint8_t* p = nullptr;
            if (!access(lane, byte_off, 1u, p, err)) return false;
            out_raw = (elem_off_in_lane & 1ULL) ? ((*p >> 4) & 0xFu) : (*p & 0xFu);
            return true;
        }
        const size_t nbytes = bits / 8u;
        const uint64_t byte_off = lane_off + elem_off_in_lane * nbytes;
        uint8_t* p = nullptr;
        if (!access(lane, byte_off, nbytes, p, err)) return false;
        out_raw = 0u;
        std::memcpy(&out_raw, p, nbytes);
        return true;
    }

    bool write_elem_bits(uint32_t local_addr, uint64_t c_idx, uint64_t elem_off_in_lane,
                         uint32_t bits, uint32_t raw_val, std::string& err) {
        if (local_addr >= kLmemSize) {
            err = "LMEM local_addr OOB: " + std::to_string(local_addr);
            return false;
        }
        const uint32_t start_lane = local_addr / kLaneSize;
        const uint64_t lane_off = local_addr % kLaneSize;
        const uint32_t lane = static_cast<uint32_t>((start_lane + c_idx) % kNpuNum);
        if (bits == 4u) {
            const uint64_t byte_off = lane_off + (elem_off_in_lane >> 1);
            uint8_t* p = nullptr;
            if (!access(lane, byte_off, 1u, p, err)) return false;
            if (elem_off_in_lane & 1ULL) {
                *p = static_cast<uint8_t>((*p & 0x0Fu) | ((raw_val & 0x0Fu) << 4));
            } else {
                *p = static_cast<uint8_t>((*p & 0xF0u) | (raw_val & 0x0Fu));
            }
            return true;
        }
        const size_t nbytes = bits / 8u;
        const uint64_t byte_off = lane_off + elem_off_in_lane * nbytes;
        uint8_t* p = nullptr;
        if (!access(lane, byte_off, nbytes, p, err)) return false;
        std::memcpy(p, &raw_val, nbytes);
        return true;
    }
};

struct TensorStrides {
    uint64_t n = 0;
    uint64_t c = 0;
    uint64_t h = 0;
    uint64_t w = 1;
};

TensorStrides resolve_tiu_strides(ShortStride mode, uint32_t c, uint32_t h, uint32_t w,
                                  uint32_t bits, uint32_t local_addr,
                                  uint32_t un, uint32_t uc, uint32_t uh, uint32_t uw) noexcept {
    TensorStrides s;
    const uint32_t start_lane = (local_addr < kLmemSize) ? (local_addr / kLaneSize) : 0u;
    const uint64_t c_blocks = div_up(start_lane + c, kNpuNum);
    if (mode == ShortStride::UserStride) {
        s.n = un; s.c = uc; s.h = uh; s.w = uw;
        return s;
    }
    if (mode == ShortStride::Compact) {
        s.w = 1;
        s.h = w;
        s.c = static_cast<uint64_t>(h) * w;
        s.n = c_blocks * s.c;
        return s;
    }
    const uint64_t eu = eu_elems_for_bits(bits);
    const uint64_t hw_eu = align_up_sz(static_cast<size_t>(h) * w, static_cast<size_t>(eu));
    s.w = 1;
    s.h = w;
    s.c = hw_eu;
    s.n = c_blocks * hw_eu;
    return s;
}

inline uint64_t lmem_elem_offset(uint32_t local_addr, uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                                 const TensorStrides& s) noexcept {
    const uint32_t start_lane = local_addr / kLaneSize;
    const uint64_t c_block = (start_lane + c) / kNpuNum;
    return static_cast<uint64_t>(n) * s.n + c_block * s.c +
           static_cast<uint64_t>(h) * s.h + static_cast<uint64_t>(w) * s.w;
}

inline float fp4_e2m1_to_f32(uint8_t nib) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

inline float raw_to_float(uint32_t raw, TiuPrec prec, uint8_t is_signed) noexcept {
    switch (prec) {
        case TiuPrec::Fp32: {
            float f = 0.0f;
            std::memcpy(&f, &raw, 4u);
            return f;
        }
        case TiuPrec::Bf16:
            return bf16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int32:
            return is_signed ? static_cast<float>(static_cast<int32_t>(raw))
                             : static_cast<float>(raw);
        case TiuPrec::Int16:
            return is_signed ? static_cast<float>(static_cast<int16_t>(raw & 0xFFFFu))
                             : static_cast<float>(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int8:
            return is_signed ? static_cast<float>(static_cast<int8_t>(raw & 0xFFu))
                             : static_cast<float>(static_cast<uint8_t>(raw & 0xFFu));
        case TiuPrec::Int4: {
            uint8_t v = static_cast<uint8_t>(raw & 0x0Fu);
            if (is_signed && (v & 0x08u)) return static_cast<float>(static_cast<int8_t>(v | 0xF0u));
            return static_cast<float>(v);
        }
        case TiuPrec::Fp4:
            return fp4_e2m1_to_f32(static_cast<uint8_t>(raw & 0x0Fu));
        default:
            return 0.0f;
    }
}

inline int64_t raw_to_int64(uint32_t raw, TiuPrec prec, uint8_t is_signed) noexcept {
    switch (prec) {
        case TiuPrec::Int32:
            return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                             : static_cast<int64_t>(raw);
        case TiuPrec::Int16:
            return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFu))
                             : static_cast<int64_t>(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int8:
            return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFu))
                             : static_cast<int64_t>(static_cast<uint8_t>(raw & 0xFFu));
        case TiuPrec::Int4: {
            uint8_t v = static_cast<uint8_t>(raw & 0x0Fu);
            if (is_signed && (v & 0x08u)) return static_cast<int8_t>(v | 0xF0u);
            return static_cast<int64_t>(v);
        }
        default: {
            const auto v = std::nearbyintf(raw_to_float(raw, prec, is_signed));
            if (std::isnan(v)) return 0;
            return static_cast<int64_t>(std::clamp<double>(v, INT32_MIN, UINT32_MAX));
        }
    }
}

inline uint32_t float_to_raw(float v, TiuPrec prec, uint8_t is_signed) noexcept {
    if (prec != TiuPrec::Fp32 && prec != TiuPrec::Bf16 && std::isnan(v)) return 0;
    switch (prec) {
        case TiuPrec::Fp32: {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4u);
            return u;
        }
        case TiuPrec::Bf16:
            return static_cast<uint32_t>(f32_to_bf16(v));
        case TiuPrec::Int32: {
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(static_cast<double>(INT32_MIN),
                                     std::min<double>(static_cast<double>(INT32_MAX), r));
                return static_cast<uint32_t>(static_cast<int32_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(static_cast<double>(UINT32_MAX), r));
            return static_cast<uint32_t>(r);
        }
        case TiuPrec::Int16: {
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(INT16_MIN, std::min<double>(INT16_MAX, r));
                return static_cast<uint16_t>(static_cast<int16_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(UINT16_MAX, r));
            return static_cast<uint16_t>(r);
        }
        case TiuPrec::Int4: {
            const auto rounded = std::nearbyint(static_cast<double>(v));
            const auto clamped = is_signed ? std::clamp(rounded, -8., 7.) : std::clamp(rounded, 0., 15.);
            return static_cast<uint32_t>(static_cast<int>(clamped)) & 15u;
        }
        case TiuPrec::Int8: {
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(INT8_MIN, std::min<double>(INT8_MAX, r));
                return static_cast<uint8_t>(static_cast<int8_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(UINT8_MAX, r));
            return static_cast<uint8_t>(r);
        }
        default:
            return 0u;
    }
}

inline uint32_t int64_to_raw(int64_t v, TiuPrec prec) noexcept {
    switch (prec) {
        case TiuPrec::Int32: return static_cast<uint32_t>(v);
        case TiuPrec::Int16: return static_cast<uint32_t>(v & 0xFFFFLL);
        case TiuPrec::Int8:  return static_cast<uint32_t>(v & 0xFFLL);
        case TiuPrec::Int4:  return static_cast<uint32_t>(v & 0x0FLL);
        default:             return 0u;
    }
}

inline uint32_t saturated_result(int64_t value, uint32_t bits, bool sign) noexcept {
    const int64_t limit = int64_t{1} << (sign ? bits - 1 : bits);
    return static_cast<uint32_t>(std::clamp(value, sign ? -limit : 0, limit - 1));
}

inline bool is_float_prec(TiuPrec p) noexcept {
    return p == TiuPrec::Fp32 || p == TiuPrec::Bf16 || p == TiuPrec::Fp4 || p == TiuPrec::Fp8;
}

// Per-launch 5-bit Tag -> ION physical base address & lock-free cached host slice table
struct TagAddressTable {
    std::array<bool, 32> valid{};
    std::array<uint64_t, 32> base_phys{};
    std::array<uint8_t*, 32> cached_ptr{};
    std::array<uint64_t, 32> cached_avail{};
    std::array<const VirtualIonAlloc*, 32> backing{};

    bool build(const MultiFullnetRequest& req, const VirtualIonPool& ion, std::string& err) {
        valid.fill(false);
        base_phys.fill(0);
        cached_ptr.fill(nullptr);
        cached_avail.fill(0);

        auto register_tag = [&](uint8_t tag, uint64_t phys, uint64_t explicit_limit = 0) {
            valid[tag] = true;
            base_phys[tag] = phys;
            cached_ptr[tag] = nullptr;
            ion.resolve_slice(phys, cached_ptr[tag], cached_avail[tag], &backing[tag]);
            if (explicit_limit > 0 && cached_ptr[tag]) {
                cached_avail[tag] = std::min(cached_avail[tag], explicit_limit);
            }
        };

        if (req.coeff_start_addr != 0) register_tag(kTagCoeff, req.coeff_start_addr);
        if (req.neuron_start_addr != 0) register_tag(kTagNeuron, req.neuron_start_addr);
        if (req.io_start_addr > UINT64_MAX - req.io_mem_offset) {
            err = "I/O tag address overflow";
            return false;
        }
        if (req.io_start_addr != 0) register_tag(3u, req.io_start_addr + req.io_mem_offset);

        auto bind_list = [&](const std::vector<TensorBinding>& list) -> bool {
            for (const auto& tb : list) {
                const uint8_t tag = extract_tag(tb.compiled_addr);
                const uint64_t comp_off = extract_offset(tb.compiled_addr);
                if (tag >= 30u || tag == 0u) continue;
                if (tb.user_addr != 0 && (tb.user_addr & 255ULL) != 0ULL) {
                    std::ostringstream oss;
                    oss << "Hardware 256B alignment violation on Tag " << static_cast<int>(tag)
                        << " user_addr=0x" << std::hex << tb.user_addr;
                    err = oss.str();
                    return false;
                }
                if (tb.user_addr < comp_off) {
                    err = "TensorBinding user_addr < compiled_addr offset";
                    return false;
                }
                const uint64_t explicit_limit =
                    (tb.bytes > 0 && comp_off <= UINT64_MAX - tb.bytes)
                        ? (comp_off + static_cast<uint64_t>(tb.bytes))
                        : 0ULL;
                register_tag(tag, tb.user_addr - comp_off, explicit_limit);
            }
            return true;
        };

        if (!bind_list(req.inputs) || !bind_list(req.outputs)) {
            return false;
        }
        return true;
    }

    inline bool resolve_ion(const VirtualIonPool& ion, uint8_t tag, uint64_t offset,
                            size_t bytes, bool is_write, uint8_t*& out_ptr, std::string& err) const {
        if (offset > kAddrMask40 || bytes > kAddrMask40 + 1 - offset) {
            err = "DDR access exceeds 40-bit tag offset";
            return false;
        }
        if (tag == 0u) {
            return ion.resolve(offset, bytes, is_write, out_ptr, nullptr, err);
        }
        if (tag >= 30u || !valid[tag]) {
            err = "DDR access to unbound tag=" + std::to_string(tag);
            return false;
        }
        if (offset > UINT64_MAX - base_phys[tag]) {
            err = "DDR tag address overflow";
            return false;
        }
        if (cached_ptr[tag]) {
            if (offset > cached_avail[tag] || bytes > cached_avail[tag] - offset) {
                err = "DDR access exceeds ION allocation for tag=" + std::to_string(tag);
                return false;
            }
            // A command buffer written via GDMA also needs a generation bump.
            if (!is_write || !backing[tag]->is_cmd_buf.load(std::memory_order_relaxed)) {
                out_ptr = cached_ptr[tag] + offset;
                return true;
            }
        }
        const uint64_t phys = base_phys[tag] + offset;
        return ion.resolve(phys, bytes, is_write, out_ptr, nullptr, err);
    }
};

struct CoreScratch {
    std::vector<float> A;
    std::vector<float> B;
    std::vector<uint16_t> a_bf16, b_bf16;
    std::vector<float> C;
    std::vector<float> bias;
    std::vector<uint32_t> tmp_u32;
    std::vector<uint8_t> dma_staging;
};

// Fast row reader for contiguous LMEM BF16/FP32 tensors
inline bool read_lmem_row_f32(CoreLmem& lmem, uint32_t local_addr, uint32_t row, uint32_t W,
                              const TensorStrides& s, TiuPrec prec, uint8_t is_signed,
                              float* dst, std::string& err, uint16_t* packed = nullptr) {
    const uint32_t start_lane = local_addr / kLaneSize;
    const uint64_t lane_off = local_addr % kLaneSize;
    const uint32_t lane = (start_lane + row) % kNpuNum;
    const uint64_t c_blk = (start_lane + row) / kNpuNum;
    const uint64_t eoff = c_blk * s.c;

    if (prec == TiuPrec::Bf16) {
        uint8_t* p = nullptr;
        if (!lmem.access(lane, lane_off + eoff * 2u, static_cast<size_t>(W) * 2u, p, err)) return false;
        if (packed) std::memcpy(packed, p, static_cast<size_t>(W) * 2u);
        else for (uint32_t c = 0; c < W; ++c) dst[c] = bf16_to_f32(load_scalar<uint16_t>(p, c));
        return true;
    }
    if (prec == TiuPrec::Fp32) {
        uint8_t* p = nullptr;
        if (!lmem.access(lane, lane_off + eoff * 4u, static_cast<size_t>(W) * 4u, p, err)) return false;
        std::memcpy(dst, p, static_cast<size_t>(W) * 4u);
        return true;
    }
    const uint32_t bits = sim_tiu_prec_bits(prec);
    for (uint32_t c = 0; c < W; ++c) {
        uint32_t raw = 0;
        if (!lmem.read_elem_bits(local_addr, row, eoff + c, bits, raw, err)) return false;
        dst[c] = raw_to_float(raw, prec, is_signed);
    }
    return true;
}

inline bool write_lmem_row_f32(CoreLmem& lmem, uint32_t local_addr, uint32_t row, uint32_t W,
                               const TensorStrides& s, TiuPrec prec, uint8_t is_signed,
                               const float* src, std::string& err) {
    const uint32_t start_lane = local_addr / kLaneSize;
    const uint64_t lane_off = local_addr % kLaneSize;
    const uint32_t lane = (start_lane + row) % kNpuNum;
    const uint64_t c_blk = (start_lane + row) / kNpuNum;
    const uint64_t eoff = c_blk * s.c;

    if (prec == TiuPrec::Bf16) {
        uint8_t* p = nullptr;
        if (!lmem.access(lane, lane_off + eoff * 2u, static_cast<size_t>(W) * 2u, p, err)) return false;
        for (uint32_t c = 0; c < W; ++c) store_scalar(p, c, f32_to_bf16(src[c]));
        return true;
    }
    if (prec == TiuPrec::Fp32) {
        uint8_t* p = nullptr;
        if (!lmem.access(lane, lane_off + eoff * 4u, static_cast<size_t>(W) * 4u, p, err)) return false;
        std::memcpy(p, src, static_cast<size_t>(W) * 4u);
        return true;
    }
    const uint32_t bits = sim_tiu_prec_bits(prec);
    for (uint32_t c = 0; c < W; ++c) {
        const uint32_t raw = float_to_raw(src[c], prec, is_signed);
        if (!lmem.write_elem_bits(local_addr, row, eoff + c, bits, raw, err)) return false;
    }
    return true;
}

bool exec_sim_bdc_op(const SimDecodedBdc& cmd, CoreLmem& lmem, CoreScratch& sc,
                     SimCudaBackend* cuda, uint64_t cuda_mm2_threshold,
                     SimExecStats& stats, std::string& err) {
    switch (cmd.kind) {
        case SimBdcKind::Sys:
            if (cmd.sys.tsk_eu_typ == SysEuType::End) return true;
            err = "Unsupported TIU SYS operation";
            return false;

        case SimBdcKind::RqDq: {
            const auto& d = cmd.rq_dq;
            if (d.tsk_eu_typ != RqDqEuType::Dq2) {
                err = "Unsupported RqDq eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                return false;
            }
            if (d.opd2_n_str > 3u || d.opd0_addr >= kLmemSize || d.opd1_addr >= kLmemSize ||
                d.opt_opd1_const || d.short_opd0_str || d.opt_opd0_prec == TiuPrec::Fp8) {
                err = "Unsupported Dq2 operands or group size";
                return false;
            }
            const uint32_t gsize = 32u << d.opd2_n_str;
            const uint32_t ng = div_up(d.res0_w, gsize);
            const uint32_t opd0_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t res_bits = sim_tiu_prec_bits(d.opt_res0_prec);
            if (!valid_result(d, res_bits, err)) return false;
            const auto s_opd0 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                    opd0_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_q = resolve_tiu_strides(ShortStride::Compact, d.res0_c, d.res0_h, ng,
                                                 32u, d.opd1_addr, 0, 0, 0, 0);
            const auto s_res = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                   res_bits, d.res0_addr, 0, 0, 0, 0);

            // Fast contiguous lane path for INT4/INT8 -> BF16/FP32 Dq2
            const uint32_t q_sl = d.opd0_addr / kLaneSize;
            const uint64_t q_lo = d.opd0_addr % kLaneSize;
            const uint32_t sz_sl = d.opd1_addr / kLaneSize;
            const uint64_t sz_lo = d.opd1_addr % kLaneSize;
            const uint32_t r_sl = d.res0_addr / kLaneSize;
            const uint64_t r_lo = d.res0_addr % kLaneSize;

            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    const uint32_t q_lane = (q_sl + c) % kNpuNum;
                    const uint32_t sz_lane = (sz_sl + c) % kNpuNum;
                    const uint32_t r_lane = (r_sl + c) % kNpuNum;
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        const uint64_t q_base_e = lmem_elem_offset(d.opd0_addr, n, c, h, 0, s_opd0);
                        const uint64_t sz_base_e = lmem_elem_offset(d.opd1_addr, n, c, h, 0, s_q);
                        const uint64_t r_base_e = lmem_elem_offset(d.res0_addr, n, c, h, 0, s_res);

                        uint8_t* sz_p = nullptr;
                        if (!lmem.access(sz_lane, sz_lo + sz_base_e * 4u, static_cast<size_t>(ng) * 4u, sz_p, err)) {
                            return false;
                        }

                        if ((opd0_bits == 4u || opd0_bits == 8u) &&
                            (d.opt_res0_prec == TiuPrec::Bf16 || d.opt_res0_prec == TiuPrec::Fp32) &&
                            (q_base_e & 1ULL) == 0ULL) {
                            const size_t q_row_b = (opd0_bits == 4u) ? ((static_cast<size_t>(d.res0_w) + 1u) >> 1)
                                                                     : static_cast<size_t>(d.res0_w);
                            uint8_t* q_p = nullptr;
                            if (!lmem.access(q_lane, q_lo + (opd0_bits == 4u ? (q_base_e >> 1) : q_base_e),
                                             q_row_b, q_p, err)) {
                                return false;
                            }
                            const size_t r_eb = (d.opt_res0_prec == TiuPrec::Bf16) ? 2u : 4u;
                            uint8_t* r_p = nullptr;
                            if (!lmem.access(r_lane, r_lo + r_base_e * r_eb,
                                             static_cast<size_t>(d.res0_w) * r_eb, r_p, err)) {
                                return false;
                            }
                            for (uint32_t g = 0; g < ng; ++g) {
                                const uint32_t sz_raw = load_scalar<uint32_t>(sz_p, g);
                                const float zp = bf16_to_f32(static_cast<uint16_t>(sz_raw & 0xFFFFu));
                                const float sc = bf16_to_f32(static_cast<uint16_t>((sz_raw >> 16) & 0xFFFFu));
                                const uint32_t w0 = g * gsize;
                                const uint32_t w1 = std::min<uint32_t>(d.res0_w, w0 + gsize);
                                for (uint32_t w = w0; w < w1; ++w) {
                                    float qf = 0.0f;
                                    if (opd0_bits == 4u) {
                                        const uint8_t b = q_p[w >> 1];
                                        const uint8_t nib = (w & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
                                        if (d.opt_opd0_prec == TiuPrec::Fp4) {
                                            qf = fp4_e2m1_to_f32(nib);
                                        } else if (d.opt_opd0_sign && (nib & 0x08u)) {
                                            qf = static_cast<float>(static_cast<int8_t>(nib | 0xF0u));
                                        } else {
                                            qf = static_cast<float>(nib);
                                        }
                                    } else {
                                        qf = d.opt_opd0_sign ? static_cast<float>(static_cast<int8_t>(q_p[w]))
                                                             : static_cast<float>(q_p[w]);
                                    }
                                    const float val = (qf - zp) * sc;
                                    if (d.opt_res0_prec == TiuPrec::Bf16) {
                                        store_scalar(r_p, w, f32_to_bf16(val));
                                    } else {
                                        store_scalar(r_p, w, val);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t g = 0; g < ng; ++g) {
                                const uint32_t sz_raw = load_scalar<uint32_t>(sz_p, g);
                                const float zp = bf16_to_f32(static_cast<uint16_t>(sz_raw & 0xFFFFu));
                                const float sc = bf16_to_f32(static_cast<uint16_t>((sz_raw >> 16) & 0xFFFFu));
                                const uint32_t w0 = g * gsize;
                                const uint32_t w1 = std::min<uint32_t>(d.res0_w, w0 + gsize);
                                for (uint32_t w = w0; w < w1; ++w) {
                                    uint32_t q_raw = 0;
                                    if (!lmem.read_elem_bits(d.opd0_addr, c, q_base_e + w, opd0_bits, q_raw, err)) {
                                        return false;
                                    }
                                    const float qf = raw_to_float(q_raw, d.opt_opd0_prec, d.opt_opd0_sign);
                                    const float val = (qf - zp) * sc;
                                    const uint32_t out_raw = float_to_raw(val, d.opt_res0_prec, d.opt_res0_sign);
                                    if (!lmem.write_elem_bits(d.res0_addr, c, r_base_e + w, res_bits, out_raw, err)) {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return true;
        }

        case SimBdcKind::Mm2: {
            const auto& d = cmd.mm2;
            const uint32_t M = d.res0_c;
            const uint32_t N = d.res0_w;
            uint32_t K = 0, a_c = 0, a_w = 0, mode = 0;
            if (d.tsk_eu_typ == Mm2EuType::NT) {
                K = d.opd1_w; a_c = M; a_w = K; mode = 0u;
            } else if (d.tsk_eu_typ == Mm2EuType::NN) {
                K = d.opd1_c; a_c = M; a_w = K; mode = 1u;
            } else if (d.tsk_eu_typ == Mm2EuType::TT) {
                K = d.opd1_w; a_c = K; a_w = M; mode = 2u;
            } else {
                err = "Unsupported Mm2 eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                return false;
            }

            const uint32_t a_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t b_bits = sim_tiu_prec_bits(d.opt_opd1_prec);
            const uint32_t r_bits = sim_tiu_prec_bits(d.opt_res0_prec);
            if ((mode == 1u ? d.opd1_w : d.opd1_c) != N ||
                !fits_lmem(uint64_t{M} * K, a_bits) || !fits_lmem(uint64_t{N} * K, b_bits) ||
                !fits_lmem(uint64_t{M} * N, r_bits) || d.opd0_addr >= kLmemSize ||
                d.opd1_addr >= kLmemSize || d.res0_addr >= kLmemSize ||
                (!d.opt_opd2_const && d.opd2_addr >= kLmemSize) ||
                d.opt_rq || d.opt_opd0_const || d.opt_opd1_const ||
                d.opt_opd0_prec == TiuPrec::Fp8 || d.opt_opd1_prec == TiuPrec::Fp8) {
                err = "Invalid MM2 shape, LMEM range or unsupported operands";
                return false;
            }
            const auto s_a = resolve_tiu_strides(ShortStride::AlignEu, a_c, 1, a_w, a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_b = resolve_tiu_strides(ShortStride::AlignEu, d.opd1_c, 1, d.opd1_w, b_bits, d.opd1_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, M, 1, N, r_bits, d.res0_addr, 0, 0, 0, 0);

            const uint64_t macs = static_cast<uint64_t>(M) * N * K;
            const bool offload = cuda && cuda->is_active() && macs >= cuda_mm2_threshold;
            // The kernel expands BF16 itself. Keep both LMEM operands packed
            // across the host and PCIe copies, still accumulating in FP32.
            auto gather = [&](uint32_t addr, uint32_t rows, uint32_t cols, const TensorStrides& strides,
                              TiuPrec prec, uint8_t sign, std::vector<float>& fp, std::vector<uint16_t>& bf) {
                const bool packed = offload && prec == TiuPrec::Bf16;
                const size_t count = static_cast<size_t>(rows) * cols;
                if (packed) bf.resize(count);
                else fp.resize(count);
                for (uint32_t row = 0; row < rows; ++row) {
                    const size_t offset = static_cast<size_t>(row) * cols;
                    if (!read_lmem_row_f32(lmem, addr, row, cols, strides, prec, sign,
                                           packed ? nullptr : fp.data() + offset, err,
                                           packed ? bf.data() + offset : nullptr)) return false;
                }
                return true;
            };
            auto& A = sc.A;
            auto& B = sc.B;
            if (!gather(d.opd0_addr, a_c, a_w, s_a, d.opt_opd0_prec, d.opt_opd0_sign, A, sc.a_bf16) ||
                !gather(d.opd1_addr, d.opd1_c, d.opd1_w, s_b, d.opt_opd1_prec, d.opt_opd1_sign, B, sc.b_bf16)) {
                return false;
            }
            auto& bias = sc.bias;
            bias.clear();
            if (!d.opt_opd2_const) {
                bias.resize(N, 0.0f);
                const uint32_t p_bits = sim_tiu_prec_bits(d.opt_opd2_prec);
                const auto s_p = resolve_tiu_strides(ShortStride::AlignEu, 1, 1, N, p_bits, d.opd2_addr, 0, 0, 0, 0);
                if (!read_lmem_row_f32(lmem, d.opd2_addr, 0, N, s_p, d.opt_opd2_prec, d.opt_opd2_sign,
                                       bias.data(), err)) {
                    return false;
                }
            }
            auto& C = sc.C;
            C.assign(static_cast<size_t>(M) * N, 0.0f);
            if (d.opt_res_add) {
                for (uint32_t i = 0; i < M; ++i) {
                    if (!read_lmem_row_f32(lmem, d.res0_addr, i, N, s_r, d.opt_res0_prec, d.opt_res0_sign,
                                           C.data() + static_cast<size_t>(i) * N, err)) {
                        return false;
                    }
                }
            }

            if (offload) {
                const bool a16 = d.opt_opd0_prec == TiuPrec::Bf16;
                const bool b16 = d.opt_opd1_prec == TiuPrec::Bf16;
                const void* a = a16 ? static_cast<const void*>(sc.a_bf16.data()) : A.data();
                const void* b = b16 ? static_cast<const void*>(sc.b_bf16.data()) : B.data();
                std::string cerr;
                if (!cuda->run_mm2(a, b, bias.empty() ? nullptr : bias.data(), C.data(), M, N, K, mode,
                                   a16 ? TiuPrec::Bf16 : TiuPrec::Fp32, b16 ? TiuPrec::Bf16 : TiuPrec::Fp32,
                                   TiuPrec::Fp32, TiuPrec::Fp32,
                                   true, true, !bias.empty(), d.opt_res_add != 0u, d.opt_relu != 0u, &cerr)) {
                    err = "CUDA sMM2 failed: " + cerr;
                    return false;
                }
                stats.cuda_offloads++;
            } else {
                for (uint32_t i = 0; i < M; ++i) {
                    float* cr = C.data() + static_cast<size_t>(i) * N;
                    if (!bias.empty()) {
                        for (uint32_t j = 0; j < N; ++j) cr[j] += bias[j];
                    }
                    if (mode == 0u) { // NT
                        const float* ar = A.data() + static_cast<size_t>(i) * K;
                        // Independent output columns can overlap without
                        // reordering a single dot product's accumulation.
                        uint32_t j = 0;
                        for (; j + 4 <= N; j += 4) {
                            const float* br = B.data() + static_cast<size_t>(j) * K;
                            float sum[4] = {cr[j], cr[j + 1], cr[j + 2], cr[j + 3]};
                            for (uint32_t k = 0; k < K; ++k) {
                                for (uint32_t t = 0; t < 4; ++t) sum[t] += ar[k] * br[t * K + k];
                            }
                            for (uint32_t t = 0; t < 4; ++t) {
                                cr[j + t] = (d.opt_relu && sum[t] < 0.0f) ? 0.0f : sum[t];
                            }
                        }
                        for (; j < N; ++j) {
                            const float* br = B.data() + static_cast<size_t>(j) * K;
                            float acc = cr[j];
                            for (uint32_t k = 0; k < K; ++k) acc += ar[k] * br[k];
                            cr[j] = (d.opt_relu && acc < 0.0f) ? 0.0f : acc;
                        }
                    } else if (mode == 1u) { // NN
                        const float* ar = A.data() + static_cast<size_t>(i) * K;
                        for (uint32_t k = 0; k < K; ++k) {
                            const float av = ar[k];
                            const float* br = B.data() + static_cast<size_t>(k) * N;
                            for (uint32_t j = 0; j < N; ++j) cr[j] += av * br[j];
                        }
                        if (d.opt_relu) {
                            for (uint32_t j = 0; j < N; ++j) if (cr[j] < 0.0f) cr[j] = 0.0f;
                        }
                    } else { // TT
                        for (uint32_t j = 0; j < N; ++j) {
                            const float* br = B.data() + static_cast<size_t>(j) * K;
                            float acc = cr[j];
                            for (uint32_t k = 0; k < K; ++k) acc += A[static_cast<size_t>(k) * M + i] * br[k];
                            cr[j] = (d.opt_relu && acc < 0.0f) ? 0.0f : acc;
                        }
                    }
                }
            }

            for (uint32_t i = 0; i < M; ++i) {
                if (!write_lmem_row_f32(lmem, d.res0_addr, i, N, s_r, d.opt_res0_prec, d.opt_res0_sign,
                                        C.data() + static_cast<size_t>(i) * N, err)) {
                    return false;
                }
            }
            return true;
        }

        case SimBdcKind::CwBc: {
            const auto& d = cmd.cw_bc;
            const uint32_t bits = sim_tiu_prec_bits(d.opt_res0_prec);
            if (!valid_result(d, bits, err)) return false;
            const auto s_in = resolve_tiu_strides(ShortStride::AlignEu, d.opd0_c, d.res0_h, d.opd0_w,
                                                  bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_out = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                   bits, d.res0_addr, 0, 0, 0, 0);
            if (d.tsk_eu_typ == CwBcEuType::WcTs || d.tsk_eu_typ == CwBcEuType::CwTs) {
                std::vector<uint32_t> tmp(static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w);
                size_t idx = 0;
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            for (uint32_t w = 0; w < d.res0_w; ++w) {
                                uint32_t raw = 0;
                                if (!lmem.read_elem_bits(d.opd0_addr, w,
                                                         lmem_elem_offset(d.opd0_addr, n, w, h, c, s_in),
                                                         bits, raw, err)) {
                                    return false;
                                }
                                tmp[idx++] = raw;
                            }
                        }
                    }
                }
                idx = 0;
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            for (uint32_t w = 0; w < d.res0_w; ++w) {
                                if (!lmem.write_elem_bits(d.res0_addr, c,
                                                          lmem_elem_offset(d.res0_addr, n, c, h, w, s_out),
                                                          bits, tmp[idx++], err)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                return true;
            }
            if (d.tsk_eu_typ == CwBcEuType::LBc || d.tsk_eu_typ == CwBcEuType::SBc ||
                d.tsk_eu_typ == CwBcEuType::LCopy) {
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t lane0_raw = 0;
                            if (d.tsk_eu_typ != CwBcEuType::LCopy) {
                                if (!lmem.read_elem_bits(d.opd0_addr, 0,
                                                         lmem_elem_offset(d.opd0_addr, n, 0, h, w, s_in),
                                                         bits, lane0_raw, err)) {
                                    return false;
                                }
                            }
                            for (uint32_t c = 0; c < d.res0_c; ++c) {
                                uint32_t val = lane0_raw;
                                if (d.tsk_eu_typ == CwBcEuType::LCopy) {
                                    if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                             lmem_elem_offset(d.opd0_addr, n, c, h, w, s_in),
                                                             bits, val, err)) {
                                        return false;
                                    }
                                }
                                if (!lmem.write_elem_bits(d.res0_addr, c,
                                                          lmem_elem_offset(d.res0_addr, n, c, h, w, s_out),
                                                          bits, val, err)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                return true;
            }
            err = "Unsupported CwBc eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
            return false;
        }

        case SimBdcKind::Ar: {
            const auto& d = cmd.ar;
            const uint32_t r_bits = sim_tiu_prec_bits(d.opt_res0_prec);
            const uint32_t a_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t b_bits = sim_tiu_prec_bits(d.opt_opd1_prec);
            const uint32_t c_bits = sim_tiu_prec_bits(d.opt_opd2_prec);
            if (!valid_result(d, r_bits, err)) return false;
            if (!supported_stride(d.short_res0_str) ||
                (!d.opt_opd0_const && (!supported_stride(d.short_opd0_str) || d.opd0_addr >= kLmemSize)) ||
                (d.tsk_opd_num >= 2 && !d.opt_opd1_const &&
                 (!supported_stride(d.short_opd1_str) || d.opd1_addr >= kLmemSize))) {
                err = "Invalid arithmetic LMEM address or unsupported stride";
                return false;
            }
            const auto s_r = resolve_tiu_strides(d.short_res0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr,
                                                 d.res0_n_str, d.res0_c_str, d.res0_h_str, d.res0_w_str);
            const auto s_a = resolve_tiu_strides(d.short_opd0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 a_bits, d.opd0_addr,
                                                 d.opd0_n_str, d.opd0_c_str, d.opd0_h_str, d.opd0_w_str);
            const auto s_b = resolve_tiu_strides(d.short_opd1_str, d.res0_c, d.res0_h, d.res0_w,
                                                 b_bits, d.opd1_addr,
                                                 d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
            const auto s_c = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 c_bits, d.opd2_addr, 0, 0, 0, 0);

            // Fast contiguous-row path #1: BF16/FP32 vector ops with unit w-stride or w-broadcast (s.w == 0)
            const bool unit_w_r = (s_r.w == 1u);
            const bool fast_w_a = d.opt_opd0_const || (s_a.w == 1u) || (s_a.w == 0u);
            const bool fast_w_b = (d.tsk_opd_num < 2u) || d.opt_opd1_const || (s_b.w == 1u) || (s_b.w == 0u);
            const bool fast_prec =
                (d.opt_res0_prec == TiuPrec::Bf16 || d.opt_res0_prec == TiuPrec::Fp32) &&
                (d.opt_opd0_prec == TiuPrec::Bf16 || d.opt_opd0_prec == TiuPrec::Fp32) &&
                (d.tsk_opd_num < 2u || d.opt_opd1_prec == TiuPrec::Bf16 || d.opt_opd1_prec == TiuPrec::Fp32);
            const bool fast_op = (d.tsk_eu_typ == ArEuType::Add || d.tsk_eu_typ == ArEuType::Sub ||
                                  d.tsk_eu_typ == ArEuType::Mul || d.tsk_eu_typ == ArEuType::Mac ||
                                  d.tsk_eu_typ == ArEuType::Max || d.tsk_eu_typ == ArEuType::Min ||
                                  d.tsk_eu_typ == ArEuType::Cast || d.tsk_eu_typ == ArEuType::Copy ||
                                  d.tsk_eu_typ == ArEuType::FuseMulCast);
            if (unit_w_r && fast_w_a && fast_w_b && fast_prec && fast_op && d.tsk_opd_num <= 2u) {
                const uint32_t r_eb = r_bits / 8u;
                const uint32_t a_eb = a_bits / 8u;
                const uint32_t b_eb = b_bits / 8u;
                const uint32_t r_sl = d.res0_addr / kLaneSize;
                const uint64_t r_lo = d.res0_addr % kLaneSize;
                const uint32_t a_sl = d.opd0_addr / kLaneSize;
                const uint64_t a_lo = d.opd0_addr % kLaneSize;
                const uint32_t b_sl = d.opd1_addr / kLaneSize;
                const uint64_t b_lo = d.opd1_addr % kLaneSize;
                const float c0_f = d.opt_opd0_const ? raw_to_float(d.opd0_addr, d.opt_opd0_prec, d.opt_opd0_sign) : 0.0f;
                const float c1_f = d.opt_opd1_const ? raw_to_float(d.opd1_addr, d.opt_opd1_prec, d.opt_opd1_sign) : 0.0f;
                const uint32_t W = d.res0_w;
                auto& row_a = sc.A;
                auto& row_b = sc.B;
                auto& row_r = sc.C;
                row_a.resize(W);
                row_b.resize(W);
                row_r.resize(W);

                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        const uint32_t r_lane = (r_sl + c) % kNpuNum;
                        const uint32_t a_lane = (a_sl + c) % kNpuNum;
                        const uint32_t b_lane = (b_sl + c) % kNpuNum;
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            const uint64_t r_off = lmem_elem_offset(d.res0_addr, n, c, h, 0, s_r);
                            uint8_t* rp = nullptr;
                            if (!lmem.access(r_lane, r_lo + r_off * r_eb, static_cast<size_t>(W) * r_eb, rp, err)) {
                                return false;
                            }
                            if (d.opt_opd0_const) {
                                std::fill(row_a.begin(), row_a.end(), c0_f);
                            } else if (s_a.w == 0u) {
                                const uint64_t a_off = lmem_elem_offset(d.opd0_addr, n, c, h, 0, s_a);
                                uint8_t* ap = nullptr;
                                if (!lmem.access(a_lane, a_lo + a_off * a_eb, a_eb, ap, err)) return false;
                                float v = 0.0f;
                                if (d.opt_opd0_prec == TiuPrec::Bf16) {
                                    uint16_t u16 = 0;
                                    std::memcpy(&u16, ap, 2u);
                                    v = bf16_to_f32(u16);
                                } else {
                                    std::memcpy(&v, ap, 4u);
                                }
                                std::fill(row_a.begin(), row_a.end(), v);
                            } else {
                                const uint64_t a_off = lmem_elem_offset(d.opd0_addr, n, c, h, 0, s_a);
                                uint8_t* ap = nullptr;
                                if (!lmem.access(a_lane, a_lo + a_off * a_eb, static_cast<size_t>(W) * a_eb, ap, err)) {
                                    return false;
                                }
                                if (d.opt_opd0_prec == TiuPrec::Bf16) {
                                    for (uint32_t w = 0; w < W; ++w) row_a[w] = bf16_to_f32(load_scalar<uint16_t>(ap, w));
                                } else {
                                    std::memcpy(row_a.data(), ap, static_cast<size_t>(W) * 4u);
                                }
                            }
                            if (d.tsk_opd_num >= 2u) {
                                if (d.opt_opd1_const) {
                                    std::fill(row_b.begin(), row_b.end(), c1_f);
                                } else if (s_b.w == 0u) {
                                    const uint64_t b_off = lmem_elem_offset(d.opd1_addr, n, c, h, 0, s_b);
                                    uint8_t* bp = nullptr;
                                    if (!lmem.access(b_lane, b_lo + b_off * b_eb, b_eb, bp, err)) return false;
                                    float v = 0.0f;
                                    if (d.opt_opd1_prec == TiuPrec::Bf16) {
                                        uint16_t u16 = 0;
                                        std::memcpy(&u16, bp, 2u);
                                        v = bf16_to_f32(u16);
                                    } else {
                                        std::memcpy(&v, bp, 4u);
                                    }
                                    std::fill(row_b.begin(), row_b.end(), v);
                                } else {
                                    const uint64_t b_off = lmem_elem_offset(d.opd1_addr, n, c, h, 0, s_b);
                                    uint8_t* bp = nullptr;
                                    if (!lmem.access(b_lane, b_lo + b_off * b_eb, static_cast<size_t>(W) * b_eb, bp, err)) {
                                        return false;
                                    }
                                    if (d.opt_opd1_prec == TiuPrec::Bf16) {
                                        for (uint32_t w = 0; w < W; ++w) row_b[w] = bf16_to_f32(load_scalar<uint16_t>(bp, w));
                                    } else {
                                        std::memcpy(row_b.data(), bp, static_cast<size_t>(W) * 4u);
                                    }
                                }
                            }
                            switch (d.tsk_eu_typ) {
                                case ArEuType::Add:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = row_a[w] + row_b[w];
                                    break;
                                case ArEuType::Sub:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = row_a[w] - row_b[w];
                                    break;
                                case ArEuType::Mul:
                                case ArEuType::FuseMulCast:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = row_a[w] * row_b[w];
                                    break;
                                case ArEuType::Max:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = std::max(row_a[w], row_b[w]);
                                    break;
                                case ArEuType::Min:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = std::min(row_a[w], row_b[w]);
                                    break;
                                case ArEuType::Mac:
                                    if (d.opt_res0_prec == TiuPrec::Bf16) {
                                        for (uint32_t w = 0; w < W; ++w) row_r[w] = bf16_to_f32(load_scalar<uint16_t>(rp, w)) + row_a[w] * row_b[w];
                                    } else {
                                        for (uint32_t w = 0; w < W; ++w) row_r[w] = load_scalar<float>(rp, w) + row_a[w] * row_b[w];
                                    }
                                    break;
                                case ArEuType::Cast:
                                case ArEuType::Copy:
                                    for (uint32_t w = 0; w < W; ++w) row_r[w] = row_a[w];
                                    break;
                                default:
                                    break;
                            }
                            if (d.opt_res0_prec == TiuPrec::Bf16) {
                                for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, f32_to_bf16(row_r[w]));
                            } else {
                                std::memcpy(rp, row_r.data(), static_cast<size_t>(W) * 4u);
                            }
                        }
                    }
                }
                return true;
            }

            // Fast contiguous-row path #2: Int8/Uint8 bitwise/shift/arith (Q4_K / Q6_K unpack hot path)
            const bool fast_i8_op = (d.tsk_eu_typ == ArEuType::And || d.tsk_eu_typ == ArEuType::Or ||
                                     d.tsk_eu_typ == ArEuType::Xor || d.tsk_eu_typ == ArEuType::Not ||
                                     d.tsk_eu_typ == ArEuType::LogicShift || d.tsk_eu_typ == ArEuType::ArithShift ||
                                     d.tsk_eu_typ == ArEuType::Add || d.tsk_eu_typ == ArEuType::Sub ||
                                     d.tsk_eu_typ == ArEuType::Copy);
            if (unit_w_r && fast_w_a && fast_w_b && d.tsk_opd_num <= 2u && fast_i8_op &&
                d.opt_res0_prec == TiuPrec::Int8 && d.opt_opd0_prec == TiuPrec::Int8 &&
                (d.tsk_opd_num < 2u || d.opt_opd1_prec == TiuPrec::Int8)) {
                const uint32_t r_sl = d.res0_addr / kLaneSize;
                const uint64_t r_lo = d.res0_addr % kLaneSize;
                const uint32_t a_sl = d.opd0_addr / kLaneSize;
                const uint64_t a_lo = d.opd0_addr % kLaneSize;
                const uint32_t b_sl = d.opd1_addr / kLaneSize;
                const uint64_t b_lo = d.opd1_addr % kLaneSize;
                const uint8_t c0_u8 = static_cast<uint8_t>(d.opd0_addr & 0xFFu);
                const uint8_t c1_u8 = static_cast<uint8_t>(d.opd1_addr & 0xFFu);
                const uint32_t W = d.res0_w;
                auto& tmp = sc.dma_staging;
                tmp.resize(W);
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        const uint32_t r_lane = (r_sl + c) % kNpuNum;
                        const uint32_t a_lane = (a_sl + c) % kNpuNum;
                        const uint32_t b_lane = (b_sl + c) % kNpuNum;
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            const uint64_t r_off = lmem_elem_offset(d.res0_addr, n, c, h, 0, s_r);
                            uint8_t* rp = nullptr;
                            if (!lmem.access(r_lane, r_lo + r_off, W, rp, err)) return false;
                            const uint8_t* ap = nullptr;
                            uint8_t a_scalar = c0_u8;
                            if (!d.opt_opd0_const) {
                                const uint64_t a_off = lmem_elem_offset(d.opd0_addr, n, c, h, 0, s_a);
                                uint8_t* p = nullptr;
                                if (!lmem.access(a_lane, a_lo + a_off, (s_a.w == 0u) ? 1u : W, p, err)) return false;
                                if (s_a.w == 0u) a_scalar = p[0];
                                else ap = p;
                            }
                            const uint8_t* bp = nullptr;
                            uint8_t b_scalar = c1_u8;
                            if (d.tsk_opd_num >= 2u && !d.opt_opd1_const) {
                                const uint64_t b_off = lmem_elem_offset(d.opd1_addr, n, c, h, 0, s_b);
                                uint8_t* p = nullptr;
                                if (!lmem.access(b_lane, b_lo + b_off, (s_b.w == 0u) ? 1u : W, p, err)) return false;
                                if (s_b.w == 0u) b_scalar = p[0];
                                else bp = p;
                            }
                            // Dispatch once per row. Stage the result for overlapping
                            // inputs and broadcast the original scalar before writing.
                            auto apply = [&](auto op) {
                                for (uint32_t w = 0; w < W; ++w) {
                                    tmp[w] = static_cast<uint8_t>(op(ap ? ap[w] : a_scalar, bp ? bp[w] : b_scalar));
                                }
                            };
                            switch (d.tsk_eu_typ) {
                                case ArEuType::And:  apply([](int a, int b) { return a & b; }); break;
                                case ArEuType::Or:   apply([](int a, int b) { return a | b; }); break;
                                case ArEuType::Xor:  apply([](int a, int b) { return a ^ b; }); break;
                                case ArEuType::Not:  apply([](int a, int) { return ~a; }); break;
                                case ArEuType::Copy: apply([](int a, int) { return a; }); break;
                                case ArEuType::Add:  apply([](int a, int b) { return a + b; }); break;
                                case ArEuType::Sub:  apply([](int a, int b) { return a - b; }); break;
                                case ArEuType::LogicShift:
                                case ArEuType::ArithShift: {
                                    const bool sign = d.tsk_eu_typ == ArEuType::ArithShift && d.opt_opd0_sign;
                                    apply([&](int a, int b) {
                                        const int sh = d.opt_opd1_sign ? static_cast<int8_t>(b) : b;
                                        if (sh >= 0) return sh >= 8 ? 0 : a << sh;
                                        const int v = sign ? static_cast<int8_t>(a) : a;
                                        return v >> std::min(-sh, 8);
                                    });
                                    break;
                                }
                                default: return false; // excluded by fast_i8_op
                            }
                            std::memcpy(rp, tmp.data(), W);
                        }
                    }
                }
                return true;
            }

            // Fast contiguous-row path #3: Int8/Uint8 -> BF16/FP32 Cast (Q4_K/Q8_0 dequant hot path)
            if (unit_w_r && fast_w_a && !d.opt_opd0_const && d.tsk_eu_typ == ArEuType::Cast &&
                d.opt_opd0_prec == TiuPrec::Int8 &&
                (d.opt_res0_prec == TiuPrec::Bf16 || d.opt_res0_prec == TiuPrec::Fp32)) {
                const uint32_t r_eb = r_bits / 8u;
                const uint32_t r_sl = d.res0_addr / kLaneSize;
                const uint64_t r_lo = d.res0_addr % kLaneSize;
                const uint32_t a_sl = d.opd0_addr / kLaneSize;
                const uint64_t a_lo = d.opd0_addr % kLaneSize;
                const uint32_t W = d.res0_w;
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        const uint32_t r_lane = (r_sl + c) % kNpuNum;
                        const uint32_t a_lane = (a_sl + c) % kNpuNum;
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            const uint64_t a_off = lmem_elem_offset(d.opd0_addr, n, c, h, 0, s_a);
                            const uint64_t r_off = lmem_elem_offset(d.res0_addr, n, c, h, 0, s_r);
                            uint8_t* ap = nullptr;
                            uint8_t* rp = nullptr;
                            if (!lmem.access(a_lane, a_lo + a_off, (s_a.w == 0u) ? 1u : W, ap, err)) return false;
                            if (!lmem.access(r_lane, r_lo + r_off * r_eb, static_cast<size_t>(W) * r_eb, rp, err)) return false;
                            if (d.opt_res0_prec == TiuPrec::Bf16) {
                                if (s_a.w == 0u) {
                                    const float fv = d.opt_opd0_sign ? static_cast<float>(static_cast<int8_t>(ap[0]))
                                                                     : static_cast<float>(ap[0]);
                                    const uint16_t bf = f32_to_bf16(fv);
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, bf);
                                } else if (d.opt_opd0_sign) {
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, f32_to_bf16(static_cast<float>(static_cast<int8_t>(ap[w]))));
                                } else {
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, f32_to_bf16(static_cast<float>(ap[w])));
                                }
                            } else {
                                if (s_a.w == 0u) {
                                    const float fv = d.opt_opd0_sign ? static_cast<float>(static_cast<int8_t>(ap[0]))
                                                                     : static_cast<float>(ap[0]);
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, fv);
                                } else if (d.opt_opd0_sign) {
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, static_cast<float>(static_cast<int8_t>(ap[w])));
                                } else {
                                    for (uint32_t w = 0; w < W; ++w) store_scalar(rp, w, static_cast<float>(ap[w]));
                                }
                            }
                        }
                    }
                }
                return true;
            }

            const size_t total = static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            auto& out_vals = sc.tmp_u32;
            out_vals.resize(total);
            size_t idx = 0;

            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t raw0 = d.opd0_addr;
                            if (!d.opt_opd0_const) {
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                            }
                            uint32_t raw1 = d.opd1_addr;
                            if (d.tsk_opd_num >= 2 && !d.opt_opd1_const) {
                                if (!lmem.read_elem_bits(d.opd1_addr, c,
                                                         lmem_elem_offset(d.opd1_addr, n, c, h, w, s_b),
                                                         b_bits, raw1, err)) {
                                    return false;
                                }
                            }
                            uint32_t raw2 = d.opd2_addr;
                            if (d.tsk_opd_num >= 3 && !d.opt_opd2_const) {
                                if (!lmem.read_elem_bits(d.opd2_addr, c,
                                                         lmem_elem_offset(d.opd2_addr, n, c, h, w, s_c),
                                                         c_bits, raw2, err)) {
                                    return false;
                                }
                            }

                            uint32_t res_raw = 0u;
                            const bool flt_mode = is_float_prec(d.opt_res0_prec) || is_float_prec(d.opt_opd0_prec);
                            switch (d.tsk_eu_typ) {
                                case ArEuType::Copy:
                                    res_raw = raw0;
                                    break;
                                case ArEuType::Cast: {
                                    if (is_float_prec(d.opt_opd0_prec) || is_float_prec(d.opt_res0_prec)) {
                                        float fv = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = float_to_raw(fv, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t iv = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = int64_to_raw(iv, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Add:
                                case ArEuType::AddSatu: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign) +
                                                raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        const auto a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        const auto b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        const auto v = a + b;
                                        res_raw = d.tsk_eu_typ == ArEuType::AddSatu
                                            ? saturated_result(v, r_bits, d.opt_res0_sign)
                                            : int64_to_raw(v, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Sub:
                                case ArEuType::SubSatu: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign) -
                                                raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        const auto a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        const auto b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        const auto v = a - b;
                                        res_raw = d.tsk_eu_typ == ArEuType::SubSatu
                                            ? saturated_result(v, r_bits, d.opt_res0_sign)
                                            : int64_to_raw(v, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Mul:
                                case ArEuType::MulSatu:
                                case ArEuType::FuseMulCast: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign) *
                                                raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        const auto a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        const auto b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        if (d.tsk_eu_typ == ArEuType::MulSatu) {
                                            // Only two positive uint32 operands can overflow int64.
                                            const auto v = (b > 0 && a > INT64_MAX / b) ? INT64_MAX : a * b;
                                            res_raw = saturated_result(v, r_bits, d.opt_res0_sign);
                                        } else {
                                            res_raw = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
                                        }
                                    }
                                    break;
                                }
                                case ArEuType::Div: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign) /
                                                raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(b != 0 ? (a / b) : 0, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Max: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            std::max(raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign),
                                                     raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign)),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        res_raw = int64_to_raw(
                                            std::max(raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign),
                                                     raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign)),
                                            d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Min: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            std::min(raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign),
                                                     raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign)),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        res_raw = int64_to_raw(
                                            std::min(raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign),
                                                     raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign)),
                                            d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Clamp: {
                                    if (flt_mode) {
                                        float x = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float lo = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        float hi = raw_to_float(raw2, d.opt_opd2_prec, d.opt_opd2_sign);
                                        res_raw = float_to_raw(std::min(std::max(x, lo), hi),
                                                               d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t x = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t lo = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        int64_t hi = raw_to_int64(raw2, d.opt_opd2_prec, d.opt_opd2_sign);
                                        res_raw = int64_to_raw(std::min(std::max(x, lo), hi), d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Mac: {
                                    uint32_t cur_raw = 0u;
                                    if (!lmem.read_elem_bits(d.res0_addr, c,
                                                             lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                             r_bits, cur_raw, err)) {
                                        return false;
                                    }
                                    float cur = raw_to_float(cur_raw, d.opt_res0_prec, d.opt_res0_sign);
                                    float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    res_raw = float_to_raw(cur + a * b, d.opt_res0_prec, d.opt_res0_sign);
                                    break;
                                }
                                case ArEuType::Abs: {
                                    if (flt_mode) {
                                        res_raw = float_to_raw(
                                            std::fabs(raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign)),
                                            d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = int64_to_raw(a < 0 ? -a : a, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::FsubAbs: {
                                    float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    res_raw = float_to_raw(std::fabs(a - b), d.opt_res0_prec, d.opt_res0_sign);
                                    break;
                                }
                                case ArEuType::And: res_raw = raw0 & raw1; break;
                                case ArEuType::Or:  res_raw = raw0 | raw1; break;
                                case ArEuType::Xor: res_raw = raw0 ^ raw1; break;
                                case ArEuType::Not: res_raw = ~raw0; break;
                                case ArEuType::LogicShift: {
                                    const int64_t sh = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    const uint32_t mask = (r_bits == 32u) ? 0xFFFFFFFFu : ((1u << r_bits) - 1u);
                                    uint32_t u = raw0 & mask;
                                    if (sh >= 0) res_raw = (sh >= 32) ? 0u : ((u << sh) & mask);
                                    else res_raw = (sh <= -32) ? 0u : (u >> (-sh));
                                    break;
                                }
                                case ArEuType::ArithShift: {
                                    const int64_t sh = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    int64_t sv = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    if (sh >= 0) res_raw = int64_to_raw(sh >= 32 ? 0 : (static_cast<uint32_t>(sv) << sh), d.opt_res0_prec);
                                    else res_raw = int64_to_raw(sh <= -32 ? (sv < 0 ? -1 : 0) : (sv >> (-sh)), d.opt_res0_prec);
                                    break;
                                }
                                default:
                                    err = "Unsupported Ar eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                                    return false;
                            }
                            out_vals[idx++] = res_raw;
                        }
                    }
                }
            }
            idx = 0;
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      r_bits, out_vals[idx++], err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        case SimBdcKind::Sfu: {
            const auto& d = cmd.sfu;
            if (!valid_result(d, sim_tiu_prec_bits(d.opt_res0_prec), err)) return false;
            const uint32_t a_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t r_bits = sim_tiu_prec_bits(d.opt_res0_prec);
            const auto s_a = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr, 0, 0, 0, 0);
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t raw0 = 0;
                            if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                     lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                     a_bits, raw0, err)) {
                                return false;
                            }
                            float x = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                            float y = 0.0f;
                            if (d.tsk_eu_typ == SfuEuType::Rsqrt) {
                                y = 1.0f / std::sqrt(x);
                            } else if (d.tsk_eu_typ == SfuEuType::Taylor || d.tsk_eu_typ == SfuEuType::Taylor4x) {
                                y = std::exp(x);
                            } else if (d.tsk_eu_typ == SfuEuType::Normalize) {
                                y = x / std::sqrt(x * x + 1e-12f);
                            } else {
                                err = "Unsupported Sfu eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                                return false;
                            }
                            const uint32_t out_raw = float_to_raw(y, d.opt_res0_prec, d.opt_res0_sign);
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      r_bits, out_raw, err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        case SimBdcKind::Reduce: {
            const auto& d = cmd.reduce;
            if (!d.opd0_h || !d.opd0_w || d.opd0_c != d.res0_c || d.opd0_n != d.res0_n ||
                d.res0_h != 1 || d.res0_w != 1 || d.opd0_addr >= kLmemSize ||
                !fits_lmem(uint64_t{d.opd0_n} * d.opd0_c * d.opd0_h * d.opd0_w, sim_tiu_prec_bits(d.opt_opd0_prec)) ||
                !supported_stride(d.short_opd0_str) || !supported_stride(d.short_res0_str)) {
                err = "Invalid reduction shape, operation or stride";
                return false;
            }
            if (!valid_result(d, sim_tiu_prec_bits(d.opt_res0_prec), err)) return false;
            const uint32_t a_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t r_bits = sim_tiu_prec_bits(d.opt_res0_prec);
            const auto s_a = resolve_tiu_strides(d.short_opd0_str, d.opd0_c, d.opd0_h, d.opd0_w,
                                                 a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(d.short_res0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr, 0, 0, 0, 0);
            const bool flt_mode = is_float_prec(d.opt_opd0_prec) || is_float_prec(d.opt_res0_prec);
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    if (flt_mode) {
                        double acc = 0.0;
                        if (d.tsk_eu_typ == ReduceEuType::Max) acc = -std::numeric_limits<double>::infinity();
                        else if (d.tsk_eu_typ == ReduceEuType::Min) acc = std::numeric_limits<double>::infinity();
                        for (uint32_t h = 0; h < d.opd0_h; ++h) {
                            for (uint32_t w = 0; w < d.opd0_w; ++w) {
                                uint32_t raw0 = 0;
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                                double v = static_cast<double>(raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign));
                                switch (d.tsk_eu_typ) {
                                    case ReduceEuType::Max:      if (v > acc) acc = v; break;
                                    case ReduceEuType::AbsMax:   if (std::fabs(v) > acc) acc = std::fabs(v); break;
                                    case ReduceEuType::Min:      if (v < acc) acc = v; break;
                                    case ReduceEuType::Sum:      acc += v; break;
                                    case ReduceEuType::PowerSum: acc += v * v; break;
                                }
                            }
                        }
                        float out_f = static_cast<float>(acc);
                        if (d.opt_relu && out_f < 0.0f) out_f = 0.0f;
                        const uint32_t out_raw = float_to_raw(out_f, d.opt_res0_prec, d.opt_res0_sign);
                        if (!lmem.write_elem_bits(d.res0_addr, c,
                                                  lmem_elem_offset(d.res0_addr, n, c, 0, 0, s_r),
                                                  r_bits, out_raw, err)) {
                            return false;
                        }
                    } else {
                        int64_t acc = 0;
                        if (d.tsk_eu_typ == ReduceEuType::Max) acc = INT64_MIN;
                        else if (d.tsk_eu_typ == ReduceEuType::Min) acc = INT64_MAX;
                        for (uint32_t h = 0; h < d.opd0_h; ++h) {
                            for (uint32_t w = 0; w < d.opd0_w; ++w) {
                                uint32_t raw0 = 0;
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                                int64_t v = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case ReduceEuType::Max:      if (v > acc) acc = v; break;
                                    case ReduceEuType::AbsMax:   if (std::abs(v) > acc) acc = std::abs(v); break;
                                    case ReduceEuType::Min:      if (v < acc) acc = v; break;
                                    case ReduceEuType::Sum:      acc += v; break;
                                    case ReduceEuType::PowerSum:
                                        acc = static_cast<int64_t>(static_cast<uint64_t>(acc) +
                                            static_cast<uint64_t>(v) * static_cast<uint64_t>(v));
                                        break;
                                }
                            }
                        }
                        if (d.opt_relu && acc < 0 && d.tsk_eu_typ != ReduceEuType::PowerSum) acc = 0;
                        const uint32_t out_raw = int64_to_raw(acc, d.opt_res0_prec);
                        if (!lmem.write_elem_bits(d.res0_addr, c,
                                                  lmem_elem_offset(d.res0_addr, n, c, 0, 0, s_r),
                                                  r_bits, out_raw, err)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        case SimBdcKind::Cmp: {
            const auto& d = cmd.cmp;
            const uint32_t cmp_bits = sim_tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t sel_bits = sim_tiu_prec_bits(d.opt_opd2_prec);
            if (!valid_result(d, sel_bits, err)) return false;
            if (d.tsk_eu_typ < CmpEuType::GtAndSg || d.tsk_eu_typ > CmpEuType::Sl ||
                !supported_stride(d.short_opd0_str) || !supported_stride(d.short_opd1_str)) {
                err = "Unsupported comparison operation or stride";
                return false;
            }
            const auto s_0 = resolve_tiu_strides(d.short_opd0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 cmp_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_1 = resolve_tiu_strides(d.short_opd1_str, d.res0_c, d.res0_h, d.res0_w,
                                                 cmp_bits, d.opd1_addr,
                                                 d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
            const auto s_2 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.opd2_addr, 0, 0, 0, 0);
            const auto s_3 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.opd3_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.res0_addr, 0, 0, 0, 0);
            const size_t total = static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            auto& out_vals = sc.tmp_u32;
            out_vals.resize(total);
            size_t idx = 0;

            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t r0 = d.opd0_addr;
                            if (!d.opt_opd0_const &&
                                !lmem.read_elem_bits(d.opd0_addr, c,
                                                     lmem_elem_offset(d.opd0_addr, n, c, h, w, s_0),
                                                     cmp_bits, r0, err)) {
                                return false;
                            }
                            uint32_t r1 = d.opd1_addr;
                            if (!d.opt_opd1_const &&
                                !lmem.read_elem_bits(d.opd1_addr, c,
                                                     lmem_elem_offset(d.opd1_addr, n, c, h, w, s_1),
                                                     cmp_bits, r1, err)) {
                                return false;
                            }
                            uint32_t r2 = d.opd2_addr;
                            if (!d.opt_opd2_const &&
                                !lmem.read_elem_bits(d.opd2_addr, c,
                                                     lmem_elem_offset(d.opd2_addr, n, c, h, w, s_2),
                                                     sel_bits, r2, err)) {
                                return false;
                            }
                            uint32_t r3 = d.opd3_addr;
                            if (!d.opt_opd3_const &&
                                !lmem.read_elem_bits(d.opd3_addr, c,
                                                     lmem_elem_offset(d.opd3_addr, n, c, h, w, s_3),
                                                     sel_bits, r3, err)) {
                                return false;
                            }
                            bool cond = false;
                            if (is_float_prec(d.opt_opd0_prec)) {
                                float a = raw_to_float(r0, d.opt_opd0_prec, d.opt_opd0_sign);
                                float b = raw_to_float(r1, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case CmpEuType::Se:      cond = (a == b); break;
                                    case CmpEuType::Sg:
                                    case CmpEuType::GtAndSg: cond = (a > b); break;
                                    case CmpEuType::Sl:
                                    case CmpEuType::LtAndSl: cond = (a < b); break;
                                }
                            } else {
                                int64_t a = raw_to_int64(r0, d.opt_opd0_prec, d.opt_opd0_sign);
                                int64_t b = raw_to_int64(r1, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case CmpEuType::Se:      cond = (a == b); break;
                                    case CmpEuType::Sg:
                                    case CmpEuType::GtAndSg: cond = (a > b); break;
                                    case CmpEuType::Sl:
                                    case CmpEuType::LtAndSl: cond = (a < b); break;
                                }
                            }
                            out_vals[idx++] = cond ? r2 : r3;
                        }
                    }
                }
            }
            idx = 0;
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      sel_bits, out_vals[idx++], err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        default:
            err = "Unknown BDC kind";
            return false;
    }
}

bool exec_sim_gdma_op(const SimDecodedGdma& cmd, CoreLmem& lmem, CoreScratch& scratch,
                      const VirtualIonPool& ion, const TagAddressTable& tags,
                      std::vector<uint8_t>* l2_sram, SimExecStats& stats, std::string& err) {
    if (cmd.kind == SimGdmaKind::Sys) {
        if (cmd.sys.sp_func == DmaSysSpFunc::ChainEnd || cmd.sys.sp_func == DmaSysSpFunc::Nop) return true;
        err = "Unsupported GDMA SYS operation";
        return false;
    }

    if (cmd.kind == SimGdmaKind::General) {
        const auto& d = cmd.general;
        const size_t elem_b = sim_dma_format_bits(d.src_data_format) / 8u;
        const uint64_t rows = uint64_t{d.src_nsize} * d.src_csize * d.src_hsize;
        if (!rows || !d.src_wsize || rows > kAddrMask40 / elem_b / d.src_wsize) {
            err = "Invalid DMA_general length";
            return false;
        }
        const size_t n_bytes = rows * d.src_wsize * elem_b;
        auto resolve_gen = [&](uint64_t addr45, bool is_write, uint8_t*& out) -> bool {
            const uint8_t tag = extract_tag(addr45);
            if (tag == 0u && addr45 >= kL2SramBaseAddr && addr45 < kL2SramBaseAddr + kL2SramSizeBytes) {
                if (!l2_sram || (addr45 - kL2SramBaseAddr) + n_bytes > l2_sram->size()) {
                    err = "DMA_general L2 SRAM OOB";
                    return false;
                }
                out = l2_sram->data() + static_cast<size_t>(addr45 - kL2SramBaseAddr);
                return true;
            }
            return tags.resolve_ion(ion, tag, extract_offset(addr45), n_bytes, is_write, out, err);
        };
        uint8_t* sp = nullptr;
        uint8_t* dp = nullptr;
        if (!resolve_gen(d.dst_addr, true, dp)) return false;
        if (d.fill_constant_en) {
            for (size_t i = 0; i < n_bytes; i += elem_b) std::memcpy(dp + i, &d.constant_value, elem_b);
        } else {
            if (!resolve_gen(d.src_addr, false, sp)) return false;
            std::memmove(dp, sp, n_bytes);
            stats.dma_bytes_read += n_bytes;
        }
        stats.dma_bytes_written += n_bytes;
        return true;
    }

    if (cmd.kind == SimGdmaKind::Tensor || cmd.kind == SimGdmaKind::Matrix) {
        const bool is_mat = (cmd.kind == SimGdmaKind::Matrix);
        const DmaFormat fmt = is_mat ? cmd.matrix.src_data_format : cmd.tensor.src_data_format;
        const uint8_t fill_en = is_mat ? cmd.matrix.fill_constant_en : cmd.tensor.fill_constant_en;
        const uint32_t fill_val = is_mat ? cmd.matrix.constant_value : cmd.tensor.constant_value;
        const uint8_t stride_en = is_mat ? cmd.matrix.stride_enable : cmd.tensor.stride_enable;
        const uint64_t src_addr = is_mat ? cmd.matrix.src_addr : cmd.tensor.src_addr;
        const uint64_t dst_addr = is_mat ? cmd.matrix.dst_addr : cmd.tensor.dst_addr;
        const uint16_t sn = is_mat ? cmd.matrix.src_nsize : cmd.tensor.src_nsize;
        const uint16_t sc = is_mat ? cmd.matrix.src_csize : cmd.tensor.src_csize;
        const uint16_t sh = is_mat ? cmd.matrix.src_hsize : cmd.tensor.src_hsize;
        const uint16_t sw = is_mat ? cmd.matrix.src_wsize : cmd.tensor.src_wsize;
        const uint16_t dn = is_mat ? cmd.matrix.dst_nsize : cmd.tensor.dst_nsize;
        const uint16_t dc = is_mat ? cmd.matrix.dst_csize : cmd.tensor.dst_csize;
        const uint16_t dh = is_mat ? cmd.matrix.dst_hsize : cmd.tensor.dst_hsize;
        const uint16_t dw = is_mat ? cmd.matrix.dst_wsize : cmd.tensor.dst_wsize;

        uint64_t s_ns = is_mat ? cmd.matrix.src_nstride : cmd.tensor.src_nstride;
        uint32_t s_cs = is_mat ? cmd.matrix.src_cstride : cmd.tensor.src_cstride;
        uint32_t s_hs = is_mat ? cmd.matrix.src_hstride : cmd.tensor.src_hstride;
        uint32_t s_ws = is_mat ? cmd.matrix.src_wstride : cmd.tensor.src_wstride;
        uint64_t d_ns = is_mat ? cmd.matrix.dst_nstride : cmd.tensor.dst_nstride;
        uint32_t d_cs = is_mat ? cmd.matrix.dst_cstride : cmd.tensor.dst_cstride;
        uint32_t d_hs = is_mat ? cmd.matrix.dst_hstride : cmd.tensor.dst_hstride;
        uint32_t d_ws = is_mat ? cmd.matrix.dst_wstride : cmd.tensor.dst_wstride;

        const size_t elem_b = sim_dma_format_bits(fmt) / 8u;
        const uint8_t src_tag = extract_tag(src_addr);
        const uint64_t src_off = extract_offset(src_addr);
        const uint8_t dst_tag = extract_tag(dst_addr);
        const uint64_t dst_off = extract_offset(dst_addr);

        if (!stride_en) {
            s_ws = 1; s_hs = sw; s_cs = static_cast<uint32_t>(sh) * sw;
            const auto s_blocks = src_tag == kTagLocalMem ? div_up(src_off / kLaneSize + sc, kNpuNum) : sc;
            s_ns = uint64_t{s_blocks} * s_cs;
            d_ws = 1; d_hs = dw; d_cs = static_cast<uint32_t>(dh) * dw;
            const auto d_blocks = dst_tag == kTagLocalMem ? div_up(dst_off / kLaneSize + dc, kNpuNum) : dc;
            d_ns = uint64_t{d_blocks} * d_cs;
        }

        const size_t src_total = static_cast<size_t>(sn) * sc * sh * sw;
        const size_t dst_total = static_cast<size_t>(dn) * dc * dh * dw;
        if (!fill_en && src_total != dst_total) {
            err = "DMA element count mismatch: src=" + std::to_string(src_total) +
                  " dst=" + std::to_string(dst_total);
            return false;
        }

        // Bound the temporary by the destination before allocating it. A
        // bad shape can overflow bytes even when the four extents fit.
        if (!dst_total || dst_total > kAddrMask40 / elem_b ||
            (!fill_en && src_tag == kTagLocalMem && src_off >= kLmemSize) ||
            (dst_tag == kTagLocalMem && (dst_off >= kLmemSize || dst_total > kLmemSize / elem_b))) {
            err = "Invalid DMA tensor size or LMEM address";
            return false;
        }
        if (dst_tag != kTagLocalMem && dst_total * elem_b > kLmemSize) {
            uint8_t* ptr = nullptr;
            if (!tags.resolve_ion(ion, dst_tag, dst_off, dst_total * elem_b, false, ptr, err)) return false;
        }
        auto& staging = scratch.dma_staging;
        staging.resize(dst_total * elem_b);
        if (fill_en) {
            for (size_t i = 0; i < dst_total; ++i) {
                std::memcpy(staging.data() + i * elem_b, &fill_val, elem_b);
            }
        } else {
            size_t flat = 0;
            const uint32_t s_sl = (src_tag == kTagLocalMem) ? static_cast<uint32_t>(src_off / kLaneSize) : 0u;
            const uint64_t s_lo = (src_tag == kTagLocalMem) ? (src_off % kLaneSize) : src_off;
            for (uint32_t n = 0; n < sn; ++n) {
                for (uint32_t c = 0; c < sc; ++c) {
                    for (uint32_t h = 0; h < sh; ++h) {
                        if (s_ws == 1u) {
                            uint8_t* sp = nullptr;
                            const size_t row_b = static_cast<size_t>(sw) * elem_b;
                            if (src_tag == kTagLocalMem) {
                                const uint32_t lane = (s_sl + c) % kNpuNum;
                                const uint64_t c_blk = (s_sl + c) / kNpuNum;
                                const uint64_t eoff = static_cast<uint64_t>(n) * s_ns + c_blk * s_cs +
                                                      static_cast<uint64_t>(h) * s_hs;
                                if (!lmem.access(lane, s_lo + eoff * elem_b, row_b, sp, err)) return false;
                            } else {
                                const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                      static_cast<uint64_t>(c) * s_cs +
                                                      static_cast<uint64_t>(h) * s_hs;
                                if (!tags.resolve_ion(ion, src_tag, src_off + eoff * elem_b, row_b, false, sp, err)) {
                                    return false;
                                }
                            }
                            std::memcpy(staging.data() + flat * elem_b, sp, row_b);
                            flat += sw;
                        } else {
                            for (uint32_t w = 0; w < sw; ++w) {
                                uint8_t* sp = nullptr;
                                if (src_tag == kTagLocalMem) {
                                    const uint32_t lane = (s_sl + c) % kNpuNum;
                                    const uint64_t c_blk = (s_sl + c) / kNpuNum;
                                    const uint64_t eoff = static_cast<uint64_t>(n) * s_ns + c_blk * s_cs +
                                                          static_cast<uint64_t>(h) * s_hs +
                                                          static_cast<uint64_t>(w) * s_ws;
                                    if (!lmem.access(lane, s_lo + eoff * elem_b, elem_b, sp, err)) return false;
                                } else {
                                    const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                          static_cast<uint64_t>(c) * s_cs +
                                                          static_cast<uint64_t>(h) * s_hs +
                                                          static_cast<uint64_t>(w) * s_ws;
                                    if (!tags.resolve_ion(ion, src_tag, src_off + eoff * elem_b, elem_b, false, sp, err)) {
                                        return false;
                                    }
                                }
                                std::memcpy(staging.data() + flat * elem_b, sp, elem_b);
                                ++flat;
                            }
                        }
                    }
                }
            }
            stats.dma_bytes_read += staging.size();
        }

        size_t flat = 0;
        const uint32_t d_sl = (dst_tag == kTagLocalMem) ? static_cast<uint32_t>(dst_off / kLaneSize) : 0u;
        const uint64_t d_lo = (dst_tag == kTagLocalMem) ? (dst_off % kLaneSize) : dst_off;
        for (uint32_t n = 0; n < dn; ++n) {
            for (uint32_t c = 0; c < dc; ++c) {
                for (uint32_t h = 0; h < dh; ++h) {
                    if (d_ws == 1u) {
                        uint8_t* dp = nullptr;
                        const size_t row_b = static_cast<size_t>(dw) * elem_b;
                        if (dst_tag == kTagLocalMem) {
                            const uint32_t lane = (d_sl + c) % kNpuNum;
                            const uint64_t c_blk = (d_sl + c) / kNpuNum;
                            const uint64_t eoff = static_cast<uint64_t>(n) * d_ns + c_blk * d_cs +
                                                  static_cast<uint64_t>(h) * d_hs;
                            if (!lmem.access(lane, d_lo + eoff * elem_b, row_b, dp, err)) return false;
                        } else {
                            const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                  static_cast<uint64_t>(c) * d_cs +
                                                  static_cast<uint64_t>(h) * d_hs;
                            if (!tags.resolve_ion(ion, dst_tag, dst_off + eoff * elem_b, row_b, true, dp, err)) {
                                return false;
                            }
                        }
                        std::memcpy(dp, staging.data() + flat * elem_b, row_b);
                        flat += dw;
                    } else {
                        for (uint32_t w = 0; w < dw; ++w) {
                            uint8_t* dp = nullptr;
                            if (dst_tag == kTagLocalMem) {
                                const uint32_t lane = (d_sl + c) % kNpuNum;
                                const uint64_t c_blk = (d_sl + c) / kNpuNum;
                                const uint64_t eoff = static_cast<uint64_t>(n) * d_ns + c_blk * d_cs +
                                                      static_cast<uint64_t>(h) * d_hs +
                                                      static_cast<uint64_t>(w) * d_ws;
                                if (!lmem.access(lane, d_lo + eoff * elem_b, elem_b, dp, err)) return false;
                            } else {
                                const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                      static_cast<uint64_t>(c) * d_cs +
                                                      static_cast<uint64_t>(h) * d_hs +
                                                      static_cast<uint64_t>(w) * d_ws;
                                if (!tags.resolve_ion(ion, dst_tag, dst_off + eoff * elem_b, elem_b, true, dp, err)) {
                                    return false;
                                }
                            }
                            std::memcpy(dp, staging.data() + flat * elem_b, elem_b);
                            ++flat;
                        }
                    }
                }
            }
        }
        stats.dma_bytes_written += staging.size();
        return true;
    }

    if (cmd.kind == SimGdmaKind::Gather) {
        const auto& d = cmd.gather;
        const size_t elem_b = sim_dma_format_bits(d.src_data_format) / 8u;
        const uint8_t src_tag = extract_tag(d.src_addr);
        const uint64_t src_off = extract_offset(d.src_addr);
        const uint8_t dst_tag = extract_tag(d.dst_addr);
        const uint64_t dst_off = extract_offset(d.dst_addr);
        const uint8_t idx_tag = extract_tag(d.index_addr);
        const uint64_t idx_off = extract_offset(d.index_addr);

        // The channel counts and pitches are full 32-bit fields. Check
        // them before converting element offsets to 40-bit byte addresses.
        auto channel_fits = [](uint32_t channels, uint32_t stride, size_t bytes) {
            return channels && uint64_t{channels - 1} * stride <= kAddrMask40 / bytes;
        };
        if (!d.dst_wsize || !d.dst_hsize || !d.src_hsize || d.dst_wsize > d.src_wsize ||
            (d.src_csize != 1 && d.src_csize < d.dst_csize) ||
            (d.index_csize != 1 && d.index_csize < d.dst_csize) ||
            (d.index_hsize != 1 && d.index_hsize < d.dst_hsize) ||
            !channel_fits(d.dst_csize, d.dst_cstride, elem_b) ||
            !channel_fits(d.src_csize, d.src_cstride, elem_b) ||
            !channel_fits(d.index_csize, d.index_cstride, 4) ||
            (src_tag == kTagLocalMem && src_off >= kLmemSize) ||
            (idx_tag == kTagLocalMem && idx_off >= kLmemSize) ||
            (dst_tag == kTagLocalMem && dst_off >= kLmemSize)) {
            err = "Invalid DMA_gather shape, stride or LMEM address";
            return false;
        }

        const uint32_t s_sl = (src_tag == kTagLocalMem) ? static_cast<uint32_t>(src_off / kLaneSize) : 0u;
        const uint64_t s_lo = (src_tag == kTagLocalMem) ? (src_off % kLaneSize) : src_off;
        const uint32_t d_sl = (dst_tag == kTagLocalMem) ? static_cast<uint32_t>(dst_off / kLaneSize) : 0u;
        const uint64_t d_lo = (dst_tag == kTagLocalMem) ? (dst_off % kLaneSize) : dst_off;
        const uint32_t i_sl = (idx_tag == kTagLocalMem) ? static_cast<uint32_t>(idx_off / kLaneSize) : 0u;
        const uint64_t i_lo = (idx_tag == kTagLocalMem) ? (idx_off % kLaneSize) : idx_off;

        const size_t row_b = static_cast<size_t>(d.dst_wsize) * elem_b;
        const uint64_t rows = uint64_t{d.dst_csize} * d.dst_hsize;
        if (rows > (dst_tag == kTagLocalMem ? kLmemSize : kAddrMask40) / row_b) {
            err = "DMA_gather output exceeds address space";
            return false;
        }
        if (dst_tag != kTagLocalMem && rows * row_b > kLmemSize) {
            uint8_t* ptr = nullptr;
            if (!tags.resolve_ion(ion, dst_tag, dst_off, rows * row_b, false, ptr, err)) return false;
        }
        std::vector<uint8_t> row_buf(row_b);

        for (uint32_t c = 0; c < d.dst_csize; ++c) {
            const uint32_t ic = (d.index_csize == 1u) ? 0u : c;
            const uint32_t sc = (d.src_csize == 1u) ? 0u : c;
            for (uint32_t h = 0; h < d.dst_hsize; ++h) {
                const uint32_t ih = (d.index_hsize == 1u) ? 0u : h;
                uint8_t* ip = nullptr;
                if (idx_tag == kTagLocalMem) {
                    const uint32_t lane = (i_sl + ic) % kNpuNum;
                    const uint64_t c_blk = (i_sl + ic) / kNpuNum;
                    const uint64_t eoff = c_blk * d.index_cstride + ih;
                    if (!lmem.access(lane, i_lo + eoff * 4u, 4u, ip, err)) return false;
                } else {
                    const uint64_t eoff = static_cast<uint64_t>(ic) * d.index_cstride + ih;
                    if (!tags.resolve_ion(ion, idx_tag, idx_off + eoff * 4u, 4u, false, ip, err)) return false;
                }
                uint32_t raw_idx = 0;
                std::memcpy(&raw_idx, ip, 4u);

                const bool oob_idx = (raw_idx < d.start_point) ||
                                     ((raw_idx - d.start_point) >= d.src_hsize);
                if (oob_idx) {
                    if (!d.fill_constant_en) {
                        err = "DMA Gather index OOB: idx=" + std::to_string(raw_idx);
                        return false;
                    }
                    for (uint32_t w = 0; w < d.dst_wsize; ++w) {
                        std::memcpy(row_buf.data() + w * elem_b, &d.constant_value, elem_b);
                    }
                } else {
                    const uint32_t sh = raw_idx - d.start_point;
                    uint8_t* sp = nullptr;
                    if (src_tag == kTagLocalMem) {
                        const uint32_t lane = (s_sl + sc) % kNpuNum;
                        const uint64_t c_blk = (s_sl + sc) / kNpuNum;
                        const uint64_t eoff = c_blk * d.src_cstride + static_cast<uint64_t>(sh) * d.src_hstride;
                        if (!lmem.access(lane, s_lo + eoff * elem_b, row_b, sp, err)) return false;
                    } else {
                        const uint64_t eoff = static_cast<uint64_t>(sc) * d.src_cstride +
                                              static_cast<uint64_t>(sh) * d.src_hstride;
                        if (!tags.resolve_ion(ion, src_tag, src_off + eoff * elem_b, row_b, false, sp, err)) {
                            return false;
                        }
                    }
                    std::memcpy(row_buf.data(), sp, row_b);
                    stats.dma_bytes_read += row_b;
                }

                uint8_t* dp = nullptr;
                if (dst_tag == kTagLocalMem) {
                    const uint32_t lane = (d_sl + c) % kNpuNum;
                    const uint64_t c_blk = (d_sl + c) / kNpuNum;
                    const uint64_t eoff = c_blk * d.dst_cstride + static_cast<uint64_t>(h) * d.dst_hstride;
                    if (!lmem.access(lane, d_lo + eoff * elem_b, row_b, dp, err)) return false;
                } else {
                    const uint64_t eoff = static_cast<uint64_t>(c) * d.dst_cstride +
                                          static_cast<uint64_t>(h) * d.dst_hstride;
                    if (!tags.resolve_ion(ion, dst_tag, dst_off + eoff * elem_b, row_b, true, dp, err)) {
                        return false;
                    }
                }
                std::memcpy(dp, row_buf.data(), row_b);
                stats.dma_bytes_written += row_b;
            }
        }
        return true;
    }

    err = "Unknown GDMA kind";
    return false;
}

// Derive synthetic router rows from the emitted tensor geometry. A TP
// launch shares its seed across ranks. A new executor starts a new run.
void synthesize_router(const TagAddressTable& tags, const VirtualIonPool& ion, uint32_t nc,
                       const std::array<const std::vector<SimDecodedGdma>*, kCoreNum>& gptrs,
                       std::atomic<uint64_t>& sequence, uint64_t shared_seed = 0) {
    constexpr uint8_t kRouterTag = 11u;
    if (!tags.valid[kRouterTag]) return;
    uint32_t iota_e = 0u;
    uint32_t row_w = 0u;
    uint64_t max_end_bytes = 0u;
    bool saw_write = false;
    uint32_t eu_scores_w = 0u;
    uint32_t eu_k = 0u;
    uint64_t eu_id_off = UINT64_MAX;
    uint64_t eu_id_end = 0u;
    uint64_t eu_w_off = UINT64_MAX;
    uint64_t eu_w_end = 0u;
    for (uint32_t c = 0; c < nc; ++c) {
        if (!gptrs[c]) continue;
        for (const auto& gd : *gptrs[c]) {
            if (gd.kind != SimGdmaKind::Tensor) continue;
            const auto& t = gd.tensor;
            const uint8_t st = extract_tag(t.src_addr);
            const uint8_t dt = extract_tag(t.dst_addr);
            if (st == kRouterTag && t.src_data_format == DmaFormat::Int32 &&
                extract_offset(t.src_addr) > 0 && t.src_wsize >= 8u) {
                iota_e = std::max<uint32_t>(iota_e, t.src_wsize);
            }
            if (dt == kRouterTag &&
                (t.src_data_format == DmaFormat::Int32 || t.src_data_format == DmaFormat::Fp32)) {
                saw_write = true;
                const uint64_t off_b = extract_offset(t.dst_addr);
                const uint32_t w = std::max<uint32_t>(1u, t.dst_wsize);
                const uint64_t rows = std::max<uint64_t>(
                    1u, static_cast<uint64_t>(t.dst_nsize) * t.dst_csize * t.dst_hsize);
                const uint64_t stride_b =
                    (t.stride_enable && t.dst_cstride >= w)
                        ? static_cast<uint64_t>(t.dst_cstride) * 4ULL
                        : static_cast<uint64_t>(w) * 4ULL;
                row_w = std::max<uint32_t>(row_w, w);
                if (rows > (SIZE_MAX - off_b) / stride_b) return;
                const uint64_t end_b = off_b + rows * stride_b;
                max_end_bytes = std::max(max_end_bytes, end_b);
                if (t.src_data_format == DmaFormat::Int32 && rows == 1u && off_b > 0ULL &&
                    w >= 8u && (w % 8u) == 0u) {
                    eu_k = std::max<uint32_t>(eu_k, w / 8u);
                    eu_id_off = std::min(eu_id_off, off_b);
                    eu_id_end = std::max(eu_id_end, end_b);
                } else if (t.src_data_format == DmaFormat::Fp32 && off_b == 0ULL && w >= 4u) {
                    eu_scores_w = std::max<uint32_t>(eu_scores_w, w);
                }
            }
        }
    }
    if (eu_id_off != UINT64_MAX && eu_k > 0u) {
        for (uint32_t c = 0; c < nc; ++c) {
            if (!gptrs[c]) continue;
            for (const auto& gd : *gptrs[c]) {
                if (gd.kind != SimGdmaKind::Tensor) continue;
                const auto& t = gd.tensor;
                if (extract_tag(t.dst_addr) != kRouterTag || t.src_data_format != DmaFormat::Fp32) continue;
                const uint64_t off_b = extract_offset(t.dst_addr);
                const uint32_t w = std::max<uint32_t>(1u, t.dst_wsize);
                const uint64_t rows = std::max<uint64_t>(
                    1u, static_cast<uint64_t>(t.dst_nsize) * t.dst_csize * t.dst_hsize);
                if (rows == 1u && off_b >= eu_id_end && w == eu_k * 8u) {
                    const uint64_t end_b = off_b + static_cast<uint64_t>(w) * 4ULL;
                    eu_w_off = std::min(eu_w_off, off_b);
                    eu_w_end = std::max(eu_w_end, end_b);
                }
            }
        }
    }
    if (!saw_write || row_w == 0u || max_end_bytes == 0u) return;

    uint8_t* dst = nullptr;
    std::string dummy_err;
    if (!tags.resolve_ion(ion, kRouterTag, 0ULL, static_cast<size_t>(max_end_bytes), true, dst, dummy_err)) {
        return;
    }
    const uint64_t seed = shared_seed ? shared_seed : sequence.fetch_add(1, std::memory_order_relaxed);
    uint64_t rng = seed * 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

    if (eu_id_off != UINT64_MAX && eu_id_end > eu_id_off &&
        eu_w_off != UINT64_MAX && eu_w_end > eu_w_off && eu_k > 0u && eu_scores_w >= eu_k) {
        // On-chip RouterTopK layout (emit_moe_router_topk_4core):
        //   [0, eu_id_off): FP32 scores [M, E] (eu_scores_w == E)
        //   [eu_id_off, eu_id_end): M * (K * 32B) EU-strided uint32_t top-k expert IDs (< E)
        //   [eu_w_off, eu_w_end):   M * (K * 32B) EU-strided float top-k normalized weights
        const uint32_t E = eu_scores_w;
        const uint32_t K = eu_k;
        const uint64_t n_score_f = eu_id_off / 4ULL;
        for (uint64_t i = 0; i < n_score_f; ++i) {
            store_scalar(dst, i, 0.05f + static_cast<float>(next_u64() & 0xFFFFu) * (0.90f / 65535.0f));
        }
        const uint64_t n_slots = std::min((eu_id_end - eu_id_off) / 32ULL, (eu_w_end - eu_w_off) / 32ULL);
        constexpr double alpha = 0.72;
        std::vector<uint32_t> perm(E);
        std::vector<double> cdf(E, 0.0);
        for (uint32_t e = 0; e < E; ++e) perm[e] = e;
        for (uint32_t e = E - 1u; e > 0u; --e) {
            const uint32_t sw = static_cast<uint32_t>(next_u64() % (e + 1u));
            std::swap(perm[e], perm[sw]);
        }
        double csum = 0.0;
        for (uint32_t e = 0; e < E; ++e) {
            csum += std::pow(static_cast<double>(e + 1u), -alpha);
            cdf[e] = csum;
        }
        const double inv_csum = (csum > 0.0) ? (1.0 / csum) : 1.0;
        for (uint32_t e = 0; e < E; ++e) cdf[e] *= inv_csum;
        cdf.back() = 1.0;
        std::vector<uint32_t> picked(K);
        for (uint64_t m = 0; m * K < n_slots; ++m) {
            const uint32_t cur_k = static_cast<uint32_t>(std::min<uint64_t>(K, n_slots - m * K));
            for (uint32_t j = 0; j < cur_k; ++j) {
                const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                uint32_t rank_idx = static_cast<uint32_t>(
                    std::min<size_t>(E - 1u, static_cast<size_t>(it - cdf.begin())));
                uint32_t cand = perm[rank_idx];
                for (uint32_t tries = 0; tries < E; ++tries) {
                    bool dup = false;
                    for (uint32_t p = 0; p < j; ++p) {
                        if (picked[p] == cand) { dup = true; break; }
                    }
                    if (!dup) break;
                    rank_idx = (rank_idx + 1u) % E;
                    cand = perm[rank_idx];
                }
                picked[j] = cand;
                const uint64_t s = m * K + j;
                store_scalar(dst + eu_id_off + s * 32ULL, 0, cand);
                store_scalar(dst + eu_w_off + s * 32ULL, 0, 1.0f / static_cast<float>(cur_k));
            }
        }
    } else if (iota_e >= 8u && row_w > 1u && (row_w & 1u) && row_w <= 33u) {
        const uint32_t K = (row_w - 1u) / 2u;
        if (K > iota_e) return;
        const uint64_t row_bytes = static_cast<uint64_t>(row_w) * 4ULL;
        const uint64_t n_rows = max_end_bytes / row_bytes;
        // Zipf exponent and per-layer permutation model uneven expert loads.
        constexpr double alpha = 0.72;
        std::vector<uint32_t> perm(iota_e);
        std::vector<double> cdf(iota_e, 0.0);
        for (uint32_t e = 0; e < iota_e; ++e) perm[e] = e;
        for (uint32_t e = iota_e - 1u; e > 0u; --e) {
            const uint32_t sw = static_cast<uint32_t>(next_u64() % (e + 1u));
            std::swap(perm[e], perm[sw]);
        }
        double csum = 0.0;
        for (uint32_t e = 0; e < iota_e; ++e) {
            csum += std::pow(static_cast<double>(e + 1u), -alpha);
            cdf[e] = csum;
        }
        const double inv_csum = (csum > 0.0) ? (1.0 / csum) : 1.0;
        for (uint32_t e = 0; e < iota_e; ++e) cdf[e] *= inv_csum;
        cdf.back() = 1.0;

        std::vector<uint32_t> picked(K);
        for (uint64_t r = 0; r < n_rows; ++r) {
            for (uint32_t j = 0; j < K; ++j) {
                const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                uint32_t rank_idx = static_cast<uint32_t>(
                    std::min<size_t>(iota_e - 1u, static_cast<size_t>(it - cdf.begin())));
                uint32_t cand = perm[rank_idx];
                for (uint32_t tries = 0; tries < iota_e; ++tries) {
                    bool dup = false;
                    for (uint32_t p = 0; p < j; ++p) {
                        if (picked[p] == cand) { dup = true; break; }
                    }
                    if (!dup) break;
                    rank_idx = (rank_idx + 1u) % iota_e;
                    cand = perm[rank_idx];
                }
                picked[j] = cand;
            }
            auto* row = dst + r * row_bytes;
            float wsum = 0.0f;
            for (uint32_t j = 0; j < K; ++j) {
                store_scalar(row, j, picked[j]);
                const float w = (1.0f / static_cast<float>(K)) *
                                (1.0f - 0.01f * static_cast<float>(j));
                store_scalar(row, K + j, w);
                wsum += w;
            }
            store_scalar(row, 2u * K, wsum);
        }
    } else {
        const uint64_t n_floats = max_end_bytes / 4ULL;
        for (uint64_t i = 0; i < n_floats; ++i) {
            store_scalar(dst, i, 0.05f + static_cast<float>(next_u64() & 0xFFFFu) * (0.90f / 65535.0f));
        }
    }
}

bool validate_groups(const MultiFullnetRequest& req, bool multi, std::string& error) {
    const size_t groups = req.cmd_groups[0].size();
    if (!CoreTopology::is_supported_width(req.num_cores) || !groups || (multi && groups != 1u) ||
        req.cdma_cmd_nums[1] || multi != (req.cdma_cmd_nums[0] != 0)) {
        error = "Invalid core count or unsupported command groups/CDMA port";
        return false;
    }
    for (uint32_t c = 0; c < req.num_cores; ++c) {
        if (req.cmd_groups[c].size() != groups) {
            error = "Inconsistent core command group count";
            return false;
        }
    }
    return true;
}

bool check_counts(const CmdGroupDesc& cg, size_t bdc, size_t gdma, std::string& error) {
    if (cg.bdc_cmd_num <= 0 || cg.gdma_cmd_num <= 0 ||
        bdc != static_cast<size_t>(cg.bdc_cmd_num) || gdma != static_cast<size_t>(cg.gdma_cmd_num)) {
        error = "BDC/GDMA command count mismatch";
        return false;
    }
    return true;
}

} // namespace

SimIsaExecutor::SimIsaExecutor(SimExecMode exec_mode, bool poison_lmem,
                               SimCudaBackend* cuda, SimTimingEngine* timing)
    : exec_mode_(exec_mode), poison_lmem_(poison_lmem), cuda_(cuda), timing_(timing) {
    const char* thr = std::getenv("CV84X6_SIM_CUDA_THRESHOLD");
    if (thr && thr[0] != '\0') {
        uint64_t threshold;
        if (detail::parse_u64(thr, threshold)) cuda_mm2_threshold_ = threshold;
    }
}

SimExecResult SimIsaExecutor::execute_single_chip(
    int dev_id,
    VirtualIonPool& ion,
    SimStreamCache& cache,
    const MultiFullnetRequest& req) {
    SimExecResult res;
    const uint32_t nc = req.num_cores;
    if (!validate_groups(req, false, res.error)) return res;

    TagAddressTable tags;
    if (!tags.build(req, ion, res.error)) {
        return res;
    }

    const size_t n_groups = req.cmd_groups[0].size();
    std::array<uint64_t, kCoreNum> bdc_off{};
    std::array<uint64_t, kCoreNum> gdma_off{};
    const bool timing_only = (exec_mode_ == SimExecMode::TimingOnly);
    std::vector<uint8_t> l2_sram;
    std::unique_ptr<std::array<CoreLmem, kCoreNum>> lmems_ptr;
    std::unique_ptr<std::array<CoreScratch, kCoreNum>> scratches_ptr;
    if (!timing_only) {
        l2_sram.assign(kL2SramSizeBytes, 0xCC);
        lmems_ptr = std::make_unique<std::array<CoreLmem, kCoreNum>>();
        scratches_ptr = std::make_unique<std::array<CoreScratch, kCoreNum>>();
    }
    SimCudaBackend* eff_cuda = (exec_mode_ == SimExecMode::FullCuda && cuda_ && cuda_->is_active())
                                   ? cuda_
                                   : nullptr;

    for (size_t g = 0; g < n_groups; ++g) {
        std::array<std::shared_ptr<const std::vector<SimDecodedBdc>>, kCoreNum> bdc_sp;
        std::array<std::shared_ptr<const std::vector<SimDecodedGdma>>, kCoreNum> gdma_sp;
        std::array<const std::vector<SimDecodedBdc>*, kCoreNum> bdc_ptrs{};
        std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gdma_ptrs{};

        uint64_t group_dyn_jit_bytes = 0ULL;
        for (uint32_t c = 0; c < nc; ++c) {
            const auto& cg = req.cmd_groups[c][g];
            std::string derr;
            bool b_dyn = false;
            bool g_dyn = false;
            if (bdc_off[c] > UINT64_MAX - req.bdc_cmd_addrs[c] ||
                gdma_off[c] > UINT64_MAX - req.gdma_cmd_addrs[c]) {
                res.error = "Command group address overflow";
                return res;
            }
            bdc_sp[c] = cache.get_or_decode_bdc(ion, req.bdc_cmd_addrs[c] + bdc_off[c], cg.bdc_cmd_bytes, derr, &b_dyn);
            if (!bdc_sp[c]) {
                res.error = "Core" + std::to_string(c) + " group[" + std::to_string(g) + "] BDC decode: " + derr;
                return res;
            }
            gdma_sp[c] = cache.get_or_decode_gdma(ion, req.gdma_cmd_addrs[c] + gdma_off[c], cg.gdma_cmd_bytes, derr, &g_dyn);
            if (!gdma_sp[c]) {
                res.error = "Core" + std::to_string(c) + " group[" + std::to_string(g) + "] GDMA decode: " + derr;
                return res;
            }
            if (!check_counts(cg, bdc_sp[c]->size(), gdma_sp[c]->size(), res.error)) return res;
            if (b_dyn) group_dyn_jit_bytes += cg.bdc_cmd_bytes;
            if (g_dyn) group_dyn_jit_bytes += cg.gdma_cmd_bytes;
            bdc_off[c] += cg.bdc_cmd_bytes;
            gdma_off[c] += cg.gdma_cmd_bytes;
            bdc_ptrs[c] = bdc_sp[c].get();
            gdma_ptrs[c] = gdma_sp[c].get();
        }

        if (timing_) {
            const uint64_t tag9_base = tags.valid[9u] ? tags.base_phys[9u] : 0ULL;
            const LaunchTimingSample smp = timing_->simulate_single_chip_launch_ptrs(
                dev_id, nc, bdc_ptrs, gdma_ptrs, 1u, group_dyn_jit_bytes, tag9_base);
            if (!smp.valid) {
                res.error = "Unresolvable ISA timing dependencies";
                return res;
            }
            if (g == 0) {
                res.timing = smp;
            } else {
                res.timing.tiu_ms += smp.tiu_ms;
                res.timing.gdma_ms += smp.gdma_ms;
                res.timing.bubble_ms += smp.bubble_ms;
                res.timing.total_ms += (smp.total_ms - smp.fw_ms - smp.host_ms);
                res.timing.bdc_cmds += smp.bdc_cmds;
                res.timing.gdma_cmds += smp.gdma_cmds;
                res.timing.msg_sync_barriers += smp.msg_sync_barriers;
                res.timing.ddr_bytes += smp.ddr_bytes;
                res.timing.l2_bytes += smp.l2_bytes;
                res.timing.tiu_flops += smp.tiu_flops;
                res.timing.mm2_flops += smp.mm2_flops;
                res.timing.anchor_weight_tokens += smp.anchor_weight_tokens;
                res.timing.touches_anchor_weight = res.timing.touches_anchor_weight || smp.touches_anchor_weight;
                res.timing.writes_logits_tag = res.timing.writes_logits_tag || smp.writes_logits_tag;
                res.timing.logits_write_bytes += smp.logits_write_bytes;
                res.timing.dynamic_jit_bytes += smp.dynamic_jit_bytes;
                res.timing.max_mm2_m = std::max(res.timing.max_mm2_m, smp.max_mm2_m);
                if (smp.min_mm2_m > 0u) {
                    res.timing.min_mm2_m = (res.timing.min_mm2_m == 0u)
                                               ? smp.min_mm2_m
                                               : std::min(res.timing.min_mm2_m, smp.min_mm2_m);
                }
                if (smp.phase == SimPhaseKind::Prefill) {
                    res.timing.phase = SimPhaseKind::Prefill;
                    res.timing.inferred_tokens = std::max(res.timing.inferred_tokens, smp.inferred_tokens);
                }
            }
        }

        if (timing_only) {
            synthesize_router(tags, ion, nc, gdma_ptrs, router_seq_);
            for (uint32_t c = 0; c < nc; ++c) {
                res.stats.bdc_executed += bdc_sp[c]->size();
                res.stats.gdma_executed += gdma_sp[c]->size();
            }
            continue;
        }

        auto& lmems = *lmems_ptr;
        auto& scratches = *scratches_ptr;

        if (poison_lmem_) {
            for (uint32_t c = 0; c < nc; ++c) lmems[c].poison();
        }

        // Parallel 1/2/4-core execution with lock-free atomic MsgSync barriers.
        std::array<std::atomic<uint32_t>, 512> total_sends{};
        for (auto& a : total_sends) a.store(0u, std::memory_order_relaxed);
        std::atomic<bool> any_error{false};
        // A blocked engine can make progress only after another SendMsg.
        // Compare all stalled cores at the same send epoch, without a wall
        // timeout that could falsely trip during a long CPU/CUDA operation.
        std::atomic<uint64_t> epoch{1};
        std::array<std::atomic<uint64_t>, kCoreNum> stalled{};
        for (auto& state : stalled) state.store(0, std::memory_order_relaxed);
        std::array<std::exception_ptr, kCoreNum> failures{};
        std::array<std::string, kCoreNum> core_errors;
        std::array<SimExecStats, kCoreNum> core_stats{};

        auto run_core = [&](uint32_t c) {
            const auto& b_vec = *bdc_sp[c];
            const auto& g_vec = *gdma_sp[c];
            size_t b_pc = 0;
            size_t g_pc = 0;
            std::array<uint32_t, 512> b_wait_round{};
            std::array<uint32_t, 512> g_wait_round{};

            uint32_t idle_spins = 0;
            while (!any_error.load(std::memory_order_relaxed)) {
                const uint64_t before = idle_spins >= 512u ? epoch.load() : 0;
                bool progressed = false;
                bool active = false;

                while (b_pc < b_vec.size()) {
                    active = true;
                    const auto& b = b_vec[b_pc];
                    const uint32_t req_gdma =
                        (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (g_pc < req_gdma) break;

                    if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                        if (total_sends[mid].load(std::memory_order_acquire) < (b_wait_round[mid] + 1u) * cnt) {
                            break;
                        }
                        b_wait_round[mid]++;
                    } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        total_sends[mid].fetch_add(1u, std::memory_order_release);
                        epoch.fetch_add(1u);
                        core_stats[c].msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!exec_sim_bdc_op(b, lmems[c], scratches[c], eff_cuda, cuda_mm2_threshold_, core_stats[c], err)) {
                            core_errors[c] = "Dev" + std::to_string(dev_id) + " Core" + std::to_string(c) +
                                             " BDC#" + std::to_string(b.cmd_id) + ": " + err;
                            any_error.store(true, std::memory_order_release);
                            return;
                        }
                    }
                    b_pc++;
                    core_stats[c].bdc_executed++;
                    progressed = true;
                }

                while (g_pc < g_vec.size()) {
                    active = true;
                    const auto& gd = g_vec[g_pc];
                    const uint32_t req_bdc =
                        (gd.kind == SimGdmaKind::Sys) ? gd.dep_id : (gd.dep_enable ? gd.dep_id : 0u);
                    if (b_pc < req_bdc) break;

                    if (gd.kind == SimGdmaKind::Sys && gd.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(gd.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((gd.sys.constant_value >> 16) & 0x7Fu);
                        if (total_sends[mid].load(std::memory_order_acquire) < (g_wait_round[mid] + 1u) * cnt) {
                            break;
                        }
                        g_wait_round[mid]++;
                    } else if (gd.kind == SimGdmaKind::Sys && gd.sys.sp_func == DmaSysSpFunc::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(gd.sys.constant_value & 0x1FFu);
                        total_sends[mid].fetch_add(1u, std::memory_order_release);
                        epoch.fetch_add(1u);
                        core_stats[c].msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!exec_sim_gdma_op(gd, lmems[c], scratches[c], ion, tags, &l2_sram, core_stats[c], err)) {
                            core_errors[c] = "Dev" + std::to_string(dev_id) + " Core" + std::to_string(c) +
                                             " GDMA#" + std::to_string(gd.cmd_id) + ": " + err;
                            any_error.store(true, std::memory_order_release);
                            return;
                        }
                    }
                    g_pc++;
                    core_stats[c].gdma_executed++;
                    progressed = true;
                }

                if (!active) break;
                if (progressed) {
                    idle_spins = 0;
                } else {
                    if (nc == 1u) {
                        core_errors[c] = "Single-core ISA execution DEADLOCK on dev " + std::to_string(dev_id);
                        any_error.store(true, std::memory_order_release);
                        return;
                    }
                    ++idle_spins;
                    if (idle_spins < 256u) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#else
                        std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
                    } else if (idle_spins < 512u) {
                        std::this_thread::yield();
                    } else {
                        if (before) {
                            stalled[c].store(before);
                            bool all_stalled = true;
                            for (uint32_t peer = 0; peer < nc; ++peer) {
                                const auto state = stalled[peer].load();
                                if (state != before && state != UINT64_MAX) all_stalled = false;
                            }
                            if (all_stalled && epoch.load() == before) {
                                core_errors[c] = "Multi-core ISA execution DEADLOCK";
                                any_error.store(true, std::memory_order_release);
                                return;
                            }
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
            }
        };

        auto guarded_run = [&](uint32_t c) {
            try {
                run_core(c);
            } catch (...) {
                failures[c] = std::current_exception();
                any_error.store(true, std::memory_order_release);
            }
            stalled[c].store(UINT64_MAX);
        };
        std::vector<std::thread> thrs;
        try {
            thrs.reserve(nc - 1u);
            for (uint32_t c = 1u; c < nc; ++c) thrs.emplace_back(guarded_run, c);
            guarded_run(0);
        } catch (...) {
            failures[0] = std::current_exception();
            any_error.store(true, std::memory_order_release);
        }
        for (auto& t : thrs) t.join();
        for (const auto& failure : failures) {
            if (failure) std::rethrow_exception(failure);
        }

        for (uint32_t c = 0; c < nc; ++c) {
            if (!core_errors[c].empty()) {
                res.error = core_errors[c];
                return res;
            }
            res.stats.bdc_executed += core_stats[c].bdc_executed;
            res.stats.gdma_executed += core_stats[c].gdma_executed;
            res.stats.msg_sync_barriers += core_stats[c].msg_sync_barriers;
            res.stats.dma_bytes_read += core_stats[c].dma_bytes_read;
            res.stats.dma_bytes_written += core_stats[c].dma_bytes_written;
            res.stats.cuda_offloads += core_stats[c].cuda_offloads;
        }
    }

    if (timing_) {
        timing_->commit_sample(res.timing);
    }
    res.ok = true;
    return res;
}

SimExecResult SimIsaExecutor::execute_multi_chip_sccl(
    const std::vector<int>& dev_ids,
    const std::vector<VirtualIonPool*>& ions,
    const std::vector<SimStreamCache*>& caches,
    const std::vector<MultiFullnetRequest>& reqs) {
    SimExecResult res;
    const size_t nr = reqs.size();
    if ((nr != 2u && nr != 4u) || ions.size() != nr || caches.size() != nr || dev_ids.size() != nr) {
        res.error = "SCCL requires two or four matching ranks";
        return res;
    }
    const uint32_t nc = reqs[0].num_cores;

    const auto& group = reqs.front().sccl;
    const bool timing_only = exec_mode_ == SimExecMode::TimingOnly;
    const uint64_t step_seed = timing_only ? multi_router_seq_.fetch_add(1, std::memory_order_relaxed) : 0;
    std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> timing_bdc(nr);
    std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> timing_gdma(nr);
    std::vector<std::vector<SimDecodedCdma>> timing_cdma(nr);
    std::vector<TagAddressTable> tags(nr);
    uint64_t max_rank_dyn = 0;
    uint64_t sum_rank_dyn = 0;
    for (size_t r = 0; r < nr; ++r) {
        const auto& req = reqs[r];
        if (!ions[r] || !caches[r] || req.num_cores != nc || req.sccl.chip_num != nr ||
            req.sccl.rank != r || req.sccl.sccl_algo != group.sccl_algo || group.sccl_algo > (nr == 4u ? 1u : 0u) ||
            req.sccl.chip_map_start != group.chip_map_start || dev_ids[r] < 0 ||
            group.chip_map_start + r != static_cast<size_t>(dev_ids[r])) {
            res.error = "Invalid or inconsistent SCCL ranks";
            return res;
        }
        if (!validate_groups(req, true, res.error) || !tags[r].build(req, *ions[r], res.error)) return res;
        uint64_t rank_dyn = 0ULL;
        for (uint32_t c = 0; c < nc; ++c) {
            const auto& cg = reqs[r].cmd_groups[c][0];
            std::string derr;
            bool b_dyn = false;
            bool g_dyn = false;
            auto bsp = caches[r]->get_or_decode_bdc(*ions[r], reqs[r].bdc_cmd_addrs[c], cg.bdc_cmd_bytes, derr, &b_dyn);
            if (!bsp) {
                res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) + " BDC: " + derr;
                return res;
            }
            auto gsp = caches[r]->get_or_decode_gdma(*ions[r], reqs[r].gdma_cmd_addrs[c], cg.gdma_cmd_bytes, derr, &g_dyn);
            if (!gsp) {
                res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) + " GDMA: " + derr;
                return res;
            }
            if (!check_counts(cg, bsp->size(), gsp->size(), res.error)) return res;
            if (b_dyn) rank_dyn += cg.bdc_cmd_bytes;
            if (g_dyn) rank_dyn += cg.gdma_cmd_bytes;
            timing_bdc[r][c] = *bsp;
            timing_gdma[r][c] = *gsp;
        }
        max_rank_dyn = std::max(max_rank_dyn, rank_dyn);
        sum_rank_dyn += rank_dyn;
        uint8_t* ptr = nullptr;
        uint64_t available = 0;
        if (!ions[r]->resolve_slice(req.cdma_cmd_addrs[0], ptr, available)) {
            res.error = "Unmapped CDMA stream";
            return res;
        }
        if (!decode_sim_cdma_stream(ptr, available, req.cdma_cmd_nums[0], timing_cdma[r], &res.error)) {
            return res;
        }
        for (const auto& cmd : timing_cdma[r]) {
            if (cmd.kind == SimCdmaKind::Sys && !sim_cdma_supported(cmd.sys)) {
                res.error = "Unsupported CDMA SYS operation or message count";
                return res;
            }
        }
    }
    if (timing_) {
        // Multi-rank dynamic JIT command emission runs in parallel across threads sharing the
        // single Cortex-A55 host DDR controller (~1.61x effective speedup across 2+ threads).
        const uint64_t mc_dyn_jit_bytes = std::max<uint64_t>(max_rank_dyn, (sum_rank_dyn * uint64_t{62}) / uint64_t{100});
        const uint64_t tag9 = tags[0].valid[9u] ? tags[0].base_phys[9u] : 0;
        res.timing = timing_->simulate_multi_chip_launch(
            static_cast<uint32_t>(nr), nc, timing_bdc, timing_gdma, timing_cdma, mc_dyn_jit_bytes, tag9,
            group.chip_map_start);
        if (!res.timing.valid) {
            res.error = "Unresolvable SCCL timing dependencies";
            return res;
        }
    }
    if (timing_only) {
        for (size_t r = 0; r < nr; ++r) {
            std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gdma{};
            for (uint32_t c = 0; c < nc; ++c) {
                gdma[c] = &timing_gdma[r][c];
                res.stats.bdc_executed += timing_bdc[r][c].size();
                res.stats.gdma_executed += timing_gdma[r][c].size();
            }
            res.stats.cdma_executed += timing_cdma[r].size();
            synthesize_router(tags[r], *ions[r], nc, gdma, multi_router_seq_, step_seed);
        }
        if (timing_) timing_->commit_sample(res.timing);
        res.ok = true;
        return res;
    }

    struct RankState {
        TagAddressTable tags;
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        std::vector<SimDecodedCdma> cdma;
        std::array<CoreLmem, kCoreNum> lmems;
        std::array<CoreScratch, kCoreNum> scratches;
        std::vector<uint8_t> l2_sram;
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
    };

    std::vector<RankState> ranks(nr);
    for (size_t r = 0; r < nr; ++r) {
        ranks[r].tags = tags[r];
        ranks[r].bdc = std::move(timing_bdc[r]);
        ranks[r].gdma = std::move(timing_gdma[r]);
        ranks[r].cdma = std::move(timing_cdma[r]);
        ranks[r].l2_sram.assign(kL2SramSizeBytes, 0xCC);
        if (poison_lmem_) {
            for (uint32_t c = 0; c < nc; ++c) ranks[r].lmems[c].poison();
        }
    }

    SimCudaBackend* eff_cuda = (exec_mode_ == SimExecMode::FullCuda && cuda_ && cuda_->is_active())
                                   ? cuda_
                                   : nullptr;

    const bool is_quad_cascade_topo = nr == 4u && group.sccl_algo == 1u;
    std::array<bool, 4> cascade_expect_inner = {false, false, false, false};
    std::array<bool, 4> cascade_just_did_inner = {false, false, false, false};
    uint32_t butterfly_step = 0u;

    auto at_send_recv = [&](size_t r) -> bool {
        return ranks[r].cdma_pc + 1u < ranks[r].cdma.size() &&
               ranks[r].cdma[ranks[r].cdma_pc].kind == SimCdmaKind::Send &&
               ranks[r].cdma[ranks[r].cdma_pc + 1u].kind == SimCdmaKind::Recv;
    };

    auto check_transfer = [&](size_t src, size_t dst) {
        const auto& tx = ranks[src].cdma[ranks[src].cdma_pc].send;
        const auto& rx = ranks[dst].cdma[ranks[dst].cdma_pc + 1u].recv;
        if (sim_cdma_supported(tx, rx)) return true;
        res.error = "Mismatched or unsupported CDMA send/receive pair";
        return false;
    };

    auto apply_cdma_recv = [&](size_t dst_r, const std::vector<uint8_t>& tx_bytes, std::string& err) -> bool {
        const auto& rc = ranks[dst_r].cdma[ranks[dst_r].cdma_pc + 1u].recv;
        const size_t elem_b = sim_dma_format_bits(rc.dst_data_format) / 8u;
        const size_t nb = static_cast<size_t>(rc.n_elems) * elem_b;
        uint8_t* dp = nullptr;
        const uint8_t dtag = extract_tag(rc.dst_addr);
        if (dtag == 0u && rc.dst_addr >= kL2SramBaseAddr &&
            (rc.dst_addr - kL2SramBaseAddr) + nb <= ranks[dst_r].l2_sram.size()) {
            dp = ranks[dst_r].l2_sram.data() + static_cast<size_t>(rc.dst_addr - kL2SramBaseAddr);
        } else {
            if (!ranks[dst_r].tags.resolve_ion(*ions[dst_r], dtag, extract_offset(rc.dst_addr), nb, true, dp, err)) {
                err = "Rank" + std::to_string(dst_r) + " CDMA Recv OOB: " + err;
                return false;
            }
        }

        const bool is_bf16 = (rc.dst_data_format == DmaFormat::Bf16);
        const bool is_f32 = (rc.dst_data_format == DmaFormat::Fp32);
        if (eff_cuda && (is_bf16 || is_f32) && rc.n_elems >= 4096u) {
            std::string cerr;
            if (!eff_cuda->run_cdma_allreduce(dp, tx_bytes.data(), rc.n_elems,
                                              rc.reduce_op, is_bf16, &cerr)) {
                err = "CUDA CDMA AllReduce failed: " + cerr;
                return false;
            }
            res.stats.cuda_offloads++;
        } else if (rc.reduce_op == CdmaReduceOp::Nop) {
            std::memcpy(dp, tx_bytes.data(), nb);
        } else if (is_bf16) {
            for (uint32_t i = 0; i < rc.n_elems; ++i) {
                const float a = bf16_to_f32(load_scalar<uint16_t>(dp, i));
                const float b = bf16_to_f32(load_scalar<uint16_t>(tx_bytes.data(), i));
                float v = a;
                if (rc.reduce_op == CdmaReduceOp::Add) v = a + b;
                else if (rc.reduce_op == CdmaReduceOp::Max) v = std::max(a, b);
                else if (rc.reduce_op == CdmaReduceOp::Min) v = std::min(a, b);
                else if (rc.reduce_op == CdmaReduceOp::Mul) v = a * b;
                store_scalar(dp, i, f32_to_bf16(v));
            }
        } else {
            for (uint32_t i = 0; i < rc.n_elems; ++i) {
                const float a = load_scalar<float>(dp, i);
                const float b = load_scalar<float>(tx_bytes.data(), i);
                float v = a;
                if (rc.reduce_op == CdmaReduceOp::Add) v = a + b;
                else if (rc.reduce_op == CdmaReduceOp::Max) v = std::max(a, b);
                else if (rc.reduce_op == CdmaReduceOp::Min) v = std::min(a, b);
                else if (rc.reduce_op == CdmaReduceOp::Mul) v = a * b;
                store_scalar(dp, i, v);
            }
        }
        return true;
    };

    auto snapshot_cdma_send = [&](size_t r, std::vector<uint8_t>& out_buf, std::string& err) -> bool {
        const auto& s = ranks[r].cdma[ranks[r].cdma_pc].send;
        const size_t elem_b = sim_dma_format_bits(s.src_data_format) / 8u;
        const size_t nb = static_cast<size_t>(s.n_elems) * elem_b;
        uint8_t* sp = nullptr;
        if (!ranks[r].tags.resolve_ion(*ions[r], extract_tag(s.src_addr),
                                       extract_offset(s.src_addr), nb, false, sp, err)) {
            err = "Rank" + std::to_string(r) + " CDMA Send DDR OOB: " + err;
            return false;
        }
        out_buf.resize(nb);
        std::memcpy(out_buf.data(), sp, nb);
        return true;
    };

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (size_t r = 0; r < nr; ++r) {
            auto& rk = ranks[r];
            for (uint32_t c = 0; c < nc; ++c) {
                while (rk.bdc_pc[c] < rk.bdc[c].size()) {
                    any_active = true;
                    const auto& b = rk.bdc[c][rk.bdc_pc[c]];
                    const uint32_t req_gdma =
                        (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (rk.gdma_pc[c] < req_gdma) break;

                    if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u;
                        if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                        rk.wait_round[eng][mid]++;
                    } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        rk.total_sends[mid]++;
                        res.stats.msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!exec_sim_bdc_op(b, rk.lmems[c], rk.scratches[c], eff_cuda, cuda_mm2_threshold_, res.stats, err)) {
                            res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) +
                                        " BDC#" + std::to_string(b.cmd_id) + ": " + err;
                            return res;
                        }
                    }
                    rk.bdc_pc[c]++;
                    res.stats.bdc_executed++;
                    progressed = true;
                }

                while (rk.gdma_pc[c] < rk.gdma[c].size()) {
                    any_active = true;
                    const auto& g = rk.gdma[c][rk.gdma_pc[c]];
                    const uint32_t req_bdc =
                        (g.kind == SimGdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                    if (rk.bdc_pc[c] < req_bdc) break;

                    if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u + 1u;
                        if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                        rk.wait_round[eng][mid]++;
                    } else if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        rk.total_sends[mid]++;
                        res.stats.msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!exec_sim_gdma_op(g, rk.lmems[c], rk.scratches[c], *ions[r], rk.tags, &rk.l2_sram, res.stats, err)) {
                            res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) +
                                        " GDMA#" + std::to_string(g.cmd_id) + ": " + err;
                            return res;
                        }
                    }
                    rk.gdma_pc[c]++;
                    res.stats.gdma_executed++;
                    progressed = true;
                }
            }

            while (rk.cdma_pc < rk.cdma.size()) {
                any_active = true;
                const auto& cd = rk.cdma[rk.cdma_pc];
                if (cd.kind != SimCdmaKind::Sys) break;
                if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                    const uint16_t mid = cd.sys.msg_id;
                    const uint32_t cnt = cd.sys.msg_cnt;
                    const uint32_t eng = kCoreNum * 2u;
                    if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                    rk.wait_round[eng][mid]++;
                } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                    rk.total_sends[cd.sys.msg_id]++;
                    res.stats.msg_sync_barriers++;
                }
                rk.cdma_pc++;
                res.stats.cdma_executed++;
                progressed = true;
            }
        }

        // Determine if current 4-chip step uses Cascade (either topology is QuadPcieCascade,
        // or Ring fell back to Cascade when butterfly is disabled for tiny n_elems < 4).
        bool use_cascade_step = is_quad_cascade_topo;
        if (!use_cascade_step && nr == 4u) {
            if (cascade_expect_inner[1] || cascade_expect_inner[2] ||
                cascade_just_did_inner[1] || cascade_just_did_inner[2]) {
                use_cascade_step = true;
            } else if (at_send_recv(0u) && at_send_recv(1u)) {
                const auto& s0 = ranks[0].cdma[ranks[0].cdma_pc].send;
                const auto& r0 = ranks[0].cdma[ranks[0].cdma_pc + 1u].recv;
                const auto& r1 = ranks[1].cdma[ranks[1].cdma_pc + 1u].recv;
                if (s0.n_elems < 4u && r0.reduce_op == CdmaReduceOp::Nop && r1.reduce_op == CdmaReduceOp::Add) {
                    use_cascade_step = true;
                }
            }
        }

        if (use_cascade_step && nr == 4u) {
            // Strictly adjacent symmetric pairs ONLY: 0<->1, 1<->2, 2<->3 (ZERO 3<->0 link!)
            auto exec_bidir_pair = [&](size_t a, size_t b) -> bool {
                if (!check_transfer(a, b) || !check_transfer(b, a)) return false;
                std::vector<uint8_t> txa, txb;
                if (!snapshot_cdma_send(a, txa, res.error)) return false;
                if (!snapshot_cdma_send(b, txb, res.error)) return false;
                if (!apply_cdma_recv(a, txb, res.error)) return false;
                if (!apply_cdma_recv(b, txa, res.error)) return false;
                ranks[a].cdma_pc += 2u;
                ranks[b].cdma_pc += 2u;
                res.stats.cdma_executed += 4u;
                progressed = true;
                return true;
            };

            if (at_send_recv(0u) && at_send_recv(1u) && !cascade_expect_inner[1]) {
                const bool inner_add = (ranks[1].cdma[ranks[1].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                if (!exec_bidir_pair(0u, 1u)) return res;
                if (inner_add) {
                    cascade_expect_inner[1] = true;
                    cascade_just_did_inner[1] = false;
                } else if (cascade_just_did_inner[1]) {
                    cascade_expect_inner[1] = false;
                    cascade_just_did_inner[1] = false;
                } else {
                    cascade_expect_inner[1] = true;
                }
            }
            if (at_send_recv(2u) && at_send_recv(3u) && !cascade_expect_inner[2]) {
                const bool inner_add = (ranks[2].cdma[ranks[2].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                if (!exec_bidir_pair(2u, 3u)) return res;
                if (inner_add) {
                    cascade_expect_inner[2] = true;
                    cascade_just_did_inner[2] = false;
                } else if (cascade_just_did_inner[2]) {
                    cascade_expect_inner[2] = false;
                    cascade_just_did_inner[2] = false;
                } else {
                    cascade_expect_inner[2] = true;
                }
            }
            if (at_send_recv(1u) && at_send_recv(2u) &&
                cascade_expect_inner[1] && cascade_expect_inner[2]) {
                if (!exec_bidir_pair(1u, 2u)) return res;
                cascade_expect_inner[1] = false;
                cascade_expect_inner[2] = false;
                cascade_just_did_inner[1] = true;
                cascade_just_did_inner[2] = true;
            }
        } else {
            // Cross-chip Butterfly or Ring/paired CDMA Send+Recv rendezvous across all nr ranks.
            bool all_cdma_ready = true;
            for (size_t r = 0; r < nr; ++r) {
                if (!at_send_recv(r)) {
                    all_cdma_ready = false;
                    break;
                }
            }
            if (all_cdma_ready) {
                bool is_butterfly = (nr == 4u);
                if (is_butterfly) {
                    const auto& s0 = ranks[0].cdma[ranks[0].cdma_pc].send;
                    for (size_t r = 1u; r < 4u; ++r) {
                        const auto& sr = ranks[r].cdma[ranks[r].cdma_pc].send;
                        if (sr.src_addr != s0.src_addr || sr.n_elems != s0.n_elems) {
                            is_butterfly = false;
                            break;
                        }
                    }
                }
                if (is_butterfly) {
                    const size_t xor_mask = (butterfly_step & 1u) ? 2u : 1u;
                    std::vector<std::vector<uint8_t>> tx_bufs(nr);
                    for (size_t r = 0; r < nr; ++r) {
                        const size_t peer = r ^ xor_mask;
                        if (!check_transfer(r, peer) ||
                            !snapshot_cdma_send(r, tx_bufs[r], res.error)) return res;
                    }
                    for (size_t r = 0; r < nr; ++r) {
                        const size_t peer = r ^ xor_mask;
                        if (!apply_cdma_recv(r, tx_bufs[peer], res.error)) return res;
                        ranks[r].cdma_pc += 2u;
                        res.stats.cdma_executed += 2u;
                    }
                    ++butterfly_step;
                    progressed = true;
                } else {
                    std::vector<std::vector<uint8_t>> tx_bufs(nr);
                    for (size_t r = 0; r < nr; ++r) {
                        if (!check_transfer(r, (r + 1u) % nr) ||
                            !snapshot_cdma_send(r, tx_bufs[r], res.error)) return res;
                    }
                    for (size_t r = 0; r < nr; ++r) {
                        const size_t src_rank = (r + nr - 1u) % nr;
                        if (!apply_cdma_recv(r, tx_bufs[src_rank], res.error)) return res;
                        ranks[r].cdma_pc += 2u;
                        res.stats.cdma_executed += 2u;
                    }
                    progressed = true;
                }
            }
        }

        if (!any_active) break;
        if (!progressed) {
            res.error = "Multi-chip C2C ISA execution DEADLOCK";
            return res;
        }
    }

    if (timing_) timing_->commit_sample(res.timing);
    res.ok = true;
    return res;
}

} // namespace cv84x6::sim
