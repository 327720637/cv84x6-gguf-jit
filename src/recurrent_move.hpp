#pragma once

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cv84x6::detail {

// Populate and upload Chunkwise WY triangular constants into the active
// scratch window. neuron_ion is shared across variable-M layouts, so smaller
// batches (e.g. M=4/6 MoE+HC scratch) overwrite a larger batch's gdn_wy_const
// range; never skip the upload based on a cached (addr, offset) pair.
template <class UploadFn>
inline void stage_gdn_wy_constants(std::vector<uint8_t>& cache, uint64_t dst_offset, UploadFn&& upload) {
    if (cache.empty()) {
        fill_gdn_wy_constants(cache, kGdnWyChunkSize);
    }
    upload(cache.data(), cache.size(), dst_offset);
}

// Upstream p_l stores each slot row as [hist, conv_dim] with hist contiguous
// per channel (src[ch * hist + r]); ple_conv_shadow stores [hist, conv_dim]
// row-major (dst[r * conv_dim + ch]).
inline void pack_ple_conv_shadow(const float* src, uint32_t conv_dim, uint32_t hist, float* dst) {
    if (!src || !dst || !conv_dim || !hist) {
        throw std::invalid_argument("pack_ple_conv_shadow: invalid dimensions");
    }
    for (uint32_t ch = 0; ch < conv_dim; ++ch) {
        for (uint32_t r = 0; r < hist; ++r) {
            dst[static_cast<size_t>(r) * conv_dim + ch] = src[static_cast<size_t>(ch) * hist + r];
        }
    }
}

inline void unpack_ple_conv_shadow(const float* src, uint32_t conv_dim, uint32_t hist, float* dst) {
    if (!src || !dst || !conv_dim || !hist) {
        throw std::invalid_argument("unpack_ple_conv_shadow: invalid dimensions");
    }
    for (uint32_t ch = 0; ch < conv_dim; ++ch) {
        for (uint32_t r = 0; r < hist; ++r) {
            dst[static_cast<size_t>(ch) * hist + r] = src[static_cast<size_t>(r) * conv_dim + ch];
        }
    }
}

// Include the slot number in the sequence of inputs. Folding slots modulo
// four would alias a rollback in slot i with a rollback in slot i+4.
inline uint64_t recurrent_plan_key(uint32_t streams, uint32_t indexed, uint32_t pending,
                                   bool keep, const uint32_t* replay) {
    uint64_t h = 0x5245504cULL;
    auto add = [&](uint32_t word) { h = (h ^ word) * 0x9e3779b97f4a7c15ULL; };
    add(streams);
    add(indexed);
    add(pending);
    add(keep);
    if (pending) {
        for (uint32_t i = 0; i < streams; ++i) add(replay ? replay[i] : 0);
    }
    return h;
}

// Upstream clears one state, gathers s_copy (including the inactive tail),
// then writes the gathered rows back at head. References can be repeated
// or cyclic. A core owns a stripe of every row and snapshots all sources
// for its stripe in private LMEM before making any DDR write.
struct RecurrentMove {
    struct Write {
        uint32_t row;
        int32_t scratch; // -1 means zero fill
    };
    uint32_t slots;
    std::vector<uint32_t> sources;
    std::vector<Write> writes;

    RecurrentMove(uint32_t rows, int32_t zero, uint32_t head, const int32_t* copy, uint32_t count)
        : slots(rows) {
        if (!rows || rows > INT32_MAX || head > rows || count > rows - head || (count && !copy) ||
            zero >= int32_t(rows)) throw std::invalid_argument("invalid recurrent state range");
        for (uint32_t i = 0; i < count; ++i) {
            const auto src = copy[i];
            const auto dst = head + i;
            if (src < 0 || uint32_t(src) >= rows) throw std::invalid_argument("invalid recurrent source");
            if (src == zero) {
                writes.push_back({dst, -1});
            } else if (uint32_t(src) != dst) {
                const auto it = std::find(sources.begin(), sources.end(), uint32_t(src));
                const auto index = static_cast<int32_t>(it - sources.begin());
                if (it == sources.end()) sources.push_back(uint32_t(src));
                writes.push_back({dst, index});
            }
        }
        if (zero >= 0 && (uint32_t(zero) < head || uint32_t(zero) >= head + count))
            writes.push_back({uint32_t(zero), -1});
    }

    // stride is the physical pitch. A packed BF16 state only occupies the
    // first half of an upstream F32 row. Never read its unused padding.
    void emit(MultiCoreCmdBuffer& cmd, uint8_t tag, uint64_t base, uint64_t size,
              uint64_t stride, uint64_t live) const {
        if (!live || live > stride || base >= size || size > kAddrMask40 + 1 ||
            stride > (size - base) / slots || sources.size() > kLaneSize / kEuBytes)
            throw std::invalid_argument("invalid recurrent state layout");
        if (writes.empty()) return;
        constexpr uint32_t unit = kNpuNum * kEuBytes;
        const uint32_t lane_cap = kLaneSize / std::max<size_t>(1, sources.size()) / kEuBytes * kEuBytes;
        const uint64_t chunks = (live + unit - 1u) / unit;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            auto& core = cmd.core(c);
            const auto end = std::min(live, (chunks * (c + 1) / cmd.num_cores()) * unit);
            for (uint64_t off = chunks * c / cmd.num_cores() * unit; off < end;) {
                const uint64_t left = end - off;
                const uint32_t lanes = left >= unit ? kNpuNum : 1;
                const uint32_t bytes = lanes == 1 ? std::min(uint32_t(left), lane_cap) :
                    uint32_t(std::min<uint64_t>(lane_cap, left / unit * kEuBytes));
                const uint32_t pitch = align_up(bytes, kEuBytes);
                DmaTensorDesc d;
                d.src_data_format = DmaFormat::Int8;
                d.src_nstride = d.dst_nstride = bytes * lanes;
                d.src_csize = d.dst_csize = lanes;
                d.src_cstride = d.dst_cstride = bytes;
                const auto width = lanes == 1 ? bytes : kEuBytes;
                d.src_hsize = d.dst_hsize = bytes / width;
                d.src_hstride = d.dst_hstride = d.src_wsize = d.dst_wsize = width;
                auto row = [&](uint32_t i) { return make_tagged_addr(tag, base + stride * i + off); };
                for (uint32_t i = 0; i < sources.size(); ++i) {
                    d.src_addr = row(sources[i]);
                    d.dst_addr = make_lmem_dma_addr(i * pitch);
                    core.emit_dma_tensor(d);
                }
                for (const auto& w : writes) {
                    d.fill_constant_en = w.scratch < 0;
                    d.src_addr = make_lmem_dma_addr(w.scratch < 0 ? 0 : uint32_t(w.scratch) * pitch);
                    d.dst_addr = row(w.row);
                    core.emit_dma_tensor(d);
                }
                off += bytes * lanes;
            }
        }
    }
};

} // namespace cv84x6::detail
