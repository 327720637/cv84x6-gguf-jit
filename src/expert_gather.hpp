#pragma once

#include "cv84x6/jit_moe.hpp"

#include <array>

namespace cv84x6::detail {

struct ExpertProjection {
    uint32_t n, k, bits;
    uint16_t sym_zp;
    uint64_t w, q, stride;
};

// GDMA gather has a 16-bit row stride in units of the channel format.
// Address a contiguous expert as a single N slice using tiled row numbers:
// (expert * scale) * (expert_stride / scale) == expert * expert_stride.
// These are decode-only views. Prefill keeps the original physical strides.
struct ExpertGatherView {
    std::array<MoeSlicedWeightLayout, 3> projections{};
    uint32_t scale = 1;

    static bool plan(const std::array<ExpertProjection, 3>& projections,
                     uint32_t experts, uint32_t group_size, ExpertGatherView& result) {
        if (experts < 2 || experts > UINT16_MAX ||
            (group_size != 32 && group_size != 64 && group_size != 128 && group_size != 256))
            return false;
        ExpertGatherView view;
        for (const auto& p : projections) {
            if (!p.n || !p.k || p.n % (kNpuNum * kCoreNum) || p.k % group_size ||
                (p.bits != 4 && p.bits != 5 && p.bits != 6 && p.bits != 8) ||
                ((p.bits == 5 || p.bits == 6) && (p.k % 256 || p.sym_zp)) ||
                !p.stride || p.stride % 4) return false;
            const uint32_t unit = p.sym_zp ? 2u : 4u;
            while (p.stride > uint64_t(UINT16_MAX) * unit * view.scale) {
                view.scale *= 2;
                if (view.scale > UINT16_MAX / experts) return false;
            }
        }
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto& p = projections[i];
            if (p.stride % (4u * view.scale)) return false;
            auto& sl = view.projections[i];
            sl.n_slices = 1;
            sl.slice_n = p.n;
            sl.n_experts = experts * view.scale;
            sl.p0_kb = p.bits == 8 ? p.k : p.k / 2;
            sl.p1_kb = p.bits == 5 ? p.k / 8 : (p.bits == 6 ? p.k / 4 : 0);
            sl.ng = p.k / group_size;
            sl.q_elem_bytes = p.sym_zp ? 2 : 4;
            const uint64_t row = sl.p0_kb + sl.p1_kb + uint64_t(sl.ng) * sl.q_elem_bytes;
            if (p.n > p.stride / row) return false;
            const uint64_t last = uint64_t(experts - 1u) * p.stride;
            const uint64_t end = kAddrMask40 + 1;
            if (p.w >= end || p.q >= end ||
                last + uint64_t(p.n) * (sl.p0_kb + sl.p1_kb) > end - p.w ||
                last + uint64_t(p.n) * sl.ng * sl.q_elem_bytes > end - p.q) return false;
            sl.w0_base = p.w;
            sl.w1_base = sl.p1_kb ? p.w + uint64_t(p.n) * sl.p0_kb : 0;
            sl.q_base = p.q;
            sl.w0_exp_stride = sl.q_exp_stride = p.stride / view.scale;
            if (sl.p1_kb) sl.w1_exp_stride = sl.w0_exp_stride;
        }
        result = view;
        return true;
    }
};

} // namespace cv84x6::detail
