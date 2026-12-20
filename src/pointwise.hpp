#pragma once

#include "cv84x6/isa.hpp"

namespace cv84x6::detail {

// Only for terminal products. Both sources stay FP32, just as with Mul
// followed by Cast. Neither input aliases the narrowing destination.
inline void multiply_to_bf16(CoreCmdStream& st, uint32_t rows, uint32_t width,
                             uint32_t dst, uint32_t lhs, uint32_t rhs) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::FuseMulCast;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = TiuPrec::Bf16;
    a.opt_opd0_prec = a.opt_opd1_prec = TiuPrec::Fp32;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(rows);
    a.res0_w = static_cast<uint16_t>(width);
    a.res0_addr = dst;
    a.opd0_addr = lhs;
    a.opd1_addr = rhs;
    st.emit_ar(a);
}

} // namespace cv84x6::detail
