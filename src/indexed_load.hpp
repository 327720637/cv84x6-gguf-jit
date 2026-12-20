#pragma once

#include "cv84x6/isa.hpp"

#include <stdexcept>

namespace cv84x6::detail {

// Channels are consecutive rows of X in LMEM. One routing id per channel
// selects the source row in the common (zero channel stride) DDR matrix.
inline DmaGatherDesc indexed_bf16_rows(uint32_t rows, uint32_t cols, uint32_t source_rows,
                                       uint8_t tag, uint64_t input, uint64_t indices, uint32_t dst) {
    if (!rows || !source_rows || !cols || cols > UINT16_MAX || cols % (kEuBytes / 2) || indices % 4)
        throw std::invalid_argument("invalid indexed input shape");
    DmaGatherDesc d;
    d.src_data_format = DmaFormat::Bf16;
    d.src_hsize = source_rows;
    d.src_csize = d.dst_csize = d.index_csize = rows;
    d.src_hstride = d.dst_hstride = d.src_wsize = d.dst_wsize = uint16_t(cols);
    d.dst_cstride = cols;
    d.index_cstride = 1;
    d.src_addr = make_tagged_addr(tag, input);
    d.index_addr = make_tagged_addr(tag, indices);
    d.dst_addr = make_lmem_dma_addr(dst);
    return d;
}

} // namespace cv84x6::detail
