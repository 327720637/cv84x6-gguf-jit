#pragma once

#include "cv84x6/isa.hpp"

#include <cstring>
#include <stdexcept>

namespace cv84x6::detail {

// Bind just the low 45 address bits. Read the addend from the immutable
// template, even if the destination has already been relocated.
inline void bind_dma(const CoreCmdStream& core, uint8_t* dst, const PatchSlot& slot,
                     uint8_t tag, uint64_t offset) {
    if (size_t(slot.gdma_byte_offset) + DmaTensorDesc::kSize > core.gdma_size())
        throw std::out_of_range("invalid DMA patch offset");
    if (tag == kKeepExistingTag) tag = extract_tag(slot.base_addr45);
    const uint64_t addr = make_tagged_addr(tag, extract_offset(slot.base_addr45) + offset);
    const size_t bit = slot.is_dst ? DmaTensorDesc::kDstAddrBitOffset : DmaTensorDesc::kSrcAddrBitOffset;
    auto* field = dst + slot.gdma_byte_offset + bit / 8u;
    uint64_t word;
    std::memcpy(&word, field, sizeof(word));
    word = (word & ~kAddrMask45) | addr;
    std::memcpy(field, &word, sizeof(word));
}

} // namespace cv84x6::detail
