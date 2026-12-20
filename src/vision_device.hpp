#pragma once

#include "cv84x6/vision.hpp"
#include "dma_binding.hpp"

namespace cv84x6::detail {

bool prepare_vision_input(const ImageRgb& img, const VisionConfig& cfg, PreprocessedImage& out,
                          uint64_t min_pixels, uint64_t max_pixels, std::string* error);
void write_vision_inputs(uint8_t* dst, size_t capacity, const VitDynamicLayout& layout,
                         const PreprocessedImage* items, uint32_t count, const VisionConfig& cfg);

inline size_t bind_vision_block(const CoreCmdStream& core, uint8_t* dst, const VitBlockWeightOffsets& w) {
    const uint64_t offsets[] = {w.ln1_w, w.ln1_b, w.qkv_w, w.qkv_b, w.out_w, w.out_b,
                                w.ln2_w, w.ln2_b, w.up_w, w.up_b, w.down_w, w.down_b};
    static_assert(sizeof(offsets) / sizeof(*offsets) == kVitSlotDownB - kVitSlotLn1W + 1);
    size_t count = 0;
    for (const auto& s : core.patch_slots()) {
        if (s.slot_id < kVitSlotLn1W || s.slot_id > kVitSlotDownB) continue;
        const auto i = s.slot_id - kVitSlotLn1W;
        if (s.role != (i & 1 ? PatchRole::Bias : PatchRole::Weight)) continue;
        bind_dma(core, dst, s, kTagVitWeights, offsets[i]);
        ++count;
    }
    return count;
}

} // namespace cv84x6::detail
