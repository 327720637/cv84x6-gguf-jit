#pragma once

#include "buffer.hpp"
#include "cv84x6/runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace cv84x6::backend {

// Linear HC and Loop use the same eight weight tags. Preserve first-use order
// when restoring a model's table. The graph owns the borrowed GGML buffers.
class WeightTagTable {
public:
    bool empty() const noexcept { return count_ == 0; }

    bool register_buf(BufferContext* buf, uint8_t& tag) noexcept {
        if (!buf) return false;
        for (size_t i = 0; i < count_; ++i) {
            if (buffers_[i] == buf) {
                tag = kTags[i];
                return true;
            }
        }
        if (count_ == kTags.size()) return false;
        tag = kTags[count_];
        buffers_[count_++] = buf;
        return true;
    }

    bool resolve_raw(const ggml_tensor* t, uint8_t& tag, uint64_t& offset) {
        if (!t || !t->buffer) return false;
        auto* buf = find_buffer(t->buffer);
        if (!register_buf(buf, tag)) return false;
        offset = buf->offset_of(t);
        return true;
    }

    bool resolve_repacked(const ggml_tensor* t, uint8_t& tag, RepackedTensorInfo& meta) {
        if (!t || !t->buffer) return false;
        auto* buf = find_buffer(t->buffer);
        if (!register_buf(buf, tag)) return false;
        const uint64_t offset = buf->offset_of(t);
        std::lock_guard<std::mutex> lock(buf->mu);
        const auto it = buf->repacked_map.find(offset);
        if (it == buf->repacked_map.end()) return false;
        meta = it->second;
        return true;
    }

    void bind(std::vector<TensorBinding>& inputs) const {
        for (size_t i = 0; i < count_; ++i) {
            inputs.push_back({buffers_[i]->base_addr, make_tagged_addr(kTags[i], 0), 0});
        }
    }

private:
    static constexpr std::array<uint8_t, 8> kTags = {9, 21, 22, 23, 24, 25, 26, 27};
    std::array<BufferContext*, kTags.size()> buffers_{};
    size_t count_ = 0;
};

} // namespace cv84x6::backend
