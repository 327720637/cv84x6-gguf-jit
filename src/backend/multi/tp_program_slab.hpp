// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cv84x6/runtime.hpp"
#include "static_program.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cv84x6::backend {

// Lightweight non-owning reference to a compiled command program packed inside
// a rank plan's contiguous command slab(s).
struct TpProgramRef {
    MultiFullnetRequest request;
    bool ready = false;

    bool valid() const noexcept { return ready; }

    void fill_request(MultiFullnetRequest& out) const {
        if (!ready) throw std::logic_error("uninitialized TpProgramRef");
        out.num_cores = request.num_cores;
        out.bdc_cmd_addrs = request.bdc_cmd_addrs;
        out.gdma_cmd_addrs = request.gdma_cmd_addrs;
        out.cmd_groups = request.cmd_groups;
        out.cdma_cmd_addrs = request.cdma_cmd_addrs;
        out.cdma_cmd_nums = request.cdma_cmd_nums;
    }
};

// Pure host-testable command-slab packer (no libbmlib dependency).
// Packs multiple MultiCoreCmdBuffer programs into bounded contiguous slabs
// (default <= 32 MiB per slab) with 4096-byte page alignment on every program
// and per-core stream start.
struct TpProgramSlabPlan {
    struct Entry {
        MultiFullnetRequest rel_request;
        size_t slab_index = 0;
        size_t slab_offset = 0;
        size_t bytes = 0;
    };

    static constexpr size_t kDefaultMaxSlabBytes = 32ULL * 1024ULL * 1024ULL;
    size_t max_slab_bytes = kDefaultMaxSlabBytes;
    std::vector<size_t> slab_bytes;
    std::vector<Entry> entries;

    explicit TpProgramSlabPlan(size_t max_bytes = kDefaultMaxSlabBytes)
        : max_slab_bytes(std::max<size_t>(4096u, align_up_sz(max_bytes, 4096u))) {}

    size_t add(const MultiCoreCmdBuffer& cmd, uint32_t expected_cores) {
        detail::StaticProgramLayout layout(cmd);
        if (layout.request.num_cores != expected_cores) {
            throw std::invalid_argument("TpProgramSlabPlan: core count mismatch");
        }
        const size_t prog_bytes = layout.bytes;
        if (slab_bytes.empty() ||
            (slab_bytes.back() > 0 && slab_bytes.back() + prog_bytes > max_slab_bytes)) {
            slab_bytes.push_back(0u);
        }
        const size_t slab_idx = slab_bytes.size() - 1u;
        const size_t off = slab_bytes[slab_idx];
        if (std::numeric_limits<size_t>::max() - off < prog_bytes) {
            throw std::length_error("TpProgramSlabPlan: slab size overflow");
        }
        slab_bytes[slab_idx] = off + prog_bytes;

        Entry e;
        e.rel_request = std::move(layout.request);
        e.slab_index = slab_idx;
        e.slab_offset = off;
        e.bytes = prog_bytes;
        entries.push_back(std::move(e));
        return entries.size() - 1u;
    }

    static TpProgramRef bind_entry(const Entry& e, uint64_t slab_base_addr) noexcept {
        TpProgramRef ref;
        ref.request = e.rel_request;
        const uint64_t base = slab_base_addr + static_cast<uint64_t>(e.slab_offset);
        for (uint32_t c = 0; c < ref.request.num_cores; ++c) {
            ref.request.bdc_cmd_addrs[c] += base;
            ref.request.gdma_cmd_addrs[c] += base;
        }
        for (size_t k = 0; k < 2u; ++k) {
            if (ref.request.cdma_cmd_nums[k] > 0u) {
                ref.request.cdma_cmd_addrs[k] += base;
            }
        }
        ref.ready = true;
        return ref;
    }
};

#ifdef CV84X6_ENABLE_BMLIB

// Batches all compiled command streams of a TP rank plan into bounded contiguous
// ION slabs (<= 32 MiB each), cutting per-plan ION handles/fds from O(layers) to O(1)
// while keeping peak host staging memory strictly bounded.
class TpProgramSlabBuilder {
public:
    TpProgramSlabBuilder(BareRuntime& rt,
                         bool allow_map,
                         std::vector<IonBuffer>& out_slabs,
                         size_t max_slab_bytes = TpProgramSlabPlan::kDefaultMaxSlabBytes)
        : rt_(rt),
          allow_map_(allow_map),
          out_slabs_(out_slabs),
          max_slab_bytes_(std::max<size_t>(4096u, align_up_sz(max_slab_bytes, 4096u))) {}

    void add(MultiCoreCmdBuffer&& cmd, std::vector<TpProgramRef>& vec, size_t idx) {
        if (idx >= vec.size()) {
            throw std::out_of_range("TpProgramSlabBuilder::add index out of range");
        }
        enqueue(std::move(cmd), &vec, idx, nullptr);
    }

    void push_back(MultiCoreCmdBuffer&& cmd, std::vector<TpProgramRef>& vec) {
        const size_t idx = vec.size();
        vec.emplace_back();
        enqueue(std::move(cmd), &vec, idx, nullptr);
    }

    void add(MultiCoreCmdBuffer&& cmd, TpProgramRef& slot) {
        enqueue(std::move(cmd), nullptr, 0u, &slot);
    }

    void finish() {
        flush();
    }

    static TpProgramRef upload_single(BareRuntime& rt,
                                      MultiCoreCmdBuffer&& cmd,
                                      bool allow_map,
                                      std::vector<IonBuffer>& out_slabs) {
        TpProgramRef ref;
        TpProgramSlabBuilder b(rt, allow_map, out_slabs);
        b.add(std::move(cmd), ref);
        b.finish();
        return ref;
    }

private:
    struct PendingItem {
        MultiCoreCmdBuffer cmd;
        detail::StaticProgramLayout layout;
        size_t slab_offset = 0;
        std::vector<TpProgramRef>* vec_target = nullptr;
        size_t vec_index = 0;
        TpProgramRef* slot_target = nullptr;
    };

    void enqueue(MultiCoreCmdBuffer&& cmd,
                 std::vector<TpProgramRef>* vec_target,
                 size_t vec_index,
                 TpProgramRef* slot_target) {
        detail::StaticProgramLayout layout(cmd);
        if (layout.request.num_cores != rt_.num_cores()) {
            throw std::invalid_argument("TpProgramSlabBuilder: program core count mismatch");
        }
        const size_t prog_bytes = layout.bytes;
        if (!pending_.empty() &&
            (prog_bytes > max_slab_bytes_ || cur_bytes_ > max_slab_bytes_ - prog_bytes)) {
            flush();
        }
        if (std::numeric_limits<size_t>::max() - cur_bytes_ < prog_bytes) {
            throw std::length_error("TpProgramSlabBuilder: slab size overflow");
        }
        const size_t off = cur_bytes_;
        cur_bytes_ += prog_bytes;
        pending_.push_back(PendingItem{
            std::move(cmd), std::move(layout), off, vec_target, vec_index, slot_target});
    }

    void flush() {
        if (pending_.empty()) return;
        IonBuffer slab = rt_.alloc_ion(cur_bytes_);
        auto* dst = allow_map_ ? static_cast<uint8_t*>(slab.map()) : nullptr;
        if (dst) {
            for (const auto& item : pending_) {
                item.layout.copy_to(item.cmd, dst + item.slab_offset);
            }
            slab.flush(0, cur_bytes_);
            slab.unmap();
        } else {
            stream_upload_slab(slab);
        }

        const uint64_t slab_base = slab.device_addr();
        for (const auto& item : pending_) {
            TpProgramSlabPlan::Entry e;
            e.rel_request = item.layout.request;
            e.slab_offset = item.slab_offset;
            e.bytes = item.layout.bytes;
            TpProgramRef ref = TpProgramSlabPlan::bind_entry(e, slab_base);
            if (item.vec_target) {
                (*item.vec_target)[item.vec_index] = std::move(ref);
            } else if (item.slot_target) {
                *item.slot_target = std::move(ref);
            }
        }
        out_slabs_.push_back(std::move(slab));
        pending_.clear();
        cur_bytes_ = 0;
    }

    void stream_upload_slab(IonBuffer& slab) const {
        constexpr size_t kChunkCap = 4ULL * 1024ULL * 1024ULL;
        std::vector<uint8_t> stage;
        stage.reserve(std::min(cur_bytes_, kChunkCap));

        size_t stage_off = 0;
        auto flush_stage = [&]() {
            if (!stage.empty()) {
                slab.upload(stage.data(), stage.size(), stage_off);
                stage_off += stage.size();
                stage.clear();
            }
        };

        auto append_bytes = [&](size_t dst_off, const uint8_t* data, size_t len) {
            if (len == 0) return;
            if (len >= kChunkCap) {
                flush_stage();
                slab.upload(data, len, dst_off);
                return;
            }
            if (!stage.empty()) {
                const size_t cur_end = stage_off + stage.size();
                if (dst_off < cur_end) {
                    flush_stage();
                } else {
                    const size_t gap = dst_off - cur_end;
                    if (stage.size() + gap + len <= kChunkCap) {
                        if (gap > 0) stage.resize(stage.size() + gap, 0);
                    } else {
                        flush_stage();
                    }
                }
            }
            if (stage.empty()) {
                stage_off = dst_off;
            }
            const size_t prev = stage.size();
            stage.resize(prev + len);
            std::memcpy(stage.data() + prev, data, len);
        };

        for (const auto& item : pending_) {
            const auto& req = item.layout.request;
            for (uint32_t c = 0; c < req.num_cores; ++c) {
                const auto& core = item.cmd.core(c);
                append_bytes(item.slab_offset + static_cast<size_t>(req.bdc_cmd_addrs[c]),
                             core.bdc_data(), core.bdc_size());
                append_bytes(item.slab_offset + static_cast<size_t>(req.gdma_cmd_addrs[c]),
                             core.gdma_data(), core.gdma_size());
            }
            if (item.layout.cdma_bytes > 0u && item.cmd.has_cdma()) {
                append_bytes(item.slab_offset + static_cast<size_t>(req.cdma_cmd_addrs[0]),
                             item.cmd.cdma().data(), item.cmd.cdma().size());
            }
        }
        flush_stage();
    }

    BareRuntime& rt_;
    bool allow_map_ = false;
    std::vector<IonBuffer>& out_slabs_;
    size_t max_slab_bytes_ = TpProgramSlabPlan::kDefaultMaxSlabBytes;
    std::vector<PendingItem> pending_;
    size_t cur_bytes_ = 0;
};

#endif

} // namespace cv84x6::backend
