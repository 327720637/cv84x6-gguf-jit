#pragma once

#include "cv84x6/jit_layer.hpp"
#include "dma_binding.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace cv84x6::detail {

// The QKV and O/FFN programs of an FA layer are independent of the KV span.
// Their existing end barriers permit separate ordered queue submissions.
enum class LayerPart { Whole, Qkv, Attention, Output, OutputNorm, Recurrent, Ffn };
MultiCoreCmdBuffer jit_layer_part_4core(const TransformerLayerConfig& cfg, LayerPart part,
                                       uint32_t num_cores, uint32_t core_start);

// A layer's DMA descriptors refer to a logical slot and role. A projection
// uses one slot twice (weights and scales). Preserve tags for multi-stream KV.
struct LayerBindings {
    static LayerBindings attention(const LayerWeightOffsets&, uint64_t k, uint64_t v);
    static LayerBindings recurrent(const LayerWeightOffsets&, uint64_t conv, uint64_t rec);

    void set(PatchRole role, uint8_t tag, uint64_t offset, LayerPatchSlot slot) {
        entries.at(index(role, slot)) = {offset, role, tag};
    }

    bool operator==(const LayerBindings& other) const { return entries == other.entries; }

    void use_weight_tag(uint64_t mask, uint8_t tag) {
        for (uint32_t i = 0; i <= kSlotMax; ++i) {
            if (!(mask & (uint64_t(1) << i))) continue;
            auto& entry = entries[index(PatchRole::Weight, i)];
            if (entry.role != PatchRole::Weight) throw std::logic_error("invalid projection slot");
            entry.tag = tag;
        }
    }

    struct Usage {
        std::array<uint16_t, kSlotMax + 1> roles{};
        uint32_t kv_tags = 0;
    };
    using Bases = std::array<uint64_t, 32>;
    static Usage usage(const MultiCoreCmdBuffer& cmd) {
        Usage used{};
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            for (const auto& s : cmd.core(c).patch_slots()) {
                if (s.slot_id >= used.roles.size()) continue;
                used.roles[s.slot_id] |= 1u << unsigned(s.role);
                if (s.role == PatchRole::KvCacheK || s.role == PatchRole::KvCacheV)
                    used.kv_tags |= 1u << extract_tag(s.base_addr45);
            }
        }
        return used;
    }

    // Remove unused entries first: e.g. an absent bias with offset zero
    // must not prevent reuse, while an actual tensor at zero is significant.
    Bases rebase(const Usage& used, bool per_stream_kv = false) {
        Bases bases;
        bases.fill(UINT64_MAX);
        uint64_t kv_base = UINT64_MAX;
        for (size_t i = 0; i < entries.size(); ++i) {
            auto& e = entries[i];
            const auto slot = i / 2;
            if (e.role == PatchRole::None) continue;
            if (!(used.roles[slot] & (1u << unsigned(e.role)))) {
                e = {};
                continue;
            }
            if (e.tag == kTagActNeuron) continue;
            if (e.tag == kKeepExistingTag) {
                // One slot can address several streams and each stream tag
                // can address both K and V. Shift all live tags equally and
                // retain the K/V displacement in the image key.
                if (per_stream_kv) {
                    kv_base = std::min(kv_base, e.offset & ~uint64_t(255));
                    continue;
                }
                switch (slot) {
                    case kSlotKvKRead: e.tag = kTagKvKRead; break;
                    case kSlotKvVRead: e.tag = kTagKvVRead; break;
                    case kSlotKvKWrite: e.tag = kTagKvKWrite; break;
                    case kSlotKvVWrite: e.tag = kTagKvVWrite; break;
                    default: throw std::logic_error("unsupported KV binding");
                }
            }
            bases.at(e.tag) = std::min(bases.at(e.tag), e.offset & ~uint64_t(255));
        }
        if (kv_base != UINT64_MAX) {
            for (size_t tag = 0; tag < bases.size(); ++tag) {
                if (!(used.kv_tags & (1u << tag))) continue;
                if (bases[tag] != UINT64_MAX) throw std::logic_error("overlapping stream and tensor tags");
                bases[tag] = kv_base;
            }
        }
        for (auto& e : entries) {
            if (e.role == PatchRole::None || e.tag == kTagActNeuron) continue;
            e.offset -= e.tag == kKeepExistingTag ? kv_base : bases[e.tag];
        }
        for (auto& base : bases) if (base == UINT64_MAX) base = 0;
        return bases;
    }

    // Read relative offsets from the immutable template, never from a previously
    // patched image. The caller has copied this core's bytes to dst.
    size_t apply(const CoreCmdStream& core, uint8_t* dst) const {
        size_t count = 0;
        for (const auto& s : core.patch_slots()) {
            if (s.role == PatchRole::None || s.slot_id > kSlotMax) continue;
            const auto& e = entries[index(s.role, s.slot_id)];
            if (e.role != s.role) continue;
            bind_dma(core, dst, s, e.tag, e.offset);
            ++count;
        }
        return count;
    }

    size_t apply(MultiCoreCmdBuffer& cmd) const {
        size_t total = 0;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            auto& core = cmd.core(c);
            total += apply(core, core.mutable_gdma_bytes().data());
        }
        return total;
    }

private:
    struct Entry {
        uint64_t offset;
        PatchRole role;
        uint8_t tag;
        bool operator==(const Entry& other) const {
            return offset == other.offset && role == other.role && tag == other.tag;
        }
    };
    static size_t index(PatchRole role, uint32_t slot) {
        return size_t(slot) * 2 + (role == PatchRole::ScaleZp);
    }
    std::array<Entry, (kSlotMax + 1) * 2> entries{};
};

} // namespace cv84x6::detail
