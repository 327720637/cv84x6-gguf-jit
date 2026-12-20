#pragma once

#include "cv84x6/runtime.hpp"
#include "parallel.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <memory>

namespace cv84x6::detail {

// One immutable program. Each core's groups are tightly concatenated in wire
// order. Only the start of a stream is page-aligned, never a group boundary.
struct StaticProgramLayout {
    MultiFullnetRequest request;
    size_t bytes = 0;

    explicit StaticProgramLayout(const MultiCoreCmdBuffer& cmd)
        : StaticProgramLayout(std::array<const MultiCoreCmdBuffer*, 1>{&cmd}) {}

    template<class Groups>
    explicit StaticProgramLayout(const Groups& groups) {
        if (groups.empty() || !groups.front()) throw std::invalid_argument("empty command list");
        auto place = [&](size_t len) {
            const size_t offset = bytes;
            // Match the alignment of independent ION allocations, including for
            // cores which have no work other than the final synchronization.
            constexpr size_t page = 4096;
            if (std::numeric_limits<size_t>::max() - bytes < len ||
                std::numeric_limits<size_t>::max() - bytes - len < page) {
                throw std::length_error("command layout exceeds address space");
            }
            bytes += len ? ((len + page - 1) / page) * page : page;
            return offset;
        };
        request.num_cores = groups.front()->num_cores();
        for (uint32_t c = 0; c < request.num_cores; ++c) {
            size_t bdc = 0, gdma = 0;
            request.cmd_groups[c].reserve(groups.size());
            for (const auto* cmd : groups) {
                if (!cmd || cmd->num_cores() != request.num_cores)
                    throw std::invalid_argument("inconsistent command group widths");
                const auto& core = cmd->core(c);
                if (core.bdc_size() > UINT32_MAX || core.gdma_size() > UINT32_MAX ||
                    core.bdc_cmd_count() > INT32_MAX || core.gdma_cmd_count() > INT32_MAX ||
                    core.bdc_size() > SIZE_MAX - bdc || core.gdma_size() > SIZE_MAX - gdma)
                    throw std::length_error("command exceeds firmware limits");
                request.cmd_groups[c].push_back({
                    static_cast<int32_t>(core.bdc_cmd_count()), static_cast<int32_t>(core.gdma_cmd_count()),
                    static_cast<uint32_t>(core.bdc_size()), static_cast<uint32_t>(core.gdma_size())});
                bdc += core.bdc_size();
                gdma += core.gdma_size();
            }
            request.bdc_cmd_addrs[c] = place(bdc);
            request.gdma_cmd_addrs[c] = place(gdma);
        }
    }

    void copy_to(const MultiCoreCmdBuffer& cmd, uint8_t* dst) const {
        copy_to(std::array<const MultiCoreCmdBuffer*, 1>{&cmd}, dst);
    }

    template<class Groups>
    void copy_to(const Groups& groups, uint8_t* dst) const {
        for (uint32_t c = 0; c < request.num_cores; ++c)
            copy_core_to(groups, dst, c, [](size_t, const CoreCmdStream&, uint8_t*) {});
    }

    // The four destination streams are disjoint. A caller may copy and
    // relocate them concurrently, then flush the allocation once after join.
    template<class Groups, class Relocate>
    void copy_core_to(const Groups& groups, uint8_t* dst, uint32_t c, Relocate relocate) const {
        if (!dst || c >= request.num_cores || groups.size() != request.cmd_groups[c].size())
            throw std::invalid_argument("invalid command copy");
        size_t bdc = request.bdc_cmd_addrs[c], gdma = request.gdma_cmd_addrs[c];
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto& desc = request.cmd_groups[c][i];
            if (!groups[i] || groups[i]->num_cores() != request.num_cores)
                throw std::invalid_argument("invalid command copy width");
            const auto& core = groups[i]->core(c);
            if (core.bdc_size() != desc.bdc_cmd_bytes || core.gdma_size() != desc.gdma_cmd_bytes)
                throw std::invalid_argument("command group size changed");
            if (core.bdc_size()) std::memcpy(dst + bdc, core.bdc_data(), core.bdc_size());
            if (core.gdma_size()) std::memcpy(dst + gdma, core.gdma_data(), core.gdma_size());
            relocate(i, core, dst + gdma);
            bdc += core.bdc_size();
            gdma += core.gdma_size();
        }
    }
};

#ifdef CV84X6_ENABLE_BMLIB
struct StaticProgram {
    IonBuffer storage;
    MultiFullnetRequest request;

    // Bind just the command streams. The caller owns the tensor addresses and
    // IO offsets, which can change even when all instructions are reused.
    void fill_request(MultiFullnetRequest& out) const {
        if (!storage.size()) throw std::logic_error("uninitialized program");
        out.num_cores = request.num_cores;
        out.bdc_cmd_addrs = request.bdc_cmd_addrs;
        out.gdma_cmd_addrs = request.gdma_cmd_addrs;
        out.cmd_groups = request.cmd_groups;
    }

    static std::shared_ptr<const StaticProgram> share(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                                                      bool allow_map) {
        return std::make_shared<StaticProgram>(upload(rt, cmd, allow_map));
    }

    template<class Commands>
    static StaticProgram upload(BareRuntime& rt, const Commands& cmd, bool allow_map) {
        return upload_to(rt, StaticProgramLayout(cmd), allow_map,
                         [&](const StaticProgramLayout& layout, uint8_t* dst, IonBuffer* ion) {
            layout.copy_to(cmd, dst);
            if (ion) ion->flush(0, layout.bytes);
        });
    }

    // BDC and GDMA for a core occupy consecutive whole pages. The worker
    // that filled those pages can flush them while peers finish relocation.
    template<class Groups, class Relocate>
    static StaticProgram upload_groups(BareRuntime& rt, const Groups& groups, bool allow_map,
                                       WorkerPool& pool, Relocate relocate) {
        return upload_to(rt, StaticProgramLayout(groups), allow_map,
                         [&](const StaticProgramLayout& layout, uint8_t* dst, IonBuffer* ion) {
            pool.run_ncore(rt.num_cores(), [&](uint32_t c) {
                layout.copy_core_to(groups, dst, c, relocate);
                if (ion) {
                    const auto first = layout.request.bdc_cmd_addrs[c];
                    const auto last = c + 1 == rt.num_cores()
                        ? layout.bytes : layout.request.bdc_cmd_addrs[c + 1u];
                    ion->flush(first, last - first);
                }
            });
        });
    }

private:
    template<class Write>
    static StaticProgram upload_to(BareRuntime& rt, StaticProgramLayout layout, bool allow_map, Write write) {
        if (rt.num_cores() != layout.request.num_cores)
            throw std::invalid_argument("program core count mismatch");
        StaticProgram prog;
        prog.storage = rt.alloc_ion(layout.bytes);
        auto* dst = allow_map ? static_cast<uint8_t*>(prog.storage.map()) : nullptr;
        if (dst) {
            write(layout, dst, &prog.storage);
            prog.storage.unmap();
        } else {
            std::vector<uint8_t> tmp(layout.bytes);
            write(layout, tmp.data(), nullptr);
            prog.storage.upload(tmp.data(), tmp.size());
        }
        prog.request = std::move(layout.request);
        for (uint32_t c = 0; c < prog.request.num_cores; ++c) {
            prog.request.bdc_cmd_addrs[c] += prog.storage.device_addr();
            prog.request.gdma_cmd_addrs[c] += prog.storage.device_addr();
        }
        return prog;
    }
};
#endif

} // namespace cv84x6::detail
