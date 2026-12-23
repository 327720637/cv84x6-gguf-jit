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
    size_t cdma_bytes = 0;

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

        // Optional CDMA port-0 stream (placed page-aligned at end of storage).
        size_t cdma_groups = 0;
        for (const auto* cmd : groups) {
            if (cmd->has_cdma()) {
                ++cdma_groups;
                if (cdma_groups > 1u) {
                    throw std::invalid_argument(
                        "StaticProgramLayout: CDMA stream only supported in single-group program");
                }
                const auto& cdma = cmd->cdma();
                if (!cdma.finalized() || cdma.size() == 0 || (cdma.size() % kCmdAlignBytes) != 0) {
                    throw std::invalid_argument("StaticProgramLayout: unfinalized CDMA stream");
                }
                cdma_bytes = cdma.size();
                request.cdma_cmd_addrs[0] = place(cdma_bytes);
                request.cdma_cmd_nums[0] = cdma.cmd_count();
            }
        }
    }

    void copy_to(const MultiCoreCmdBuffer& cmd, uint8_t* dst) const {
        copy_to(std::array<const MultiCoreCmdBuffer*, 1>{&cmd}, dst);
    }

    template<class Groups>
    void copy_to(const Groups& groups, uint8_t* dst) const {
        for (uint32_t c = 0; c < request.num_cores; ++c)
            copy_core_to(groups, dst, c, [](size_t, const CoreCmdStream&, uint8_t*) {});
        copy_cdma_to(groups, dst);
    }

    template<class Groups>
    void copy_cdma_to(const Groups& groups, uint8_t* dst) const {
        if (cdma_bytes == 0u) return;
        if (!dst) throw std::invalid_argument("invalid CDMA copy dst");
        for (const auto* cmd : groups) {
            if (cmd && cmd->has_cdma()) {
                if (cmd->cdma().size() != cdma_bytes) {
                    throw std::invalid_argument("CDMA command stream size changed");
                }
                std::memcpy(dst + request.cdma_cmd_addrs[0], cmd->cdma().data(), cdma_bytes);
                return;
            }
        }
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
        out.cdma_cmd_addrs = request.cdma_cmd_addrs;
        out.cdma_cmd_nums = request.cdma_cmd_nums;
    }

    static std::shared_ptr<const StaticProgram> share(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                                                      bool allow_map) {
        return std::make_shared<StaticProgram>(upload(rt, cmd, allow_map));
    }

    static StaticProgram upload(BareRuntime& rt, const MultiCoreCmdBuffer& cmd, bool allow_map) {
        return upload_groups(rt, std::array<const MultiCoreCmdBuffer*, 1>{&cmd}, allow_map,
                             [](size_t, const CoreCmdStream&, uint8_t*) {});
    }

    template<class Groups>
    static StaticProgram upload(BareRuntime& rt, const Groups& groups, bool allow_map) {
        return upload_groups(rt, groups, allow_map,
                             [](size_t, const CoreCmdStream&, uint8_t*) {});
    }

    // BDC and GDMA for a core occupy consecutive whole pages. The worker
    // that filled those pages can flush them while peers finish relocation.
    template<class Groups, class Relocate>
    static StaticProgram upload_groups(BareRuntime& rt, const Groups& groups, bool allow_map,
                                       WorkerPool& pool, Relocate relocate) {
        StaticProgramLayout layout(groups);
        if (rt.num_cores() != layout.request.num_cores)
            throw std::invalid_argument("program core count mismatch");
        StaticProgram prog;
        prog.storage = rt.alloc_ion(layout.bytes);
        auto* dst = allow_map ? static_cast<uint8_t*>(prog.storage.map()) : nullptr;
        if (dst) {
            pool.run_ncore(rt.num_cores(), [&](uint32_t c) {
                layout.copy_core_to(groups, dst, c, relocate);
                if (c + 1 == rt.num_cores()) {
                    layout.copy_cdma_to(groups, dst);
                }
                const auto first = layout.request.bdc_cmd_addrs[c];
                const auto last = c + 1 == rt.num_cores()
                    ? layout.bytes : layout.request.bdc_cmd_addrs[c + 1u];
                prog.storage.flush(first, last - first);
            });
            prog.storage.unmap();
        } else {
            stream_upload_unmapped(prog.storage, layout, groups, relocate);
        }
        return finish_program(std::move(prog), std::move(layout.request));
    }

private:
    template<class Groups, class Relocate>
    static StaticProgram upload_groups(BareRuntime& rt, const Groups& groups, bool allow_map,
                                       Relocate relocate) {
        StaticProgramLayout layout(groups);
        if (rt.num_cores() != layout.request.num_cores)
            throw std::invalid_argument("program core count mismatch");
        StaticProgram prog;
        prog.storage = rt.alloc_ion(layout.bytes);
        auto* dst = allow_map ? static_cast<uint8_t*>(prog.storage.map()) : nullptr;
        if (dst) {
            for (uint32_t c = 0; c < layout.request.num_cores; ++c) {
                layout.copy_core_to(groups, dst, c, relocate);
            }
            layout.copy_cdma_to(groups, dst);
            prog.storage.flush(0, layout.bytes);
            prog.storage.unmap();
        } else {
            stream_upload_unmapped(prog.storage, layout, groups, relocate);
        }
        return finish_program(std::move(prog), std::move(layout.request));
    }

    // Stream-upload command streams to non-mmap (PCIe EP) ION in bounded 4 MiB chunks
    // so large multi-layer plans never spike Host RAM on low-memory ARM hosts.
    template<class Groups, class Relocate>
    static void stream_upload_unmapped(IonBuffer& storage, const StaticProgramLayout& layout,
                                       const Groups& groups, Relocate relocate) {
        constexpr size_t kChunkCap = 4ULL * 1024ULL * 1024ULL;
        std::vector<uint8_t> stage;
        stage.reserve(std::min(layout.bytes, kChunkCap));

        auto flush_stage = [&](size_t& base_off) {
            if (!stage.empty()) {
                storage.upload(stage.data(), stage.size(), base_off);
                base_off += stage.size();
                stage.clear();
            }
        };

        for (uint32_t c = 0; c < layout.request.num_cores; ++c) {
            // Stream BDC stream for core c (read-only, no relocation)
            size_t bdc_off = layout.request.bdc_cmd_addrs[c];
            stage.clear();
            for (size_t i = 0; i < groups.size(); ++i) {
                const auto& core = groups[i]->core(c);
                const size_t sz = core.bdc_size();
                if (!sz) continue;
                if (sz >= kChunkCap) {
                    flush_stage(bdc_off);
                    storage.upload(core.bdc_data(), sz, bdc_off);
                    bdc_off += sz;
                } else {
                    if (stage.size() + sz > kChunkCap) flush_stage(bdc_off);
                    const size_t prev = stage.size();
                    stage.resize(prev + sz);
                    std::memcpy(stage.data() + prev, core.bdc_data(), sz);
                }
            }
            flush_stage(bdc_off);

            // Stream GDMA stream for core c (apply per-group relocation in bounded staging buffer)
            size_t gdma_off = layout.request.gdma_cmd_addrs[c];
            stage.clear();
            for (size_t i = 0; i < groups.size(); ++i) {
                const auto& core = groups[i]->core(c);
                const size_t sz = core.gdma_size();
                if (!sz) continue;
                if (!stage.empty() && stage.size() + sz > kChunkCap) {
                    flush_stage(gdma_off);
                }
                const size_t prev = stage.size();
                stage.resize(prev + sz);
                std::memcpy(stage.data() + prev, core.gdma_data(), sz);
                relocate(i, core, stage.data() + prev);
                if (stage.size() >= kChunkCap) {
                    flush_stage(gdma_off);
                }
            }
            flush_stage(gdma_off);
        }

        if (layout.cdma_bytes > 0u) {
            for (const auto* cmd : groups) {
                if (cmd && cmd->has_cdma()) {
                    storage.upload(cmd->cdma().data(), cmd->cdma().size(),
                                   layout.request.cdma_cmd_addrs[0]);
                    break;
                }
            }
        }
    }

    static StaticProgram finish_program(StaticProgram prog, MultiFullnetRequest req) {
        prog.request = std::move(req);
        for (uint32_t c = 0; c < prog.request.num_cores; ++c) {
            prog.request.bdc_cmd_addrs[c] += prog.storage.device_addr();
            prog.request.gdma_cmd_addrs[c] += prog.storage.device_addr();
        }
        for (size_t k = 0; k < 2u; ++k) {
            if (prog.request.cdma_cmd_nums[k] > 0u) {
                prog.request.cdma_cmd_addrs[k] += prog.storage.device_addr();
            }
        }
        return prog;
    }
};
#endif

} // namespace cv84x6::detail
