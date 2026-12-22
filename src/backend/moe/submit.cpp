#include "request.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void MoeRequest::submit_payload(const std::vector<uint8_t>& payload) {
    rt->launch_async(payload);
    rt->sync();
    ctx.stats.multi_fullnet_launches++;
}

void MoeRequest::submit_prepared(const PreparedLaunch& prepared) {
    rt->launch_sync(prepared);
    ctx.stats.multi_fullnet_launches++;
}

void MoeRequest::submit(const MultiFullnetRequest& request) {
    rt->launch_sync(request);
    ctx.stats.multi_fullnet_launches++;
}

void MoeRequest::enqueue(const MultiFullnetRequest& request) {
    rt->launch_async(request);
    ctx.stats.multi_fullnet_launches++;
}

// Assemble one expert wave into a reusable slot. The optional attention
// tail is a separate command group, with its own barriers and byte counts.
void MoeRequest::assemble_wave(int buf_slot, const MoeFfnPrefillConfig& pc, const MoeRouteResult& route,
                               MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req, double& out_jit_ms,
                               double& out_up_ms, size_t& out_bdc_b, size_t& out_gdma_b, bool do_prof,
                               const MultiCoreCmdBuffer* tail) {
    const double t0 = do_prof ? now_ms() : 0.0;
    const bool use_direct_mmap = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
    const uint32_t nc = rt->num_cores();
    auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
    auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];

    out_req = MultiFullnetRequest{};
    out_req.num_cores = nc;
    out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

    if (use_direct_mmap) {
        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
        for (uint32_t c = 0; c < nc; ++c) {
            ctx.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u) + (tail ? tail->core(c).bdc_size() : 0));
            ctx.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u) + (tail ? tail->core(c).gdma_size() : 0));
            uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
            uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
            cmd_tmp.core(c).bind_external_buffers(
                bp, bdc_pool[c].size() - (tail ? tail->core(c).bdc_size() : 0),
                gp, gdma_pool[c].size() - (tail ? tail->core(c).gdma_size() : 0));
        }
        emit_moe_ffn_prefill_4core(
            cmd_tmp, pc, route, /*finalize_in_workers=*/true,
            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                // The CB attention stage uses the same activation/weight tags.
                // Append it as an independent command group before flushing,
                // preserving all intra-group dependencies and end barriers.
                if (tail) {
                    const auto& next = tail->core(c);
                    std::memcpy(static_cast<uint8_t*>(bdc_pool[c].map()) + b_sz,
                                next.bdc_data(), next.bdc_size());
                    std::memcpy(static_cast<uint8_t*>(gdma_pool[c].map()) + g_sz,
                                next.gdma_data(), next.gdma_size());
                    b_sz += next.bdc_size();
                    g_sz += next.gdma_size();
                }
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            });
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_bdc_b += b_sz;
            out_gdma_b += g_sz;
            out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
            if (tail) {
                const auto& next = tail->core(c);
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(next.bdc_cmd_count()), static_cast<int32_t>(next.gdma_cmd_count()),
                    static_cast<uint32_t>(next.bdc_size()), static_cast<uint32_t>(next.gdma_size())});
                out_bdc_b += next.bdc_size();
                out_gdma_b += next.gdma_size();
            }
            cmd_tmp.core(c).unbind_external_buffers();
        }
        if (do_prof) out_jit_ms += now_ms() - t0;
    } else {
        for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
        cmd_tmp.reset();
        emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);
        const double t1 = do_prof ? now_ms() : 0.0;
        if (do_prof) out_jit_ms += t1 - t0;
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_bdc_b += b_sz;
            out_gdma_b += g_sz;
            ctx.ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
            ctx.ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
            bdc_pool[c].upload(cmd_tmp.core(c).bdc_data(), b_sz, 0);
            gdma_pool[c].upload(cmd_tmp.core(c).gdma_data(), g_sz, 0);
            out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
        }
        if (do_prof) out_up_ms += now_ms() - t1;
    }
}

} // namespace cv84x6::backend
