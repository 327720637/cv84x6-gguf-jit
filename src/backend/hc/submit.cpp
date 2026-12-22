#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void HcRequest::launch_ephemeral_cmd(MultiCoreCmdBuffer& cmd, const std::vector<TensorBinding>& inputs,
                                     int pool_slot) {
    cmd.finalize();
    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.num_cores = nc;
    req.inputs = inputs;
    auto& bdc_pool = ctx.moe_prefill_bdc[pool_slot];
    auto& gdma_pool = ctx.moe_prefill_gdma[pool_slot];
    for (uint32_t c = 0; c < nc; ++c) {
        const size_t b_sz = cmd.core(c).bdc_size();
        const size_t g_sz = cmd.core(c).gdma_size();
        ctx.ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
        ctx.ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
        if (ctx.opt_mmap_ion && bdc_pool[c].is_mapped() && gdma_pool[c].is_mapped()) {
            std::memcpy(bdc_pool[c].map(), cmd.core(c).bdc_data(), b_sz);
            std::memcpy(gdma_pool[c].map(), cmd.core(c).gdma_data(), g_sz);
            bdc_pool[c].flush(0, b_sz);
            gdma_pool[c].flush(0, g_sz);
        } else {
            bdc_pool[c].upload(cmd.core(c).bdc_data(), b_sz, 0);
            gdma_pool[c].upload(cmd.core(c).gdma_data(), g_sz, 0);
        }
        req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
        req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(b_sz),
            static_cast<uint32_t>(g_sz),
        });
    }
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
}

std::vector<TensorBinding> HcRequest::make_base_inputs(bool with_kv, bool with_gdn, bool with_ple, bool with_router,
                                                       bool with_logits, uint64_t kv_w_shift_bytes) {
    std::vector<TensorBinding> in;
    in.reserve(12);
    in.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    in.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    in.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    in.push_back({aux_base, make_tagged_addr(13u, 0), 0});
    if (with_kv) {
        in.push_back({graph.kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvKRead, 0), 0});
        in.push_back({graph.kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvVRead, 0), 0});
        in.push_back({graph.kv_buf->base_addr + kv_stream_off0 + kv_w_shift_bytes, make_tagged_addr(kTagKvKWrite, 0), 0});
        in.push_back({graph.kv_buf->base_addr + kv_stream_off0 + kv_w_shift_bytes, make_tagged_addr(kTagKvVWrite, 0), 0});
    }
    if (with_ple) {
        in.push_back({history.ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
    } else if (with_gdn) {
        in.push_back({history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        in.push_back({history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
    }
    if (with_router) {
        in.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
    }
    if (with_logits) {
        in.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    return in;
}

detail::StaticProgram HcRequest::upload_program(const MultiCoreCmdBuffer& cmd) {
    return detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
}

} // namespace cv84x6::backend
