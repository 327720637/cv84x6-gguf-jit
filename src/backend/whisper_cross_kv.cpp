#include "whisper_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "half_pair.hpp"

#include <cmath>

namespace cv84x6::backend {

// ============================================================================
// Executor 3: Cross-KV Precompute & Persistent ION Pack (1-Launch 1/2/4-core)
// ============================================================================

ggml_status execute_matched_cross_kv(BackendContext& ctx, const MatchedCrossKvGraph& g) {
    if (g.layers.empty() || !g.input_enc || !g.kv_cross_k || !g.kv_cross_v) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].k_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& ly : g.layers) {
        if (ly.k_w->buffer != w_ggml_buf || ly.v_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
        if (ly.k_b && ly.k_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (ly.v_b && ly.v_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }

    // Infer head_dim from k_scale = head_dim^(-0.25) (standard 64 when k_scale == 0.35355339)
    uint32_t head_dim = 64u;
    const float ks = g.layers[0].k_scale;
    if (ks > 0.05f && ks < 0.99f) {
        const long cand = std::lround(std::pow(static_cast<double>(ks), -4.0));
        if (cand >= 16 && (cand % 8) == 0 && (g.hidden_size % static_cast<uint32_t>(cand)) == 0) {
            head_dim = static_cast<uint32_t>(cand);
        }
    }
    if ((g.hidden_size % head_dim) != 0) return GGML_STATUS_FAILED;
    const uint32_t n_heads = g.hidden_size / head_dim;

    auto& ws = get_whisper_state(ctx);

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(g.S_enc, head_dim, S_pad, B_kv);
    const uint64_t layer_kv_bytes = align_up_sz(
        static_cast<size_t>(n_heads) * S_pad * head_dim * sizeof(uint16_t), 4096u);
    const uint64_t total_kv_bytes = layer_kv_bytes * g.layers.size();

    // Ensure persistent ION Cross-KV buffers exist and match geometry
    if (!ws.cross_kv.valid ||
        ws.cross_kv.kv_k_tensor != g.kv_cross_k ||
        ws.cross_kv.kv_v_tensor != g.kv_cross_v ||
        ws.cross_kv.n_layers != g.layers.size() ||
        ws.cross_kv.S_enc != g.S_enc ||
        ws.cross_kv.S_pad != S_pad ||
        ws.cross_kv.n_heads != n_heads ||
        ws.cross_kv.head_dim != head_dim) {
        ws.cross_kv.k_ion.release();
        ws.cross_kv.v_ion.release();
        ws.cross_kv.k_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
        ws.cross_kv.v_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
        ws.cross_kv.kv_k_tensor = g.kv_cross_k;
        ws.cross_kv.kv_v_tensor = g.kv_cross_v;
        ws.cross_kv.n_layers = static_cast<uint32_t>(g.layers.size());
        ws.cross_kv.S_enc = g.S_enc;
        ws.cross_kv.S_pad = S_pad;
        ws.cross_kv.n_heads = n_heads;
        ws.cross_kv.head_dim = head_dim;
        ws.cross_kv.layer_bytes = layer_kv_bytes;
        ws.cross_kv.valid = true;
    }

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48) ^
                          (static_cast<uint64_t>(head_dim) << 40);
    auto it = ws.cross_plans.find(pkey);
    if (it == ws.cross_plans.end()) {
        WhisperCrossPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.S_enc = g.S_enc;
        plan.S_pad = S_pad;
        plan.H = g.hidden_size;
        plan.n_heads = n_heads;
        plan.head_dim = head_dim;
        plan.layer_kv_bytes = layer_kv_bytes;

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 2u);
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.k_w, 0});
            wreqs.push_back({ly.v_w, 0});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_enc_in = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        const uint64_t off_k_tmp = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        const uint64_t off_v_tmp = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        plan.off_enc_in = off_enc_in;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            emit_whisper_linear(cmd, g.S_enc, off_enc_in, kTagActNeuron, off_k_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.k_w), wbuf, ly.k_b);
            emit_whisper_linear(cmd, g.S_enc, off_enc_in, kTagActNeuron, off_v_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.v_w), wbuf, ly.v_b);

            CrossKvPackConfig pk;
            pk.S_kv = g.S_enc;
            pk.n_heads = n_heads;
            pk.head_dim = head_dim;
            pk.k_scale = ly.k_scale;
            pk.tag_in = kTagActNeuron;
            pk.offset_k_in = off_k_tmp;
            pk.offset_v_in = off_v_tmp;
            pk.tag_kv_k = kTagWhisperCrossK;
            pk.tag_kv_v = kTagWhisperCrossV;
            pk.offset_kv_k = static_cast<uint64_t>(il) * layer_kv_bytes;
            pk.offset_kv_v = static_cast<uint64_t>(il) * layer_kv_bytes;
            pk.emit_end_barrier = true;
            pk.barrier_msg_id = 0x18;
            emit_cross_kv_pack_4core(cmd, pk);
        }
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = ws.cross_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Upload encoder features (fast-path direct ION copy when immediately following Encoder)
    bool reused_enc = false;
    if (ws.last_enc_out_ptr == g.input_enc->data) {
        BufferContext* ibuf = find_buffer(g.input_enc->buffer);
        if (ibuf && whisper_buf_signature(ibuf, g.input_enc) == ws.last_enc_out_sig) {
            auto eit = ws.enc_plans.find(ws.last_enc_plan_key);
            if (eit != ws.enc_plans.end() &&
                eit->second.S == g.S_enc && eit->second.H == g.hidden_size) {
                const size_t bytes = static_cast<size_t>(g.S_enc) * g.hidden_size * sizeof(uint16_t);
                std::vector<uint16_t> tmp_bf(bytes / 2u);
                eit->second.act_ion.download(tmp_bf.data(), bytes, eit->second.off_enc_out);
                plan.act_ion.upload(tmp_bf.data(), bytes, plan.off_enc_in);
                reused_enc = true;
            }
        }
    }
    if (!reused_enc) {
        std::vector<float> enc_f32 = fetch_tensor_as_f32_flat(g.input_enc);
        std::vector<uint16_t> enc_bf16(enc_f32.size());
        f32_to_bf16_vec(enc_f32.data(), enc_bf16.data(), enc_f32.size());
        plan.act_ion.upload(enc_bf16.data(), enc_bf16.size() * sizeof(uint16_t), plan.off_enc_in);
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({ws.cross_kv.k_ion.device_addr(), make_tagged_addr(kTagWhisperCrossK, 0), 0});
    req.outputs.push_back({ws.cross_kv.v_ion.device_addr(), make_tagged_addr(kTagWhisperCrossV, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
