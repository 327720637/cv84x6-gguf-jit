#include "request.hpp"
#include "backend/workers.hpp"

#include <algorithm>

namespace cv84x6::backend {

CachedMoePrefillAttnPlan MoeRequest::build_prefill_attn_plan(const PrefillConfig& config, uint32_t cur_M,
                                                             uint32_t kv_bucket, const MoeAttnCbParams& cb) {
    NeuronLayout nlayout = layers.neuron_layout(cur_M, g.hidden_size);
    MoeScratchLayout mscratch = plan_moe_scratch_layout(
        cur_M, g.hidden_size, layers.max_ffn_exp, layers.max_top_k, layers.max_ffn_shexp, /*reuse_input_rows=*/true);
    RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, layers.rotary_dim, kv_bucket, cb.fa_causal_suffix, cb.index_streams);

    CachedMoePrefillAttnPlan p;
    p.neuron_layout = nlayout;
    p.moe_scratch = mscratch;
    p.rope_layout = rlayout;
    p.chunk_M = cur_M;
    p.kv_bucket = kv_bucket;
    p.max_experts = layers.max_experts;
    p.fa_n_streams = cb.fa_n_streams;
    p.fa_per_stream_kv_read = cb.fa_per_stream_kv_read;
    p.fa_per_token_kv_write = cb.fa_per_token_kv_write;
    p.attn_router_cmds.resize(n_layers);
    p.shexp_cmds.resize(n_layers);
    p.attn_bases.resize(n_layers);
    p.shared_bases.resize(n_layers);

    // This layout describes the bytes written by a program. Compute it
    // also for layers borrowed from a previous KV window, which skip JIT.
    p.prefill_selection.resize(n_layers);
    if (cur_M >= 64 && g.hidden_size >= 1024 && !env_flag("CV84X6_MOE_NO_SELECT_ROWS")) {
        for (size_t i = 0; i < n_layers; ++i) {
            if (!g.layers[i].is_moe) continue;
            const auto& moe = g.layers[i].moe;
            if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                aux.layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16 &&
                moe.n_experts >= 64 && moe.n_experts <= 1024) {
                p.prefill_selection[i] = moe.top_k;
                p.prefill_iota_offset = align_up_sz(size_t(cur_M) * layers.max_experts * 4, 64);
            }
        }
    }

    // Recurrent layers and shared experts have no dependency on the KV
    // window. Share their immutable programs with a live, compatible plan.
    // No separate cache holds ION after the last referencing plan expires.
    const uint64_t owner_n_seqs = batch.n_shortconv_layers ? cb.shortconv_n_seqs : cb.gdn_n_seqs;
    const uint64_t owner_slot_stride = batch.n_shortconv_layers ? cb.shortconv_slot_stride : cb.gdn_conv_slot_stride;
    const uint64_t owner_rec_base = batch.n_shortconv_layers
                                        ? (batch.rec_buf ? batch.rec_buf->base_addr : 0ULL)
                                        : state.gdn_conv4_base;
    p.prefill_owner = {g.structural_hash, cur_M, owner_n_seqs,
        owner_slot_stride, cb.gdn_rec_slot_stride, config.gdn_fp32, config.static_shexp,
        cb.skip_start_barrier, nlayout.total_bytes, mscratch.total_bytes,
        aux.aux_ion.device_addr(), owner_rec_base, cb.replay_key};
    for (const auto& kv : ctx.moe_prefill_plans) {
        const auto& other = kv.second;
        if (other.prefill_owner != p.prefill_owner || other.attn_router_cmds.size() != n_layers ||
            other.prefill_selection != p.prefill_selection || other.prefill_iota_offset != p.prefill_iota_offset)
            continue;
        for (size_t i = 0; i < n_layers; ++i) {
            if (g.layers[i].is_gdn || g.layers[i].is_shortconv) {
                p.attn_router_cmds[i] = other.attn_router_cmds[i];
                p.attn_bases[i] = other.attn_bases[i];
            }
        }
        p.shexp_cmds = other.shexp_cmds;
        p.shared_bases = other.shared_bases;
        break;
    }
    // An attention/router or shared-expert submission has independent
    // address tags. Compile and upload once per distinct relative layout.
    // A layer with even one different offset gets its own program.
    const bool rebase = !env_flag("CV84X6_MOE_NO_REBASE");
    using Key = detail::MoeProgramKey;
    using Program = CachedMoePrefillAttnPlan::Program;
    struct Attn {
        TransformerLayerConfig t;
        MoeRouterConfig r;
        uint64_t conv;
    };
    std::vector<Attn> attn(n_layers);
    std::vector<MoeFfnPrefillConfig> shared(n_layers);
    auto compile = [&](std::vector<Program>& programs, auto prepare, auto emit) {
        std::vector<Key> keys;
        std::vector<size_t> unique, owner(n_layers, n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            if (programs[i]) continue;
            Key key;
            if (!prepare(i, key)) continue;
            const auto it = rebase ? std::find(keys.begin(), keys.end(), key) : keys.end();
            if (it == keys.end()) {
                keys.push_back(std::move(key));
                unique.push_back(i);
            } else {
                owner[i] = unique[it - keys.begin()];
            }
        }
        // Bound host memory in the heterogeneous case. bmlib uploads
        // stay serialized on the submitting thread.
        size_t bytes = 0;
        for (size_t base = 0; base < unique.size(); base += kCoreNum) {
            const size_t count = std::min<size_t>(kCoreNum, unique.size() - base);
            std::array<MultiCoreCmdBuffer, kCoreNum> cmds;
            g_thread_pool().parallel_for(count, 1, [&](size_t begin, size_t end) {
                for (size_t j = begin; j < end; ++j) {
                    cmds[j] = MultiCoreCmdBuffer(rt->topology());
                    emit(unique[base + j], cmds[j]);
                }
            });
            for (size_t j = 0; j < count; ++j) {
                auto& prog = programs[unique[base + j]];
                prog = detail::StaticProgram::share(*rt, cmds[j], ctx.opt_mmap_ion);
                bytes += prog->storage.size();
            }
        }
        size_t reused = 0;
        for (size_t i = 0; i < n_layers; ++i) {
            if (owner[i] == n_layers) continue;
            programs[i] = programs[owner[i]];
            ++reused;
        }
        if (env_flag("CV84X6_MOE_PROFILE") && !unique.empty()) {
            std::fprintf(stderr, "[cv84x6-moe-plan] %s M=%u kv=%u unique=%zu reused=%zu bytes=%zu\n",
                         &programs == &p.shexp_cmds ? "shared" : "attn", cur_M, kv_bucket,
                         unique.size(), reused, bytes);
        }
    };
    compile(p.attn_router_cmds, [&](size_t i, Key& key) {
        auto& x = attn[i];
        fill_moe_attn_layer_cfg(ctx, g, i, cur_M, kv_bucket, batch.max_seq,
                                layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
                                aux, gdn_conv4_layer_offs[i], cb, x.t);
        if (!g.layers[i].is_moe) {
            x.conv = aux.layers[i].gdn_conv_w_off;
            if (rebase) {
                key.fields = {UINT64_MAX, static_cast<uint64_t>(i)};
            }
            return true;
        }
        x.r = moe_router_config(g, i, cur_M, nlayout, aux);
        x.r.select_k = p.prefill_selection[i];
        x.r.offset_iota_u32 = p.prefill_iota_offset;
        x.conv = aux.layers[i].gdn_conv_w_off;
        if (rebase) key = Key::attention(x.t, x.r, x.conv, p.attn_bases[i]);
        return true;
    }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
        auto& x = attn[i];
        uint16_t msg = 0x18;
        emit_transformer_attn_and_resnorm_4core(cmd, x.t, msg);
        if (!g.layers[i].is_moe) {
            emit_transformer_ffn_4core(cmd, x.t, msg);
        } else {
            x.r.barrier_msg_id = msg;
            emit_moe_router_4core(cmd, x.r);
        }
        cmd.finalize();
        if (x.t.is_gdn) cmd.patch_addresses(PatchRole::Weight, 13u, x.conv, kSlotGdnConvW);
    });
    if (config.static_shexp) {
        compile(p.shexp_cmds, [&](size_t i, Key& key) {
            if (!g.layers[i].is_moe || !layers.moe_w[i].has_shared) return false;
            shared[i] = shared_expert_config(g, i, layers.moe_w[i], cur_M, nlayout, mscratch);
            if (rebase) key = Key::shared(shared[i], p.shared_bases[i]);
            return true;
        }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
            emit_moe_shared_expert_prefill_4core(cmd, shared[i]);
            cmd.finalize();
        });
    }
    return p;
}

} // namespace cv84x6::backend
