#include "vision_request.hpp"
#include "dma_binding.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cstdio>
#include <unordered_set>

namespace cv84x6::backend {

namespace {

// 23 user tags disjoint from kTagActNeuron (4), kTagRopeMask (10), kTagLogitsOut (12).
constexpr std::array<uint8_t, VitReuseKey::kMaxTags> kVitReuseTags = {
    5u, 6u, 7u, 8u, 9u, 11u,
    13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u,
    21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u,
};

struct VitTemplateKey {
    uint32_t ffn_size = 0;
    float ln1_eps = 1e-6f;
    float ln2_eps = 1e-6f;
    float attn_scale = 0.0f;
    bool has_rope = true;
    bool separate_qkv = false;
    bool has_ln1_b = false;
    bool has_qkv_b = false;
    bool has_q_b = false;
    bool has_k_b = false;
    bool has_v_b = false;
    bool has_o_b = false;
    bool has_ln2_b = false;
    bool has_fc1_b = false;
    bool has_fc2_b = false;
    bool fc1_gelu_erf = false;
    uint8_t qkv_tag = 0;
    uint8_t q_tag = 0;
    uint8_t k_tag = 0;
    uint8_t v_tag = 0;
    uint8_t o_tag = 0;
    uint8_t fc1_tag = 0;
    uint8_t fc2_tag = 0;
    uint64_t off_tmask = 0;
    std::vector<uint32_t> chunk_lens{};
    bool operator==(const VitTemplateKey& o) const {
        return ffn_size == o.ffn_size && ln1_eps == o.ln1_eps && ln2_eps == o.ln2_eps &&
               attn_scale == o.attn_scale && has_rope == o.has_rope &&
               separate_qkv == o.separate_qkv && has_ln1_b == o.has_ln1_b &&
               has_qkv_b == o.has_qkv_b && has_q_b == o.has_q_b &&
               has_k_b == o.has_k_b && has_v_b == o.has_v_b &&
               has_o_b == o.has_o_b && has_ln2_b == o.has_ln2_b &&
               has_fc1_b == o.has_fc1_b && has_fc2_b == o.has_fc2_b &&
               fc1_gelu_erf == o.fc1_gelu_erf && qkv_tag == o.qkv_tag &&
               q_tag == o.q_tag && k_tag == o.k_tag && v_tag == o.v_tag &&
               o_tag == o.o_tag && fc1_tag == o.fc1_tag && fc2_tag == o.fc2_tag &&
               off_tmask == o.off_tmask && chunk_lens == o.chunk_lens;
    }
};

struct VitInlinePatchEntry {
    bool is_template = false;
    std::array<uint8_t, 19> weight_tag{};
    std::array<uint64_t, 19> weight_off{};
    std::array<uint8_t, 19> bias_tag{};
    std::array<uint64_t, 19> bias_off{};
};

void prune_expired_vit_programs(
    std::unordered_map<uint64_t, std::vector<VitSharedProgramEntry>>& cache) {
    for (auto it = cache.begin(); it != cache.end();) {
        auto& vec = it->second;
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [](const VitSharedProgramEntry& e) { return e.program.expired(); }),
                  vec.end());
        if (vec.empty()) {
            it = cache.erase(it);
        } else {
            ++it;
        }
    }
}

std::shared_ptr<const detail::StaticProgram> find_shared_vit_program(
    std::unordered_map<uint64_t, std::vector<VitSharedProgramEntry>>& cache,
    const VitReuseKey& key) {
    const uint64_t h = key.hash64();
    auto it = cache.find(h);
    if (it == cache.end()) return nullptr;
    auto& vec = it->second;
    for (auto vit = vec.begin(); vit != vec.end();) {
        auto sp = vit->program.lock();
        if (!sp) {
            vit = vec.erase(vit);
            continue;
        }
        if (vit->key == key) return sp;
        ++vit;
    }
    if (vec.empty()) cache.erase(it);
    return nullptr;
}

void store_shared_vit_program(
    std::unordered_map<uint64_t, std::vector<VitSharedProgramEntry>>& cache,
    const VitReuseKey& key,
    const std::shared_ptr<const detail::StaticProgram>& prog) {
    if (!prog) return;
    const uint64_t h = key.hash64();
    auto& vec = cache[h];
    for (auto& e : vec) {
        if (e.key == key) {
            e.program = prog;
            return;
        }
    }
    vec.push_back({key, prog});
}

void ensure_shared_vit_ion(BareRuntime& rt, IonBuffer& buf, size_t need, bool allow_map) {
    const size_t aligned = std::max<size_t>(4096u, align_up_sz(need, 4096u));
    if (!buf.valid() || buf.size() < aligned) {
        rt.sync_if_inflight();
        buf = rt.alloc_ion(aligned);
        if (allow_map) buf.map();
    } else if (allow_map && !buf.is_mapped()) {
        buf.map();
    }
}

} // namespace

uint8_t VitRequest::vit_w_tag(const ggml_tensor* t) const {
    return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights;
}

uint64_t VitRequest::vit_w_off(const ggml_tensor* t) const {
    const uint64_t src = wbuf->offset_of(t);
    return t->type == GGML_TYPE_F16 ? vit_parts[vit_indices.at(src)].dest : src;
}

const RepackedTensorInfo* VitRequest::find_vit_dq2(const ggml_tensor* t) const {
    if (!t || !ggml_is_quantized(t->type)) return nullptr;
    auto it = vit_dq2.find(wbuf->offset_of(t));
    return it != vit_dq2.end() ? &it->second : nullptr;
}

VitLayout VitRequest::scratch_layout() const {
    VitLayout layout;
    plan_vision_attention_scratch(S, D, layout.s_pad, layout.b_kv);
    uint32_t max_kv_pad = 0;
    bool any_attn_layer = false;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_conv2d_layer) continue;
        any_attn_layer = true;
        uint32_t sp = 0, bkv = 0;
        std::vector<uint32_t> ut;
        const auto& cl = (i < resolved_chunk_lens.size()) ? resolved_chunk_lens[i] : std::vector<uint32_t>{};
        plan_vision_attention_chunked_scratch(S, cl, D, sp, bkv, ut);
        if (sp > max_kv_pad) max_kv_pad = sp;
    }
    if (any_attn_layer && max_kv_pad > 0u) {
        layout.s_pad = max_kv_pad;
    }

    uint64_t cur = 0;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    bool any_clamp_or_post = false;
    bool any_glu_ffn = false;
    for (const auto& l : g.layers) {
        if (l.is_glu_ffn) any_glu_ffn = true;
        if (l.attn_post_norm_w || l.ffn_post_norm_w ||
            l.q_clamp.any() || l.k_clamp.any() || l.v_clamp.any() ||
            l.o_clamp.any() || l.gate_clamp.any() || l.up_clamp.any() || l.down_clamp.any()) {
            any_clamp_or_post = true;
        }
    }
    // Place core transformer block scratch first so multi-segment ViT graphs
    // (with/without patch_embed or merger) share identical block offsets and
    // can reuse one compiled layer StaticProgram across all segments.
    layout.off_hidden = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_norm = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_qkv = alloc_bf16(static_cast<uint64_t>(S) * 3u * H);
    layout.off_k_rot = alloc_bf16(static_cast<uint64_t>(n_heads) * layout.s_pad * D);
    layout.off_v_pad = alloc_bf16(static_cast<uint64_t>(n_heads) * layout.s_pad * D);
    layout.off_attn_out = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_ffn_h = alloc_bf16(static_cast<uint64_t>(S) * ffn);
    layout.off_ffn_up = any_glu_ffn ? alloc_bf16(static_cast<uint64_t>(S) * ffn) : 0ULL;
    layout.off_clamp_tmp = any_clamp_or_post ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
    layout.off_patch_in = g.has_patch_embed ? alloc_bf16(static_cast<uint64_t>(S) * patch_k) : 0ULL;
    layout.off_pos_res = (g.has_patch_embed && g.pos_embd) ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
    layout.off_merge_h = g.has_merger
                             ? alloc_bf16(static_cast<uint64_t>(out_tokens) * static_cast<uint32_t>(g.mm0_w->ne[1]))
                             : 0ULL;
    layout.act_total = cur;

    uint64_t dcur = 0;
    auto alloc_f32 = [&](uint64_t elems) {
        uint64_t off = dcur;
        dcur += align_up_sz(static_cast<size_t>(elems * 4ULL), 256u);
        return off;
    };
    layout.off_cos = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
    layout.off_sin = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
    layout.off_tmask = dcur;
    layout.layer_tmask_offs.assign(g.layers.size(), layout.off_tmask);

    struct TmaskGroup {
        std::vector<uint32_t> chunk_lens;
        uint64_t base_off = 0;
    };
    std::vector<TmaskGroup> tmask_groups;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_conv2d_layer) continue;
        const std::vector<uint32_t>& cl =
            (i < resolved_chunk_lens.size()) ? resolved_chunk_lens[i] : std::vector<uint32_t>{};
        uint64_t found_off = UINT64_MAX;
        for (const auto& tg : tmask_groups) {
            if (tg.chunk_lens == cl) {
                found_off = tg.base_off;
                break;
            }
        }
        if (found_off == UINT64_MAX) {
            uint32_t sp = 0, bkv = 0;
            std::vector<uint32_t> ut;
            plan_vision_attention_chunked_scratch(S, cl, D, sp, bkv, ut);
            const uint64_t grp_off = dcur;
            if (ut.empty()) {
                const uint64_t slot_off = alloc_f32(bkv);
                layout.tail_masks.push_back({slot_off, bkv, 0u});
            } else {
                for (uint32_t rem : ut) {
                    const uint64_t slot_off = alloc_f32(bkv);
                    layout.tail_masks.push_back({slot_off, bkv, rem});
                }
            }
            tmask_groups.push_back({cl, grp_off});
            found_off = grp_off;
        }
        layout.layer_tmask_offs[i] = found_off;
    }
    if (layout.tail_masks.empty()) {
        const uint64_t slot_off = alloc_f32(layout.b_kv);
        layout.tail_masks.push_back({slot_off, layout.b_kv, S % layout.b_kv});
    }
    layout.dyn_total = align_up_sz(static_cast<size_t>(dcur), 4096u);
    return layout;
}

void VitRequest::lookup_plan() {
    uint64_t vit_key = g.structural_hash ^ (static_cast<uint64_t>(S) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < resolved_chunk_lens.size(); ++i) {
        if (resolved_chunk_lens[i].empty()) continue;
        vit_key ^= (static_cast<uint64_t>(i + 1u) << 32) | resolved_chunk_lens[i].size();
        vit_key *= 1099511628211ULL;
        for (uint32_t cl : resolved_chunk_lens[i]) {
            vit_key ^= cl;
            vit_key *= 1099511628211ULL;
        }
    }
    auto vit_it = ctx.vit_plans.find(vit_key);
    if (vit_it == ctx.vit_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vit_plans.size() >= BackendContext::kMaxVitPlans && !ctx.vit_lru.empty()) {
            uint64_t ev = ctx.vit_lru.front();
            ctx.vit_lru.pop_front();
            ctx.vit_plans.erase(ev);
            ctx.vit_run_plans.erase(ev);
            prune_expired_vit_programs(ctx.vit_shared_programs);
        }

        const VitLayout layout = scratch_layout();
        const size_t out_bytes = align_up_sz(static_cast<size_t>(out_tokens) * out_dim * sizeof(uint16_t), 4096u);

        // Estimate unshared multi-layer instruction footprint (pure topology/shape driven).
        // Small images keep the single-launch fused path; large multi-layer plans automatically
        // switch to single-layer template reuse so vplan->cmd stays bounded to ~1 layer.
        const uint32_t b_q_est = std::min<uint32_t>(S, (D <= 64u) ? 768u : 256u);
        uint64_t est_total_bytes = 0;
        for (size_t i = 0; i < g.layers.size(); ++i) {
            uint64_t layer_tiles = 0;
            const auto& cl = (i < resolved_chunk_lens.size()) ? resolved_chunk_lens[i] : std::vector<uint32_t>{};
            if (!cl.empty()) {
                uint32_t sp = 0, bkv = 0;
                std::vector<uint32_t> ut;
                plan_vision_attention_chunked_scratch(S, cl, D, sp, bkv, ut);
                for (uint32_t len : cl) {
                    layer_tiles += static_cast<uint64_t>(div_up(len, std::max(1u, b_q_est))) *
                                   static_cast<uint64_t>(div_up(len, std::max(1u, bkv)));
                }
            } else {
                layer_tiles = static_cast<uint64_t>(div_up(S, std::max(1u, b_q_est))) *
                              static_cast<uint64_t>(div_up(S, std::max(1u, layout.b_kv)));
            }
            const uint64_t est_attn_tiles = static_cast<uint64_t>(n_heads) * layer_tiles;
            est_total_bytes += est_attn_tiles * 1800ULL +
                               static_cast<uint64_t>(div_up(S, 128u)) * 65536ULL;
        }
        const int thresh_mib = env_int("CV84X6_VIT_REUSE_THRESHOLD_MIB", 8);
        const uint64_t reuse_threshold_bytes =
            (thresh_mib <= 0) ? 0ULL : (static_cast<uint64_t>(thresh_mib) << 20);
        const bool use_layer_reuse =
            ctx.opt_vit_template && (g.layers.size() >= 2u) && (est_total_bytes > reuse_threshold_bytes);

        auto build_prolog = [&]() -> MultiCoreCmdBuffer {
            MultiCoreCmdBuffer prolog(rt->topology());
            prolog.emit_all_cores_barrier(0x18);
            Bf16MatMulConfig pm;
            pm.M = S;
            pm.K = patch_k;
            pm.N = H;
            pm.tag_input = kTagActNeuron;
            pm.offset_input = layout.off_patch_in;
            pm.tag_output = kTagActNeuron;
            pm.offset_output = layout.off_hidden;
            pm.tag_weight = 16u;
            pm.offset_weight = 0;
            pm.has_bias = (g.patch_bias != nullptr);
            pm.tag_bias = kTagLayerWeights;
            pm.offset_bias = g.patch_bias ? wbuf->offset_of(g.patch_bias) : 0ULL;
            pm.fuse_residual = (g.pos_embd != nullptr);
            pm.tag_residual = kTagActNeuron;
            pm.offset_residual = layout.off_pos_res;
            pm.emit_barriers = false;
            emit_bf16_matmul_4core(prolog, pm);
            prolog.emit_all_cores_barrier(0x19);
            if (g.has_pre_embd_norm && g.pre_embd_norm_w != nullptr) {
                RmsNormConfig en;
                en.M = S;
                en.hidden = H;
                en.eps = g.pre_embd_norm_eps;
                en.has_weight = true;
                en.tag_input = kTagActNeuron;
                en.offset_input = layout.off_hidden;
                en.tag_weight = kTagLayerWeights;
                en.offset_weight = wbuf->offset_of(g.pre_embd_norm_w);
                en.tag_output = kTagActNeuron;
                en.offset_output = layout.off_hidden;
                en.weight_role = PatchRole::None;
                en.emit_end_barrier = true;
                en.barrier_msg_id = 0x1A;
                emit_rmsnorm_4core(prolog, en);
            }
            prolog.finalize();
            return prolog;
        };

        auto build_tail = [&](bool emit_start_barrier) -> MultiCoreCmdBuffer {
            MultiCoreCmdBuffer tail(rt->topology());
            uint16_t tmsg = 0x18;
            if (emit_start_barrier) {
                tail.emit_all_cores_barrier(tmsg++);
            } else {
                tmsg = 0x19;
            }
            uint64_t cur_off = layout.off_hidden;
            if (g.has_post_ln) {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = g.post_ln_eps;
                ln.has_bias = (g.post_ln_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = layout.off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(g.post_ln_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = g.post_ln_b ? wbuf->offset_of(g.post_ln_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = layout.off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = tmsg++;
                emit_layernorm_4core(tail, ln);
                cur_off = layout.off_norm;
            }
            if (g.has_post_ln2) {
                const uint64_t ln2_dst = (cur_off == layout.off_hidden) ? layout.off_norm : layout.off_hidden;
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = g.post_ln2_eps;
                ln.has_bias = (g.post_ln2_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = cur_off;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(g.post_ln2_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = g.post_ln2_b ? wbuf->offset_of(g.post_ln2_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = ln2_dst;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = tmsg++;
                emit_layernorm_4core(tail, ln);
                cur_off = ln2_dst;
            }
            if (g.has_merger) {
                if (g.merger_interleave_2x2) {
                    const uint64_t il_dst = (cur_off == layout.off_hidden) ? layout.off_norm : layout.off_hidden;
                    VitSpatialInterleave2x2Config il;
                    il.grid_h = g.merger_grid_h;
                    il.grid_w = g.merger_grid_w;
                    il.hidden = H;
                    il.tag_input = kTagActNeuron;
                    il.offset_input = cur_off;
                    il.tag_output = kTagActNeuron;
                    il.offset_output = il_dst;
                    il.emit_end_barrier = true;
                    il.barrier_msg_id = tmsg++;
                    emit_vit_spatial_interleave_2x2_4core(tail, il);
                    cur_off = il_dst;
                }
                const uint32_t merge_in_dim = H * g.merge_factor;
                const uint32_t merge_mid_dim = static_cast<uint32_t>(g.mm0_w->ne[1]);
                MatchedVitClamp no_clamp;
                emit_vit_linear(tail, out_tokens, merge_in_dim, merge_mid_dim,
                                cur_off, kTagActNeuron, layout.off_merge_h,
                                g.mm0_w, g.mm0_b, no_clamp,
                                g.mm0_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh,
                                false, 0ULL, false, 0u, 0u, true, tmsg);
                tail.emit_all_cores_barrier(tmsg++);

                emit_vit_linear(tail, out_tokens, merge_mid_dim, g.projection_dim,
                                layout.off_merge_h, kTagLogitsOut, 0ULL,
                                g.mm1_w, g.mm1_b, no_clamp, MatMulPostAct::None,
                                false, 0ULL, false, 0u, 0u, true, tmsg);
                tail.emit_all_cores_barrier(tmsg++);
            } else if (g.has_pool_proj) {
                VitSpatialAvgPoolNormConfig pc;
                pc.grid_w = g.pool_grid_w;
                pc.grid_h = g.pool_grid_h;
                pc.kernel = g.pool_kernel;
                pc.hidden = H;
                pc.post_scale = g.pool_scale;
                pc.has_std_affine = (g.std_bias != nullptr && g.std_scale != nullptr);
                pc.has_rms_norm = g.pool_rms_norm;
                pc.rms_eps = g.pool_rms_eps;
                pc.has_out_clamp = g.mm_proj_clamp.has_in;
                pc.out_clamp_min = g.mm_proj_clamp.in_min;
                pc.out_clamp_max = g.mm_proj_clamp.in_max;
                pc.tag_input = kTagActNeuron;
                pc.offset_input = cur_off;
                pc.tag_output = kTagActNeuron;
                pc.offset_output = layout.off_norm;
                pc.tag_params = kTagLayerWeights;
                pc.offset_std_bias = g.std_bias ? wbuf->offset_of(g.std_bias) : 0ULL;
                pc.offset_std_scale = g.std_scale ? wbuf->offset_of(g.std_scale) : 0ULL;
                pc.emit_end_barrier = true;
                pc.barrier_msg_id = tmsg++;
                emit_vit_spatial_avg_pool_norm_4core(tail, pc);

                emit_vit_linear(tail, out_tokens, H, g.projection_dim,
                                layout.off_norm, kTagLogitsOut, 0ULL,
                                g.mm_proj_w, g.mm_proj_b, g.mm_proj_clamp, MatMulPostAct::None,
                                false, 0ULL, false, 0u, 0u, /*skip_in_clamp=*/true, tmsg);
                tail.emit_all_cores_barrier(tmsg++);
            }
            tail.finalize();
            return tail;
        };

        CachedVitPlan built;
        built.structural_hash = g.structural_hash;
        built.n_patches = S;
        built.hidden_size = H;
        built.s_pad = layout.s_pad;
        built.b_kv = layout.b_kv;
        built.has_patch_embed = g.has_patch_embed;
        built.patch_k = patch_k;
        built.act_patch_in_off = layout.off_patch_in;
        built.act_pos_res_off = layout.off_pos_res;
        built.act_hidden_off = layout.off_hidden;
        built.act_out_off = (g.has_post_ln != g.has_post_ln2) ? layout.off_norm : layout.off_hidden;
        built.dyn_cos_off = layout.off_cos;
        built.dyn_sin_off = layout.off_sin;
        built.dyn_tmask_off = layout.off_tmask;

        VitRunPlan run_plan;
        run_plan.act_bytes = static_cast<size_t>(layout.act_total);
        run_plan.dyn_bytes = static_cast<size_t>(layout.dyn_total);
        run_plan.out_bytes = out_bytes;
        run_plan.tail_masks = layout.tail_masks;

        if (use_layer_reuse) {
            auto share_parallel = [&](const MultiCoreCmdBuffer& cmd) {
                return std::make_shared<detail::StaticProgram>(
                    detail::StaticProgram::upload_groups(
                        *rt, std::array<const MultiCoreCmdBuffer*, 1>{&cmd}, ctx.opt_mmap_ion,
                        g_thread_pool(), [](size_t, const CoreCmdStream&, uint8_t*) {}));
            };

            auto make_base_key = [&](size_t layer_idx, const MatchedVitLayer& l, uint8_t kind) -> VitReuseKey {
                VitReuseKey k;
                k.num_cores = rt->num_cores();
                k.core_start = rt->core_start();
                k.kind = kind;
                k.S = S;
                k.H = H;
                k.D = D;
                k.n_heads = n_heads;
                k.n_kv_heads = (l.n_kv_heads > 0u) ? l.n_kv_heads : n_heads;
                k.ffn_size = l.ffn_size;
                k.s_pad = layout.s_pad;
                k.b_kv = layout.b_kv;
                k.off_hidden = layout.off_hidden;
                k.off_norm = layout.off_norm;
                k.off_clamp_tmp = layout.off_clamp_tmp;
                k.off_qkv = layout.off_qkv;
                k.off_k_rot = layout.off_k_rot;
                k.off_v_pad = layout.off_v_pad;
                k.off_attn_out = layout.off_attn_out;
                k.off_ffn_h = layout.off_ffn_h;
                k.off_ffn_up = layout.off_ffn_up;
                k.off_cos = layout.off_cos;
                k.off_sin = layout.off_sin;
                k.off_tmask = (layer_idx < layout.layer_tmask_offs.size())
                                  ? layout.layer_tmask_offs[layer_idx]
                                  : layout.off_tmask;
                if (layer_idx < resolved_chunk_lens.size()) {
                    k.chunk_lens = resolved_chunk_lens[layer_idx];
                }
                k.is_rmsnorm = l.is_rmsnorm;
                k.has_rope = l.has_rope;
                k.rope_split_2d = l.rope_split_2d;
                k.separate_qkv = l.separate_qkv;
                k.has_v_norm = l.has_v_norm;
                k.is_glu_ffn = l.is_glu_ffn;
                k.ffn_glu_act = static_cast<uint8_t>(l.ffn_glu_act);
                k.fc1_gelu_erf = l.fc1_gelu_erf;
                k.ln1_eps_bits = VitReuseKey::fbits(l.ln1_eps);
                k.ln2_eps_bits = VitReuseKey::fbits(l.ln2_eps);
                k.attn_scale_bits = VitReuseKey::fbits(l.attn_scale);
                k.q_norm_eps_bits = VitReuseKey::fbits(l.q_norm_eps);
                k.v_norm_eps_bits = VitReuseKey::fbits(l.v_norm_eps);
                k.attn_post_norm_eps_bits = VitReuseKey::fbits(l.attn_post_norm_eps);
                k.ffn_post_norm_eps_bits = VitReuseKey::fbits(l.ffn_post_norm_eps);
                k.clamps[0] = VitReuseKey::pack_clamp(l.q_clamp);
                k.clamps[1] = VitReuseKey::pack_clamp(l.k_clamp);
                k.clamps[2] = VitReuseKey::pack_clamp(l.v_clamp);
                k.clamps[3] = VitReuseKey::pack_clamp(l.o_clamp);
                k.clamps[4] = VitReuseKey::pack_clamp(l.gate_clamp);
                k.clamps[5] = VitReuseKey::pack_clamp(l.up_clamp);
                k.clamps[6] = VitReuseKey::pack_clamp(l.down_clamp);
                auto pack_q = [&](const ggml_tensor* t) -> VitReuseKey::QuantBits {
                    const RepackedTensorInfo* dq = find_vit_dq2(t);
                    if (!dq) return {};
                    return {static_cast<uint8_t>(dq->weight_bits),
                            static_cast<uint16_t>(dq->group_size), dq->sym_zp_bf16};
                };
                if (kind == 0u) {
                    k.quants[0] = pack_q(l.separate_qkv ? l.q_w : l.qkv_w);
                    k.quants[1] = pack_q(l.separate_qkv ? l.k_w : nullptr);
                    k.quants[2] = pack_q(l.separate_qkv ? l.v_w : nullptr);
                    k.quants[3] = pack_q(l.o_w);
                    k.quants[4] = pack_q(l.is_glu_ffn ? l.ffn_gate_w : nullptr);
                    k.quants[5] = pack_q(l.fc1_w);
                    k.quants[6] = pack_q(l.fc2_w);
                }
                return k;
            };

            auto assign_layer_tags = [&](const MatchedVitLayer& l, VitLayerTagMap& out) -> bool {
                out = VitLayerTagMap{};
                size_t next_tag = 0;
                auto alloc_one = [&](VitReusableStep::Source src, uint64_t off, VitTagSlot& dst) -> bool {
                    if (next_tag >= kVitReuseTags.size()) return false;
                    const uint8_t tag = kVitReuseTags[next_tag++];
                    dst.tag = tag;
                    dst.rem = static_cast<uint16_t>(off & 255ULL);
                    out.bindings.push_back({tag, src, off & ~255ULL});
                    return true;
                };
                auto alloc_vec = [&](const ggml_tensor* t, VitTagSlot& dst) -> bool {
                    if (!t) return true;
                    return alloc_one(VitReusableStep::Source::Weights, wbuf->offset_of(t), dst);
                };
                auto alloc_mat = [&](const ggml_tensor* t, VitTagSlot& wdst, VitTagSlot& qdst) -> bool {
                    if (!t) return true;
                    if (const RepackedTensorInfo* dq = find_vit_dq2(t)) {
                        return alloc_one(VitReusableStep::Source::Weights, dq->w_offset, wdst) &&
                               alloc_one(VitReusableStep::Source::Weights, dq->q_offset, qdst);
                    }
                    const auto src = (t->type == GGML_TYPE_F16)
                                         ? VitReusableStep::Source::HalfPack
                                         : VitReusableStep::Source::Weights;
                    return alloc_one(src, vit_w_off(t), wdst);
                };

                if (!alloc_vec(l.ln1_w, out.ln1_w) || !alloc_vec(l.ln1_b, out.ln1_b)) return false;
                if (l.separate_qkv) {
                    if (!alloc_mat(l.q_w, out.q_w, out.q_q) || !alloc_vec(l.q_b, out.q_b) ||
                        !alloc_mat(l.k_w, out.k_w, out.k_q) || !alloc_vec(l.k_b, out.k_b) ||
                        !alloc_mat(l.v_w, out.v_w, out.v_q) || !alloc_vec(l.v_b, out.v_b)) {
                        return false;
                    }
                } else {
                    if (!alloc_mat(l.qkv_w, out.qkv_w, out.qkv_q) || !alloc_vec(l.qkv_b, out.qkv_b)) {
                        return false;
                    }
                }
                if (l.q_norm_w && l.k_norm_w) {
                    if (!alloc_vec(l.q_norm_w, out.q_norm_w) || !alloc_vec(l.k_norm_w, out.k_norm_w)) {
                        return false;
                    }
                }
                if (!alloc_mat(l.o_w, out.o_w, out.o_q) || !alloc_vec(l.o_b, out.o_b) ||
                    !alloc_vec(l.attn_post_norm_w, out.attn_post_norm_w)) {
                    return false;
                }
                if (!alloc_vec(l.ln2_w, out.ln2_w) || !alloc_vec(l.ln2_b, out.ln2_b)) return false;
                if (l.is_glu_ffn) {
                    if (!alloc_mat(l.ffn_gate_w, out.gate_w, out.gate_q) ||
                        !alloc_vec(l.ffn_gate_b, out.gate_b)) {
                        return false;
                    }
                }
                if (!alloc_mat(l.fc1_w, out.fc1_w, out.fc1_q) || !alloc_vec(l.fc1_b, out.fc1_b) ||
                    !alloc_mat(l.fc2_w, out.fc2_w, out.fc2_q) || !alloc_vec(l.fc2_b, out.fc2_b) ||
                    !alloc_vec(l.ffn_post_norm_w, out.ffn_post_norm_w)) {
                    return false;
                }
                out.active = true;
                return true;
            };

            auto default_static_bindings = [&](bool need_patch, bool need_half, bool need_conv) {
                std::vector<VitReusableStep::TagBinding> b;
                b.push_back({kTagLayerWeights, VitReusableStep::Source::Weights, 0ULL});
                if (need_patch) b.push_back({16u, VitReusableStep::Source::PatchWeight, 0ULL});
                if (need_half && vit_pack.dev_addr != 0) b.push_back({17u, VitReusableStep::Source::HalfPack, 0ULL});
                if (need_conv && conv_w_dev_addr != 0) b.push_back({18u, VitReusableStep::Source::ConvWeight, 0ULL});
                return b;
            };

            if (g.has_patch_embed) {
                MultiCoreCmdBuffer prolog = build_prolog();
                run_plan.steps.push_back({
                    detail::StaticProgram::share(*rt, prolog, ctx.opt_mmap_ion),
                    default_static_bindings(/*need_patch=*/true, /*need_half=*/false, /*need_conv=*/false),
                });
            }

            std::vector<VitLayerTagMap> layer_tags(g.layers.size());
            std::vector<VitReuseKey> layer_keys(g.layers.size());
            std::vector<VitReuseKey> unique_keys;
            bool all_fit_tags = true;
            size_t n_attn_layers = 0;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.is_conv2d_layer) continue;
                ++n_attn_layers;
                if (!assign_layer_tags(l, layer_tags[i])) {
                    all_fit_tags = false;
                    break;
                }
                layer_keys[i] = make_base_key(i, l, /*kind=*/0u);
                layer_keys[i].slot_tag_rem = layer_tags[i].pack_slot_key();
                if (std::find(unique_keys.begin(), unique_keys.end(), layer_keys[i]) == unique_keys.end()) {
                    unique_keys.push_back(layer_keys[i]);
                }
            }

            const bool use_whole_layer =
                all_fit_tags && n_attn_layers > 0 &&
                (unique_keys.size() <= std::max<size_t>(2u, n_attn_layers / 2u));

            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.is_conv2d_layer) {
                    MultiCoreCmdBuffer ccmd = build_vit_block_cmd(layout, i, l, false, true, nullptr);
                    run_plan.steps.push_back({
                        detail::StaticProgram::share(*rt, ccmd, ctx.opt_mmap_ion),
                        default_static_bindings(false, true, true),
                    });
                    continue;
                }

                if (use_whole_layer) {
                    auto prog = find_shared_vit_program(ctx.vit_shared_programs, layer_keys[i]);
                    if (!prog) {
                        MultiCoreCmdBuffer bcmd =
                            build_vit_block_cmd(layout, i, l, false, true, &layer_tags[i]);
                        prog = share_parallel(bcmd);
                        store_shared_vit_program(ctx.vit_shared_programs, layer_keys[i], prog);
                    }
                    run_plan.steps.push_back({std::move(prog), std::move(layer_tags[i].bindings)});
                } else {
                    // Fallback for heterogeneous/misaligned weights or >23 tags:
                    // keep the large O(S^2) VisionAttention StaticProgram 100% shared across layers.
                    MultiCoreCmdBuffer pre_cmd = build_vit_pre_qkv_cmd(layout, l);
                    run_plan.steps.push_back({
                        detail::StaticProgram::share(*rt, pre_cmd, ctx.opt_mmap_ion),
                        default_static_bindings(false, true, false),
                    });

                    VitReuseKey akey = make_base_key(i, l, /*kind=*/1u);
                    std::vector<VitReusableStep::TagBinding> abindings;
                    VitTagSlot qn_slot{}, kn_slot{};
                    if (l.q_norm_w && l.k_norm_w) {
                        const uint64_t qoff = wbuf->offset_of(l.q_norm_w);
                        const uint64_t koff = wbuf->offset_of(l.k_norm_w);
                        qn_slot = {kVitReuseTags[0], static_cast<uint16_t>(qoff & 255ULL)};
                        kn_slot = {kVitReuseTags[1], static_cast<uint16_t>(koff & 255ULL)};
                        abindings.push_back({qn_slot.tag, VitReusableStep::Source::Weights, qoff & ~255ULL});
                        abindings.push_back({kn_slot.tag, VitReusableStep::Source::Weights, koff & ~255ULL});
                        akey.slot_tag_rem[0] = static_cast<uint16_t>((uint16_t(qn_slot.tag) << 8) | qn_slot.rem);
                        akey.slot_tag_rem[1] = static_cast<uint16_t>((uint16_t(kn_slot.tag) << 8) | kn_slot.rem);
                    }
                    auto aprog = find_shared_vit_program(ctx.vit_shared_programs, akey);
                    if (!aprog) {
                        MultiCoreCmdBuffer acmd = build_vit_attn_cmd(
                            layout, i, l,
                            (l.q_norm_w && l.k_norm_w) ? &qn_slot : nullptr,
                            (l.q_norm_w && l.k_norm_w) ? &kn_slot : nullptr);
                        aprog = share_parallel(acmd);
                        store_shared_vit_program(ctx.vit_shared_programs, akey, aprog);
                    }
                    run_plan.steps.push_back({std::move(aprog), std::move(abindings)});

                    MultiCoreCmdBuffer post_cmd = build_vit_post_ffn_cmd(layout, l);
                    run_plan.steps.push_back({
                        detail::StaticProgram::share(*rt, post_cmd, ctx.opt_mmap_ion),
                        default_static_bindings(false, true, false),
                    });
                }
            }

            if (g.has_post_ln || g.has_post_ln2 || g.has_merger || g.has_pool_proj) {
                MultiCoreCmdBuffer tail = build_tail(/*emit_start_barrier=*/true);
                run_plan.steps.push_back({
                    detail::StaticProgram::share(*rt, tail, ctx.opt_mmap_ion),
                    default_static_bindings(false, true, false),
                });
            }

            std::unordered_set<const detail::StaticProgram*> seen;
            size_t unique_bytes = 0;
            for (const auto& s : run_plan.steps) {
                if (s.program && seen.insert(s.program.get()).second) {
                    unique_bytes += s.program->storage.size();
                }
            }
            run_plan.unique_cmd_bytes = unique_bytes;
            built.n_groups = static_cast<uint32_t>(run_plan.steps.size());

            if (ctx.profile || ctx.debug) {
                std::fprintf(stderr,
                             "[cv84x6-vit-plan] S=%u L=%zu mode=%s steps=%zu unique_progs=%zu unique_cmd_bytes=%zu\n",
                             S, g.layers.size(), use_whole_layer ? "reuse_layer" : "reuse_attn_split",
                             run_plan.steps.size(), seen.size(), unique_bytes);
            }
        } else {
            // Small-image / single-layer 1-launch fused fast path (zero extra launches,
            // zero-clone parallel template relocation straight into ION).
            std::vector<MultiCoreCmdBuffer> owned_cmds;
            owned_cmds.reserve(g.layers.size() + 4u);
            std::vector<const MultiCoreCmdBuffer*> ptrs;
            ptrs.reserve(g.layers.size() + 2u);
            std::vector<VitInlinePatchEntry> patches;
            patches.reserve(g.layers.size() + 2u);

            if (g.has_patch_embed) {
                owned_cmds.push_back(build_prolog());
                ptrs.push_back(&owned_cmds.back());
                patches.emplace_back();
            }

            auto is_custom_block = [&](const MatchedVitLayer& l) -> bool {
                return !ctx.opt_vit_template || l.is_rmsnorm || l.is_glu_ffn || l.is_conv2d_layer ||
                       (l.n_kv_heads > 0u && l.n_kv_heads != l.n_heads) ||
                       l.q_norm_w != nullptr || l.has_v_norm || l.rope_split_2d ||
                       l.attn_post_norm_w != nullptr || l.ffn_post_norm_w != nullptr ||
                       l.q_clamp.any() || l.k_clamp.any() || l.v_clamp.any() ||
                       l.o_clamp.any() || l.gate_clamp.any() || l.up_clamp.any() ||
                       l.down_clamp.any() || !vit_dq2.empty();
            };

            bool all_custom = true;
            for (const auto& l : g.layers) {
                if (!is_custom_block(l)) {
                    all_custom = false;
                    break;
                }
            }

            std::vector<std::pair<VitTemplateKey, size_t>> vit_templates;
            if (all_custom && g.layers.size() >= 2u) {
                std::vector<MultiCoreCmdBuffer> layer_cmds(g.layers.size());
                g_thread_pool().parallel_for(g.layers.size(), 1u, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) {
                        const bool need_start = (!g.has_patch_embed && i == 0u);
                        layer_cmds[i] = build_vit_block_cmd(layout, i, g.layers[i], false, need_start);
                    }
                });
                for (auto& lc : layer_cmds) {
                    owned_cmds.push_back(std::move(lc));
                    ptrs.push_back(&owned_cmds.back());
                    patches.emplace_back();
                }
            } else {
                for (size_t i = 0; i < g.layers.size(); ++i) {
                    const auto& l = g.layers[i];
                    const bool need_start = (!g.has_patch_embed && i == 0u);
                    if (is_custom_block(l) || need_start) {
                        owned_cmds.push_back(build_vit_block_cmd(layout, i, l, false, need_start));
                        ptrs.push_back(&owned_cmds.back());
                        patches.emplace_back();
                        continue;
                    }
                    VitTemplateKey tk;
                    tk.ffn_size = l.ffn_size;
                    tk.ln1_eps = l.ln1_eps;
                    tk.ln2_eps = l.ln2_eps;
                    tk.attn_scale = l.attn_scale;
                    tk.has_rope = l.has_rope;
                    tk.separate_qkv = l.separate_qkv;
                    tk.has_ln1_b = (l.ln1_b != nullptr);
                    tk.has_qkv_b = (l.qkv_b != nullptr);
                    tk.has_q_b = (l.q_b != nullptr);
                    tk.has_k_b = (l.k_b != nullptr);
                    tk.has_v_b = (l.v_b != nullptr);
                    tk.has_o_b = (l.o_b != nullptr);
                    tk.has_ln2_b = (l.ln2_b != nullptr);
                    tk.has_fc1_b = (l.fc1_b != nullptr);
                    tk.has_fc2_b = (l.fc2_b != nullptr);
                    tk.fc1_gelu_erf = l.fc1_gelu_erf;
                    tk.qkv_tag = l.qkv_w ? vit_w_tag(l.qkv_w) : 0u;
                    tk.q_tag = l.q_w ? vit_w_tag(l.q_w) : 0u;
                    tk.k_tag = l.k_w ? vit_w_tag(l.k_w) : 0u;
                    tk.v_tag = l.v_w ? vit_w_tag(l.v_w) : 0u;
                    tk.o_tag = vit_w_tag(l.o_w);
                    tk.fc1_tag = vit_w_tag(l.fc1_w);
                    tk.fc2_tag = vit_w_tag(l.fc2_w);
                    tk.off_tmask = (i < layout.layer_tmask_offs.size()) ? layout.layer_tmask_offs[i] : layout.off_tmask;
                    if (i < resolved_chunk_lens.size()) tk.chunk_lens = resolved_chunk_lens[i];

                    size_t tmpl_idx = SIZE_MAX;
                    for (const auto& kv : vit_templates) {
                        if (kv.first == tk) {
                            tmpl_idx = kv.second;
                            break;
                        }
                    }
                    if (tmpl_idx == SIZE_MAX) {
                        owned_cmds.push_back(build_vit_block_cmd(layout, i, l, /*as_template=*/true, false));
                        tmpl_idx = owned_cmds.size() - 1u;
                        vit_templates.emplace_back(tk, tmpl_idx);
                    }
                    ptrs.push_back(&owned_cmds[tmpl_idx]);

                    VitInlinePatchEntry pe;
                    pe.is_template = true;
                    auto set_w = [&](uint32_t slot, uint8_t tag, uint64_t off) {
                        pe.weight_tag[slot] = tag;
                        pe.weight_off[slot] = off;
                    };
                    auto set_b = [&](uint32_t slot, uint8_t tag, uint64_t off) {
                        pe.bias_tag[slot] = tag;
                        pe.bias_off[slot] = off;
                    };
                    set_w(kVitSlotLn1W, kTagLayerWeights, wbuf->offset_of(l.ln1_w));
                    if (l.ln1_b) set_b(kVitSlotLn1B, kTagLayerWeights, wbuf->offset_of(l.ln1_b));
                    if (l.separate_qkv) {
                        set_w(kVitSlotQW, vit_w_tag(l.q_w), vit_w_off(l.q_w));
                        if (l.q_b) set_b(kVitSlotQB, kTagLayerWeights, wbuf->offset_of(l.q_b));
                        set_w(kVitSlotKW, vit_w_tag(l.k_w), vit_w_off(l.k_w));
                        if (l.k_b) set_b(kVitSlotKB, kTagLayerWeights, wbuf->offset_of(l.k_b));
                        set_w(kVitSlotVW, vit_w_tag(l.v_w), vit_w_off(l.v_w));
                        if (l.v_b) set_b(kVitSlotVB, kTagLayerWeights, wbuf->offset_of(l.v_b));
                    } else {
                        set_w(kVitSlotQkvW, vit_w_tag(l.qkv_w), vit_w_off(l.qkv_w));
                        if (l.qkv_b) set_b(kVitSlotQkvB, kTagLayerWeights, wbuf->offset_of(l.qkv_b));
                    }
                    set_w(kVitSlotOW, vit_w_tag(l.o_w), vit_w_off(l.o_w));
                    if (l.o_b) set_b(kVitSlotOB, kTagLayerWeights, wbuf->offset_of(l.o_b));
                    set_w(kVitSlotLn2W, kTagLayerWeights, wbuf->offset_of(l.ln2_w));
                    if (l.ln2_b) set_b(kVitSlotLn2B, kTagLayerWeights, wbuf->offset_of(l.ln2_b));
                    set_w(kVitSlotFc1W, vit_w_tag(l.fc1_w), vit_w_off(l.fc1_w));
                    if (l.fc1_b) set_b(kVitSlotFc1B, kTagLayerWeights, wbuf->offset_of(l.fc1_b));
                    set_w(kVitSlotFc2W, vit_w_tag(l.fc2_w), vit_w_off(l.fc2_w));
                    if (l.fc2_b) set_b(kVitSlotFc2B, kTagLayerWeights, wbuf->offset_of(l.fc2_b));
                    patches.push_back(pe);
                }
            }

            if (g.has_post_ln || g.has_post_ln2 || g.has_merger || g.has_pool_proj) {
                owned_cmds.push_back(build_tail(/*emit_start_barrier=*/false));
                ptrs.push_back(&owned_cmds.back());
                patches.emplace_back();
            }

            built.cmd = detail::StaticProgram::upload_groups(
                *rt, ptrs, ctx.opt_mmap_ion, g_thread_pool(),
                [&](size_t gi, const CoreCmdStream& core, uint8_t* gdma) {
                    const auto& pe = patches[gi];
                    if (!pe.is_template) return;
                    for (const auto& s : core.patch_slots()) {
                        if (s.slot_id == 0u || s.slot_id >= pe.weight_tag.size()) continue;
                        if (s.role == PatchRole::Weight && pe.weight_tag[s.slot_id] != 0u) {
                            detail::bind_dma(core, gdma, s, pe.weight_tag[s.slot_id], pe.weight_off[s.slot_id]);
                        } else if (s.role == PatchRole::Bias && pe.bias_tag[s.slot_id] != 0u) {
                            detail::bind_dma(core, gdma, s, pe.bias_tag[s.slot_id], pe.bias_off[s.slot_id]);
                        }
                    }
                });
            built.n_groups = static_cast<uint32_t>(ptrs.size());
            run_plan.unique_cmd_bytes = built.cmd.storage.size();

            if (ctx.profile || ctx.debug) {
                std::fprintf(stderr,
                             "[cv84x6-vit-plan] S=%u L=%zu mode=inline_1launch groups=%zu unique_cmd_bytes=%zu\n",
                             S, g.layers.size(), ptrs.size(), run_plan.unique_cmd_bytes);
            }
        }

        auto ins = ctx.vit_plans.emplace(vit_key, std::move(built));
        auto rins = ctx.vit_run_plans.emplace(vit_key, std::move(run_plan));
        ctx.vit_lru.push_back(vit_key);
        vplan = &ins.first->second;
        vrun = &rins.first->second;
    } else {
        vplan = &vit_it->second;
        auto rit = ctx.vit_run_plans.find(vit_key);
        vrun = (rit != ctx.vit_run_plans.end()) ? &rit->second : nullptr;
        ctx.stats.plan_cache_hits++;
    }

    if (vrun != nullptr) {
        ensure_shared_vit_ion(*rt, ctx.vit_act_ion, vrun->act_bytes, ctx.opt_mmap_ion);
        ensure_shared_vit_ion(*rt, ctx.vit_dyn_ion, vrun->dyn_bytes, ctx.opt_mmap_ion);
        ensure_shared_vit_ion(*rt, ctx.vit_out_ion, vrun->out_bytes, ctx.opt_mmap_ion);
        act_ion = &ctx.vit_act_ion;
        dyn_ion = &ctx.vit_dyn_ion;
        out_ion = &ctx.vit_out_ion;
    } else {
        act_ion = &vplan->act_ion;
        dyn_ion = &vplan->dyn_ion;
        out_ion = &vplan->out_ion;
    }
}

} // namespace cv84x6::backend
