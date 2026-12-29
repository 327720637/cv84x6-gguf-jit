#include "vision_request.hpp"
#include "workers.hpp"

namespace cv84x6::backend {

namespace {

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
               o_tag == o.o_tag && fc1_tag == o.fc1_tag && fc2_tag == o.fc2_tag;
    }
};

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
    layout.off_patch_in = g.has_patch_embed ? alloc_bf16(static_cast<uint64_t>(S) * patch_k) : 0ULL;
    layout.off_pos_res = (g.has_patch_embed && g.pos_embd) ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
    layout.off_hidden = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_norm = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_clamp_tmp = any_clamp_or_post ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
    layout.off_qkv = alloc_bf16(static_cast<uint64_t>(S) * 3u * H);
    layout.off_k_rot = alloc_bf16(static_cast<uint64_t>(n_heads) * layout.s_pad * D);
    layout.off_v_pad = alloc_bf16(static_cast<uint64_t>(n_heads) * layout.s_pad * D);
    layout.off_attn_out = alloc_bf16(static_cast<uint64_t>(S) * H);
    layout.off_ffn_h = alloc_bf16(static_cast<uint64_t>(S) * ffn);
    layout.off_ffn_up = any_glu_ffn ? alloc_bf16(static_cast<uint64_t>(S) * ffn) : 0ULL;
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
    layout.off_tmask = alloc_f32(layout.b_kv);
    layout.dyn_total = align_up_sz(static_cast<size_t>(dcur), 4096u);
    return layout;
}

void VitRequest::lookup_plan() {
    const uint64_t vit_key = g.structural_hash ^ (static_cast<uint64_t>(S) * 0x9e3779b97f4a7c15ULL);
    auto vit_it = ctx.vit_plans.find(vit_key);
    if (vit_it == ctx.vit_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vit_plans.size() >= BackendContext::kMaxVitPlans && !ctx.vit_lru.empty()) {
            uint64_t ev = ctx.vit_lru.front();
            ctx.vit_lru.pop_front();
            ctx.vit_plans.erase(ev);
        }

        const VitLayout layout = scratch_layout();

        // Emit optional Patch-Embed + all ViT blocks (1-template + PatchTable!) + optional post_ln & merger
        std::vector<MultiCoreCmdBuffer> cmds;
        cmds.reserve(g.layers.size() + (g.has_patch_embed ? 2u : 1u));

        if (g.has_patch_embed) {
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
            cmds.push_back(std::move(prolog));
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

        if (all_custom && g.layers.size() >= 2u) {
            // Parallelize non-template block JIT compilation across worker threads!
            std::vector<MultiCoreCmdBuffer> layer_cmds(g.layers.size());
            g_thread_pool().parallel_for(g.layers.size(), 1u, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    const bool need_start = (!g.has_patch_embed && i == 0u);
                    layer_cmds[i] = build_vit_block_cmd(layout, i, g.layers[i], /*as_template=*/false, need_start);
                }
            });
            for (auto& lc : layer_cmds) cmds.push_back(std::move(lc));
        } else {
            std::vector<std::pair<VitTemplateKey, MultiCoreCmdBuffer>> vit_templates;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                const bool need_start = (!g.has_patch_embed && i == 0u);
                if (is_custom_block(l)) {
                    cmds.push_back(build_vit_block_cmd(layout, i, l, /*as_template=*/false, need_start));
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

                if (need_start) {
                    cmds.push_back(build_vit_block_cmd(layout, i, l, /*as_template=*/false, /*emit_start_barrier=*/true));
                    continue;
                }
                const MultiCoreCmdBuffer* tmpl = nullptr;
                for (const auto& kv : vit_templates) {
                    if (kv.first == tk) {
                        tmpl = &kv.second;
                        break;
                    }
                }
                if (!tmpl) {
                    vit_templates.emplace_back(tk, build_vit_block_cmd(layout, i, l, /*as_template=*/true, /*emit_start_barrier=*/false));
                    tmpl = &vit_templates.back().second;
                }
                MultiCoreCmdBuffer cmd = *tmpl;
                cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, wbuf->offset_of(l.ln1_w), kVitSlotLn1W);
                if (l.ln1_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.ln1_b), kVitSlotLn1B);
                if (l.separate_qkv) {
                    cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.q_w), vit_w_off(l.q_w), kVitSlotQW);
                    if (l.q_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.q_b), kVitSlotQB);
                    cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.k_w), vit_w_off(l.k_w), kVitSlotKW);
                    if (l.k_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.k_b), kVitSlotKB);
                    cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.v_w), vit_w_off(l.v_w), kVitSlotVW);
                    if (l.v_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.v_b), kVitSlotVB);
                } else {
                    cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.qkv_w), vit_w_off(l.qkv_w), kVitSlotQkvW);
                    if (l.qkv_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.qkv_b), kVitSlotQkvB);
                }
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.o_w), vit_w_off(l.o_w), kVitSlotOW);
                if (l.o_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.o_b), kVitSlotOB);
                cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, wbuf->offset_of(l.ln2_w), kVitSlotLn2W);
                if (l.ln2_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.ln2_b), kVitSlotLn2B);
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.fc1_w), vit_w_off(l.fc1_w), kVitSlotFc1W);
                if (l.fc1_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.fc1_b), kVitSlotFc1B);
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.fc2_w), vit_w_off(l.fc2_w), kVitSlotFc2W);
                if (l.fc2_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.fc2_b), kVitSlotFc2B);
                cmds.push_back(std::move(cmd));
            }
        }

        // Optional Post-LN + 2x2 Spatial Merger OR Spatial AvgPool2D + RMSNorm + Projection tail
        if (g.has_post_ln || g.has_merger || g.has_pool_proj) {
            MultiCoreCmdBuffer tail(rt->topology());
            uint16_t tmsg = 0x19;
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
            if (g.has_merger) {
                if (g.merger_interleave_2x2) {
                    // Permute raster-scan [gh, gw, H] -> 2x2 block-interleaved [gh/2, gw/2, 4*H] on NPU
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
            cmds.push_back(std::move(tail));
        }

        std::vector<const MultiCoreCmdBuffer*> ptrs;
        ptrs.reserve(cmds.size());
        for (const auto& c : cmds) ptrs.push_back(&c);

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
        built.act_out_off = g.has_post_ln ? layout.off_norm : layout.off_hidden;
        built.dyn_cos_off = layout.off_cos;
        built.dyn_sin_off = layout.off_sin;
        built.dyn_tmask_off = layout.off_tmask;
        built.act_ion = rt->alloc_ion(layout.act_total);
        built.dyn_ion = rt->alloc_ion(layout.dyn_total);
        built.out_ion = rt->alloc_ion(static_cast<size_t>(out_tokens) * out_dim * sizeof(uint16_t));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.dyn_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, ptrs, ctx.opt_mmap_ion);
        built.n_groups = static_cast<uint32_t>(ptrs.size());
        auto ins = ctx.vit_plans.emplace(vit_key, std::move(built));
        ctx.vit_lru.push_back(vit_key);
        vplan = &ins.first->second;
    } else {
        vplan = &vit_it->second;
        ctx.stats.plan_cache_hits++;
    }
}

} // namespace cv84x6::backend
