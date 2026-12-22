#include "vision.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "workers.hpp"
#include "bf16_neon.hpp"
#include "cv84x6/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

ggml_status execute_matched_vit_graph(BackendContext& ctx,
                                           const MatchedVitGraph& g) {
    const bool prof = ctx.profile;
    auto tp_vplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    auto layer_first_w = [](const MatchedVitLayer& l) -> const ggml_tensor* {
        return l.separate_qkv ? l.q_w : l.qkv_w;
    };
    const ggml_tensor* ref_w = layer_first_w(g.layers[0]);
    if (!ref_w) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(ref_w->buffer);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& l : g.layers) {
        const ggml_tensor* fw = layer_first_w(l);
        if (!fw || fw->buffer != ref_w->buffer) return GGML_STATUS_FAILED;
    }

    const uint32_t S = g.n_patches;
    const uint32_t H = g.hidden_size;
    const uint32_t D = g.layers[0].head_dim;
    const uint32_t n_heads = g.layers[0].n_heads;
    const uint32_t ffn = g.layers[0].ffn_size;
    const uint32_t out_tokens = g.has_merger ? (S / g.merge_factor) : S;
    const uint32_t out_dim = g.has_merger ? g.projection_dim : H;
    const uint32_t patch_k = g.has_patch_embed ? (3u * g.patch_size * g.patch_size) : 0u;

    if (g.has_patch_embed && g.patch_bias != nullptr) {
        if (g.patch_bias->buffer != ref_w->buffer ||
            g.patch_bias->type != GGML_TYPE_F32) {
            return GGML_STATUS_FAILED;
        }
    }

    // Pre-pack fused BF16 patch conv weights [H, 3*P*P] on ION (Tag 16) once per model
    // NOTE: fetch_tensor_as_f32_flat() calls read_tensor_to_host() which locks wbuf->mu;
    // NEVER hold wbuf->mu across fetch_tensor_as_f32_flat() to avoid self-deadlock.
    uint64_t patch_w_dev_addr = 0;
    if (g.has_patch_embed) {
        const uint64_t pw_key = reinterpret_cast<uintptr_t>(g.patch_embd_0->data) ^
                                (g.patch_embd_1 ? (reinterpret_cast<uintptr_t>(g.patch_embd_1->data) * 0x9e3779b97f4a7c15ULL) : 0ULL);
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto it = wbuf->vit_patch_weights.find(pw_key);
            if (it != wbuf->vit_patch_weights.end()) {
                patch_w_dev_addr = it->second.device_addr();
                found = true;
            }
        }
        if (!found) {
            const size_t n_elems = static_cast<size_t>(H) * patch_k;
            auto w0_f32 = fetch_tensor_as_f32_flat(g.patch_embd_0);
            std::vector<float> w_sum = std::move(w0_f32);
            if (g.patch_embd_1 != nullptr) {
                auto w1_f32 = fetch_tensor_as_f32_flat(g.patch_embd_1);
                for (size_t i = 0; i < n_elems && i < w1_f32.size(); ++i) {
                    w_sum[i] += w1_f32[i];
                }
            }
            std::vector<uint16_t> w_bf16(n_elems);
            f32_to_bf16_vec(w_sum.data(), w_bf16.data(), n_elems);
            IonBuffer pib = rt->alloc_ion(n_elems * sizeof(uint16_t));
            pib.upload(w_bf16.data(), n_elems * sizeof(uint16_t), 0);
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto [it, inserted] = wbuf->vit_patch_weights.try_emplace(pw_key, std::move(pib));
            patch_w_dev_addr = it->second.device_addr();
        }
    }

    // Only the command plan depends on S. Reuse the converted F16 weights
    // (tag 17) across all resolutions of this model, including fresh views.
    std::vector<HalfProjection> vit_parts;
    std::unordered_map<uint64_t, size_t> vit_indices;
    auto add_projection = [&](const ggml_tensor* t) {
        if (!t || t->buffer != ref_w->buffer ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) return false;
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        if (t->ne[0] > UINT32_MAX || t->ne[1] > UINT32_MAX) return false;
        const uint64_t dest = vit_parts.empty() ? 0 : align_up_sz(vit_parts.back().end(false), 256u);
        const auto [it, inserted] = vit_indices.emplace(src, vit_parts.size());
        if (inserted)
            vit_parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        else {
            const auto& prior = vit_parts[it->second];
            if (prior.width != t->ne[0] || prior.rows != t->ne[1]) return false;
        }
        return true;
    };
    for (const auto& l : g.layers) {
        if (l.separate_qkv) {
            if (!add_projection(l.q_w) || !add_projection(l.k_w) || !add_projection(l.v_w))
                return GGML_STATUS_FAILED;
        } else {
            if (!add_projection(l.qkv_w)) return GGML_STATUS_FAILED;
        }
        if (l.is_glu_ffn && !add_projection(l.ffn_gate_w)) return GGML_STATUS_FAILED;
        if (!add_projection(l.o_w) || !add_projection(l.fc1_w) || !add_projection(l.fc2_w))
            return GGML_STATUS_FAILED;
    }
    if (g.has_merger && (!add_projection(g.mm0_w) || !add_projection(g.mm1_w)))
        return GGML_STATUS_FAILED;
    std::shared_ptr<IonBuffer> vit_pack;
    if (!vit_parts.empty())
        vit_pack = wbuf->pack_half(*rt, vit_parts, false, ctx.opt_mmap_ion);
    auto vit_w_tag = [](const ggml_tensor* t) -> uint8_t {
        return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights;
    };
    auto vit_w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? vit_parts[vit_indices.at(src)].dest : src;
    };

    const uint64_t vit_key = g.structural_hash ^ (static_cast<uint64_t>(S) * 0x9e3779b97f4a7c15ULL);
    CachedVitPlan* vplan = nullptr;
    auto vit_it = ctx.vit_plans.find(vit_key);
    if (vit_it == ctx.vit_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vit_plans.size() >= BackendContext::kMaxVitPlans && !ctx.vit_lru.empty()) {
            uint64_t ev = ctx.vit_lru.front();
            ctx.vit_lru.pop_front();
            ctx.vit_plans.erase(ev);
        }
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, D, s_pad, b_kv);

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
        const uint64_t off_patch_in = g.has_patch_embed ? alloc_bf16(static_cast<uint64_t>(S) * patch_k) : 0ULL;
        const uint64_t off_pos_res = (g.has_patch_embed && g.pos_embd) ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_clamp_tmp = any_clamp_or_post ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(S) * 3u * H);
        const uint64_t off_k_rot = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_v_pad = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_ffn_h = alloc_bf16(static_cast<uint64_t>(S) * ffn);
        const uint64_t off_ffn_up = any_glu_ffn ? alloc_bf16(static_cast<uint64_t>(S) * ffn) : 0ULL;
        const uint64_t off_merge_h = g.has_merger
                                         ? alloc_bf16(static_cast<uint64_t>(out_tokens) * static_cast<uint32_t>(g.mm0_w->ne[1]))
                                         : 0ULL;
        const uint64_t act_total = cur;

        uint64_t dcur = 0;
        auto alloc_f32 = [&](uint64_t elems) {
            uint64_t off = dcur;
            dcur += align_up_sz(static_cast<size_t>(elems * 4ULL), 256u);
            return off;
        };
        const uint64_t off_cos = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_sin = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_tmask = alloc_f32(b_kv);
        const uint64_t dyn_total = align_up_sz(static_cast<size_t>(dcur), 4096u);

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
            pm.offset_input = off_patch_in;
            pm.tag_output = kTagActNeuron;
            pm.offset_output = off_hidden;
            pm.tag_weight = 16u;
            pm.offset_weight = 0;
            pm.has_bias = (g.patch_bias != nullptr);
            pm.tag_bias = kTagLayerWeights;
            pm.offset_bias = g.patch_bias ? wbuf->offset_of(g.patch_bias) : 0ULL;
            pm.fuse_residual = (g.pos_embd != nullptr);
            pm.tag_residual = kTagActNeuron;
            pm.offset_residual = off_pos_res;
            pm.emit_barriers = false;
            emit_bf16_matmul_4core(prolog, pm);
            prolog.emit_all_cores_barrier(0x19);
            prolog.finalize();
            cmds.push_back(std::move(prolog));
        }

        constexpr uint32_t kVitSlotLn1W = 1u;
        constexpr uint32_t kVitSlotLn1B = 2u;
        constexpr uint32_t kVitSlotQkvW = 3u;
        constexpr uint32_t kVitSlotQkvB = 4u;
        constexpr uint32_t kVitSlotOW   = 5u;
        constexpr uint32_t kVitSlotOB   = 6u;
        constexpr uint32_t kVitSlotLn2W = 7u;
        constexpr uint32_t kVitSlotLn2B = 8u;
        constexpr uint32_t kVitSlotFc1W = 9u;
        constexpr uint32_t kVitSlotFc1B = 10u;
        constexpr uint32_t kVitSlotFc2W = 11u;
        constexpr uint32_t kVitSlotFc2B = 12u;
        constexpr uint32_t kVitSlotQW   = 13u;
        constexpr uint32_t kVitSlotQB   = 14u;
        constexpr uint32_t kVitSlotKW   = 15u;
        constexpr uint32_t kVitSlotKB   = 16u;
        constexpr uint32_t kVitSlotVW   = 17u;
        constexpr uint32_t kVitSlotVB   = 18u;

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
        std::vector<std::pair<VitTemplateKey, MultiCoreCmdBuffer>> vit_templates;

        auto build_vit_block_cmd = [&](const MatchedVitLayer& l, bool as_template, bool emit_start_barrier) -> MultiCoreCmdBuffer {
            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t msg = 0x18;
            auto next_msg = [&]() -> uint16_t {
                uint16_t m = msg;
                msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
                return m;
            };
            if (emit_start_barrier) {
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 1. Pre-Attention Norm (LayerNorm or RMSNorm): hidden -> norm
            if (l.is_rmsnorm) {
                RmsNormConfig rn;
                rn.M = S;
                rn.hidden = H;
                rn.eps = l.ln1_eps;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                rn.patch_slot_id = kVitSlotLn1W;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln1_eps;
                ln.has_bias = (l.ln1_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = (as_template || !l.ln1_b) ? 0ULL : wbuf->offset_of(l.ln1_b);
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
                ln.patch_slot_id = kVitSlotLn1W;
                ln.bias_slot_id = kVitSlotLn1B;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            auto emit_in_clamp = [&](uint64_t src_off, uint64_t dst_off, uint32_t dim, const MatchedVitClamp& cl) -> uint64_t {
                if (!cl.has_in) return src_off;
                ClampConfig cc;
                cc.M = S;
                cc.N = dim;
                cc.min_val = cl.in_min;
                cc.max_val = cl.in_max;
                cc.tag_input = kTagActNeuron;
                cc.offset_input = src_off;
                cc.tag_output = kTagActNeuron;
                cc.offset_output = dst_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = next_msg();
                emit_clamp_4core(cmd, cc);
                return dst_off;
            };

            // 2. QKV BF16 MatMul + optional Clamp/Bias: norm -> qkv (fused [S, 3H] or planar [3, S, H])
            if (l.separate_qkv) {
                const uint64_t plane_bytes = static_cast<uint64_t>(S) * H * 2ULL;
                const ggml_tensor* ws[3] = {l.q_w, l.k_w, l.v_w};
                const ggml_tensor* bs[3] = {l.q_b, l.k_b, l.v_b};
                const MatchedVitClamp cs[3] = {l.q_clamp, l.k_clamp, l.v_clamp};
                const uint32_t wslots[3] = {kVitSlotQW, kVitSlotKW, kVitSlotVW};
                const uint32_t bslots[3] = {kVitSlotQB, kVitSlotKB, kVitSlotVB};
                for (int p = 0; p < 3; ++p) {
                    uint64_t in_off = emit_in_clamp(off_norm, off_clamp_tmp, H, cs[p]);
                    Bf16MatMulConfig mm;
                    mm.M = S;
                    mm.K = H;
                    mm.N = H;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = in_off;
                    mm.tag_output = kTagActNeuron;
                    mm.offset_output = off_qkv + static_cast<uint64_t>(p) * plane_bytes;
                    mm.tag_weight = vit_w_tag(ws[p]);
                    mm.offset_weight = as_template ? 0ULL : vit_w_off(ws[p]);
                    mm.has_bias = (bs[p] != nullptr);
                    mm.tag_bias = kTagLayerWeights;
                    mm.offset_bias = (as_template || !bs[p]) ? 0ULL : wbuf->offset_of(bs[p]);
                    mm.has_out_clamp = cs[p].has_out;
                    mm.out_clamp_min = cs[p].out_min;
                    mm.out_clamp_max = cs[p].out_max;
                    mm.patch_slot_id = wslots[p];
                    mm.bias_slot_id = bslots[p];
                    mm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mm);
                    if (cs[p].has_in && p < 2) {
                        cmd.emit_all_cores_barrier(next_msg());
                    }
                }
                cmd.emit_all_cores_barrier(next_msg());
            } else {
                uint64_t in_off = emit_in_clamp(off_norm, off_clamp_tmp, H, l.q_clamp);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = 3u * H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_qkv;
                mm.tag_weight = vit_w_tag(l.qkv_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.qkv_w);
                mm.has_bias = (l.qkv_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.qkv_b) ? 0ULL : wbuf->offset_of(l.qkv_b);
                mm.has_out_clamp = l.q_clamp.has_out;
                mm.out_clamp_min = l.q_clamp.out_min;
                mm.out_clamp_max = l.q_clamp.out_max;
                mm.patch_slot_id = kVitSlotQkvW;
                mm.bias_slot_id = kVitSlotQkvB;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 3. Optional Q/K/V-Norm + 2D Vision RoPE + Bidirectional FlashAttention: qkv -> attn_out
            {
                VisionAttentionConfig va;
                va.S = S;
                va.S_kv = S;
                va.n_heads = n_heads;
                va.head_dim = D;
                va.apply_rope = l.has_rope;
                va.rope_split_2d = l.rope_split_2d;
                va.qkv_planar = l.separate_qkv;
                va.attn_scale = l.attn_scale;
                va.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
                va.has_v_norm = l.has_v_norm;
                va.rms_eps = l.q_norm_w ? l.q_norm_eps : l.v_norm_eps;
                va.tag_qk_norm_w = kTagLayerWeights;
                va.offset_q_norm_w = (as_template || !l.q_norm_w) ? 0ULL : wbuf->offset_of(l.q_norm_w);
                va.offset_k_norm_w = (as_template || !l.k_norm_w) ? 0ULL : wbuf->offset_of(l.k_norm_w);
                va.tag_act = kTagActNeuron;
                va.offset_qkv = off_qkv;
                va.offset_k_rot = off_k_rot;
                va.offset_v_pad = off_v_pad;
                va.offset_out = off_attn_out;
                va.tag_rope_mask = kTagRopeMask;
                va.offset_rope_cos = off_cos;
                va.offset_rope_sin = off_sin;
                va.offset_tail_mask = off_tmask;
                va.emit_end_barrier = true;
                va.barrier_msg_id = next_msg();
                emit_vision_attention_4core(cmd, va);
            }

            // 4. O-proj BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
            {
                uint64_t o_in_off = emit_in_clamp(off_attn_out, off_clamp_tmp, H, l.o_clamp);
                const bool post_attn = (l.attn_post_norm_w != nullptr);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = o_in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = post_attn ? off_norm : off_hidden;
                mm.tag_weight = vit_w_tag(l.o_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.o_w);
                mm.has_bias = (l.o_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.o_b) ? 0ULL : wbuf->offset_of(l.o_b);
                mm.has_out_clamp = l.o_clamp.has_out;
                mm.out_clamp_min = l.o_clamp.out_min;
                mm.out_clamp_max = l.o_clamp.out_max;
                mm.fuse_residual = !post_attn;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.patch_slot_id = kVitSlotOW;
                mm.bias_slot_id = kVitSlotOB;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
                if (post_attn) {
                    RmsNormConfig pn;
                    pn.M = S;
                    pn.hidden = H;
                    pn.eps = l.attn_post_norm_eps;
                    pn.tag_input = kTagActNeuron;
                    pn.offset_input = off_norm;
                    pn.tag_weight = kTagLayerWeights;
                    pn.offset_weight = wbuf->offset_of(l.attn_post_norm_w);
                    pn.tag_output = kTagActNeuron;
                    pn.offset_output = off_clamp_tmp;
                    pn.weight_role = PatchRole::None;
                    pn.emit_end_barrier = true;
                    pn.barrier_msg_id = next_msg();
                    emit_rmsnorm_4core(cmd, pn);

                    ResidualAddConfig ra;
                    ra.M = S;
                    ra.hidden = H;
                    ra.tag_a = kTagActNeuron;
                    ra.offset_a = off_hidden;
                    ra.tag_b = kTagActNeuron;
                    ra.offset_b = off_clamp_tmp;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_output = off_hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = next_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            }

            // 5. Pre-FFN Norm (LayerNorm or RMSNorm): hidden -> norm
            if (l.is_rmsnorm) {
                RmsNormConfig rn;
                rn.M = S;
                rn.hidden = H;
                rn.eps = l.ln2_eps;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                rn.patch_slot_id = kVitSlotLn2W;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln2_eps;
                ln.has_bias = (l.ln2_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = (as_template || !l.ln2_b) ? 0ULL : wbuf->offset_of(l.ln2_b);
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
                ln.patch_slot_id = kVitSlotLn2W;
                ln.bias_slot_id = kVitSlotLn2B;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            // 6. FFN Expansion (2-layer MLP or Gated GLU): norm -> ffn_h
            if (l.is_glu_ffn) {
                uint64_t g_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.gate_clamp);
                Bf16MatMulConfig mg;
                mg.M = S;
                mg.K = H;
                mg.N = l.ffn_size;
                mg.tag_input = kTagActNeuron;
                mg.offset_input = g_in;
                mg.tag_output = kTagActNeuron;
                mg.offset_output = off_ffn_h;
                mg.tag_weight = vit_w_tag(l.ffn_gate_w);
                mg.offset_weight = vit_w_off(l.ffn_gate_w);
                mg.has_bias = (l.ffn_gate_b != nullptr);
                mg.tag_bias = kTagLayerWeights;
                mg.offset_bias = l.ffn_gate_b ? wbuf->offset_of(l.ffn_gate_b) : 0ULL;
                mg.has_out_clamp = l.gate_clamp.has_out;
                mg.out_clamp_min = l.gate_clamp.out_min;
                mg.out_clamp_max = l.gate_clamp.out_max;
                mg.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mg);
                if (l.up_clamp.has_in) cmd.emit_all_cores_barrier(next_msg());

                uint64_t u_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.up_clamp);
                Bf16MatMulConfig mu;
                mu.M = S;
                mu.K = H;
                mu.N = l.ffn_size;
                mu.tag_input = kTagActNeuron;
                mu.offset_input = u_in;
                mu.tag_output = kTagActNeuron;
                mu.offset_output = off_ffn_up;
                mu.tag_weight = vit_w_tag(l.fc1_w);
                mu.offset_weight = vit_w_off(l.fc1_w);
                mu.has_bias = (l.fc1_b != nullptr);
                mu.tag_bias = kTagLayerWeights;
                mu.offset_bias = l.fc1_b ? wbuf->offset_of(l.fc1_b) : 0ULL;
                mu.has_out_clamp = l.up_clamp.has_out;
                mu.out_clamp_min = l.up_clamp.out_min;
                mu.out_clamp_max = l.up_clamp.out_max;
                mu.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mu);
                cmd.emit_all_cores_barrier(next_msg());

                SwiGluConfig sg;
                sg.M = S;
                sg.ffn_size = l.ffn_size;
                sg.act = l.ffn_glu_act;
                sg.tag_gate = kTagActNeuron;
                sg.offset_gate = off_ffn_h;
                sg.tag_up = kTagActNeuron;
                sg.offset_up = off_ffn_up;
                sg.tag_output = kTagActNeuron;
                sg.offset_output = off_ffn_h;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = next_msg();
                emit_swiglu_4core(cmd, sg);
            } else {
                uint64_t u_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.up_clamp);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = l.ffn_size;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = u_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_ffn_h;
                mm.tag_weight = vit_w_tag(l.fc1_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc1_w);
                mm.has_bias = (l.fc1_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.fc1_b) ? 0ULL : wbuf->offset_of(l.fc1_b);
                mm.post_act = l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                mm.has_out_clamp = l.up_clamp.has_out;
                mm.out_clamp_min = l.up_clamp.out_min;
                mm.out_clamp_max = l.up_clamp.out_max;
                mm.patch_slot_id = kVitSlotFc1W;
                mm.bias_slot_id = kVitSlotFc1B;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 7. FC2/Down BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
            {
                uint64_t d_in = l.down_clamp.has_in
                                    ? emit_in_clamp(off_ffn_h, l.is_glu_ffn ? off_ffn_up : off_ffn_h, l.ffn_size, l.down_clamp)
                                    : off_ffn_h;
                const bool post_ffn = (l.ffn_post_norm_w != nullptr);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = l.ffn_size;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = d_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = post_ffn ? off_norm : off_hidden;
                mm.tag_weight = vit_w_tag(l.fc2_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc2_w);
                mm.has_bias = (l.fc2_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.fc2_b) ? 0ULL : wbuf->offset_of(l.fc2_b);
                mm.has_out_clamp = l.down_clamp.has_out;
                mm.out_clamp_min = l.down_clamp.out_min;
                mm.out_clamp_max = l.down_clamp.out_max;
                mm.fuse_residual = !post_ffn;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.patch_slot_id = kVitSlotFc2W;
                mm.bias_slot_id = kVitSlotFc2B;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
                if (post_ffn) {
                    RmsNormConfig pn;
                    pn.M = S;
                    pn.hidden = H;
                    pn.eps = l.ffn_post_norm_eps;
                    pn.tag_input = kTagActNeuron;
                    pn.offset_input = off_norm;
                    pn.tag_weight = kTagLayerWeights;
                    pn.offset_weight = wbuf->offset_of(l.ffn_post_norm_w);
                    pn.tag_output = kTagActNeuron;
                    pn.offset_output = off_clamp_tmp;
                    pn.weight_role = PatchRole::None;
                    pn.emit_end_barrier = true;
                    pn.barrier_msg_id = next_msg();
                    emit_rmsnorm_4core(cmd, pn);

                    ResidualAddConfig ra;
                    ra.M = S;
                    ra.hidden = H;
                    ra.tag_a = kTagActNeuron;
                    ra.offset_a = off_hidden;
                    ra.tag_b = kTagActNeuron;
                    ra.offset_b = off_clamp_tmp;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_output = off_hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = next_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            }

            cmd.finalize();
            return cmd;
        };

        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& l = g.layers[i];
            const bool need_start = (!g.has_patch_embed && i == 0u);
            const bool custom_block = l.is_rmsnorm || l.is_glu_ffn || l.q_norm_w != nullptr ||
                                      l.has_v_norm || l.rope_split_2d ||
                                      l.attn_post_norm_w != nullptr || l.ffn_post_norm_w != nullptr ||
                                      l.q_clamp.any() || l.k_clamp.any() || l.v_clamp.any() ||
                                      l.o_clamp.any() || l.gate_clamp.any() || l.up_clamp.any() ||
                                      l.down_clamp.any();
            if (!ctx.opt_vit_template || custom_block) {
                cmds.push_back(build_vit_block_cmd(l, /*as_template=*/false, need_start));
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
                cmds.push_back(build_vit_block_cmd(l, /*as_template=*/false, /*emit_start_barrier=*/true));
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
                vit_templates.emplace_back(tk, build_vit_block_cmd(l, /*as_template=*/true, /*emit_start_barrier=*/false));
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

        // Optional Post-LN + 2x2 Spatial Merger group (previous ViT block ended with all-cores barrier)
        if (g.has_post_ln || g.has_merger) {
            MultiCoreCmdBuffer tail(rt->topology());
            uint64_t cur_off = off_hidden;
            if (g.has_post_ln) {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = g.post_ln_eps;
                ln.has_bias = (g.post_ln_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(g.post_ln_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = g.post_ln_b ? wbuf->offset_of(g.post_ln_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = 0x19;
                emit_layernorm_4core(tail, ln);
                cur_off = off_norm;
            }
            if (g.has_merger) {
                const uint32_t merge_in_dim = H * g.merge_factor;
                const uint32_t merge_mid_dim = static_cast<uint32_t>(g.mm0_w->ne[1]);
                Bf16MatMulConfig m0;
                m0.M = out_tokens;
                m0.K = merge_in_dim;
                m0.N = merge_mid_dim;
                m0.tag_input = kTagActNeuron;
                m0.offset_input = cur_off;
                m0.tag_output = kTagActNeuron;
                m0.offset_output = off_merge_h;
                m0.tag_weight = vit_w_tag(g.mm0_w);
                m0.offset_weight = vit_w_off(g.mm0_w);
                m0.has_bias = (g.mm0_b != nullptr);
                m0.tag_bias = kTagLayerWeights;
                m0.offset_bias = g.mm0_b ? wbuf->offset_of(g.mm0_b) : 0ULL;
                m0.post_act = g.mm0_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                m0.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m0);
                tail.emit_all_cores_barrier(0x1A);

                Bf16MatMulConfig m1;
                m1.M = out_tokens;
                m1.K = merge_mid_dim;
                m1.N = g.projection_dim;
                m1.tag_input = kTagActNeuron;
                m1.offset_input = off_merge_h;
                m1.tag_output = kTagLogitsOut;
                m1.offset_output = 0;
                m1.tag_weight = vit_w_tag(g.mm1_w);
                m1.offset_weight = vit_w_off(g.mm1_w);
                m1.has_bias = (g.mm1_b != nullptr);
                m1.tag_bias = kTagLayerWeights;
                m1.offset_bias = g.mm1_b ? wbuf->offset_of(g.mm1_b) : 0ULL;
                m1.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m1);
                tail.emit_all_cores_barrier(0x1B);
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
        built.s_pad = s_pad;
        built.b_kv = b_kv;
        built.has_patch_embed = g.has_patch_embed;
        built.patch_k = patch_k;
        built.act_patch_in_off = off_patch_in;
        built.act_pos_res_off = off_pos_res;
        built.act_hidden_off = off_hidden;
        built.act_out_off = g.has_post_ln ? off_norm : off_hidden;
        built.dyn_cos_off = off_cos;
        built.dyn_sin_off = off_sin;
        built.dyn_tmask_off = off_tmask;
        built.act_ion = rt->alloc_ion(act_total);
        built.dyn_ion = rt->alloc_ion(dyn_total);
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
    if (prof) ctx.prof.vit_plan_us += us_since(tp_vplan);
    auto tp_vpre = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    uint8_t* act_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(vplan->act_ion.map()) : nullptr;
    uint8_t* dyn_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(vplan->dyn_ion.map()) : nullptr;

    if (g.has_patch_embed) {
        // 1. Extract patches directly from raw_image [img_w, img_h, 3] F32 into BF16 [S, 3*P*P] (4-thread NEON!)
        const uint32_t P = g.patch_size;
        const uint32_t img_w = g.grid_w * P;
        const uint32_t img_h = g.grid_h * P;
        const size_t raw_elems = static_cast<size_t>(3u) * img_h * img_w;
        const float* raw_p = nullptr;
        if ((g.raw_image->buffer == nullptr || ggml_backend_buffer_is_host(g.raw_image->buffer)) &&
            g.raw_image->data != nullptr) {
            raw_p = static_cast<const float*>(g.raw_image->data);
        } else {
            ctx.host_f32_in.resize(raw_elems);
            if (!read_tensor_to_host(g.raw_image, ctx.host_f32_in.data(), raw_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            raw_p = ctx.host_f32_in.data();
        }
        const size_t patch_elems = static_cast<size_t>(S) * patch_k;
        uint16_t* dst_p = nullptr;
        if (act_mapped) {
            dst_p = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_patch_in_off);
        } else {
            ctx.host_bf16_in.resize(patch_elems);
            dst_p = ctx.host_bf16_in.data();
        }
        g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
            for (size_t s = s_begin; s < s_end; ++s) {
                uint32_t gy = 0, gx = 0;
                if (g.patch_spatial_merge_2x2) {
                    uint32_t blk = static_cast<uint32_t>(s) >> 2;
                    uint32_t sub = static_cast<uint32_t>(s) & 3u;
                    uint32_t by = blk / (g.grid_w / 2u);
                    uint32_t bx = blk % (g.grid_w / 2u);
                    gy = by * 2u + (sub >> 1);
                    gx = bx * 2u + (sub & 1u);
                } else {
                    gy = static_cast<uint32_t>(s) / g.grid_w;
                    gx = static_cast<uint32_t>(s) % g.grid_w;
                }
                uint16_t* row = dst_p + s * patch_k;
                size_t k_idx = 0;
                for (uint32_t c = 0; c < 3u; ++c) {
                    const float* ch_plane = raw_p + static_cast<size_t>(c) * img_h * img_w;
                    for (uint32_t py = 0; py < P; ++py) {
                        const float* src_row = ch_plane + static_cast<size_t>(gy * P + py) * img_w + gx * P;
                        f32_to_bf16_range(src_row, row + k_idx, P);
                        k_idx += P;
                    }
                }
            }
        });
        if (act_mapped) {
            vplan->act_ion.flush(vplan->act_patch_in_off, patch_elems * sizeof(uint16_t));
        } else {
            vplan->act_ion.upload(dst_p, patch_elems * sizeof(uint16_t), vplan->act_patch_in_off);
        }

        // 2. Bilinear interpolate learned position embeddings into BF16 [S, H] (4-thread NEON, cached source!)
        // NOTE: unlock wbuf->mu before fetch_tensor_as_f32_flat() to avoid self-deadlock.
        if (g.pos_embd != nullptr) {
            const uint64_t pe_key = reinterpret_cast<uintptr_t>(g.pos_embd->data);
            const std::vector<float>* pe_src = nullptr;
            {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto it = wbuf->vit_pos_embd_host.find(pe_key);
                if (it != wbuf->vit_pos_embd_host.end()) {
                    pe_src = &it->second;
                }
            }
            if (!pe_src) {
                auto loaded = fetch_tensor_as_f32_flat(g.pos_embd);
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto [it, inserted] = wbuf->vit_pos_embd_host.try_emplace(pe_key, std::move(loaded));
                pe_src = &it->second;
            }
            const uint32_t n_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(g.pos_embd->ne[1]))));
            const size_t pos_elems = static_cast<size_t>(S) * H;
            uint16_t* pos_dst = nullptr;
            if (act_mapped) {
                pos_dst = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_pos_res_off);
            } else {
                ctx.host_bf16_pos.resize(pos_elems);
                pos_dst = ctx.host_bf16_pos.data();
            }
            const float* pe_data = pe_src->data();
            const bool ac = g.pos_embd_align_corners;
            const float sx = ac
                                 ? ((g.grid_w > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_w - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_w));
            const float sy = ac
                                 ? ((g.grid_h > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_h - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_h));
            g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
                std::vector<float> tmp_row(H);
                for (size_t s = s_begin; s < s_end; ++s) {
                    uint32_t gy = 0, gx = 0;
                    if (g.patch_spatial_merge_2x2) {
                        uint32_t blk = static_cast<uint32_t>(s) >> 2;
                        uint32_t sub = static_cast<uint32_t>(s) & 3u;
                        uint32_t by = blk / (g.grid_w / 2u);
                        uint32_t bx = blk % (g.grid_w / 2u);
                        gy = by * 2u + (sub >> 1);
                        gx = bx * 2u + (sub & 1u);
                    } else {
                        gy = static_cast<uint32_t>(s) / g.grid_w;
                        gx = static_cast<uint32_t>(s) % g.grid_w;
                    }
                    uint16_t* out_row = pos_dst + s * H;
                    if (g.grid_w == n_side && g.grid_h == n_side) {
                        const float* r = pe_data + static_cast<size_t>(gy * n_side + gx) * H;
                        f32_to_bf16_range(r, out_row, H);
                    } else {
                        float fy = ac ? (gy * sy) : ((gy + 0.5f) * sy - 0.5f);
                        float fx = ac ? (gx * sx) : ((gx + 0.5f) * sx - 0.5f);
                        fy = std::max(0.0f, std::min(fy, static_cast<float>(n_side - 1)));
                        fx = std::max(0.0f, std::min(fx, static_cast<float>(n_side - 1)));
                        uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
                        uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
                        uint32_t y1 = std::min(y0 + 1u, n_side - 1u);
                        uint32_t x1 = std::min(x0 + 1u, n_side - 1u);
                        float wy = fy - static_cast<float>(y0);
                        float wx = fx - static_cast<float>(x0);
                        float w00 = (1.0f - wy) * (1.0f - wx);
                        float w01 = (1.0f - wy) * wx;
                        float w10 = wy * (1.0f - wx);
                        float w11 = wy * wx;
                        const float* p00 = pe_data + static_cast<size_t>(y0 * n_side + x0) * H;
                        const float* p01 = pe_data + static_cast<size_t>(y0 * n_side + x1) * H;
                        const float* p10 = pe_data + static_cast<size_t>(y1 * n_side + x0) * H;
                        const float* p11 = pe_data + static_cast<size_t>(y1 * n_side + x1) * H;
                        uint32_t h = 0;
#if defined(__aarch64__)
                        const float32x4_t vw00 = vdupq_n_f32(w00);
                        const float32x4_t vw01 = vdupq_n_f32(w01);
                        const float32x4_t vw10 = vdupq_n_f32(w10);
                        const float32x4_t vw11 = vdupq_n_f32(w11);
                        for (; h + 4 <= H; h += 4) {
                            float32x4_t acc = vmulq_f32(vld1q_f32(p00 + h), vw00);
                            acc = vmlaq_f32(acc, vld1q_f32(p01 + h), vw01);
                            acc = vmlaq_f32(acc, vld1q_f32(p10 + h), vw10);
                            acc = vmlaq_f32(acc, vld1q_f32(p11 + h), vw11);
                            vst1q_f32(tmp_row.data() + h, acc);
                        }
#endif
                        for (; h < H; ++h) {
                            tmp_row[h] = w00 * p00[h] + w01 * p01[h] + w10 * p10[h] + w11 * p11[h];
                        }
                        f32_to_bf16_range(tmp_row.data(), out_row, H);
                    }
                }
            });
            if (act_mapped) {
                vplan->act_ion.flush(vplan->act_pos_res_off, pos_elems * sizeof(uint16_t));
            } else {
                vplan->act_ion.upload(pos_dst, pos_elems * sizeof(uint16_t), vplan->act_pos_res_off);
            }
        }
    } else {
        // Read pre-embedded input patches F32 -> BF16 and upload
        const size_t in_elems = static_cast<size_t>(S) * H;
        ctx.host_f32_in.resize(in_elems);
        if (!read_tensor_to_host(g.input_patches, ctx.host_f32_in.data(), in_elems * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        if (act_mapped) {
            f32_to_bf16_vec(ctx.host_f32_in.data(),
                            reinterpret_cast<uint16_t*>(act_mapped + vplan->act_hidden_off), in_elems);
            vplan->act_ion.flush(vplan->act_hidden_off, in_elems * sizeof(uint16_t));
        } else {
            ctx.host_bf16_in.resize(in_elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
            vplan->act_ion.upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t),
                                  vplan->act_hidden_off);
        }
    }

    // Compute optional 2D Vision RoPE cos/sin + tail mask
    const bool any_rope = g.layers[0].has_rope;
    const bool split_2d_rope = g.layers[0].rope_split_2d;
    std::vector<int32_t> pos_y_buf;
    if (any_rope) {
        if (split_2d_rope) {
            ctx.host_pos_buf.resize(S);
            pos_y_buf.resize(S);
            if (!read_tensor_to_host(g.layers[0].rope.pos, ctx.host_pos_buf.data(), S * sizeof(int32_t)) ||
                !read_tensor_to_host(g.layers[0].rope_pos_y, pos_y_buf.data(), S * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            if (!ctx.vit_rope_table.matches(g.layers[0].rope, D / 2u, nullptr)) {
                build_rope_freq_table(g.layers[0].rope, nullptr, D / 2u, ctx.vit_rope_table);
            }
        } else {
            ctx.host_pos_buf.resize(4u * S);
            if (!read_tensor_to_host(g.layers[0].rope.pos, ctx.host_pos_buf.data(), 4u * S * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            if (!ctx.vit_rope_table.matches(g.layers[0].rope, D, nullptr)) {
                build_rope_freq_table(g.layers[0].rope, nullptr, D, ctx.vit_rope_table);
            }
        }
    }
    auto fill_vit_dyn = [&](uint8_t* base_buf) {
        if (any_rope) {
            auto* cos_p = reinterpret_cast<float*>(base_buf + vplan->dyn_cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + vplan->dyn_sin_off);
            if (split_2d_rope) {
                const uint32_t q = D / 4u;
                const uint32_t half_d = D / 2u;
                std::vector<float> cx(static_cast<size_t>(S) * q), sx(static_cast<size_t>(S) * q);
                std::vector<float> cy(static_cast<size_t>(S) * q), sy(static_cast<size_t>(S) * q);
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cx.data(), sx.data());
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, pos_y_buf.data(), S, cy.data(), sy.data());
                for (uint32_t s = 0; s < S; ++s) {
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d, cx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d + q, cy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d, sx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d + q, sy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                }
            } else {
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cos_p, sin_p);
            }
        }
        auto* tmask_p = reinterpret_cast<float*>(base_buf + vplan->dyn_tmask_off);
        const uint32_t valid_tail = S % vplan->b_kv;
        for (uint32_t k = 0; k < vplan->b_kv; ++k) {
            tmask_p[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
        }
    };
    if (dyn_mapped) {
        fill_vit_dyn(dyn_mapped);
        vplan->dyn_ion.flush(0, vplan->dyn_ion.size());
    } else {
        ctx.host_rope_buf.assign(vplan->dyn_ion.size(), 0);
        fill_vit_dyn(ctx.host_rope_buf.data());
        vplan->dyn_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
    if (prof) ctx.prof.vit_pre_us += us_since(tp_vpre);

    // Launch ONE single MULTI_FULLNET for Patch-Embed + all 24 ViT blocks + post_ln + merger!
    MultiFullnetRequest req;
    req.inputs.push_back({vplan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({vplan->dyn_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    if (g.has_patch_embed) {
        req.inputs.push_back({patch_w_dev_addr, make_tagged_addr(16u, 0), 0});
    }
    if (vit_pack) {
        req.inputs.push_back({vit_pack->device_addr(), make_tagged_addr(17u, 0), 0});
    }
    req.outputs.push_back({vplan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    vplan->cmd.fill_request(req);

    auto tp_vnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    if (prof) ctx.prof.vit_npu_us += us_since(tp_vnpu);

    auto tp_vpost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t out_elems = static_cast<size_t>(out_tokens) * out_dim;
    ctx.host_f32_out.resize(out_elems);
    if (g.has_merger) {
        const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(vplan->out_ion.map()) : nullptr;
        if (m_out) {
            vplan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            vplan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    } else {
        if (act_mapped) {
            vplan->act_ion.invalidate(vplan->act_out_off, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(act_mapped + vplan->act_out_off),
                            ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            vplan->act_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t),
                                    vplan->act_out_off);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    }
    write_tensor_from_host(g.output_tensor, ctx.host_f32_out.data(),
                           out_elems * sizeof(float), /*keep_shadow=*/true);
    if (prof) {
        ctx.prof.vit_post_us += us_since(tp_vpost);
        ctx.prof.vit_calls++;
    }

    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
