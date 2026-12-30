#include "vision.hpp"
#include "vision_request.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "workers.hpp"
#include "bf16_neon.hpp"
#include "cv84x6/jit_vision_ops.hpp"
#include "cv84x6/vision.hpp"

#include <array>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

ggml_status execute_matched_vision_mlp(BackendContext& ctx, const MatchedVisionMlp& m) {
    if (!m.fc1_w || !m.fc2_w || !m.input_tensor || !m.output_tensor) return GGML_STATUS_FAILED;
    if (m.M == 0 || (m.in_dim % 16u) != 0 || (m.hidden_dim % 16u) != 0 || (m.out_dim % 16u) != 0) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(m.fc1_w->buffer);
    if (!wbuf || m.fc2_w->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.ln_w && m.ln_w->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.ln_b && m.ln_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.fc1_b && m.fc1_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.fc2_b && m.fc2_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;

    std::vector<HalfProjection> parts;
    std::unordered_map<uint64_t, size_t> part_idx;
    auto add_proj = [&](const ggml_tensor* t) -> bool {
        if (!t || t->buffer != m.fc1_w->buffer || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) {
            return false;
        }
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        const uint64_t dest = parts.empty() ? 0ULL : align_up_sz(parts.back().end(false), 256u);
        const auto [it, inserted] = part_idx.emplace(src, parts.size());
        if (inserted) parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        return true;
    };
    if (!add_proj(m.fc1_w) || !add_proj(m.fc2_w)) return GGML_STATUS_FAILED;
    VisionHalfPackHandle half_pack;
    if (!parts.empty()) {
        half_pack = pack_vision_half_cached(*wbuf, *rt, parts, ctx.opt_mmap_ion);
        if (half_pack.dev_addr == 0) return GGML_STATUS_FAILED;
    }
    auto w_tag = [](const ggml_tensor* t) -> uint8_t { return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights; };
    auto w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? parts[part_idx.at(src)].dest : src;
    };

    if (m.has_gather_concat) {
        if (m.gather_sub_dim == 0 || m.in_dim != 4u * m.gather_sub_dim || (m.gather_sub_dim % 16u) != 0) {
            return GGML_STATUS_FAILED;
        }
        for (int k = 0; k < 4; ++k) {
            if (!m.gather_idx[k]) return GGML_STATUS_FAILED;
        }
        if (m.has_mean_residual && m.out_dim != m.gather_sub_dim) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool has_res = (m.residual_tensor != nullptr || m.has_mean_residual);

    const uint64_t key = m.structural_hash ^ (static_cast<uint64_t>(m.M) * 0x9e3779b97f4a7c15ULL) ^ 0x564d4c50ULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_in = alloc_bf16(static_cast<uint64_t>(m.M) * m.in_dim);
        const uint64_t off_norm = m.ln_w ? alloc_bf16(static_cast<uint64_t>(m.M) * m.in_dim) : off_in;
        const uint64_t off_fc1 = alloc_bf16(static_cast<uint64_t>(m.M) * m.hidden_dim);
        const uint64_t off_res = has_res ? alloc_bf16(static_cast<uint64_t>(m.M) * m.out_dim) : 0ULL;

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        if (m.ln_w) {
            LayerNormConfig ln;
            ln.M = m.M;
            ln.hidden = m.in_dim;
            ln.eps = m.ln_eps;
            ln.has_bias = (m.ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_in;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(m.ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = m.ln_b ? wbuf->offset_of(m.ln_b) : 0ULL;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = off_norm;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x19;
            emit_layernorm_4core(cmd, ln);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = m.M;
            mm.K = m.in_dim;
            mm.N = m.hidden_dim;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = off_norm;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = off_fc1;
            mm.tag_weight = w_tag(m.fc1_w);
            mm.offset_weight = w_off(m.fc1_w);
            mm.has_bias = (m.fc1_b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = m.fc1_b ? wbuf->offset_of(m.fc1_b) : 0ULL;
            mm.post_act = m.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = m.M;
            mm.K = m.hidden_dim;
            mm.N = m.out_dim;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = off_fc1;
            mm.tag_output = kTagLogitsOut;
            mm.offset_output = 0ULL;
            mm.tag_weight = w_tag(m.fc2_w);
            mm.offset_weight = w_off(m.fc2_w);
            mm.has_bias = (m.fc2_b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = m.fc2_b ? wbuf->offset_of(m.fc2_b) : 0ULL;
            mm.fuse_residual = has_res;
            mm.tag_residual = kTagActNeuron;
            mm.offset_residual = off_res;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1B);
        }
        cmd.finalize();

        CachedVisionAuxPlan built;
        built.off_in0 = off_in;
        built.off_in1 = off_res;
        built.act_ion = rt->alloc_ion(cur);
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(m.M) * m.out_dim * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    }

    uint8_t* mapped_act = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
    auto stage_f32_as_bf16 = [&](const ggml_tensor* src_t, size_t elems, uint64_t ion_off) -> bool {
        ctx.host_f32_in.resize(elems);
        if (!read_tensor_to_host(src_t, ctx.host_f32_in.data(), elems * sizeof(float))) return false;
        if (mapped_act) {
            f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped_act + ion_off), elems);
        } else {
            ctx.host_bf16_in.resize(elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
            plan->act_ion.upload(ctx.host_bf16_in.data(), elems * sizeof(uint16_t), ion_off);
        }
        return true;
    };
    const size_t in0_elems = static_cast<size_t>(m.M) * m.in_dim;
    size_t flush_end = static_cast<size_t>(plan->off_in0) + in0_elems * sizeof(uint16_t);
    if (m.has_gather_concat) {
        const size_t src_rows = static_cast<size_t>(m.input_tensor->ne[1]);
        const uint32_t sub_d = m.gather_sub_dim;
        const size_t src_elems = src_rows * sub_d;
        ctx.host_f32_in.resize(src_elems);
        if (!read_tensor_to_host(m.input_tensor, ctx.host_f32_in.data(), src_elems * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        std::array<std::vector<int32_t>, 4> g_idx;
        for (int k = 0; k < 4; ++k) {
            g_idx[k].resize(m.M);
            if (!read_tensor_to_host(m.gather_idx[k], g_idx[k].data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            for (uint32_t r = 0; r < m.M; ++r) {
                if (g_idx[k][r] < 0 || static_cast<size_t>(g_idx[k][r]) >= src_rows) {
                    return GGML_STATUS_FAILED;
                }
            }
        }
        uint16_t* dst_in = nullptr;
        uint16_t* dst_res = nullptr;
        if (mapped_act) {
            dst_in = reinterpret_cast<uint16_t*>(mapped_act + plan->off_in0);
            if (m.has_mean_residual) {
                dst_res = reinterpret_cast<uint16_t*>(mapped_act + plan->off_in1);
            }
        } else {
            ctx.host_bf16_in.resize(in0_elems);
            dst_in = ctx.host_bf16_in.data();
            if (m.has_mean_residual) {
                ctx.host_bf16_pos.resize(static_cast<size_t>(m.M) * m.out_dim);
                dst_res = ctx.host_bf16_pos.data();
            }
        }
        const float* src_base = ctx.host_f32_in.data();
        const float mscale = m.mean_res_scale;
        g_thread_pool().parallel_for(m.M, 16u, [&](size_t r_begin, size_t r_end) {
            std::vector<float> res_tmp(m.has_mean_residual ? sub_d : 0u);
            for (size_t r = r_begin; r < r_end; ++r) {
                const float* p0 = src_base + static_cast<size_t>(g_idx[0][r]) * sub_d;
                const float* p1 = src_base + static_cast<size_t>(g_idx[1][r]) * sub_d;
                const float* p2 = src_base + static_cast<size_t>(g_idx[2][r]) * sub_d;
                const float* p3 = src_base + static_cast<size_t>(g_idx[3][r]) * sub_d;
                uint16_t* out_row = dst_in + r * m.in_dim;
                f32_to_bf16_range(p0, out_row + 0u * sub_d, sub_d);
                f32_to_bf16_range(p1, out_row + 1u * sub_d, sub_d);
                f32_to_bf16_range(p2, out_row + 2u * sub_d, sub_d);
                f32_to_bf16_range(p3, out_row + 3u * sub_d, sub_d);
                if (m.has_mean_residual) {
                    uint32_t d = 0;
#if defined(__aarch64__)
                    const float32x4_t vs = vdupq_n_f32(mscale);
                    for (; d + 4u <= sub_d; d += 4u) {
                        float32x4_t acc = vaddq_f32(vaddq_f32(vld1q_f32(p0 + d), vld1q_f32(p1 + d)),
                                                    vaddq_f32(vld1q_f32(p2 + d), vld1q_f32(p3 + d)));
                        vst1q_f32(res_tmp.data() + d, vmulq_f32(acc, vs));
                    }
#endif
                    for (; d < sub_d; ++d) {
                        res_tmp[d] = (p0[d] + p1[d] + p2[d] + p3[d]) * mscale;
                    }
                    f32_to_bf16_range(res_tmp.data(), dst_res + r * sub_d, sub_d);
                }
            }
        });
        if (!mapped_act) {
            plan->act_ion.upload(dst_in, in0_elems * sizeof(uint16_t), plan->off_in0);
            if (m.has_mean_residual) {
                plan->act_ion.upload(dst_res, static_cast<size_t>(m.M) * m.out_dim * sizeof(uint16_t), plan->off_in1);
            }
        }
        if (m.has_mean_residual) {
            flush_end = std::max(flush_end, static_cast<size_t>(plan->off_in1) +
                                                static_cast<size_t>(m.M) * m.out_dim * sizeof(uint16_t));
        }
    } else {
        if (!stage_f32_as_bf16(m.input_tensor, in0_elems, plan->off_in0)) {
            return GGML_STATUS_FAILED;
        }
    }
    if (m.residual_tensor) {
        const size_t in1_elems = static_cast<size_t>(m.M) * m.out_dim;
        if (!stage_f32_as_bf16(m.residual_tensor, in1_elems, plan->off_in1)) {
            return GGML_STATUS_FAILED;
        }
        flush_end = std::max(flush_end, static_cast<size_t>(plan->off_in1) + in1_elems * sizeof(uint16_t));
    }
    if (mapped_act && flush_end > static_cast<size_t>(plan->off_in0)) {
        plan->act_ion.flush(static_cast<size_t>(plan->off_in0), flush_end - static_cast<size_t>(plan->off_in0));
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (half_pack.dev_addr != 0) req.inputs.push_back({half_pack.dev_addr, make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(m.M) * m.out_dim;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(m.output_tensor, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status execute_matched_vision_resampler(BackendContext& ctx, const MatchedVisionResampler& r) {
    if (!r.q_in || !r.k_in || !r.v_in || !r.q_w || !r.k_w || !r.v_w || !r.o_w || !r.output_tensor) {
        return GGML_STATUS_FAILED;
    }
    const uint32_t q_in_dim = static_cast<uint32_t>(r.q_in->ne[0]);
    const uint32_t k_in_dim = static_cast<uint32_t>(r.k_in->ne[0]);
    const uint32_t v_in_dim = static_cast<uint32_t>(r.v_in->ne[0]);
    if (r.num_queries == 0 || r.num_kv == 0 || r.n_heads == 0 || r.head_dim == 0 ||
        (q_in_dim % 16u) != 0 || (k_in_dim % 16u) != 0 || (v_in_dim % 16u) != 0 ||
        (r.embed_dim % 16u) != 0 || (r.out_dim % 16u) != 0) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(r.q_w->buffer);
    if (!wbuf || r.k_w->buffer != r.q_w->buffer || r.v_w->buffer != r.q_w->buffer ||
        r.o_w->buffer != r.q_w->buffer) {
        return GGML_STATUS_FAILED;
    }
    if ((r.pre_ln_w && r.pre_ln_w->buffer != r.q_w->buffer) ||
        (r.pre_ln_b && r.pre_ln_b->buffer != r.q_w->buffer) ||
        (r.q_b && r.q_b->buffer != r.q_w->buffer) ||
        (r.k_b && r.k_b->buffer != r.q_w->buffer) ||
        (r.v_b && r.v_b->buffer != r.q_w->buffer) ||
        (r.o_b && r.o_b->buffer != r.q_w->buffer) ||
        (r.post_ln_w && r.post_ln_w->buffer != r.q_w->buffer) ||
        (r.post_ln_b && r.post_ln_b->buffer != r.q_w->buffer) ||
        (r.proj_w && r.proj_w->buffer != r.q_w->buffer) ||
        (r.proj_b && r.proj_b->buffer != r.q_w->buffer)) {
        return GGML_STATUS_FAILED;
    }
    const bool shared_self_in = (r.q_in == r.k_in && r.k_in == r.v_in && r.num_queries == r.num_kv);
    if ((r.pre_ln_w || r.gather_in_idx || r.attn_mask || r.window_size > 0u) && !shared_self_in) {
        return GGML_STATUS_FAILED;
    }
    if (r.pre_ln_w && (q_in_dim % 64u) != 0) {
        return GGML_STATUS_FAILED;
    }

    // Either structural batched window self-attention (r.window_size > 0) or an attached
    // 2D self-attention mask verified at runtime as a uniform block-diagonal window mask
    // (window size 1 <= W <= 64, S % W == 0).
    uint32_t window_size = r.window_size;
    if (window_size > 0u) {
        if (window_size > 64u || (r.num_queries % window_size) != 0) {
            return GGML_STATUS_FAILED;
        }
    } else if (r.attn_mask != nullptr) {
        const uint32_t S = r.num_queries;
        const size_t mask_elems = static_cast<size_t>(S) * S;
        auto mask_val = [&](size_t idx, const float* mf32, const uint16_t* mf16) -> float {
            if (mf32) return mf32[idx];
            return ggml_fp16_to_fp32(mf16[idx]);
        };
        std::vector<float> mf32_buf;
        std::vector<uint16_t> mf16_buf;
        if (r.attn_mask->type == GGML_TYPE_F32) {
            mf32_buf.resize(mask_elems);
            if (!read_tensor_to_host(r.attn_mask, mf32_buf.data(), mask_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
        } else if (r.attn_mask->type == GGML_TYPE_F16) {
            mf16_buf.resize(mask_elems);
            if (!read_tensor_to_host(r.attn_mask, mf16_buf.data(), mask_elems * sizeof(uint16_t))) {
                return GGML_STATUS_FAILED;
            }
        } else {
            return GGML_STATUS_FAILED;
        }
        const float* mf32 = mf32_buf.empty() ? nullptr : mf32_buf.data();
        const uint16_t* mf16 = mf16_buf.empty() ? nullptr : mf16_buf.data();
        uint32_t w_cand = 0;
        while (w_cand < S && w_cand <= 64u && mask_val(w_cand, mf32, mf16) == 0.0f) {
            ++w_cand;
        }
        if (w_cand == 0 || w_cand > 64u || (S % w_cand) != 0) {
            return GGML_STATUS_FAILED;
        }
        for (uint32_t row = 0; row < S; ++row) {
            const uint32_t rb = row / w_cand;
            const size_t row_off = static_cast<size_t>(row) * S;
            for (uint32_t col = 0; col < S; ++col) {
                const float v = mask_val(row_off + col, mf32, mf16);
                if (col / w_cand == rb) {
                    if (v != 0.0f) return GGML_STATUS_FAILED;
                } else {
                    if (!(v <= -1e4f || (std::isinf(v) && v < 0.0f))) return GGML_STATUS_FAILED;
                }
            }
        }
        window_size = w_cand;
    }

    std::vector<HalfProjection> parts;
    std::unordered_map<uint64_t, size_t> part_idx;
    auto add_proj = [&](const ggml_tensor* t) -> bool {
        if (!t || t->buffer != r.q_w->buffer || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) {
            return false;
        }
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        const uint64_t dest = parts.empty() ? 0ULL : align_up_sz(parts.back().end(false), 256u);
        const auto [it, inserted] = part_idx.emplace(src, parts.size());
        if (inserted) parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        return true;
    };
    if (!add_proj(r.q_w) || !add_proj(r.k_w) || !add_proj(r.v_w) || !add_proj(r.o_w)) return GGML_STATUS_FAILED;
    if (r.proj_w && !add_proj(r.proj_w)) return GGML_STATUS_FAILED;
    VisionHalfPackHandle half_pack;
    if (!parts.empty()) {
        half_pack = pack_vision_half_cached(*wbuf, *rt, parts, ctx.opt_mmap_ion);
        if (half_pack.dev_addr == 0) return GGML_STATUS_FAILED;
    }
    auto w_tag = [](const ggml_tensor* t) -> uint8_t { return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights; };
    auto w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? parts[part_idx.at(src)].dest : src;
    };

    const uint64_t key = r.structural_hash ^ ((static_cast<uint64_t>(r.num_queries) << 20) | r.num_kv) ^
                         (static_cast<uint64_t>(window_size) * 0x517cc1b727220a95ULL) ^ 0x5652534dULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        uint32_t s_kv_pad = 0, b_kv = 0;
        if (window_size > 0) {
            b_kv = plan_vision_window_attention_tile(r.num_queries, window_size, r.head_dim);
            if (b_kv == 0) return GGML_STATUS_FAILED;
        } else {
            plan_vision_attention_scratch(r.num_kv, r.head_dim, s_kv_pad, b_kv);
        }
        ctx.stats.plan_cache_misses++;
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_q_in = alloc_bf16(static_cast<uint64_t>(r.num_queries) * q_in_dim);
        const uint64_t off_k_in = shared_self_in ? off_q_in : alloc_bf16(static_cast<uint64_t>(r.num_kv) * k_in_dim);
        const uint64_t off_v_in = shared_self_in ? off_q_in : alloc_bf16(static_cast<uint64_t>(r.num_kv) * v_in_dim);
        const uint64_t off_pre_ln = r.pre_ln_w ? alloc_bf16(static_cast<uint64_t>(r.num_queries) * q_in_dim) : off_q_in;
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(r.num_kv) * r.embed_dim);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(r.num_kv) * r.embed_dim);
        const uint64_t off_k_pad = (window_size == 0)
                                       ? alloc_bf16(static_cast<uint64_t>(r.n_heads) * s_kv_pad * r.head_dim)
                                       : 0ULL;
        const uint64_t off_v_pad = (window_size == 0)
                                       ? alloc_bf16(static_cast<uint64_t>(r.n_heads) * s_kv_pad * r.head_dim)
                                       : 0ULL;
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim);
        const uint64_t off_o_out = (r.post_ln_w || r.proj_w)
                                       ? alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim)
                                       : 0ULL;
        const uint64_t off_ln_out = (r.post_ln_w && r.proj_w)
                                        ? alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim)
                                        : 0ULL;

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        if (r.pre_ln_w) {
            LayerNormConfig ln;
            ln.M = r.num_queries;
            ln.hidden = q_in_dim;
            ln.eps = r.pre_ln_eps;
            ln.has_bias = (r.pre_ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_q_in;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(r.pre_ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = r.pre_ln_b ? wbuf->offset_of(r.pre_ln_b) : 0ULL;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = off_pre_ln;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x1E;
            emit_layernorm_4core(cmd, ln);
        }
        auto emit_proj = [&](uint32_t M, uint32_t K, uint32_t N, uint64_t in_off,
                             uint8_t out_tag, uint64_t out_off,
                             const ggml_tensor* w, const ggml_tensor* b) {
            Bf16MatMulConfig mm;
            mm.M = M;
            mm.K = K;
            mm.N = N;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = in_off;
            mm.tag_output = out_tag;
            mm.offset_output = out_off;
            mm.tag_weight = w_tag(w);
            mm.offset_weight = w_off(w);
            mm.has_bias = (b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = b ? wbuf->offset_of(b) : 0ULL;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
        };
        const uint64_t q_src_off = r.pre_ln_w ? off_pre_ln : off_q_in;
        const uint64_t k_src_off = r.pre_ln_w ? off_pre_ln : off_k_in;
        const uint64_t v_src_off = r.pre_ln_w ? off_pre_ln : off_v_in;
        emit_proj(r.num_queries, q_in_dim, r.embed_dim, q_src_off, kTagActNeuron, off_q, r.q_w, r.q_b);
        emit_proj(r.num_kv, k_in_dim, r.embed_dim, k_src_off, kTagActNeuron, off_k, r.k_w, r.k_b);
        emit_proj(r.num_kv, v_in_dim, r.embed_dim, v_src_off, kTagActNeuron, off_v, r.v_w, r.v_b);
        cmd.emit_all_cores_barrier(0x19);

        if (window_size > 0) {
            VisionWindowAttentionConfig wa;
            wa.S = r.num_queries;
            wa.window_size = window_size;
            wa.n_heads = r.n_heads;
            wa.head_dim = r.head_dim;
            wa.attn_scale = r.attn_scale;
            wa.tag_act = kTagActNeuron;
            wa.offset_q = off_q;
            wa.offset_k = off_k;
            wa.offset_v = off_v;
            wa.offset_out = off_attn_out;
            wa.tag_mask = kTagRopeMask;
            wa.offset_window_mask = 0ULL;
            wa.emit_end_barrier = true;
            wa.barrier_msg_id = 0x1A;
            emit_vision_window_attention_4core(cmd, wa);
        } else {
            VisionAttentionConfig va;
            va.S = r.num_queries;
            va.S_kv = r.num_kv;
            va.n_heads = r.n_heads;
            va.head_dim = r.head_dim;
            va.apply_rope = false;
            va.qkv_planar = true;
            va.attn_scale = r.attn_scale;
            va.tag_act = kTagActNeuron;
            va.offset_qkv = off_q;
            va.offset_k_in = off_k;
            va.offset_v_in = off_v;
            va.offset_k_rot = off_k_pad;
            va.offset_v_pad = off_v_pad;
            va.offset_out = off_attn_out;
            va.tag_rope_mask = kTagRopeMask;
            va.offset_tail_mask = 0ULL;
            va.emit_end_barrier = true;
            va.barrier_msg_id = 0x1A;
            emit_vision_attention_4core(cmd, va);
        }

        const bool o_is_final = (!r.post_ln_w && !r.proj_w);
        emit_proj(r.num_queries, r.embed_dim, r.embed_dim, off_attn_out,
                  o_is_final ? kTagLogitsOut : kTagActNeuron,
                  o_is_final ? 0ULL : off_o_out, r.o_w, r.o_b);
        cmd.emit_all_cores_barrier(0x1B);

        uint64_t next_in = off_o_out;
        if (r.post_ln_w) {
            const bool ln_is_final = !r.proj_w;
            LayerNormConfig ln;
            ln.M = r.num_queries;
            ln.hidden = r.embed_dim;
            ln.eps = r.post_ln_eps;
            ln.has_bias = (r.post_ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_o_out;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(r.post_ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = r.post_ln_b ? wbuf->offset_of(r.post_ln_b) : 0ULL;
            ln.tag_output = ln_is_final ? kTagLogitsOut : kTagActNeuron;
            ln.offset_output = ln_is_final ? 0ULL : off_ln_out;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x1C;
            emit_layernorm_4core(cmd, ln);
            next_in = off_ln_out;
        }
        if (r.proj_w) {
            emit_proj(r.num_queries, r.embed_dim, r.out_dim, next_in, kTagLogitsOut, 0ULL, r.proj_w, r.proj_b);
            cmd.emit_all_cores_barrier(0x1D);
        }
        cmd.finalize();

        const size_t dyn_bytes = (window_size > 0)
                                     ? align_up_sz(static_cast<size_t>(b_kv) * b_kv * sizeof(float), 4096u)
                                     : align_up_sz(static_cast<size_t>(b_kv) * sizeof(float), 4096u);
        CachedVisionAuxPlan built;
        built.off_in0 = off_q_in;
        built.off_in1 = off_k_in;
        built.off_in2 = off_v_in;
        built.dyn_tmask_off = 0ULL;
        built.b_kv = b_kv;
        built.act_ion = rt->alloc_ion(cur);
        built.dyn_ion = rt->alloc_ion(dyn_bytes);
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(r.num_queries) * r.out_dim * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.dyn_ion.map();
            built.out_ion.map();
        }
        if (window_size > 0) {
            std::vector<float> wmask(static_cast<size_t>(b_kv) * b_kv);
            fill_vision_window_mask(b_kv, window_size, wmask.data());
            built.dyn_ion.upload(wmask.data(), wmask.size() * sizeof(float), 0);
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    }

    uint8_t* mapped_act = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
    auto stage_f32_as_bf16 = [&](const ggml_tensor* src_t, size_t elems, uint64_t ion_off) -> bool {
        ctx.host_f32_in.resize(elems);
        if (!read_tensor_to_host(src_t, ctx.host_f32_in.data(), elems * sizeof(float))) return false;
        if (mapped_act) {
            f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped_act + ion_off), elems);
        } else {
            ctx.host_bf16_in.resize(elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
            plan->act_ion.upload(ctx.host_bf16_in.data(), elems * sizeof(uint16_t), ion_off);
        }
        return true;
    };
    const size_t q_elems = static_cast<size_t>(r.num_queries) * q_in_dim;
    const size_t k_elems = static_cast<size_t>(r.num_kv) * k_in_dim;
    const size_t v_elems = static_cast<size_t>(r.num_kv) * v_in_dim;
    bool q_raw_cached_in_host_f32 = false;
    if (shared_self_in) {
        if (r.gather_in_idx) {
            const size_t src_rows = static_cast<size_t>(r.q_in->ne[1]);
            const size_t src_elems = src_rows * q_in_dim;
            ctx.host_f32_in.resize(src_elems);
            if (!read_tensor_to_host(r.q_in, ctx.host_f32_in.data(), src_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            q_raw_cached_in_host_f32 = (src_rows == r.num_queries);
            std::vector<int32_t> gin(r.num_queries);
            if (!read_tensor_to_host(r.gather_in_idx, gin.data(), r.num_queries * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            for (uint32_t i = 0; i < r.num_queries; ++i) {
                if (gin[i] < 0 || static_cast<size_t>(gin[i]) >= src_rows) return GGML_STATUS_FAILED;
            }
            uint16_t* dst_p = nullptr;
            if (mapped_act) {
                dst_p = reinterpret_cast<uint16_t*>(mapped_act + plan->off_in0);
            } else {
                ctx.host_bf16_in.resize(q_elems);
                dst_p = ctx.host_bf16_in.data();
            }
            const float* src_p = ctx.host_f32_in.data();
            g_thread_pool().parallel_for(r.num_queries, 16u, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    f32_to_bf16_range(src_p + static_cast<size_t>(gin[i]) * q_in_dim,
                                      dst_p + i * q_in_dim, q_in_dim);
                }
            });
            if (mapped_act) {
                plan->act_ion.flush(static_cast<size_t>(plan->off_in0), q_elems * sizeof(uint16_t));
            } else {
                plan->act_ion.upload(dst_p, q_elems * sizeof(uint16_t), plan->off_in0);
            }
        } else {
            if (!stage_f32_as_bf16(r.q_in, q_elems, plan->off_in0)) return GGML_STATUS_FAILED;
            q_raw_cached_in_host_f32 = true;
            if (mapped_act) {
                plan->act_ion.flush(static_cast<size_t>(plan->off_in0), q_elems * sizeof(uint16_t));
            }
        }
    } else {
        if (!stage_f32_as_bf16(r.q_in, q_elems, plan->off_in0) ||
            !stage_f32_as_bf16(r.k_in, k_elems, plan->off_in1) ||
            !stage_f32_as_bf16(r.v_in, v_elems, plan->off_in2)) {
            return GGML_STATUS_FAILED;
        }
        if (mapped_act) {
            const size_t flush_end = static_cast<size_t>(plan->off_in2) + v_elems * sizeof(uint16_t);
            if (flush_end > static_cast<size_t>(plan->off_in0)) {
                plan->act_ion.flush(static_cast<size_t>(plan->off_in0), flush_end - static_cast<size_t>(plan->off_in0));
            }
        }
    }
    if (window_size == 0) {
        const uint32_t valid_tail = r.num_kv % plan->b_kv;
        uint8_t* dyn_m = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->dyn_ion.map()) : nullptr;
        if (dyn_m) {
            auto* tm = reinterpret_cast<float*>(dyn_m + plan->dyn_tmask_off);
            for (uint32_t k = 0; k < plan->b_kv; ++k) tm[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
            plan->dyn_ion.flush(0, plan->b_kv * sizeof(float));
        } else {
            std::vector<float> tm(plan->b_kv);
            for (uint32_t k = 0; k < plan->b_kv; ++k) tm[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
            plan->dyn_ion.upload(tm.data(), tm.size() * sizeof(float), 0);
        }
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan->dyn_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    if (half_pack.dev_addr != 0) req.inputs.push_back({half_pack.dev_addr, make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(r.num_queries) * r.out_dim;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    const uint16_t* out_bf16_src = nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        out_bf16_src = m_out;
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        out_bf16_src = ctx.host_bf16_out.data();
    }

    if (r.gather_out_idx || r.residual_tensor) {
        std::vector<int32_t> gout;
        if (r.gather_out_idx) {
            gout.resize(r.num_queries);
            if (!read_tensor_to_host(r.gather_out_idx, gout.data(), r.num_queries * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            for (uint32_t i = 0; i < r.num_queries; ++i) {
                if (gout[i] < 0 || static_cast<uint32_t>(gout[i]) >= r.num_queries) {
                    return GGML_STATUS_FAILED;
                }
            }
        }
        const float* res_ptr = nullptr;
        std::vector<float> res_tmp;
        if (r.residual_tensor) {
            if (r.residual_tensor == r.q_in && q_raw_cached_in_host_f32 && r.out_dim == q_in_dim) {
                res_ptr = ctx.host_f32_in.data();
            } else {
                res_tmp.resize(out_elems);
                if (!read_tensor_to_host(r.residual_tensor, res_tmp.data(), out_elems * sizeof(float))) {
                    return GGML_STATUS_FAILED;
                }
                res_ptr = res_tmp.data();
            }
        }
        float* dst_f32 = ctx.host_f32_out.data();
        const uint32_t D_out = r.out_dim;
        g_thread_pool().parallel_for(r.num_queries, 16u, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                const size_t src_row = r.gather_out_idx ? static_cast<size_t>(gout[i]) : i;
                float* out_r = dst_f32 + i * D_out;
                bf16_to_f32_range(out_bf16_src + src_row * D_out, out_r, D_out);
                if (res_ptr) {
                    const float* rr = res_ptr + i * D_out;
                    uint32_t d = 0;
#if defined(__aarch64__)
                    for (; d + 4u <= D_out; d += 4u) {
                        vst1q_f32(out_r + d, vaddq_f32(vld1q_f32(out_r + d), vld1q_f32(rr + d)));
                    }
#endif
                    for (; d < D_out; ++d) out_r[d] += rr[d];
                }
            }
        });
    } else {
        bf16_to_f32_vec(out_bf16_src, ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(r.output_tensor, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

bool try_execute_bf16_matmul_npu(BackendContext& ctx, const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (!ggml_is_matrix(w) || !ggml_is_contiguous(w) || ggml_is_empty(w)) return false;
    if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || node->type != GGML_TYPE_F32) return false;
    if (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16) return false;
    if (!w->buffer || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);
    const uint32_t M = static_cast<uint32_t>(x->ne[1]);
    if (M < 4u || K < 16u || (K % 16u) != 0 || N < 16u) return false;
    BufferContext* wbuf = find_buffer(w->buffer);
    if (!wbuf) return false;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;

    VisionHalfPackHandle half_pack;
    uint8_t w_tag = kTagLayerWeights;
    uint64_t w_off = wbuf->offset_of(w);
    if (w->type == GGML_TYPE_F16) {
        std::vector<HalfProjection> parts = {{w_off, 0ULL, N, K}};
        half_pack = pack_vision_half_cached(*wbuf, *rt, parts, ctx.opt_mmap_ion);
        if (half_pack.dev_addr == 0) return false;
        w_tag = 17u;
        w_off = 0ULL;
    }

    const uint64_t key = reinterpret_cast<uintptr_t>(w->data) ^
                         (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(N) << 16) ^ K ^ 0x4d4d3443ULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        MultiCoreCmdBuffer cmd(rt->topology());
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = 0ULL;
        mm.tag_output = kTagLogitsOut;
        mm.offset_output = 0ULL;
        mm.tag_weight = w_tag;
        mm.offset_weight = w_off;
        mm.emit_barriers = true;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.finalize();

        CachedVisionAuxPlan built;
        built.act_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(M) * K * sizeof(uint16_t), 4096u));
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(M) * N * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
    }

    const size_t in_elems = static_cast<size_t>(M) * K;
    ctx.host_f32_in.resize(in_elems);
    if (!read_tensor_to_host(x, ctx.host_f32_in.data(), in_elems * sizeof(float))) return false;
    uint8_t* mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
    if (mapped) {
        f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped), in_elems);
        plan->act_ion.flush(0, in_elems * sizeof(uint16_t));
    } else {
        ctx.host_bf16_in.resize(in_elems);
        f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
        plan->act_ion.upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t), 0);
    }

    MultiFullnetRequest req;
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (half_pack.dev_addr != 0) req.inputs.push_back({half_pack.dev_addr, make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(M) * N;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(node, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    return true;
}

} // namespace cv84x6::backend
