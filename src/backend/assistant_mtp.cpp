#include "mtp.hpp"
#include "assistant_request.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

ggml_status execute_matched_assistant_mtp_graph(BackendContext& ctx, const MatchedMtpGraph& m) {
    if (m.layers.empty()) return GGML_STATUS_FAILED;
    for (const auto& l : m.layers) {
        if (l.is_gdn || l.is_moe || !l.kv_shared || !l.k_cache || !l.v_cache) {
            return GGML_STATUS_FAILED;
        }
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    AssistantRequest request{ctx, m, rt};
    if (!request.prepare()) return GGML_STATUS_FAILED;
    request.execute_chunks();
    request.execute_head();
    request.publish_hidden();
    request.publish_logits();
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

bool AssistantRequest::prepare() {
    wbuf0 = find_buffer(m.eh_proj_w->buffer);
    head_wbuf = find_buffer(m.shared_head_norm_w->buffer);
    if (!wbuf0 || !head_wbuf) return false;
    for (const auto& l : m.layers) {
        if (l.attn_norm_w->buffer != m.eh_proj_w->buffer ||
            l.wq->buffer != m.eh_proj_w->buffer ||
            l.wo->buffer != m.eh_proj_w->buffer ||
            l.w_down->buffer != m.eh_proj_w->buffer) {
            return false;
        }
    }
    if (m.post_proj_w && m.post_proj_w->buffer != m.shared_head_norm_w->buffer) return false;
    if (m.has_lm_head && m.lm_head_w->buffer != m.shared_head_norm_w->buffer) return false;

    if ((H_draft % 64u) != 0 || (H_in % 64u) != 0) return false;

    // 1. Discover distinct external KV domains (e.g. SWA head_dim=256, Full head_dim=512)
    layer_domain.resize(m.layers.size());

    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& l = m.layers[i];
        BufferContext* kb = find_buffer(l.k_cache->buffer);
        if (!kb || l.v_cache->buffer != l.k_cache->buffer) return false;
        const uint32_t ms = static_cast<uint32_t>(l.k_cache->ne[1]);
        const uint32_t ns = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
        if (ns != 1u) return false;
        const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;

        int found = -1;
        for (size_t d = 0; d < domains.size(); ++d) {
            if (domains[d].kv_buf == kb &&
                domains[d].max_seq == ms &&
                domains[d].head_dim == l.head_dim &&
                domains[d].n_kv_heads == l.n_kv_heads &&
                domains[d].rotary_dim == rdim &&
                domains[d].rope.mode == l.rope.mode &&
                domains[d].rope.freq_base == l.rope.freq_base &&
                domains[d].rope.freq_factors == l.rope.freq_factors &&
                domains[d].ref_layer->kq_mask == l.kq_mask &&
                domains[d].ref_layer->kv_rows == l.kv_rows) {
                found = static_cast<int>(d);
                break;
            }
        }
        if (found < 0) {
            if (domains.size() >= 2u) return false;
            AssistKvDomain dom;
            dom.kv_buf = kb;
            dom.max_seq = ms;
            dom.n_kv_streams = ns;
            dom.head_dim = l.head_dim;
            dom.n_kv_heads = l.n_kv_heads;
            dom.rotary_dim = rdim;
            dom.rope = l.rope;
            dom.ref_layer = &l;
            if (domains.empty()) {
                dom.tag_k_read = kTagKvKRead;
                dom.tag_v_read = kTagKvVRead;
            } else {
                dom.tag_k_read = 18u;
                dom.tag_v_read = 19u;
            }
            found = static_cast<int>(domains.size());
            domains.push_back(std::move(dom));
        }
        layer_domain[i] = static_cast<uint32_t>(found);
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_n_heads = std::max(max_n_heads, l.n_heads);
        max_n_kv_heads = std::max(max_n_kv_heads, l.n_kv_heads);
        max_head_dim = std::max(max_head_dim, l.head_dim);
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
    }

    // Read positions once from layer 0
    mrope_used = (domains[0].rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * m.M) : m.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(domains[0].rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return false;
    }

    // Read freq_factors, kq_mask, kv_rows per domain
    for (auto& dom : domains) {
        const float* ff_ptr = nullptr;
        if (dom.rope.freq_factors != nullptr) {
            const size_t ff_n = static_cast<size_t>(ggml_nelements(dom.rope.freq_factors));
            dom.freq_factors.resize(ff_n);
            if (!read_tensor_to_host(dom.rope.freq_factors, dom.freq_factors.data(), ff_n * sizeof(float))) {
                return false;
            }
            ff_ptr = dom.freq_factors.data();
        }
        build_rope_freq_table(dom.rope, ff_ptr, dom.head_dim, dom.rope_table);

        if (dom.ref_layer->kq_mask != nullptr) {
            dom.has_mask = true;
            dom.mask_cols = static_cast<uint32_t>(dom.ref_layer->kq_mask->ne[0]);
            const size_t ne = static_cast<size_t>(dom.mask_cols) * m.M;
            dom.mask_f16.resize(ne);
            if (!read_tensor_to_host(dom.ref_layer->kq_mask, dom.mask_f16.data(), ne * sizeof(uint16_t))) {
                return false;
            }
        }
        if (dom.ref_layer->kv_rows != nullptr) {
            dom.has_kv_rows = true;
            dom.kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, dom.ref_layer->kv_rows->ne[1]));
            if (!dom.has_mask || dom.ref_layer->kv_rows->ne[0] != dom.mask_cols || (m.M % dom.kv_rows_slices) != 0) {
                return false;
            }
            const size_t ne = static_cast<size_t>(dom.mask_cols) * dom.kv_rows_slices;
            dom.kv_rows.resize(ne);
            if (!read_tensor_to_host(dom.ref_layer->kv_rows, dom.kv_rows.data(), ne * sizeof(int32_t))) {
                return false;
            }
        }
    }

    // Resolve eh_proj, post_proj, lm_head weights
    auto resolve_proj = [&](const ggml_tensor* t, BufferContext* buf,
                            bool& is_bf16, RepackedTensorInfo& meta,
                            uint64_t& w_off, uint64_t& q_off) -> bool {
        if (!t) return false;
        if (t->type == GGML_TYPE_BF16) {
            is_bf16 = true;
            w_off = buf->offset_of(t);
            q_off = 0;
            return true;
        }
        is_bf16 = false;
        BufferContext* tb = nullptr;
        if (!resolve_weight_meta(t, tb, meta)) return false;
        w_off = meta.w_offset;
        q_off = meta.q_offset;
        return true;
    };

    if (!resolve_proj(m.eh_proj_w, wbuf0, eh_is_bf16, eh_meta, eh_w_off, eh_q_off)) {
        return false;
    }
    if (m.post_proj_w && !resolve_proj(m.post_proj_w, head_wbuf, post_is_bf16, post_meta, post_w_off, post_q_off)) {
        return false;
    }
    if (m.has_lm_head && !resolve_proj(m.lm_head_w, head_wbuf, lm_is_bf16, lm_meta, lm_w_off, lm_q_off)) {
        return false;
    }
    return input.prepare_output_ids(ctx, m) && input.prepare_rows(ctx, m, H_in);
}

uint32_t AssistantRequest::dom_max_active_kv(const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M) {
    if (!dom.has_mask) {
        uint32_t max_col = 0;
        for (uint32_t i = 0; i < cur_M; ++i) {
            int32_t p = ctx.host_pos_buf[c0 + i];
            if (p > 0) max_col = std::max<uint32_t>(max_col, static_cast<uint32_t>(p));
        }
        return std::min(max_col, dom.max_seq - 1u);
    }
    uint32_t max_col = 0;
    const uint32_t rows_per_slice = dom.has_kv_rows ? (m.M / dom.kv_rows_slices) : m.M;
    for (uint32_t i = 0; i < cur_M; ++i) {
        const uint32_t row = c0 + i;
        const uint16_t* mrow = dom.mask_f16.data() + static_cast<size_t>(row) * dom.mask_cols;
        if (dom.has_kv_rows) {
            const uint32_t s = row / rows_per_slice;
            const int32_t* rrow = dom.kv_rows.data() + static_cast<size_t>(s) * dom.mask_cols;
            for (uint32_t c = 0; c < dom.mask_cols; ++c) {
                if (ggml_fp16_to_fp32(mrow[c]) > -1e30f) {
                    const int32_t cell = rrow[c];
                    if (cell >= 0 && static_cast<uint32_t>(cell) < dom.max_seq) {
                        max_col = std::max(max_col, static_cast<uint32_t>(cell));
                    }
                }
            }
        } else {
            for (uint32_t c = dom.mask_cols; c-- > 0;) {
                if (ggml_fp16_to_fp32(mrow[c]) > -1e30f) {
                    max_col = std::max(max_col, std::min(c, dom.max_seq - 1u));
                    break;
                }
            }
        }
    }
    return max_col;
}

void AssistantRequest::dom_fill_mask(const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M, uint32_t bucket,
                                     float* dst) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const uint32_t rows_per_slice = dom.has_kv_rows ? (m.M / dom.kv_rows_slices) : m.M;
    for (uint32_t i = 0; i < cur_M; ++i) {
        float* out_row = dst + static_cast<size_t>(i) * bucket;
        std::fill(out_row, out_row + bucket, neg_inf);
        const uint32_t row = c0 + i;
        if (!dom.has_mask) {
            const uint32_t lim = std::min<uint32_t>(bucket, static_cast<uint32_t>(std::max<int32_t>(0, ctx.host_pos_buf[row])) + 1u);
            std::fill(out_row, out_row + lim, 0.0f);
            continue;
        }
        const uint16_t* mrow = dom.mask_f16.data() + static_cast<size_t>(row) * dom.mask_cols;
        if (dom.has_kv_rows) {
            const uint32_t s = row / rows_per_slice;
            const int32_t* rrow = dom.kv_rows.data() + static_cast<size_t>(s) * dom.mask_cols;
            for (uint32_t c = 0; c < dom.mask_cols; ++c) {
                const float mv = ggml_fp16_to_fp32(mrow[c]);
                if (mv > -1e30f) {
                    const int32_t cell = rrow[c];
                    if (cell >= 0 && static_cast<uint32_t>(cell) < bucket) {
                        out_row[cell] = mv;
                    }
                }
            }
        } else {
            const uint32_t lim = std::min(dom.mask_cols, bucket);
            for (uint32_t c = 0; c < lim; ++c) {
                out_row[c] = ggml_fp16_to_fp32(mrow[c]);
            }
        }
    }
}

void AssistantRequest::execute_chunks() {
    ctx.begin_logits_generation();
    ctx.last_mask_kv_bucket = 0;

    const uint32_t chunk_cap = std::min(m.M, 256u);
    single_launch = (m.M <= 8u && input.outids_identity);
    if (!single_launch) {
        collected_norm_bf16.assign(static_cast<size_t>(m.M) * H_draft, 0);
    }

    for (uint32_t c0 = 0; c0 < m.M; c0 += chunk_cap) {
        const uint32_t cur_M = std::min(chunk_cap, m.M - c0);
        std::vector<uint32_t> dom_buckets(domains.size(), 64u);
        uint64_t plan_key = m.structural_hash ^ 0x4153535400000000ULL ^ (static_cast<uint64_t>(cur_M) << 32);
        for (size_t d = 0; d < domains.size(); ++d) {
            const uint32_t max_col = dom_max_active_kv(domains[d], c0, cur_M);
            dom_buckets[d] = choose_kv_bucket(max_col + 1u, domains[d].max_seq, cur_M > 16u);
            plan_key = (plan_key ^ (static_cast<uint64_t>(dom_buckets[d]) << (16u * d))) * 0x9e3779b97f4a7c15ULL;
        }
        const bool fuse_here = (c0 == 0u && cur_M == m.M && single_launch);
        plan_key ^= (fuse_here ? 0x1000000000000ULL : 0ULL);

        CachedMtpPlan* plan = nullptr;
        if (cur_M == 1u || cur_M == chunk_cap) {
            auto it = ctx.mtp_plans.find(plan_key);
            if (it != ctx.mtp_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.mtp_plans.size() >= BackendContext::kMaxMtpPlans && !ctx.mtp_lru.empty()) {
                    uint64_t ev = ctx.mtp_lru.front();
                    ctx.mtp_lru.pop_front();
                    ctx.mtp_plans.erase(ev);
                }
                auto ins = ctx.mtp_plans.emplace(
                    plan_key, build_assist_plan(cur_M, dom_buckets, fuse_here, fuse_here));
                ctx.mtp_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_mtp_key == plan_key && plan_key != 0 && ctx.tail_mtp_plan.chunk_M == cur_M) {
                plan = &ctx.tail_mtp_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                ctx.tail_mtp_plan = build_assist_plan(cur_M, dom_buckets, fuse_here, fuse_here);
                ctx.tail_mtp_key = plan_key;
                plan = &ctx.tail_mtp_plan;
            }
        }
        last_nl = plan->neuron_layout;
        last_post_off = plan->post_proj_out_off;

        ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_total_bytes);
        if (plan->includes_lm_head) {
            ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_M) * m.draft_vocab_size * sizeof(uint16_t));
        }

        // Upload e_in & h_in (when !has_enorm_hnorm, pack directly into eh_concat [cur_M, 2*H_in] BF16!)
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (!m.has_enorm_hnorm) {
            const size_t concat_bytes = static_cast<size_t>(cur_M) * (2u * H_in) * sizeof(uint16_t);
            std::vector<uint16_t> tmp_cat;
            uint16_t* dst_cat = nullptr;
            if (m_neu) {
                dst_cat = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.eh_concat);
            } else {
                tmp_cat.resize(static_cast<size_t>(cur_M) * (2u * H_in));
                dst_cat = tmp_cat.data();
            }
            for (uint32_t r = 0; r < cur_M; ++r) {
                uint16_t* row_e = dst_cat + static_cast<size_t>(r) * (2u * H_in);
                uint16_t* row_h = row_e + H_in;
                if (input.use_fused_e_get_rows) {
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, input.embd_gt, input.tok_ids_ptr + c0 + r, 1u,
                                              H_in, m.tok_embd_scale, row_e);
                } else {
                    std::memcpy(row_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0 + r) * H_in,
                                H_in * sizeof(uint16_t));
                }
                std::memcpy(row_h, ctx.host_bf16_h_in.data() + static_cast<size_t>(c0 + r) * H_in,
                            H_in * sizeof(uint16_t));
            }
            if (m_neu) {
                ctx.neuron_ion.flush(plan->neuron_layout.eh_concat, concat_bytes);
            } else {
                ctx.neuron_ion.upload(tmp_cat.data(), concat_bytes, plan->neuron_layout.eh_concat);
            }
        } else {
            const size_t chunk_bytes = static_cast<size_t>(cur_M) * H_in * sizeof(uint16_t);
            if (m_neu) {
                auto* dst_e = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.e_in);
                if (input.use_fused_e_get_rows) {
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, input.embd_gt, input.tok_ids_ptr + c0, cur_M,
                                              H_in, m.tok_embd_scale, dst_e);
                } else {
                    std::memcpy(dst_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * H_in, chunk_bytes);
                }
                std::memcpy(m_neu + plan->neuron_layout.h_in,
                            ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * H_in, chunk_bytes);
                const size_t e_off = static_cast<size_t>(plan->neuron_layout.e_in);
                const size_t h_off = static_cast<size_t>(plan->neuron_layout.h_in);
                const size_t lo = std::min(e_off, h_off);
                const size_t hi = std::max(e_off, h_off) + chunk_bytes;
                if (hi - lo <= 2u * chunk_bytes + 4096u) {
                    ctx.neuron_ion.flush(lo, hi - lo);
                } else {
                    ctx.neuron_ion.flush(e_off, chunk_bytes);
                    ctx.neuron_ion.flush(h_off, chunk_bytes);
                }
            } else {
                if (input.use_fused_e_get_rows) {
                    ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * H_in);
                    dequant_embd_rows_to_bf16(m.tok_embd_weight, input.embd_gt, input.tok_ids_ptr + c0, cur_M,
                                              H_in, m.tok_embd_scale, ctx.host_bf16_in.data());
                    ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.e_in);
                } else {
                    ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * H_in,
                                          chunk_bytes, plan->neuron_layout.e_in);
                }
                ctx.neuron_ion.upload(ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * H_in,
                                      chunk_bytes, plan->neuron_layout.h_in);
            }
        }

        // Fill RoPE + Attention mask for all KV domains
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                std::memcpy(chunk_pos.data() + ax * cur_M,
                            ctx.host_pos_buf.data() + ax * m.M + c0, cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        auto fill_domains_rm = [&](uint8_t* base_p) {
            for (size_t d = 0; d < domains.size(); ++d) {
                const auto& rl = plan->domain_rope_layouts[d];
                auto* cos_p = reinterpret_cast<float*>(base_p + rl.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base_p + rl.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base_p + rl.mask_off);
                compute_ggml_rope_cos_sin_fast(domains[d].rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
                dom_fill_mask(domains[d], c0, cur_M, dom_buckets[d], mask_p);
            }
        };
        uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_domains_rm(m_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_total_bytes);
            fill_domains_rm(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        // Single 4-core NPU launch!
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (const auto& dom : domains) {
            req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(dom.tag_k_read, 0), 0});
            req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(dom.tag_v_read, 0), 0});
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (plan->includes_lm_head) {
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            fused_lm_ran = true;
        }
        if (plan->includes_post_proj) {
            fused_post_ran = true;
        }
        plan->cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        if (!single_launch) {
            const size_t nbytes = static_cast<size_t>(cur_M) * H_draft * sizeof(uint16_t);
            const uint8_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_out) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.layer_neuron.norm, nbytes);
                std::memcpy(collected_norm_bf16.data() + static_cast<size_t>(c0) * H_draft,
                            m_out + plan->neuron_layout.layer_neuron.norm, nbytes);
            } else {
                ctx.neuron_ion.download(collected_norm_bf16.data() + static_cast<size_t>(c0) * H_draft,
                                        nbytes, plan->neuron_layout.layer_neuron.norm);
            }
        }
    }
}

} // namespace cv84x6::backend
