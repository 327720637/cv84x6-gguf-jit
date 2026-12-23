#include "graph_cache.hpp"

#include <algorithm>

namespace cv84x6::backend {

namespace {

// O(1) cgraph structural match cache (eliminates per-token ~1,000-node reverse DAG traversal)
inline size_t cgraph_total_view_offset(const ggml_tensor* t) {
    size_t off = 0;
    int guard = 0;
    while (t != nullptr && guard++ < 8) {
        off += t->view_offs;
        t = t->view_src;
    }
    return off;
}

bool is_output_crop(const ggml_tensor* t, const ggml_tensor* ids) {
    return ids && t && t->op == GGML_OP_GET_ROWS && t->src[1] == ids;
}

// Pointer equality alone cannot distinguish recycled tensors. The ordinary
// probes compare the two producer pointers, extents and view offsets. Recheck
// the layouts that allow a flat read, including single-row and empty batches.
bool output_layout_matches(const CachedCgraphLlmEntry& e, const ggml_tensor* t) {
    const auto* ids = e.matched.inp_out_ids;
    if (!is_output_crop(t, ids) || e.matched.has_hc) return true;
    const auto* src = t->src[0];
    auto matrix = [](const ggml_tensor* a, ggml_type type, int64_t width, int64_t rows) {
        const size_t element = type == GGML_TYPE_I32 ? sizeof(int32_t) : sizeof(float);
        const size_t stride = width * element;
        return a && a->type == type && a->ne[0] == width && a->ne[1] == rows &&
               a->ne[2] == 1 && a->ne[3] == 1 && a->nb[0] == element && a->nb[1] == stride &&
               a->nb[2] == stride * rows && a->nb[3] == a->nb[2];
    };
    if (!matrix(src, GGML_TYPE_F32, t->ne[0], e.matched.M) ||
        !matrix(t, GGML_TYPE_F32, t->ne[0], e.matched.n_outputs) ||
        !matrix(ids, GGML_TYPE_I32, e.matched.n_outputs, 1)) return false;
    if (ids->op == GGML_OP_NONE) return !ids->view_src && !ids->view_offs;
    // An input view must itself have a probe, guarding its original source.
    const auto* end = e.probe_ptr + e.n_probes;
    const auto* base = ids->src[0];
    return (ids->op == GGML_OP_VIEW || ids->op == GGML_OP_RESHAPE) &&
           base && base->op == GGML_OP_NONE && ids->view_src == base && base->type == ids->type &&
           ids->view_offs <= ggml_nbytes(base) && ggml_nbytes(ids) <= ggml_nbytes(base) - ids->view_offs &&
           std::find(e.probe_ptr, end, ids) != end;
}

} // namespace

const CachedCgraphLlmEntry* lookup_cgraph_llm_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes) {
    for (const auto& e : ctx.cgraph_llm_cache) {
        if (e.cgraph != cgraph || e.n_nodes != n_nodes) continue;
        bool ok = true;
        for (size_t p = 0; p < e.n_probes; ++p) {
            const ggml_tensor* t = ggml_graph_node(cgraph, e.probe_idx[p]);
            const size_t t_voff = cgraph_total_view_offset(t);
            const size_t s0_voff = (t && t->src[0]) ? cgraph_total_view_offset(t->src[0]) : 0;
            const size_t s1_voff = (t && t->src[1]) ? cgraph_total_view_offset(t->src[1]) : 0;
            const size_t s5_voff = (t && t->src[5]) ? cgraph_total_view_offset(t->src[5]) : 0;
            const int64_t s1_ne0 = (t && t->src[1]) ? t->src[1]->ne[0] : -1;
            const int32_t p1 = t ? op_param_i32(t, 1) : 0;
            const int32_t p2 = t ? op_param_i32(t, 2) : 0;
            if (t != e.probe_ptr[p] || t->data != e.probe_data[p] ||
                t->src[0] != e.probe_src0_ptr[p] || t->src[1] != e.probe_src1_ptr[p] ||
                t->op != e.probe_op[p] ||
                t->ne[0] != e.probe_ne0[p] || t->ne[1] != e.probe_ne1[p] ||
                t->ne[2] != e.probe_ne2[p] || t->ne[3] != e.probe_ne3[p] ||
                t_voff != e.probe_view_offs[p] ||
                s0_voff != e.probe_src0_view_offs[p] ||
                s1_voff != e.probe_src1_view_offs[p] ||
                s5_voff != e.probe_src5_view_offs[p] ||
                s1_ne0 != e.probe_src1_ne0[p] ||
                p1 != e.probe_op_param1[p] ||
                p2 != e.probe_op_param2[p] || !output_layout_matches(e, t)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ctx.stats.cgraph_cache_hits++;
            return &e;
        }
    }
    return nullptr;
}

const CachedCgraphLlmEntry& insert_cgraph_llm_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes,
                                                    int prefix_end, MatchedLlmGraph&& matched) {
    CachedCgraphLlmEntry e;
    e.cgraph = cgraph;
    e.n_nodes = n_nodes;
    e.prefix_end = prefix_end;
    e.matched = std::move(matched);
    auto add_probe = [&](int idx) {
        if (idx < 0 || idx >= n_nodes || e.n_probes >= CachedCgraphLlmEntry::kMaxProbes) return;
        for (size_t k = 0; k < e.n_probes; ++k) {
            if (e.probe_idx[k] == idx) return;
        }
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        e.probe_idx[e.n_probes] = idx;
        e.probe_ptr[e.n_probes] = t;
        e.probe_data[e.n_probes] = t->data;
        e.probe_src0_ptr[e.n_probes] = t->src[0];
        e.probe_src1_ptr[e.n_probes] = t->src[1];
        e.probe_op[e.n_probes] = t->op;
        e.probe_ne0[e.n_probes] = t->ne[0];
        e.probe_ne1[e.n_probes] = t->ne[1];
        e.probe_ne2[e.n_probes] = t->ne[2];
        e.probe_ne3[e.n_probes] = t->ne[3];
        e.probe_view_offs[e.n_probes] = cgraph_total_view_offset(t);
        e.probe_src0_view_offs[e.n_probes] = t->src[0] ? cgraph_total_view_offset(t->src[0]) : 0;
        e.probe_src1_view_offs[e.n_probes] = t->src[1] ? cgraph_total_view_offset(t->src[1]) : 0;
        e.probe_src5_view_offs[e.n_probes] = t->src[5] ? cgraph_total_view_offset(t->src[5]) : 0;
        e.probe_src1_ne0[e.n_probes] = t->src[1] ? t->src[1]->ne[0] : -1;
        e.probe_op_param1[e.n_probes] = op_param_i32(t, 1);
        e.probe_op_param2[e.n_probes] = op_param_i32(t, 2);
        e.n_probes++;
    };
    add_probe(0);
    if (prefix_end > 0) add_probe(prefix_end - 1);
    add_probe(n_nodes - 1);
    add_probe(e.matched.h_nextn_write_idx);
    if (e.matched.last_node_idx >= 0) add_probe(e.matched.last_node_idx);
    // Reserve probes for every use of the same selection, not just the
    // first GET_ROWS. Guard the consumers too, in case an edge is rewired.
    if (const auto* ids = e.matched.inp_out_ids) {
        for (int i = 0; i < n_nodes; ++i) {
            const auto* t = ggml_graph_node(cgraph, i);
            if (t == ids || is_output_crop(t, ids) ||
                is_output_crop(t->src[0], ids) || is_output_crop(t->src[1], ids)) {
                add_probe(i);
                if (e.n_probes == CachedCgraphLlmEntry::kMaxProbes) {
                    e.cgraph = nullptr; // This invocation only, never reuse a partial guard.
                    break;
                }
            }
        }
    }
    // Probe first FA, GDN, SSM_CONV, FILL, state CPY, and non-embedding GET_ROWS nodes so
    // rs_head/rs_zero/rs_in_place/n_streams changes NEVER alias across slots!
    bool got_fa = false, got_gdn = false, got_conv = false, got_fill = false, got_cpy = false, got_rs_gr = false;
    for (int i = 0; i < n_nodes && !(got_fa && got_gdn && got_conv && got_fill && got_cpy && got_rs_gr); ++i) {
        const ggml_tensor* t = ggml_graph_node(cgraph, i);
        if (!got_fa && t->op == GGML_OP_FLASH_ATTN_EXT) { add_probe(i); got_fa = true; }
        else if (!got_gdn && t->op == GGML_OP_GATED_DELTA_NET) { add_probe(i); got_gdn = true; }
        else if (!got_conv && t->op == GGML_OP_SSM_CONV) { add_probe(i); got_conv = true; }
        else if (!got_fill && t->op == GGML_OP_FILL) { add_probe(i); got_fill = true; }
        else if (!got_cpy && t->op == GGML_OP_CPY) { add_probe(i); got_cpy = true; }
        else if (!got_rs_gr && t->op == GGML_OP_GET_ROWS &&
                 !is_output_crop(t, e.matched.inp_out_ids) &&
                 t->src[0] != e.matched.tok_embd_weight &&
                 t->src[0] != e.matched.ple_table_w &&
                 t->src[0] != e.matched.gated_ple_tok_embd_w) {
            add_probe(i);
            got_rs_gr = true;
        }
    }
    // Probe all trailing sampling nodes (both single-row sampling_tail and multi-row sampled_rows)
    if (e.matched.sampling_tail.valid || !e.matched.sampled_rows.empty()) {
        for (int i = n_nodes - 1; i >= 0 && e.n_probes < CachedCgraphLlmEntry::kMaxProbes; --i) {
            const ggml_tensor* t = ggml_graph_node(cgraph, i);
            if (t == e.matched.logits_tensor) break;
            if (t->op == GGML_OP_ARGMAX || t->op == GGML_OP_VIEW || t->op == GGML_OP_GET_ROWS) {
                add_probe(i);
            }
        }
    }
    // Evenly sample interior nodes across the graph for O(1) structural guard
    for (int s = 1; s <= 8; ++s) {
        add_probe((n_nodes * s) / 9);
    }
    if (ctx.cgraph_llm_cache.size() >= BackendContext::kMaxCgraphCache) {
        ctx.cgraph_llm_cache.erase(ctx.cgraph_llm_cache.begin());
    }
    ctx.cgraph_llm_cache.push_back(std::move(e));
    return ctx.cgraph_llm_cache.back();
}

const CachedCgraphMtpEntry* lookup_cgraph_mtp_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes) {
    for (const auto& e : ctx.cgraph_mtp_cache) {
        if (e.cgraph != cgraph || e.n_nodes != n_nodes) continue;
        bool ok = true;
        for (size_t p = 0; p < e.n_probes; ++p) {
            const ggml_tensor* t = ggml_graph_node(cgraph, e.probe_idx[p]);
            if (t != e.probe_ptr[p] || t->op != e.probe_op[p] ||
                t->ne[0] != e.probe_ne0[p] || t->ne[1] != e.probe_ne1[p] ||
                cgraph_total_view_offset(t) != e.probe_view_offs[p]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ctx.stats.cgraph_cache_hits++;
            return &e;
        }
    }
    return nullptr;
}

const CachedCgraphMtpEntry& insert_cgraph_mtp_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes,
                                                    int prefix_end, MatchedMtpGraph&& matched) {
    CachedCgraphMtpEntry e;
    e.cgraph = cgraph;
    e.n_nodes = n_nodes;
    e.prefix_end = prefix_end;
    e.matched = std::move(matched);
    auto add_probe = [&](int idx) {
        if (idx < 0 || idx >= n_nodes || e.n_probes >= CachedCgraphMtpEntry::kMaxProbes) return;
        for (size_t k = 0; k < e.n_probes; ++k) {
            if (e.probe_idx[k] == idx) return;
        }
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        e.probe_idx[e.n_probes] = idx;
        e.probe_ptr[e.n_probes] = t;
        e.probe_op[e.n_probes] = t->op;
        e.probe_ne0[e.n_probes] = t->ne[0];
        e.probe_ne1[e.n_probes] = t->ne[1];
        e.probe_view_offs[e.n_probes] = cgraph_total_view_offset(t);
        e.n_probes++;
    };
    add_probe(0);
    add_probe(n_nodes - 1);
    if (e.matched.last_node_idx >= 0) add_probe(e.matched.last_node_idx);
    for (int i = 0; i < n_nodes && e.n_probes < CachedCgraphMtpEntry::kMaxProbes; ++i) {
        const ggml_tensor* t = ggml_graph_node(cgraph, i);
        if (t->op == GGML_OP_CONCAT || t->op == GGML_OP_FLASH_ATTN_EXT ||
            t->op == GGML_OP_TOP_K || t->op == GGML_OP_SET_ROWS) {
            add_probe(i);
        }
    }
    for (int s = 1; s <= 6; ++s) {
        add_probe((n_nodes * s) / 7);
    }
    if (ctx.cgraph_mtp_cache.size() >= BackendContext::kMaxCgraphCache) {
        ctx.cgraph_mtp_cache.erase(ctx.cgraph_mtp_cache.begin());
    }
    ctx.cgraph_mtp_cache.push_back(std::move(e));
    return ctx.cgraph_mtp_cache.back();
}

bool lookup_cgraph_sd_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes) {
    for (const auto& e : ctx.cgraph_sd_cache) {
        if (e.cgraph != cgraph || e.n_nodes != n_nodes) continue;
        bool ok = true;
        for (size_t p = 0; p < e.n_probes; ++p) {
            const ggml_tensor* t = ggml_graph_node(cgraph, e.probe_idx[p]);
            if (t != e.probe_ptr[p] || t->data != e.probe_data[p] ||
                t->src[0] != e.probe_src0_ptr[p] || t->src[1] != e.probe_src1_ptr[p] ||
                t->op != e.probe_op[p] ||
                t->ne[0] != e.probe_ne0[p] || t->ne[1] != e.probe_ne1[p] ||
                t->ne[2] != e.probe_ne2[p] || t->ne[3] != e.probe_ne3[p] ||
                cgraph_total_view_offset(t) != e.probe_view_offs[p] ||
                op_param_i32(t, 1) != e.probe_op_param1[p] ||
                op_param_i32(t, 2) != e.probe_op_param2[p]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ctx.stats.cgraph_cache_hits++;
            return true;
        }
    }
    return false;
}

void insert_cgraph_sd_cache(BackendContext& ctx, ggml_cgraph* cgraph, int n_nodes) {
    if (!cgraph || n_nodes <= 0) return;
    CachedCgraphSdEntry e;
    e.cgraph = cgraph;
    e.n_nodes = n_nodes;
    auto add_probe = [&](int idx) {
        if (idx < 0 || idx >= n_nodes || e.n_probes >= CachedCgraphSdEntry::kMaxProbes) return;
        for (size_t k = 0; k < e.n_probes; ++k) {
            if (e.probe_idx[k] == idx) return;
        }
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        e.probe_idx[e.n_probes] = idx;
        e.probe_ptr[e.n_probes] = t;
        e.probe_data[e.n_probes] = t->data;
        e.probe_src0_ptr[e.n_probes] = t->src[0];
        e.probe_src1_ptr[e.n_probes] = t->src[1];
        e.probe_op[e.n_probes] = t->op;
        e.probe_ne0[e.n_probes] = t->ne[0];
        e.probe_ne1[e.n_probes] = t->ne[1];
        e.probe_ne2[e.n_probes] = t->ne[2];
        e.probe_ne3[e.n_probes] = t->ne[3];
        e.probe_view_offs[e.n_probes] = cgraph_total_view_offset(t);
        e.probe_op_param1[e.n_probes] = op_param_i32(t, 1);
        e.probe_op_param2[e.n_probes] = op_param_i32(t, 2);
        e.n_probes++;
    };
    add_probe(0);
    add_probe(n_nodes - 1);
    bool got_conv = false, got_gn = false, got_ts = false, got_fa = false, got_mm = false;
    // A rejected LLM graph can run through the segment executor. Do not let
    // that shortcut bypass output-index validation when the graph is reused.
    bool has_state = false, has_rows = false;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* t = ggml_graph_node(cgraph, i);
        has_state |= t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_GATED_DELTA_NET;
        has_rows |= t->op == GGML_OP_GET_ROWS && t->src[0] && t->src[0]->type == GGML_TYPE_F32;
        if (has_state && has_rows) return;
        if (!got_conv && t->op == GGML_OP_CONV_2D) { add_probe(i); got_conv = true; }
        else if (!got_gn && t->op == GGML_OP_GROUP_NORM) { add_probe(i); got_gn = true; }
        else if (!got_ts && t->op == GGML_OP_TIMESTEP_EMBEDDING) { add_probe(i); got_ts = true; }
        else if (!got_fa && t->op == GGML_OP_FLASH_ATTN_EXT) { add_probe(i); got_fa = true; }
        else if (!got_mm && t->op == GGML_OP_MUL_MAT) { add_probe(i); got_mm = true; }
    }
    for (int s = 1; s <= 12; ++s) {
        add_probe((n_nodes * s) / 13);
    }
    if (ctx.cgraph_sd_cache.size() >= BackendContext::kMaxCgraphCache) {
        ctx.cgraph_sd_cache.erase(ctx.cgraph_sd_cache.begin());
    }
    ctx.cgraph_sd_cache.push_back(e);
}

} // namespace cv84x6::backend
