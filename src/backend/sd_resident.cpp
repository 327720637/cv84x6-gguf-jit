#include "sd_resident.hpp"
#include "sd_npu.hpp"
#include "conversion.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend::sd_exec {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

constexpr size_t kInitialResidentBytes = 96ULL << 20; // 96 MiB initial pool (covers SD1.5 & Z-Image 512 without mid-graph realloc)
constexpr size_t kInitialAuxBytes      = 16ULL << 20; // 16 MiB aux bump arena (covers full 34-layer DiT with 0 resets)

const ggml_tensor* root_base_tensor(const ggml_tensor* t) {
    while (t && t->view_src) t = t->view_src;
    return t;
}

} // namespace

ResidentBf16Pool::ResidentBf16Pool(BareRuntime& rt, SdRuntimeState& st, ggml_cgraph* cgraph,
                                   const std::vector<int>& owner, const std::vector<SdGraphSegment>& segs,
                                   bool mmap)
    : rt_(rt), st_(st), cgraph_(cgraph), mmap_(mmap) {
    compute_liveness(owner, segs);
    // Size initial ION lazily for small graphs (e.g. auto-probe) to avoid stalling probes,
    // while pre-sizing full diffusion graphs (n_nodes >= 64) to avoid mid-graph realloc.
    const int n_nodes = cgraph_ ? ggml_graph_n_nodes(cgraph_) : 0;
    const size_t init_res = (n_nodes >= 64) ? kInitialResidentBytes : (4ULL << 20);
    const size_t init_aux = (n_nodes >= 64) ? kInitialAuxBytes : (1ULL << 20);
    if (!st_.resident_ion.valid() || st_.resident_ion.size() < init_res) {
        st_.ensure_resident_ion_preserve(rt_, init_res, 0u, mmap_);
    }
    if (!st_.aux_ion.valid() || st_.aux_ion.size() < init_aux) {
        st_.ensure_aux_ion(rt_, init_aux, mmap_);
    }
}

ResidentBf16Pool::GgmlRange ResidentBf16Pool::ggml_range_of(const ggml_tensor* t) {
    GgmlRange r;
    if (!t) return r;
    const ggml_tensor* base = root_base_tensor(t);
    if (!base || !base->buffer) return r;
    r.buf = base->buffer;
    if (auto* bctx = find_buffer(base->buffer)) {
        uint64_t total_view_offs = 0;
        const ggml_tensor* p = t;
        while (p && p->view_src) {
            total_view_offs += p->view_offs;
            p = p->view_src;
        }
        r.off = bctx->offset_of(base) + total_view_offs;
    } else {
        r.off = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data));
    }
    r.bytes = static_cast<uint64_t>(ggml_nbytes(t));
    return r;
}

bool ResidentBf16Pool::ranges_overlap(const GgmlRange& a, const GgmlRange& b) noexcept {
    if (!a.valid() || !b.valid() || a.buf != b.buf) return false;
    return (a.off < b.off + b.bytes) && (b.off < a.off + a.bytes);
}

void ResidentBf16Pool::compute_liveness(const std::vector<int>& owner,
                                        const std::vector<SdGraphSegment>& segs) {
    if (!cgraph_) return;
    const int n_nodes = ggml_graph_n_nodes(cgraph_);
    last_use_.reserve(static_cast<size_t>(n_nodes) * 2u);
    std::unordered_map<const ggml_tensor*, int> use_cnt;
    use_cnt.reserve(static_cast<size_t>(n_nodes) * 2u);

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph_, i);
        // A fused segment actually executes at seg.last_node_idx, so all inputs consumed by
        // any node owned by that segment MUST remain live through seg.last_node_idx!
        const int seg_id = (static_cast<size_t>(i) < owner.size()) ? owner[static_cast<size_t>(i)] : -1;
        const int eff_use_idx = (seg_id >= 0 && static_cast<size_t>(seg_id) < segs.size())
                                    ? std::max(i, segs[static_cast<size_t>(seg_id)].last_node_idx)
                                    : i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor* src = n->src[s];
            if (!src) continue;
            use_cnt[src]++;
            auto& lu = last_use_[src];
            if (eff_use_idx > lu) lu = eff_use_idx;
            // Extend lifetime of underlying view_src ancestors too
            const ggml_tensor* anc = src->view_src;
            int guard = 0;
            while (anc && guard++ < 8) {
                auto& alu = last_use_[anc];
                if (eff_use_idx > alu) alu = eff_use_idx;
                anc = anc->view_src;
            }
        }
    }
    // Compute per-node GGML byte ranges once so we can detect which nodes' output buffers
    // survive un-overwritten to the end of this cgraph (including cross-split live tensors
    // produced for a subsequent ggml_backend_sched split that lack GGML_TENSOR_FLAG_OUTPUT).
    std::vector<GgmlRange> node_ranges(static_cast<size_t>(n_nodes));
    std::vector<uint8_t> writes_mem(static_cast<size_t>(n_nodes), 0u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph_, i);
        node_ranges[static_cast<size_t>(i)] = ggml_range_of(n);
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE &&
            n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE) {
            writes_mem[static_cast<size_t>(i)] = 1u;
        }
    }

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph_, i);
        bool sink = (i == n_nodes - 1) ||
                    ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ||
                    (use_cnt.find(n) == use_cnt.end());
        if (!sink && writes_mem[static_cast<size_t>(i)] && node_ranges[static_cast<size_t>(i)].valid()) {
            bool overwritten_later = false;
            const auto& ri = node_ranges[static_cast<size_t>(i)];
            for (int j = i + 1; j < n_nodes; ++j) {
                if (writes_mem[static_cast<size_t>(j)] && ranges_overlap(ri, node_ranges[static_cast<size_t>(j)])) {
                    overwritten_later = true;
                    break;
                }
            }
            if (!overwritten_later) {
                sink = true;
            }
        }
        if (sink) {
            is_sink_[n] = 1u;
            last_use_[n] = n_nodes;
            const ggml_tensor* anc = n->view_src;
            int guard = 0;
            while (anc && guard++ < 8) {
                last_use_[anc] = n_nodes;
                anc = anc->view_src;
            }
        }
    }
}

void ResidentBf16Pool::sync_npu() {
    rt_.sync_if_inflight();
}

IonBuffer& ResidentBf16Pool::scratch_ion(size_t need_bytes) {
    if (!st_.act_ion.valid() || st_.act_ion.size() < need_bytes) {
        sync_npu();
        const size_t grow = std::max<size_t>(need_bytes, st_.act_ion.size() ? (st_.act_ion.size() * 2u) : (32ULL << 20));
        st_.ensure_act_ion(rt_, grow, mmap_);
    }
    return st_.act_ion;
}

uint64_t ResidentBf16Pool::alloc_aux(size_t bytes) {
    const size_t aligned = align_up_sz(std::max<size_t>(bytes, 256u), 256u);
    if (aux_cursor_ + aligned > st_.aux_ion.size()) {
        sync_npu();
        if (aligned > st_.aux_ion.size()) {
            const size_t grow = std::max<size_t>(aligned * 2u, st_.aux_ion.size() * 2u);
            st_.ensure_aux_ion(rt_, grow, mmap_);
        }
        aux_cursor_ = 0;
        pe_cache_.clear();
    }
    const uint64_t off = aux_cursor_;
    aux_cursor_ += aligned;
    return off;
}

void ResidentBf16Pool::reclaim_dead_slots() {
    for (auto it = by_tensor_.begin(); it != by_tensor_.end(); ) {
        const auto& e = it->second;
        if (!e.is_sink && e.last_use_idx >= 0 && e.last_use_idx < cur_node_idx_) {
            // Never reclaim a parent slot while an alias pointing into it is still live!
            bool has_live_alias = false;
            if (!e.is_alias && e.slot_bytes > 0) {
                const uint64_t lo = e.bf16_off;
                const uint64_t hi = e.bf16_off + e.slot_bytes;
                for (const auto& kv : by_tensor_) {
                    if (kv.second.is_alias &&
                        kv.second.bf16_off >= lo && kv.second.bf16_off < hi &&
                        (kv.second.is_sink || kv.second.last_use_idx >= cur_node_idx_)) {
                        has_live_alias = true;
                        break;
                    }
                }
            }
            if (has_live_alias) {
                ++it;
                continue;
            }
            if (!e.is_alias && e.slot_bytes > 0) {
                free_blocks_.push_back(FreeBlock{e.bf16_off, e.slot_bytes, e.last_use_idx});
            }
            it = by_tensor_.erase(it);
        } else {
            ++it;
        }
    }
    if (free_blocks_.size() > 1u) {
        std::sort(free_blocks_.begin(), free_blocks_.end(),
                  [](const FreeBlock& a, const FreeBlock& b) { return a.off < b.off; });
        size_t w = 0;
        for (size_t i = 0; i < free_blocks_.size(); ++i) {
            if (w > 0 &&
                free_blocks_[w - 1].off + free_blocks_[w - 1].bytes == free_blocks_[i].off &&
                free_blocks_[w - 1].ready_after_idx < cur_node_idx_ &&
                free_blocks_[i].ready_after_idx < cur_node_idx_) {
                free_blocks_[w - 1].bytes += free_blocks_[i].bytes;
                free_blocks_[w - 1].ready_after_idx =
                    std::max(free_blocks_[w - 1].ready_after_idx, free_blocks_[i].ready_after_idx);
            } else {
                free_blocks_[w++] = free_blocks_[i];
            }
        }
        free_blocks_.resize(w);
    }
    // Reclaim contiguous retired tail blocks back into resident_cursor_ to keep peak ION tight.
    while (!free_blocks_.empty() &&
           free_blocks_.back().ready_after_idx < cur_node_idx_ &&
           free_blocks_.back().off + free_blocks_.back().bytes == resident_cursor_) {
        resident_cursor_ = free_blocks_.back().off;
        free_blocks_.pop_back();
    }
}

uint64_t ResidentBf16Pool::alloc_resident_slot(size_t bytes, bool allow_recycle) {
    const size_t aligned = align_up_sz(std::max<size_t>(bytes, 256u), 256u);
    auto pop_best_fit = [&](uint64_t& out_off) -> bool {
        reclaim_dead_slots();
        size_t best_idx = free_blocks_.size();
        size_t best_sz = SIZE_MAX;
        for (size_t i = 0; i < free_blocks_.size(); ++i) {
            if (free_blocks_[i].ready_after_idx < cur_node_idx_ &&
                free_blocks_[i].bytes >= aligned && free_blocks_[i].bytes < best_sz) {
                best_sz = free_blocks_[i].bytes;
                best_idx = i;
            }
        }
        if (best_idx < free_blocks_.size()) {
            out_off = free_blocks_[best_idx].off;
            const size_t rem = free_blocks_[best_idx].bytes - aligned;
            if (rem >= 256u) {
                free_blocks_[best_idx].off += aligned;
                free_blocks_[best_idx].bytes = rem;
            } else {
                free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(best_idx));
            }
            return true;
        }
        return false;
    };

    uint64_t recycled_off = 0;
    if (allow_recycle && pop_best_fit(recycled_off)) {
        return recycled_off;
    }
    if (resident_cursor_ + aligned > st_.resident_ion.size()) {
        // Synchronize NPU first; once idle, retired free blocks and tail space can be safely
        // recycled even for CPU uploads before resorting to growing resident_ion.
        sync_npu();
        if (pop_best_fit(recycled_off)) {
            return recycled_off;
        }
        if (resident_cursor_ + aligned > st_.resident_ion.size()) {
            const size_t cur_sz = st_.resident_ion.size();
            const size_t capped_double = std::min<size_t>(cur_sz * 2u, cur_sz + (512ULL << 20));
            const size_t grow = std::max<size_t>(resident_cursor_ + aligned + (32ULL << 20), capped_double);
            st_.ensure_resident_ion_preserve(rt_, grow, static_cast<size_t>(resident_cursor_), mmap_);
        }
    }
    const uint64_t off = resident_cursor_;
    resident_cursor_ += aligned;
    return off;
}

void ResidentBf16Pool::materialize_entry(ResidentEntry& e) {
    if (!e.dirty_ggml || !e.tensor) return;
    sync_npu();
    download_bf16_to_tensor(st_.resident_ion, e.bf16_off, e.tensor, e.elems, mmap_);
    e.dirty_ggml = false;
    st_.stats.resident_downloads++;
    // Clear dirty flag on any alias pointing to the exact same (bf16_off, elems)
    for (auto& kv : by_tensor_) {
        if (kv.second.bf16_off == e.bf16_off && kv.second.elems == e.elems) {
            kv.second.dirty_ggml = false;
        }
    }
}

void ResidentBf16Pool::materialize_overlapping_dirty(const GgmlRange& r) {
    if (!r.valid()) return;
    for (auto& kv : by_tensor_) {
        if (kv.second.dirty_ggml && !kv.second.is_alias && ranges_overlap(kv.second.range, r)) {
            materialize_entry(kv.second);
        }
    }
}

void ResidentBf16Pool::invalidate_overlapping(const GgmlRange& r, const ggml_tensor* keep_tensor,
                                              const ggml_tensor* force_erase_tensor) {
    if (!r.valid()) return;
    for (auto it = by_tensor_.begin(); it != by_tensor_.end(); ) {
        if (it->first != keep_tensor && ranges_overlap(it->second.range, r)) {
            if (it->second.is_sink && it->second.dirty_ggml && !it->second.is_alias) {
                materialize_entry(it->second);
            }
            const bool force_erase = (force_erase_tensor != nullptr &&
                                      (it->first == force_erase_tensor ||
                                       it->first == force_erase_tensor->view_src));
            // If this resident tensor is still live for a later fused NPU segment (ggml_gallocr
            // frequently reuses an earlier tensor's GGML buffer address once intermediate nodes
            // like PERMUTE/CONT finish, e.g. Q/K/V MUL_MATs before fused JointAttention), keep
            // its resident_ion BF16 slot intact and only detach its GGML range association!
            if (!force_erase && it->second.last_use_idx >= cur_node_idx_) {
                it->second.range = GgmlRange{};
                it->second.dirty_ggml = false;
                ++it;
                continue;
            }
            if (!it->second.is_alias && it->second.slot_bytes > 0) {
                // Never allow this slot to be recycled during the current segment.
                const int retire = std::max(cur_node_idx_, it->second.last_use_idx);
                free_blocks_.push_back(FreeBlock{it->second.bf16_off, it->second.slot_bytes, retire});
            }
            it = by_tensor_.erase(it);
        } else {
            ++it;
        }
    }
}

bool ResidentBf16Pool::try_propagate_alias(const ggml_tensor* node) {
    if (!node || !node->src[0]) return false;
    if (node->op != GGML_OP_RESHAPE && node->op != GGML_OP_VIEW) return false;
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) return false;

    auto it = by_tensor_.find(node->src[0]);
    if (it == by_tensor_.end()) return false;
    const auto parent = it->second;

    size_t elem_off = 0;
    if (node->op == GGML_OP_VIEW) {
        // GGML stores the relative byte offset from node->src[0] in op_params[0..sizeof(size_t)-1],
        // whereas node->view_offs is cumulative from the root view_src (which may predate an in-place op).
        size_t rel_bytes = 0;
        std::memcpy(&rel_bytes, node->op_params, sizeof(rel_bytes));
        if ((rel_bytes % sizeof(float)) != 0) return false;
        elem_off = rel_bytes / sizeof(float);
    }
    const size_t n_elems = static_cast<size_t>(ggml_nelements(node));
    if (elem_off + n_elems > parent.elems) return false;

    ResidentEntry e;
    e.tensor = node;
    e.range = ggml_range_of(node);
    e.bf16_off = parent.bf16_off + static_cast<uint64_t>(elem_off) * sizeof(uint16_t);
    e.slot_bytes = 0;
    e.elems = n_elems;
    auto luit = last_use_.find(node);
    e.last_use_idx = (luit != last_use_.end()) ? luit->second : cur_node_idx_;
    e.dirty_ggml = parent.dirty_ggml;
    e.is_alias = true;
    e.is_sink = (is_sink_.find(node) != is_sink_.end());
    by_tensor_[node] = e;
    st_.stats.resident_aliases++;
    return true;
}

bool ResidentBf16Pool::lookup_resident_bf16(const ggml_tensor* t, uint64_t& out_bf16_off,
                                            size_t& out_elems) const {
    if (!t) return false;
    auto it = by_tensor_.find(t);
    if (it != by_tensor_.end()) {
        out_bf16_off = it->second.bf16_off;
        out_elems = it->second.elems;
        return true;
    }
    // Check if `t` is a contiguous F32 view inside an active resident entry
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        const GgmlRange tr = ggml_range_of(t);
        if (tr.valid()) {
            for (const auto& kv : by_tensor_) {
                const auto& e = kv.second;
                if (e.range.valid() && e.range.buf == tr.buf &&
                    tr.off >= e.range.off && tr.off + tr.bytes <= e.range.off + e.range.bytes &&
                    ((tr.off - e.range.off) % sizeof(float)) == 0) {
                    const uint64_t elem_delta = (tr.off - e.range.off) / sizeof(float);
                    out_bf16_off = e.bf16_off + elem_delta * sizeof(uint16_t);
                    out_elems = static_cast<size_t>(ggml_nelements(t));
                    return true;
                }
            }
        }
    }
    return false;
}

bool ResidentBf16Pool::ensure_input_bf16(const ggml_tensor* t, uint64_t& out_bf16_off, size_t& out_elems) {
    if (!t) return false;
    if (lookup_resident_bf16(t, out_bf16_off, out_elems)) {
        st_.stats.resident_hits++;
        return true;
    }
    // If `t` overlaps a dirty resident entry (e.g. non-contiguous view of a dirty NPU output),
    // materialize that dirty entry first so CPU fetch reads fresh values.
    const GgmlRange tr = ggml_range_of(t);
    materialize_overlapping_dirty(tr);

    const size_t n = static_cast<size_t>(ggml_nelements(t));
    // Never recycle a recently-freed slot for a CPU upload while NPU jobs may still be in-flight!
    const uint64_t off = alloc_resident_slot(n * sizeof(uint16_t), /*allow_recycle=*/false);
    upload_tensor_as_bf16(st_.resident_ion, off, t, n, mmap_);
    st_.stats.resident_uploads++;

    ResidentEntry e;
    e.tensor = t;
    e.range = tr;
    e.bf16_off = off;
    e.slot_bytes = align_up_sz(std::max<size_t>(n * sizeof(uint16_t), 256u), 256u);
    e.elems = n;
    auto luit = last_use_.find(t);
    e.last_use_idx = (luit != last_use_.end()) ? luit->second : cur_node_idx_;
    e.dirty_ggml = false;
    e.is_alias = false;
    e.is_sink = false;
    by_tensor_[t] = e;

    out_bf16_off = off;
    out_elems = n;
    return true;
}

uint64_t ResidentBf16Pool::alloc_output_bf16(const ggml_tensor* out, size_t elems) {
    const GgmlRange r = ggml_range_of(out);
    invalidate_overlapping(r, out, nullptr);
    const size_t bytes = align_up_sz(std::max<size_t>(elems * sizeof(uint16_t), 256u), 256u);
    const uint64_t off = alloc_resident_slot(bytes, /*allow_recycle=*/true);

    ResidentEntry e;
    e.tensor = out;
    e.range = r;
    e.bf16_off = off;
    e.slot_bytes = bytes;
    e.elems = elems;
    auto luit = last_use_.find(out);
    e.last_use_idx = (luit != last_use_.end()) ? luit->second : cur_node_idx_;
    e.dirty_ggml = true;
    e.is_alias = false;
    e.is_sink = (is_sink_.find(out) != is_sink_.end());
    by_tensor_[out] = e;
    return off;
}

bool ResidentBf16Pool::get_or_stage_pe_cos_sin(const ggml_tensor* pe_leaf, uint32_t tok_off, uint32_t S,
                                               uint32_t half_d, uint64_t& out_cos_off, uint64_t& out_sin_off) {
    if (!pe_leaf || S == 0 || half_d == 0) return false;
    PeCacheKey key{pe_leaf, tok_off, S, half_d};
    for (const auto& c : pe_cache_) {
        if (c.key == key) {
            out_cos_off = c.cos_off;
            out_sin_off = c.sin_off;
            return true;
        }
    }
    // If PE was computed inside the graph and still sits dirty in resident_ion, materialize it first.
    auto pit = by_tensor_.find(pe_leaf);
    if (pit != by_tensor_.end() && pit->second.dirty_ggml) {
        materialize_entry(pit->second);
    }
    materialize_overlapping_dirty(ggml_range_of(pe_leaf));
    auto pe_all = fetch_tensor_as_f32_flat(pe_leaf);
    const size_t tok_floats = static_cast<size_t>(4u) * half_d;
    const size_t start = static_cast<size_t>(tok_off) * tok_floats;
    const size_t need = static_cast<size_t>(S) * tok_floats;
    if (start + need > pe_all.size()) return false;

    // Sanity-check rotation matrix symmetry [[cos, -sin], [sin, cos]] on sample entry
    const float* p0 = pe_all.data() + start;
    if (std::fabs(p0[0] - p0[3]) > 1e-3f || std::fabs(p0[1] + p0[2]) > 1e-3f) return false;

    std::vector<float> cos_v, sin_v;
    extract_sd_pe_cos_sin(pe_all.data() + start, S, half_d, cos_v, sin_v);
    const size_t table_bytes = align_up_sz(cos_v.size() * sizeof(float), 256u);
    const uint64_t base_off = alloc_aux(table_bytes * 2u);
    out_cos_off = base_off;
    out_sin_off = base_off + table_bytes;
    stage_f32_to_ion(st_.aux_ion, out_cos_off, cos_v.data(), cos_v.size(), mmap_);
    stage_f32_to_ion(st_.aux_ion, out_sin_off, sin_v.data(), sin_v.size(), mmap_);
    if (mmap_ && st_.aux_ion.is_mapped()) {
        st_.aux_ion.flush(static_cast<size_t>(base_off), table_bytes * 2u);
    }
    pe_cache_.push_back(PeCacheEntry{key, out_cos_off, out_sin_off});
    return true;
}

void ResidentBf16Pool::before_cpu_fallback(const ggml_tensor* node) {
    if (!node) return;
    sync_npu();
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor* src = node->src[s];
        if (!src) continue;
        auto it = by_tensor_.find(src);
        if (it != by_tensor_.end() && it->second.dirty_ggml) {
            materialize_entry(it->second);
        }
        materialize_overlapping_dirty(ggml_range_of(src));
        if (src->view_src) {
            auto vit = by_tensor_.find(src->view_src);
            if (vit != by_tensor_.end() && vit->second.dirty_ggml) {
                materialize_entry(vit->second);
            }
            materialize_overlapping_dirty(ggml_range_of(src->view_src));
        }
    }
}

void ResidentBf16Pool::after_cpu_fallback(const ggml_tensor* node) {
    if (!node) return;
    // Do not invalidate on zero-data-movement alias ops if we ever fell back on them
    if (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE) return;
    invalidate_overlapping(ggml_range_of(node), nullptr, node);
}

void ResidentBf16Pool::finalize_graph() {
    sync_npu();
    if (!cgraph_) return;
    const int n_nodes = ggml_graph_n_nodes(cgraph_);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph_, i);
        if (is_sink_.find(n) == is_sink_.end()) continue;
        auto it = by_tensor_.find(n);
        if (it != by_tensor_.end() && it->second.dirty_ggml) {
            materialize_entry(it->second);
        } else {
            materialize_overlapping_dirty(ggml_range_of(n));
        }
    }
}

#endif // CV84X6_ENABLE_BMLIB

} // namespace cv84x6::backend::sd_exec
