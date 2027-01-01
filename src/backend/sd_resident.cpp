#include "sd_resident.hpp"
#include "sd_npu.hpp"
#include "conversion.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <chrono>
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
                                   bool mmap, SdRuntimeState::CachedGraphPlan* cached_plan)
    : rt_(rt), st_(st), cgraph_(cgraph), mmap_(mmap) {
    const int n_nodes = cgraph_ ? ggml_graph_n_nodes(cgraph_) : 0;
    size_t init_res = (n_nodes >= 64) ? kInitialResidentBytes : (4ULL << 20);
    if (cached_plan && cached_plan->has_liveness) {
        last_use_ = cached_plan->last_use;
        is_sink_ = cached_plan->is_sink;
        init_res = cached_plan->init_res_bytes;
    } else {
        compute_liveness(owner, segs);
        // Size initial ION lazily for small graphs (e.g. auto-probe) to avoid stalling probes,
        // while pre-sizing full diffusion graphs (n_nodes >= 64) from exact liveness peak to
        // eliminate mid-graph resident_ion reallocation + D2D copy + cache invalidation overhead.
        if (n_nodes >= 64 && !segs.empty()) {
            struct LiveEvent { int pos; int8_t delta_sign; size_t bytes; };
            std::vector<LiveEvent> events;
            events.reserve(segs.size() * 2u);
            for (const auto& s : segs) {
                if (!s.output) continue;
                const size_t b = align_up_sz(static_cast<size_t>(ggml_nelements(s.output)) * 2ULL, 4096u);
                auto it = last_use_.find(s.output);
                const int end_idx = (it != last_use_.end()) ? it->second : n_nodes;
                if (end_idx < s.last_node_idx) continue;
                events.push_back(LiveEvent{s.last_node_idx, 1, b});
                events.push_back(LiveEvent{end_idx, -1, b});
            }
            std::sort(events.begin(), events.end(), [](const LiveEvent& a, const LiveEvent& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.delta_sign > b.delta_sign; // Add before subtract for inclusive [start, end]
            });
            size_t live = 0, peak_live = 0;
            for (const auto& ev : events) {
                if (ev.delta_sign > 0) {
                    live += ev.bytes;
                    if (live > peak_live) peak_live = live;
                } else {
                    live -= ev.bytes;
                }
            }
            // Add 25% headroom for fragmentation/aliasing, capped at 2 GiB
            const size_t est = align_up_sz(peak_live + peak_live / 4u + (16ULL << 20), 4096u);
            const size_t kMaxPrealloc = 2ULL << 30;
            if (est > init_res) {
                init_res = std::min(est, kMaxPrealloc);
            }
        }
        if (cached_plan) {
            cached_plan->last_use = last_use_;
            cached_plan->is_sink = is_sink_;
            cached_plan->init_res_bytes = init_res;
            cached_plan->has_liveness = true;
        }
    }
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
            // Extend lifetime of underlying view_src ancestors (and contiguous CONT chains) too
            const ggml_tensor* anc = src->view_src;
            if (!anc && src->op == GGML_OP_CONT && src->src[0] && ggml_is_contiguous(src->src[0])) {
                anc = src->src[0];
            }
            int guard = 0;
            while (anc && guard++ < 64) {
                auto& alu = last_use_[anc];
                if (eff_use_idx > alu) alu = eff_use_idx;
                if (anc->view_src) {
                    anc = anc->view_src;
                } else if (anc->op == GGML_OP_CONT && anc->src[0] && ggml_is_contiguous(anc->src[0])) {
                    anc = anc->src[0];
                } else {
                    break;
                }
            }
        }
    }
    // Also extend liveness for segment inputs rewritten during planning (e.g. substituting an
    // earlier contiguous CONT(v) for a strided VIEW operand, or unwrapping strided per-token mod views)
    // so their resident_ion slots are never reclaimed before the consuming segment executes.
    auto extend_lu = [&](const ggml_tensor* t, int u) {
        if (!t) return;
        use_cnt[t]++;
        auto& lu = last_use_[t];
        if (u > lu) lu = u;
        const ggml_tensor* anc = t->view_src;
        if (!anc && t->op == GGML_OP_CONT && t->src[0] && ggml_is_contiguous(t->src[0])) {
            anc = t->src[0];
        }
        int guard = 0;
        while (anc && guard++ < 64) {
            auto& alu = last_use_[anc];
            if (u > alu) alu = u;
            if (anc->view_src) {
                anc = anc->view_src;
            } else if (anc->op == GGML_OP_CONT && anc->src[0] && ggml_is_contiguous(anc->src[0])) {
                anc = anc->src[0];
            } else {
                break;
            }
        }
    };
    for (const auto& s : segs) {
        const int u = s.last_node_idx;
        const ggml_tensor* seg_ins[] = {s.input, s.elem_b, s.concat_b, s.lin_residual, s.gres_residual,
                                        s.adaln_scale, s.adaln_scale1, s.adaln_shift, s.adaln_shift1,
                                        s.adaln_mask, s.gres_gate, s.gres_gate1, s.gres_mask,
                                        s.attn_q, s.attn_k, s.attn_v,
                                        s.concat_a_4d.base, s.concat_b_4d.base, s.copy_src_4d.base,
                                        s.conv1d_residual, s.conv1d_res_4d.base};
        for (const ggml_tensor* t : seg_ins) extend_lu(t, u);
        if (s.cfg_dit) {
            extend_lu(s.cfg_dit->cond_in, u);
            extend_lu(s.cfg_dit->ada_precomputed, u);
            extend_lu(s.cfg_dit->att_k_in.base, u);
            extend_lu(s.cfg_dit->att_v_in.base, u);
            extend_lu(s.cfg_dit->cnn_c1_in.base, u);
            extend_lu(s.cfg_dit->cnn_c2_in.base, u);
        }
        for (const auto& bi : s.batch_items) {
            extend_lu(bi.input, u);
            extend_lu(bi.pre_gres_residual, u);
            extend_lu(bi.pre_gres_gate, u);
            extend_lu(bi.adaln_scale, u);
            extend_lu(bi.adaln_shift, u);
            extend_lu(bi.post_gres_residual, u);
            extend_lu(bi.post_gres_gate, u);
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

    // Reverse-sweep interval-merged overwrite detection: O(N) instead of O(N^2),
    // identical semantics for detecting which nodes' output buffers survive un-overwritten.
    struct ByteInterval { uint64_t lo, hi; };
    std::unordered_map<ggml_backend_buffer_t, std::vector<ByteInterval>> overwritten;
    auto overlaps_any = [](const std::vector<ByteInterval>& ivs, uint64_t lo, uint64_t hi) noexcept -> bool {
        for (const auto& iv : ivs) {
            if (lo < iv.hi && iv.lo < hi) return true;
            if (iv.lo >= hi) break;
        }
        return false;
    };
    auto insert_interval = [](std::vector<ByteInterval>& ivs, uint64_t lo, uint64_t hi) {
        auto it = std::lower_bound(ivs.begin(), ivs.end(), lo,
                                   [](const ByteInterval& a, uint64_t v) { return a.hi < v; });
        if (it == ivs.end() || hi < it->lo) {
            ivs.insert(it, ByteInterval{lo, hi});
            return;
        }
        it->lo = std::min(it->lo, lo);
        it->hi = std::max(it->hi, hi);
        auto nxt = it + 1;
        while (nxt != ivs.end() && nxt->lo <= it->hi) {
            it->hi = std::max(it->hi, nxt->hi);
            nxt = ivs.erase(nxt);
        }
    };

    for (int i = n_nodes - 1; i >= 0; --i) {
        const ggml_tensor* n = ggml_graph_node(cgraph_, i);
        const auto& ri = node_ranges[static_cast<size_t>(i)];
        bool sink = (i == n_nodes - 1) ||
                    ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ||
                    (use_cnt.find(n) == use_cnt.end());
        if (!sink && writes_mem[static_cast<size_t>(i)] && ri.valid()) {
            auto oit = overwritten.find(ri.buf);
            if (oit == overwritten.end() || !overlaps_any(oit->second, ri.off, ri.off + ri.bytes)) {
                sink = true;
            }
        }
        if (writes_mem[static_cast<size_t>(i)] && ri.valid()) {
            insert_interval(overwritten[ri.buf], ri.off, ri.off + ri.bytes);
        }
        if (sink) {
            is_sink_[n] = 1u;
            last_use_[n] = n_nodes;
            const ggml_tensor* anc = n->view_src;
            if (!anc && n->op == GGML_OP_CONT && n->src[0] && ggml_is_contiguous(n->src[0])) {
                anc = n->src[0];
            }
            int guard = 0;
            while (anc && guard++ < 64) {
                last_use_[anc] = n_nodes;
                if (anc->view_src) {
                    anc = anc->view_src;
                } else if (anc->op == GGML_OP_CONT && anc->src[0] && ggml_is_contiguous(anc->src[0])) {
                    anc = anc->src[0];
                } else {
                    break;
                }
            }
        }
    }
}

void ResidentBf16Pool::sync_npu() {
    rt_.sync_if_inflight();
    inflight_tail_hi_ = 0;
    direct_device_dirty_.clear();
}

IonBuffer& ResidentBf16Pool::scratch_ion(size_t need_bytes) {
    if (!st_.act_ion.valid() || st_.act_ion.size() < need_bytes) {
        if (st_.profile_enabled) st_.prof.scratch_grow_syncs++;
        sync_npu();
        const size_t grow = std::max<size_t>(need_bytes, st_.act_ion.size() ? (st_.act_ion.size() * 2u) : (32ULL << 20));
        st_.ensure_act_ion(rt_, grow, mmap_);
    }
    return st_.act_ion;
}

uint64_t ResidentBf16Pool::alloc_aux(size_t bytes) {
    if (st_.profile_enabled) st_.prof.aux_alloc_calls++;
    const size_t aligned = align_up_sz(std::max<size_t>(bytes, 256u), 256u);
    if (aux_cursor_ + aligned > st_.aux_ion.size()) {
        if (st_.profile_enabled) st_.prof.aux_wrap_syncs++;
        sync_npu();
        if (aligned > st_.aux_ion.size()) {
            const size_t grow = std::max<size_t>(aligned * 2u, st_.aux_ion.size() * 2u);
            st_.ensure_aux_ion(rt_, grow, mmap_);
        }
        aux_cursor_ = 0;
        aux_f32_cache_.clear();
    }
    const uint64_t off = aux_cursor_;
    aux_cursor_ += aligned;
    return off;
}

void ResidentBf16Pool::reclaim_dead_slots() {
    if (cur_node_idx_ == last_reclaim_idx_) return;
    last_reclaim_idx_ = cur_node_idx_;
    for (auto it = by_tensor_.begin(); it != by_tensor_.end(); ) {
        const auto& e = it->second;
        if (!e.is_sink && e.last_use_idx >= 0 && e.last_use_idx < cur_node_idx_) {
            // Never reclaim a parent slot while an alias or batched slice pointing into it is still live!
            bool has_live_child = false;
            if (has_aliased_slots_ && e.slot_bytes > 0) {
                const uint64_t lo = e.bf16_off;
                const uint64_t hi = e.bf16_off + e.slot_bytes;
                for (const auto& kv : by_tensor_) {
                    if (kv.first != it->first &&
                        kv.second.bf16_off >= lo && kv.second.bf16_off < hi &&
                        (kv.second.is_sink || kv.second.last_use_idx >= cur_node_idx_)) {
                        has_live_child = true;
                        break;
                    }
                }
            }
            if (has_live_child) {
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
    // Never let a host CPU upload (!allow_recycle) overwrite tail space recently reclaimed
    // from dead slots while earlier NPU launches may still be reading it in-flight!
    if (!allow_recycle && inflight_tail_hi_ > resident_cursor_) {
        if (inflight_tail_hi_ + aligned <= st_.resident_ion.size()) {
            const size_t gap = static_cast<size_t>(inflight_tail_hi_ - resident_cursor_);
            free_blocks_.push_back(FreeBlock{resident_cursor_, gap, cur_node_idx_ - 1});
            resident_cursor_ = inflight_tail_hi_;
        } else {
            sync_npu();
            if (pop_best_fit(recycled_off)) {
                return recycled_off;
            }
        }
    }
    if (resident_cursor_ + aligned > st_.resident_ion.size()) {
        // Synchronize NPU first; once idle, retired free blocks and tail space can be safely
        // recycled even for CPU uploads before resorting to growing resident_ion.
        if (st_.profile_enabled) st_.prof.res_grow_syncs++;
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
    if (resident_cursor_ > inflight_tail_hi_) inflight_tail_hi_ = resident_cursor_;
    return off;
}

void ResidentBf16Pool::materialize_entry(ResidentEntry& e) {
    if (!e.dirty_ggml || !e.tensor) return;
    const auto t0 = st_.profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (st_.profile_enabled) st_.prof.materialize_syncs++;
    sync_npu();
    download_bf16_to_tensor(st_.resident_ion, e.bf16_off, e.tensor, e.elems, mmap_);
    e.dirty_ggml = false;
    st_.stats.resident_downloads++;
    if (st_.profile_enabled) {
        st_.prof.materialize_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    // Clear dirty flag ONLY on aliases pointing to the exact same (bf16_off, elems)
    // AND the exact same GGML RAM range (a contiguous CONT alias has its own GGML buffer!).
    for (auto& kv : by_tensor_) {
        if (kv.second.bf16_off == e.bf16_off && kv.second.elems == e.elems &&
            kv.second.range.valid() && e.range.valid() &&
            kv.second.range.buf == e.range.buf &&
            kv.second.range.off == e.range.off &&
            kv.second.range.bytes == e.range.bytes) {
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
            const bool force_erase = (force_erase_tensor != nullptr &&
                                      (it->first == force_erase_tensor ||
                                       it->first == force_erase_tensor->view_src));
            const bool fully_covered = (it->second.range.valid() &&
                                        r.off <= it->second.range.off &&
                                        r.off + r.bytes >= it->second.range.off + it->second.range.bytes);
            if ((it->second.is_sink || (force_erase && !fully_covered)) &&
                it->second.dirty_ggml && !it->second.is_alias) {
                materialize_entry(it->second);
            }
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
    const bool is_cont = (node->op == GGML_OP_CONT);
    if (!is_cont &&
        node->op != GGML_OP_RESHAPE && node->op != GGML_OP_VIEW &&
        node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(node)) {
        return false;
    }
    if (is_cont && (!ggml_is_contiguous(node->src[0]) ||
                    ggml_nelements(node) != ggml_nelements(node->src[0]))) {
        return false;
    }

    if (by_tensor_.find(node->src[0]) == by_tensor_.end()) return false;
    const GgmlRange nr = ggml_range_of(node);
    if (is_cont) {
        invalidate_overlapping(nr, node, nullptr);
    }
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
    e.range = nr;
    e.bf16_off = parent.bf16_off + static_cast<uint64_t>(elem_off) * sizeof(uint16_t);
    e.slot_bytes = 0;
    e.elems = n_elems;
    auto luit = last_use_.find(node);
    e.last_use_idx = (luit != last_use_.end()) ? luit->second : cur_node_idx_;
    e.dirty_ggml = is_cont ? true : parent.dirty_ggml;
    e.is_alias = true;
    e.is_sink = (is_sink_.find(node) != is_sink_.end());
    by_tensor_[node] = e;
    has_aliased_slots_ = true;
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
                if (e.tensor && ggml_is_contiguous(e.tensor) &&
                    e.range.valid() && e.range.buf == tr.buf &&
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
    // If `t` overlaps a dirty resident entry (e.g. non-contiguous view of a dirty NPU output)
    // or an in-flight direct device write (e.g. NPU CPY into external ION), sync/materialize first
    // so the CPU upload reads coherent data!
    const GgmlRange tr = ggml_range_of(t);
    if (tr.valid()) {
        for (const auto& dr : direct_device_dirty_) {
            if (ranges_overlap(dr, tr)) {
                sync_npu();
                break;
            }
        }
    }
    materialize_overlapping_dirty(tr);

    const size_t n = static_cast<size_t>(ggml_nelements(t));
    // Never recycle a recently-freed slot for a CPU upload while NPU jobs may still be in-flight!
    const auto t0 = st_.profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint64_t off = alloc_resident_slot(n * sizeof(uint16_t), /*allow_recycle=*/false);
    upload_tensor_as_bf16(st_.resident_ion, off, t, n, mmap_);
    st_.stats.resident_uploads++;
    if (st_.profile_enabled) {
        st_.prof.upload_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }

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
    invalidate_overlapping(r, out, (out && out->view_src) ? out : nullptr);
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

uint64_t ResidentBf16Pool::alloc_batched_outputs_bf16(const std::vector<const ggml_tensor*>& outs,
                                                      const std::vector<size_t>& elems_per_out) {
    size_t total_elems = 0;
    int max_lu = cur_node_idx_;
    bool any_sink = false;
    for (size_t i = 0; i < outs.size(); ++i) {
        invalidate_overlapping(ggml_range_of(outs[i]), outs[i],
                               (outs[i] && outs[i]->view_src) ? outs[i] : nullptr);
        total_elems += elems_per_out[i];
        auto luit = last_use_.find(outs[i]);
        if (luit != last_use_.end() && luit->second > max_lu) max_lu = luit->second;
        if (is_sink_.find(outs[i]) != is_sink_.end()) any_sink = true;
    }
    const size_t total_bytes = align_up_sz(std::max<size_t>(total_elems * sizeof(uint16_t), 256u), 256u);
    const uint64_t base_off = alloc_resident_slot(total_bytes, /*allow_recycle=*/true);

    uint64_t cur_off = base_off;
    for (size_t i = 0; i < outs.size(); ++i) {
        ResidentEntry e;
        e.tensor = outs[i];
        e.range = ggml_range_of(outs[i]);
        e.bf16_off = cur_off;
        e.slot_bytes = (i == 0) ? total_bytes : 0u;
        e.elems = elems_per_out[i];
        auto luit = last_use_.find(outs[i]);
        e.last_use_idx = (i == 0) ? max_lu : ((luit != last_use_.end()) ? luit->second : cur_node_idx_);
        e.dirty_ggml = true;
        e.is_alias = false;
        e.is_sink = (i == 0) ? (any_sink || is_sink_.find(outs[i]) != is_sink_.end())
                             : (is_sink_.find(outs[i]) != is_sink_.end());
        by_tensor_[outs[i]] = e;
        if (i > 0) has_aliased_slots_ = true;
        cur_off += static_cast<uint64_t>(elems_per_out[i]) * sizeof(uint16_t);
    }
    return base_off;
}

bool ResidentBf16Pool::get_or_stage_pe_cos_sin(const ggml_tensor* pe_leaf, uint32_t tok_off, uint32_t S,
                                               uint32_t half_d, uint64_t& out_cos_dev_addr) {
    if (!pe_leaf || S == 0 || half_d == 0) return false;
    // If PE was computed inside the graph and still sits dirty in resident_ion, materialize it first.
    auto pit = by_tensor_.find(pe_leaf);
    if (pit != by_tensor_.end() && pit->second.dirty_ggml) {
        materialize_entry(pit->second);
    }
    materialize_overlapping_dirty(ggml_range_of(pe_leaf));
    return st_.get_or_stage_pe_persistent(rt_, pe_leaf, tok_off, S, half_d, mmap_, out_cos_dev_addr);
}

bool ResidentBf16Pool::get_or_stage_f32_aux(const ggml_tensor* t, size_t n_elems, uint64_t& out_dev_addr) {
    if (!t || n_elems == 0) return false;
    auto it = aux_f32_cache_.find(t);
    if (it != aux_f32_cache_.end()) {
        out_dev_addr = it->second;
        return true;
    }
    prepare_cpu_read(t);
    auto v = fetch_tensor_as_f32_flat(t);
    if (v.size() < n_elems) return false;
    const uint64_t aux_off = alloc_aux(n_elems * sizeof(float));
    upload_f32_to_ion(st_.aux_ion, aux_off, v.data(), n_elems, mmap_);
    out_dev_addr = st_.aux_ion.device_addr() + aux_off;
    aux_f32_cache_[t] = out_dev_addr;
    return true;
}

void ResidentBf16Pool::prepare_cpu_read(const ggml_tensor* t) {
    if (!t) return;
    const GgmlRange tr = ggml_range_of(t);
    if (tr.valid()) {
        for (const auto& dr : direct_device_dirty_) {
            if (ranges_overlap(dr, tr)) {
                sync_npu();
                break;
            }
        }
    }
    auto it = by_tensor_.find(t);
    if (it != by_tensor_.end() && it->second.dirty_ggml) {
        materialize_entry(it->second);
    }
    materialize_overlapping_dirty(tr);
    const ggml_tensor* anc = t->view_src;
    int guard = 0;
    while (anc && guard++ < 8) {
        const GgmlRange ar = ggml_range_of(anc);
        if (ar.valid()) {
            for (const auto& dr : direct_device_dirty_) {
                if (ranges_overlap(dr, ar)) {
                    sync_npu();
                    break;
                }
            }
        }
        auto vit = by_tensor_.find(anc);
        if (vit != by_tensor_.end() && vit->second.dirty_ggml) {
            materialize_entry(vit->second);
        }
        materialize_overlapping_dirty(ar);
        anc = anc->view_src;
    }
}

void ResidentBf16Pool::prepare_device_ion_read(const ggml_tensor* t) {
    if (!t) return;
    // NPU-to-NPU direct ION reads are already ordered after earlier in-flight NPU writes on the same
    // command queue, so only materialize dirty resident_ion entries that overlap `t`.
    auto it = by_tensor_.find(t);
    if (it != by_tensor_.end() && it->second.dirty_ggml) {
        materialize_entry(it->second);
    }
    materialize_overlapping_dirty(ggml_range_of(t));
    const ggml_tensor* anc = t->view_src;
    int guard = 0;
    while (anc && guard++ < 8) {
        auto vit = by_tensor_.find(anc);
        if (vit != by_tensor_.end() && vit->second.dirty_ggml) {
            materialize_entry(vit->second);
        }
        materialize_overlapping_dirty(ggml_range_of(anc));
        anc = anc->view_src;
    }
}

void ResidentBf16Pool::on_direct_device_write(const ggml_tensor* dst_base, uint64_t byte_off, uint64_t byte_len) {
    if (!dst_base || !dst_base->buffer) return;
    const ggml_tensor* root = root_base_tensor(dst_base);
    if (!root || !root->buffer) return;
    if (auto* bctx = find_buffer(root->buffer)) {
        const uint64_t root_off = bctx->offset_of(root);
        GgmlRange wr;
        wr.buf = root->buffer;
        wr.off = root_off + byte_off;
        wr.bytes = byte_len;
        invalidate_overlapping(wr, nullptr, nullptr);
        direct_device_dirty_.push_back(wr);
        bctx->write_epoch.fetch_add(1, std::memory_order_release);
        std::lock_guard<std::mutex> lk(bctx->mu);
        bctx->host_shadows.erase(root_off);
    }
}

ResidentBf16Pool::~ResidentBf16Pool() {
    if (st_.has_transient_weights()) {
        rt_.sync_if_inflight();
        st_.clear_transient_weights();
    }
}

void ResidentBf16Pool::before_cpu_fallback(const ggml_tensor* node) {
    if (!node) return;
    if (st_.profile_enabled) st_.prof.cpu_fb_syncs++;
    sync_npu();
    st_.clear_transient_weights();
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        prepare_cpu_read(node->src[s]);
    }
}

void ResidentBf16Pool::after_cpu_fallback(const ggml_tensor* node) {
    if (!node) return;
    // Do not invalidate on zero-data-movement alias ops if we ever fell back on them
    if (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
        node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) return;
    invalidate_overlapping(ggml_range_of(node), nullptr, node);
    aux_f32_cache_.clear();
    // Bump write_epoch immediately so any subsequent weight read in the SAME graph
    // sees the updated storage version instead of hitting a stale cached weight pack.
    auto bump_buf = [](ggml_backend_buffer_t b) {
        if (!b || ggml_backend_buffer_is_host(b)) return;
        if (auto* bc = find_buffer(b)) {
            bc->write_epoch.fetch_add(1, std::memory_order_release);
        }
    };
    bump_buf(node->buffer);
    if (node->view_src && node->view_src->buffer != node->buffer) {
        bump_buf(node->view_src->buffer);
    }
}

void ResidentBf16Pool::finalize_graph() {
    sync_npu();
    st_.clear_transient_weights();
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
