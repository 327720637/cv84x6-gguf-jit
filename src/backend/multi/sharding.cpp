#include "sharding.hpp"
#include "../buffer.hpp"
#include "../common.hpp"
#include "../device.hpp"
#include "../weights.hpp"
#include "cv84x6/gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

namespace {

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

size_t compute_local_alloc_size(const ggml_tensor* t, bool is_weights_usage) {
    if (!t) return 0;
    if (is_weights_usage && is_repackable_weight(t)) {
        size_t w = 0, qr = 0, qb = 0, es = 0, tot = 0;
        uint32_t bits = 0, gs = 0;
        calc_repacked_layout(t, w, qr, qb, es, tot, bits, gs);
        return align_up_sz(tot, 4096u);
    }
    return align_up_sz(ggml_nbytes(t), 4096u);
}

void init_synthetic_tensor(ggml_tensor& dst,
                           const MultiTensorRecord& rec,
                           const int64_t ne_local[4],
                           ggml_backend_buffer_t rank_buf_handle,
                           uint64_t rank_base_addr,
                           uint64_t rank_off) {
    std::memset(&dst, 0, sizeof(dst));
    dst.type = rec.type;
    dst.buffer = rank_buf_handle;
    for (int d = 0; d < 4; ++d) dst.ne[d] = ne_local[d];
    const size_t blck = static_cast<size_t>(ggml_blck_size(rec.type));
    const size_t tsz = ggml_type_size(rec.type);
    dst.nb[0] = tsz;
    const size_t n_blcks = std::max<size_t>(1u, (static_cast<size_t>(ne_local[0]) + std::max<size_t>(1u, blck) - 1u) /
                                                    std::max<size_t>(1u, blck));
    dst.nb[1] = n_blcks * tsz;
    dst.nb[2] = dst.nb[1] * static_cast<size_t>(ne_local[1]);
    dst.nb[3] = dst.nb[2] * static_cast<size_t>(ne_local[2]);
    dst.op = GGML_OP_NONE;
    dst.data = reinterpret_cast<void*>(static_cast<uintptr_t>(rank_base_addr + rank_off));
    const size_t copy_len = std::min(rec.name.size(), sizeof(dst.name) - 1u);
    std::memcpy(dst.name, rec.name.data(), copy_len);
    dst.name[copy_len] = '\0';
}

void compute_rank_ne_local(const MultiTensorPlacement& pl,
                           size_t n_ranks,
                           size_t rank,
                           int64_t ne_local[4]) {
    for (int d = 0; d < 4; ++d) ne_local[d] = pl.rec.ne[d];
    const uint32_t rep = std::max<uint32_t>(1u, pl.kv_group_rep);
    const uint32_t n_slices = static_cast<uint32_t>(n_ranks / rep);
    const uint32_t s_idx = static_cast<uint32_t>(rank / rep);
    switch (pl.kind) {
        case TensorShardKind::ColSplit:
            ne_local[1] = static_cast<int64_t>(
                aligned_shard_len(static_cast<uint32_t>(pl.rec.ne[1]), n_slices, s_idx, pl.split_align));
            break;
        case TensorShardKind::GdnQkvSplit:
        case TensorShardKind::GdnConvSplit:
        case TensorShardKind::GdnQkvZSplit:
        case TensorShardKind::GdnBetaAlphaSplit:
            ne_local[1] = pl.rec.ne[1] / static_cast<int64_t>(n_ranks);
            break;
        case TensorShardKind::GateUpExpsSplit:
            ne_local[1] = 2 * static_cast<int64_t>(
                aligned_shard_len(static_cast<uint32_t>(pl.rec.ne[1] / 2),
                                  static_cast<uint32_t>(n_ranks), static_cast<uint32_t>(rank), pl.split_align));
            break;
        case TensorShardKind::GdnHead1dSplit:
            ne_local[0] = static_cast<int64_t>(
                aligned_shard_len(static_cast<uint32_t>(pl.rec.ne[0]), n_slices, s_idx, pl.split_align));
            break;
        case TensorShardKind::KvHeadSplit:
            ne_local[0] = pl.rec.ne[0] / static_cast<int64_t>(n_slices);
            break;
        case TensorShardKind::RowSplit:
            ne_local[0] = static_cast<int64_t>(
                aligned_shard_len(static_cast<uint32_t>(pl.rec.ne[0]),
                                  static_cast<uint32_t>(n_ranks), static_cast<uint32_t>(rank), pl.split_align));
            break;
        case TensorShardKind::GdnStateSplit:
            ne_local[0] = pl.rec.ne[0] / static_cast<int64_t>(n_ranks);
            break;
        case TensorShardKind::Replicated:
        case TensorShardKind::StageOwned:
            break;
    }
}

} // namespace

// ============================================================================
// MultiBufferState
// ============================================================================

MultiBufferState::MultiBufferState(DeviceContext* dev,
                                   ggml_backend_buffer_usage u,
                                   MultiChipMode m,
                                   bool ffn_only)
    : vdev(dev), usage(u), mode(m), tp_ffn_only(ffn_only) {}

MultiBufferState::~MultiBufferState() {
    for (size_t r = 0; r < rank_ggml_bufs.size(); ++r) {
        unregister_internal_buffer(&rank_ggml_bufs[r]);
    }
    rank_bufs.clear();
    rank_ggml_bufs.clear();
}

void MultiBufferState::register_tensor(const ggml_tensor* t, uint64_t virt_off) {
    if (!t || t->view_src) return;
    std::lock_guard<std::mutex> lk(mu);
    MultiTensorRecord rec;
    rec.virt_off = virt_off;
    rec.name = t->name;
    rec.type = t->type;
    for (int d = 0; d < 4; ++d) {
        rec.ne[d] = t->ne[d];
        rec.nb[d] = t->nb[d];
    }
    rec.orig_nbytes = ggml_nbytes(t);
    rec.layer_idx = parse_blk_layer_index(t->name);
    if (!rec.layer_idx.has_value()) {
        rec.layer_idx = parse_cache_layer_index(t->name);
    }
    rec.is_nextn = is_nextn_tensor_name(t->name);
    registered.push_back(std::move(rec));
}

void MultiBufferState::finalize_layout() {
    std::lock_guard<std::mutex> lk(mu);
    if (finalized) return;
    if (!vdev || vdev->multi_sub_devs.empty()) {
        throw std::runtime_error("MultiBufferState::finalize_layout: missing sub-devices");
    }

    const size_t n_ranks = vdev->multi_sub_devs.size();
    const bool is_weights = (usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Inspect layers and per-layer GDN k_dim / v_dim / ratio (vh = rep * num_k_heads + kh)
    uint32_t max_layer = 0;
    bool has_any_layer = false;
    bool has_separate_output = false;
    std::unordered_map<uint32_t, uint32_t> layer_gdn_vdim;
    std::unordered_map<uint32_t, uint32_t> layer_gdn_qkvdim;
    std::unordered_map<uint32_t, uint32_t> layer_gdn_qkvzdim;
    std::unordered_map<uint32_t, uint32_t> layer_gdn_ratio;
    std::unordered_map<uint32_t, uint32_t> layer_attn_head_dim;
    std::unordered_map<uint32_t, uint32_t> layer_attn_q_dim;
    std::unordered_map<uint32_t, uint32_t> layer_attn_o_dim;
    std::unordered_map<uint32_t, ggml_type> layer_attn_o_type;
    std::unordered_map<uint32_t, uint32_t> layer_attn_kv_dim;
    std::unordered_map<uint32_t, bool> layer_has_hc;
    std::unordered_map<uint32_t, bool> layer_has_moe;
    std::unordered_map<uint32_t, uint32_t> layer_kv_group_rep;
    std::unordered_map<uint32_t, bool> layer_kv_unshardable;
    std::unordered_map<uint32_t, bool> layer_ffn_down_replicated;
    std::unordered_map<uint32_t, bool> layer_moe_down_replicated;
    std::unordered_map<uint32_t, bool> layer_shexp_down_replicated;
    std::unordered_map<uint32_t, bool> layer_ffn_down_sub_blk;
    std::unordered_map<uint32_t, bool> layer_moe_down_sub_blk;
    std::unordered_map<uint32_t, bool> layer_shexp_down_sub_blk;
    std::unordered_map<uint32_t, bool> layer_is_nextn;
    for (const auto& rec : registered) {
        if (rec.name == "output.weight") has_separate_output = true;
        if (rec.layer_idx.has_value()) {
            const uint32_t li = *rec.layer_idx;
            if (rec.is_nextn) {
                layer_is_nextn[li] = true;
            }
            if (ends_with(rec.name, ".ssm_out.weight")) {
                layer_gdn_vdim[li] = static_cast<uint32_t>(rec.ne[0]);
            }
            if (ends_with(rec.name, ".attn_qkv.weight")) {
                layer_gdn_qkvdim[li] = static_cast<uint32_t>(rec.ne[1]);
            }
            if (ends_with(rec.name, ".attn_qkv_gate.weight")) {
                layer_gdn_qkvzdim[li] = static_cast<uint32_t>(rec.ne[1]);
            }
            if (ends_with(rec.name, ".attn_k_norm.weight") || ends_with(rec.name, ".attn_q_norm.weight")) {
                layer_attn_head_dim[li] = static_cast<uint32_t>(rec.ne[0]);
            }
            if (ends_with(rec.name, ".attn_q.weight")) {
                layer_attn_q_dim[li] = static_cast<uint32_t>(rec.ne[1]);
            }
            if (ends_with(rec.name, ".attn_output.weight")) {
                layer_attn_o_dim[li] = static_cast<uint32_t>(rec.ne[0]);
                layer_attn_o_type[li] = rec.type;
            }
            if (ends_with(rec.name, ".attn_k.weight") || ends_with(rec.name, ".attn_v.weight")) {
                layer_attn_kv_dim[li] = static_cast<uint32_t>(rec.ne[1]);
            }
            if (rec.name.find(".hc_attn_") != std::string::npos ||
                rec.name.find(".hc_ffn_") != std::string::npos) {
                layer_has_hc[li] = true;
            }
            if (ends_with(rec.name, ".ffn_down_exps.weight") ||
                ends_with(rec.name, ".ffn_gate_up_exps.weight")) {
                layer_has_moe[li] = true;
            }
        }
    }
    for (const auto& kv : layer_gdn_vdim) {
        auto it_q = layer_gdn_qkvdim.find(kv.first);
        auto it_qz = layer_gdn_qkvzdim.find(kv.first);
        uint32_t kdim = 0;
        if (it_q != layer_gdn_qkvdim.end() && it_q->second > kv.second) {
            kdim = (it_q->second - kv.second) / 2u;
        } else if (it_qz != layer_gdn_qkvzdim.end() && it_qz->second > 2u * kv.second) {
            kdim = (it_qz->second - 2u * kv.second) / 2u;
        }
        if (kdim > 0 && (kv.second % kdim) == 0) {
            layer_gdn_ratio[kv.first] = kv.second / kdim;
        }
    }
    for (const auto& rec : registered) {
        if (rec.layer_idx.has_value() && !layer_is_nextn[*rec.layer_idx]) {
            has_any_layer = true;
            max_layer = std::max(max_layer, *rec.layer_idx);
        }
    }
    const size_t n_layers = has_any_layer ? (static_cast<size_t>(max_layer) + 1u) : 0u;

    // Analyze per-layer TP sharding feasibility once (used for both Auto->PP fallback and
    // explicit TP pre-load validation so weights and KV caches share one persistent plan).
    std::unordered_map<uint32_t, DeviceContext::TpLayerShardMeta> analyzed_meta;
    std::string attn_reject_reason;
    std::string moe_reject_reason;
    bool all_layers_ffn_shardable = true;
    bool all_layers_attn_shardable = true;

    const uint32_t nr = static_cast<uint32_t>(n_ranks);
    if (is_weights && (mode == MultiChipMode::Auto || mode == MultiChipMode::Tp)) {
        auto ffn_pair_splittable = [&](const MultiTensorRecord& down_rec) -> bool {
            if (!k_divisible_for_row_split(down_rec.type, down_rec.ne[0], nr)) return false;
            const bool sub_blk = k_divisible_for_sub_block_row_split(down_rec.type, down_rec.ne[0], nr);
            if (sub_blk) {
                // Sub-block equal split requires gate/up to be equally divisible by nr too.
                return (down_rec.ne[0] % static_cast<int64_t>(nr)) == 0;
            }
            return is_aligned_shardable(down_rec.ne[0], nr, 64u);
        };

        for (const auto& rec : registered) {
            if (!rec.layer_idx.has_value() || rec.is_nextn || layer_is_nextn[*rec.layer_idx]) continue;
            const uint32_t li = *rec.layer_idx;
            auto& lm = analyzed_meta[li];
            if (ends_with(rec.name, ".ffn_down.weight")) {
                layer_ffn_down_sub_blk[li] = k_divisible_for_sub_block_row_split(rec.type, rec.ne[0], nr);
                if (!ffn_pair_splittable(rec)) {
                    lm.ffn_replicated = true;
                    layer_ffn_down_replicated[li] = true;
                    all_layers_ffn_shardable = false;
                }
            } else if (ends_with(rec.name, ".ffn_down_exps.weight")) {
                layer_moe_down_sub_blk[li] = k_divisible_for_sub_block_row_split(rec.type, rec.ne[0], nr);
                if (!ffn_pair_splittable(rec)) {
                    lm.moe_replicated = true;
                    layer_moe_down_replicated[li] = true;
                    all_layers_ffn_shardable = false;
                    if (moe_reject_reason.empty()) {
                        moe_reject_reason = "layer " + std::to_string(li) + " MoE ffn_down_exps.weight (K=" +
                                            std::to_string(rec.ne[0]) + ") cannot be row-sharded across TP=" +
                                            std::to_string(nr);
                    }
                }
            } else if (ends_with(rec.name, ".ffn_down_shexp.weight")) {
                layer_shexp_down_sub_blk[li] = k_divisible_for_sub_block_row_split(rec.type, rec.ne[0], nr);
                if (!ffn_pair_splittable(rec)) {
                    lm.shexp_replicated = true;
                    layer_shexp_down_replicated[li] = true;
                    all_layers_ffn_shardable = false;
                    if (moe_reject_reason.empty()) {
                        moe_reject_reason = "layer " + std::to_string(li) + " ffn_down_shexp.weight (K=" +
                                            std::to_string(rec.ne[0]) + ") cannot be row-sharded across TP=" +
                                            std::to_string(nr);
                    }
                }
            }
        }
        // Parallel dense+MoE or HC layers also require dense FFN to be sharded (they unconditionally AllReduce).
        for (const auto& kv : layer_ffn_down_replicated) {
            if (!kv.second) continue;
            const uint32_t li = kv.first;
            if ((layer_has_moe[li] || layer_has_hc[li]) && moe_reject_reason.empty()) {
                moe_reject_reason = "layer " + std::to_string(li) +
                                    " dense FFN in hybrid MoE/HC layer cannot be row-sharded across TP=" +
                                    std::to_string(nr);
            }
        }

        // Check Attention / GDN sharding for every non-NextN layer when !tp_ffn_only.
        if (!tp_ffn_only) {
            // 1) Standard GQA attention layers
            for (const auto& kv : layer_attn_kv_dim) {
                const uint32_t li = kv.first;
                if (layer_is_nextn[li]) continue;
                auto& lm = analyzed_meta[li];
                const uint32_t kv_dim = kv.second;
                const uint32_t o_dim = layer_attn_o_dim.count(li) ? layer_attn_o_dim[li] : 0u;
                const uint32_t q_dim = layer_attn_q_dim.count(li) ? layer_attn_q_dim[li] : o_dim;
                const ggml_type o_type = layer_attn_o_type.count(li) ? layer_attn_o_type[li] : GGML_TYPE_F32;

                if (o_dim > 0u) {
                    if ((o_dim % nr) != 0u || (q_dim % nr) != 0u ||
                        !k_divisible_for_row_split(o_type, static_cast<int64_t>(o_dim), nr)) {
                        all_layers_attn_shardable = false;
                        if (attn_reject_reason.empty()) {
                            attn_reject_reason = "layer " + std::to_string(li) +
                                                 " attention projection (o_dim=" + std::to_string(o_dim) +
                                                 ", q_dim=" + std::to_string(q_dim) +
                                                 ") cannot be sharded across TP=" + std::to_string(nr);
                        }
                        continue;
                    }
                }

                uint32_t hd = 0;
                auto it_hd = layer_attn_head_dim.find(li);
                if (it_hd != layer_attn_head_dim.end() && it_hd->second > 0u) {
                    hd = it_hd->second;
                }
                if (hd > 0u) {
                    if ((kv_dim % hd) != 0u || (o_dim > 0u && (o_dim % hd) != 0u)) {
                        all_layers_attn_shardable = false;
                        if (attn_reject_reason.empty()) {
                            attn_reject_reason = "layer " + std::to_string(li) +
                                                 " attention dims not divisible by head_dim=" + std::to_string(hd);
                        }
                        continue;
                    }
                    const uint32_t n_kv = kv_dim / hd;
                    const uint32_t n_q = (o_dim > 0u) ? (o_dim / hd) : n_kv;
                    lm.head_dim = hd;
                    lm.global_n_heads = n_q;
                    lm.global_n_kv_heads = n_kv;
                    const GqaShardDecision dec = validate_tp_gqa_sharding(n_q, n_kv, nr);
                    if (!dec.valid) {
                        all_layers_attn_shardable = false;
                        lm.kv_unshardable = true;
                        if (attn_reject_reason.empty()) {
                            attn_reject_reason = "layer " + std::to_string(li) + ": " + dec.reason;
                        }
                        continue;
                    }
                    lm.attn_sharded = true;
                    lm.kv_group_rep = dec.kv_group_rep;
                    lm.kv_unshardable = (dec.kv_group_rep >= nr);
                    if (dec.kv_group_rep > 1u) {
                        layer_kv_group_rep[li] = dec.kv_group_rep;
                    }
                } else {
                    // No QK-norm weight: guard against sub-64 head splitting and non-uniform KV replication.
                    if (o_dim > 0u && ((o_dim % kv_dim) != 0u || ((o_dim / nr) % 64u) != 0u)) {
                        all_layers_attn_shardable = false;
                        lm.kv_unshardable = true;
                        if (attn_reject_reason.empty()) {
                            attn_reject_reason = "layer " + std::to_string(li) +
                                                 " attention dims (o_dim=" + std::to_string(o_dim) +
                                                 ", kv_dim=" + std::to_string(kv_dim) +
                                                 ") cannot be uniformly sharded across TP=" + std::to_string(nr);
                        }
                        continue;
                    }
                    if (kv_dim < nr * 64u) {
                        if (kv_dim >= 64u && (kv_dim % 64u) == 0u) {
                            const uint32_t n_kv_est = kv_dim / 64u;
                            if ((nr % n_kv_est) == 0u) {
                                lm.attn_sharded = true;
                                lm.kv_group_rep = nr / n_kv_est;
                                lm.kv_unshardable = (lm.kv_group_rep >= nr);
                                if (lm.kv_group_rep > 1u) layer_kv_group_rep[li] = lm.kv_group_rep;
                            } else {
                                all_layers_attn_shardable = false;
                                lm.kv_unshardable = true;
                                if (attn_reject_reason.empty()) {
                                    attn_reject_reason = "layer " + std::to_string(li) +
                                                         " kv_dim=" + std::to_string(kv_dim) +
                                                         " cannot be uniformly mapped to TP=" + std::to_string(nr);
                                }
                            }
                        } else {
                            all_layers_attn_shardable = false;
                            lm.kv_unshardable = true;
                            if (attn_reject_reason.empty()) {
                                attn_reject_reason = "layer " + std::to_string(li) +
                                                     " kv_dim=" + std::to_string(kv_dim) +
                                                     " too small for TP=" + std::to_string(nr);
                            }
                        }
                    } else if ((kv_dim % (nr * 64u)) != 0u) {
                        all_layers_attn_shardable = false;
                        lm.kv_unshardable = true;
                        if (attn_reject_reason.empty()) {
                            attn_reject_reason = "layer " + std::to_string(li) +
                                                 " kv_dim=" + std::to_string(kv_dim) +
                                                 " is not a multiple of TP*64 for TP=" + std::to_string(nr);
                        }
                    } else {
                        lm.attn_sharded = true;
                        lm.kv_group_rep = 1u;
                    }
                }
            }
            // 2) GDN recurrent layers
            for (const auto& kv : layer_gdn_vdim) {
                const uint32_t li = kv.first;
                if (layer_is_nextn[li]) continue;
                auto& lm = analyzed_meta[li];
                lm.is_gdn = true;
                const uint32_t vdim = kv.second;
                const uint32_t ratio = layer_gdn_ratio.count(li) ? layer_gdn_ratio[li] : 1u;
                const uint32_t kdim = (ratio > 0u) ? (vdim / ratio) : vdim;
                if ((kdim % nr) != 0u || (vdim % nr) != 0u) {
                    all_layers_attn_shardable = false;
                    if (attn_reject_reason.empty()) {
                        attn_reject_reason = "layer " + std::to_string(li) +
                                             " GDN dims (k_dim=" + std::to_string(kdim) +
                                             ", v_dim=" + std::to_string(vdim) +
                                             ") not divisible by TP=" + std::to_string(nr);
                    }
                } else {
                    lm.attn_sharded = true;
                }
            }
        }
    }

    // Resolve Auto mode: prefer TP only when all layers shard cleanly, else PP.
    MultiChipMode resolved_mode = mode;
    if (resolved_mode == MultiChipMode::Auto) {
        bool tp_ok = (n_layers > 0);
        if (is_weights) {
            tp_ok = tp_ok && all_layers_ffn_shardable && all_layers_attn_shardable;
            vdev->resolved_auto_mode = tp_ok ? MultiChipMode::Tp : MultiChipMode::Pp;
        }
        resolved_mode = (vdev->resolved_auto_mode != MultiChipMode::None)
                            ? vdev->resolved_auto_mode
                            : (tp_ok ? MultiChipMode::Tp : MultiChipMode::Pp);
        mode = resolved_mode;
    }

    // Explicit TP validation BEFORE allocating/loading weights: reject unsupported GQA/GDN/MoE shapes
    // instead of silently mis-sharding heads or overflowing KV caches.
    if (resolved_mode == MultiChipMode::Tp && is_weights) {
        if (!tp_ffn_only && !all_layers_attn_shardable) {
            throw std::invalid_argument(
                "Explicit CV84X6_MULTI_MODE=tp (n_ranks=" + std::to_string(nr) +
                ") unsupported: " + attn_reject_reason +
                " (use CV84X6_MULTI_MODE=pp, auto, or CV84X6_TP_FFN_ONLY=1)");
        }
        if (!moe_reject_reason.empty()) {
            throw std::invalid_argument(
                "Explicit CV84X6_MULTI_MODE=tp (n_ranks=" + std::to_string(nr) +
                ") unsupported: " + moe_reject_reason +
                " (use CV84X6_MULTI_MODE=pp or auto)");
        }
        vdev->tp_kv_group_rep = layer_kv_group_rep;
        vdev->tp_layer_meta = analyzed_meta;
    } else if (resolved_mode == MultiChipMode::Tp && !is_weights) {
        layer_kv_group_rep = vdev->tp_kv_group_rep;
        for (const auto& kv : vdev->tp_layer_meta) {
            if (kv.second.kv_unshardable) {
                layer_kv_unshardable[kv.first] = true;
            }
            if (kv.second.kv_group_rep > 1u) {
                layer_kv_group_rep[kv.first] = kv.second.kv_group_rep;
            }
        }
    }

    // Compute PP stage boundaries (remember on vdev so KV/Recurrent buffers match weight buffer!).
    stage_layer_begin.assign(n_ranks, 0);
    stage_layer_end.assign(n_ranks, 0);
    if (resolved_mode == MultiChipMode::Pp) {
        std::vector<size_t> counts;
        if (!is_weights && !vdev->pp_stage_counts.empty() && vdev->pp_stage_counts.size() == n_ranks) {
            counts = vdev->pp_stage_counts;
        } else {
            counts = compute_weighted_layer_split(n_layers, vdev->multi_dev_modes);
            if (is_weights && n_layers > 0) {
                vdev->pp_stage_counts = counts;
            }
        }
        size_t cur = 0;
        for (size_t r = 0; r < n_ranks; ++r) {
            stage_layer_begin[r] = cur;
            cur += counts[r];
            stage_layer_end[r] = cur;
        }
    }

    auto stage_owner_for_layer = [&](uint32_t li) -> uint32_t {
        for (size_t r = 0; r < n_ranks; ++r) {
            if (li >= stage_layer_begin[r] && li < stage_layer_end[r]) {
                return static_cast<uint32_t>(r);
            }
        }
        return static_cast<uint32_t>(n_ranks - 1u);
    };

    // Plan placements and accumulate per-rank ION sizes
    std::vector<size_t> rank_totals(n_ranks, 0);
    placements.clear();
    placements.reserve(registered.size());

    for (const auto& rec : registered) {
        MultiTensorPlacement pl;
        pl.rec = rec;
        pl.rank_off.assign(n_ranks, UINT64_MAX);
        pl.rank_alloc_size.assign(n_ranks, 0);
        pl.rank_views.resize(n_ranks);

        if (resolved_mode == MultiChipMode::Pp) {
            pl.kind = TensorShardKind::StageOwned;
            if (rec.layer_idx.has_value()) {
                pl.owner_rank = stage_owner_for_layer(*rec.layer_idx);
            } else if (rec.name == "output.weight" || rec.name == "output.bias" ||
                       rec.name == "output_norm.weight" ||
                       rec.name.compare(0, 7, "output.") == 0 ||
                       rec.name.compare(0, 7, "output_") == 0) {
                pl.owner_rank = static_cast<uint32_t>(n_ranks - 1u);
            } else if (rec.name == "token_embd.weight") {
                pl.owner_rank = has_separate_output ? 0u : static_cast<uint32_t>(n_ranks - 1u);
            } else {
                pl.owner_rank = 0u;
            }
            ggml_tensor dummy{};
            init_synthetic_tensor(dummy, rec, rec.ne, nullptr, 0, 0);
            const size_t sz = compute_local_alloc_size(&dummy, is_weights);
            pl.rank_off[pl.owner_rank] = rank_totals[pl.owner_rank];
            pl.rank_alloc_size[pl.owner_rank] = sz;
            rank_totals[pl.owner_rank] += sz;
        } else {
            // TP mode
            pl.kind = is_weights
                          ? classify_tp_weight_tensor(rec.name.c_str(), rec.type, rec.ne,
                                                      static_cast<uint32_t>(n_ranks), tp_ffn_only,
                                                      has_separate_output)
                          : classify_tp_cache_tensor(rec.name.c_str(), rec.ne,
                                                     static_cast<uint32_t>(n_ranks), tp_ffn_only);
            if ((pl.kind == TensorShardKind::GdnQkvSplit || pl.kind == TensorShardKind::GdnConvSplit) &&
                rec.layer_idx.has_value()) {
                auto it_v = layer_gdn_vdim.find(*rec.layer_idx);
                if (it_v != layer_gdn_vdim.end() && rec.ne[1] > static_cast<int64_t>(it_v->second)) {
                    pl.gdn_v_dim = it_v->second;
                    pl.gdn_k_dim = static_cast<uint32_t>((rec.ne[1] - pl.gdn_v_dim) / 2);
                    pl.gdn_ratio = (pl.gdn_k_dim > 0 && (pl.gdn_v_dim % pl.gdn_k_dim) == 0)
                                       ? (pl.gdn_v_dim / pl.gdn_k_dim)
                                       : 1u;
                    if ((pl.gdn_k_dim % n_ranks) != 0 || (pl.gdn_v_dim % n_ranks) != 0) {
                        pl.kind = TensorShardKind::Replicated;
                    }
                } else {
                    pl.kind = TensorShardKind::Replicated;
                }
            } else if (pl.kind == TensorShardKind::GdnQkvZSplit && rec.layer_idx.has_value()) {
                auto it_v = layer_gdn_vdim.find(*rec.layer_idx);
                if (it_v != layer_gdn_vdim.end() && rec.ne[1] > static_cast<int64_t>(2u * it_v->second)) {
                    pl.gdn_v_dim = it_v->second;
                    pl.gdn_k_dim = static_cast<uint32_t>((rec.ne[1] - 2u * pl.gdn_v_dim) / 2);
                    pl.gdn_ratio = (pl.gdn_k_dim > 0 && (pl.gdn_v_dim % pl.gdn_k_dim) == 0)
                                       ? (pl.gdn_v_dim / pl.gdn_k_dim)
                                       : 1u;
                    if ((pl.gdn_k_dim % n_ranks) != 0 || (pl.gdn_v_dim % n_ranks) != 0) {
                        pl.kind = TensorShardKind::Replicated;
                    }
                } else {
                    pl.kind = TensorShardKind::Replicated;
                }
            } else if (pl.kind == TensorShardKind::GdnBetaAlphaSplit && rec.layer_idx.has_value()) {
                auto it_rat = layer_gdn_ratio.find(*rec.layer_idx);
                pl.gdn_ratio = (it_rat != layer_gdn_ratio.end() && it_rat->second > 1u) ? it_rat->second : 1u;
                const uint32_t nv = static_cast<uint32_t>(rec.ne[1] / 2);
                if ((nv % (pl.gdn_ratio * static_cast<uint32_t>(n_ranks))) != 0) {
                    pl.kind = TensorShardKind::Replicated;
                }
            } else if (rec.layer_idx.has_value()) {
                // GDN V-head tensors use tiled layout vh = rep * num_k_heads + kh (ratio = v_dim / k_dim).
                auto it_rat = layer_gdn_ratio.find(*rec.layer_idx);
                if (it_rat != layer_gdn_ratio.end() && it_rat->second > 1u) {
                    if (ends_with(rec.name, ".attn_gate.weight") ||
                        ends_with(rec.name, ".ssm_alpha.weight") ||
                        ends_with(rec.name, ".ssm_beta.weight") ||
                        ends_with(rec.name, ".ssm_a") ||
                        ends_with(rec.name, ".ssm_dt.bias") ||
                        ends_with(rec.name, ".ssm_out.weight")) {
                        pl.gdn_ratio = it_rat->second;
                        if (ends_with(rec.name, ".ssm_out.weight") && pl.kind == TensorShardKind::RowSplit) {
                            const int64_t blck = std::max<int64_t>(1, static_cast<int64_t>(ggml_blck_size(rec.type)));
                            const int64_t k_blk_r = (rec.ne[0] / static_cast<int64_t>(pl.gdn_ratio)) /
                                                    static_cast<int64_t>(n_ranks);
                            if ((k_blk_r % blck) != 0) {
                                pl.kind = TensorShardKind::Replicated;
                            }
                        }
                    }
                }
            }

            if (rec.layer_idx.has_value() && !rec.is_nextn) {
                const uint32_t li = *rec.layer_idx;
                // Keep gate/up sharding coupled to down-projection RowSplit divisibility.
                if (is_weights) {
                    if (layer_ffn_down_replicated[li] &&
                        (ends_with(rec.name, ".ffn_gate.weight") || ends_with(rec.name, ".ffn_up.weight"))) {
                        pl.kind = TensorShardKind::Replicated;
                    }
                    if (layer_moe_down_replicated[li] &&
                        (ends_with(rec.name, ".ffn_gate_exps.weight") ||
                         ends_with(rec.name, ".ffn_up_exps.weight") ||
                         ends_with(rec.name, ".ffn_gate_up_exps.weight"))) {
                        pl.kind = TensorShardKind::Replicated;
                    }
                    if (layer_shexp_down_replicated[li] &&
                        (ends_with(rec.name, ".ffn_gate_shexp.weight") ||
                         ends_with(rec.name, ".ffn_up_shexp.weight"))) {
                        pl.kind = TensorShardKind::Replicated;
                    }
                }
                // Apply GQA KV-head group replication when n_kv_heads < n_ranks.
                const bool is_kv_weight = is_weights &&
                    (ends_with(rec.name, ".attn_k.weight") || ends_with(rec.name, ".attn_v.weight") ||
                     ends_with(rec.name, ".attn_k.bias") || ends_with(rec.name, ".attn_v.bias"));
                const bool is_kv_cache = !is_weights && pl.kind == TensorShardKind::KvHeadSplit;
                if (is_kv_weight || is_kv_cache) {
                    if (layer_kv_unshardable[li]) {
                        pl.kind = TensorShardKind::Replicated;
                    } else {
                        auto it_rep = layer_kv_group_rep.find(li);
                        if (it_rep != layer_kv_group_rep.end() && it_rep->second > 1u) {
                            pl.kv_group_rep = it_rep->second;
                            if (pl.kv_group_rep >= static_cast<uint32_t>(n_ranks)) {
                                pl.kind = TensorShardKind::Replicated;
                                pl.kv_group_rep = 1u;
                            }
                        }
                    }
                }
            }

            if ((pl.kind == TensorShardKind::ColSplit || pl.kind == TensorShardKind::GdnHead1dSplit) &&
                (rec.name == "output.weight" || rec.name == "output.bias" || rec.name == "token_embd.weight")) {
                pl.split_align = 16u;
            } else if ((pl.kind == TensorShardKind::ColSplit &&
                        (ends_with(rec.name, ".ffn_gate.weight") || ends_with(rec.name, ".ffn_up.weight") ||
                         ends_with(rec.name, ".ffn_gate_exps.weight") || ends_with(rec.name, ".ffn_up_exps.weight") ||
                         ends_with(rec.name, ".ffn_gate_shexp.weight") || ends_with(rec.name, ".ffn_up_shexp.weight"))) ||
                       pl.kind == TensorShardKind::GateUpExpsSplit ||
                       (pl.kind == TensorShardKind::RowSplit &&
                        (ends_with(rec.name, ".ffn_down.weight") || ends_with(rec.name, ".ffn_down_exps.weight") ||
                         ends_with(rec.name, ".ffn_down_shexp.weight") ||
                         ends_with(rec.name, ".ffn_gate_exps.bias") || ends_with(rec.name, ".ffn_up_exps.bias")) &&
                        is_aligned_shardable(rec.ne[0], static_cast<uint32_t>(n_ranks), 64u))) {
                bool need_sub_blk_32 = false;
                if (rec.layer_idx.has_value() && !rec.is_nextn) {
                    const uint32_t li = *rec.layer_idx;
                    if (ends_with(rec.name, ".ffn_gate.weight") || ends_with(rec.name, ".ffn_up.weight") ||
                        ends_with(rec.name, ".ffn_down.weight")) {
                        need_sub_blk_32 = layer_ffn_down_sub_blk[li];
                    } else if (ends_with(rec.name, ".ffn_gate_exps.weight") || ends_with(rec.name, ".ffn_up_exps.weight") ||
                               ends_with(rec.name, ".ffn_gate_up_exps.weight") || ends_with(rec.name, ".ffn_down_exps.weight") ||
                               ends_with(rec.name, ".ffn_gate_exps.bias") || ends_with(rec.name, ".ffn_up_exps.bias")) {
                        need_sub_blk_32 = layer_moe_down_sub_blk[li];
                    } else if (ends_with(rec.name, ".ffn_gate_shexp.weight") || ends_with(rec.name, ".ffn_up_shexp.weight") ||
                               ends_with(rec.name, ".ffn_down_shexp.weight")) {
                        need_sub_blk_32 = layer_shexp_down_sub_blk[li];
                    }
                }
                const int64_t split_dim =
                    (pl.kind == TensorShardKind::RowSplit)
                        ? rec.ne[0]
                        : (pl.kind == TensorShardKind::GateUpExpsSplit ? (rec.ne[1] / 2) : rec.ne[1]);
                pl.split_align = choose_ffn_tp_split_align(split_dim, static_cast<uint32_t>(n_ranks), need_sub_blk_32);
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                int64_t ne_local[4];
                compute_rank_ne_local(pl, n_ranks, r, ne_local);
                ggml_tensor dummy{};
                init_synthetic_tensor(dummy, rec, ne_local, nullptr, 0, 0);
                const size_t sz = compute_local_alloc_size(&dummy, is_weights);
                pl.rank_off[r] = rank_totals[r];
                pl.rank_alloc_size[r] = sz;
                rank_totals[r] += sz;
            }
        }
        placements.emplace(rec.virt_off, std::move(pl));
    }

    // Allocate real BufferContext + physical ION per rank device
    rank_bufs.resize(n_ranks);
    rank_ggml_bufs.resize(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        DeviceContext* sub = vdev->multi_sub_devs[r].get();
        auto bc = std::make_unique<BufferContext>();
        bc->dev_ctx = sub;
        const size_t alloc_sz = std::max<size_t>(4096u, align_up_sz(rank_totals[r], 4096u));
        bc->size = alloc_sz;
#ifdef CV84X6_ENABLE_BMLIB
        BareRuntime* rt = sub->ensure_runtime();
        if (!rt) {
            throw std::runtime_error("MultiBufferState: failed to initialize BareRuntime on rank " +
                                     std::to_string(r));
        }
        bc->ion = rt->alloc_ion(alloc_sz);
        bc->ion.zero();
        rt->sync_all();
        bc->base_addr = bc->ion.device_addr();
        sub->active_ion_bytes.fetch_add(bc->ion.size());
#else
        bc->host_mem.assign(alloc_sz + 4096u, 0);
        uintptr_t raw = reinterpret_cast<uintptr_t>(bc->host_mem.data());
        uintptr_t aligned = align_up_sz(raw, 4096u);
        bc->host_align_pad = static_cast<size_t>(aligned - raw);
        bc->base_addr = static_cast<uint64_t>(aligned);
#endif
        std::memset(&rank_ggml_bufs[r], 0, sizeof(ggml_backend_buffer));
        rank_ggml_bufs[r].buft = sub->buft;
        rank_ggml_bufs[r].context = bc.get();
        rank_ggml_bufs[r].size = alloc_sz;
        rank_ggml_bufs[r].usage = usage;
        register_internal_buffer(&rank_ggml_bufs[r], bc.get());
        rank_bufs[r] = std::move(bc);
    }

    // Populate synthetic ggml_tensor views bound to each rank's real BufferContext
    for (auto& kv : placements) {
        auto& pl = kv.second;
        for (size_t r = 0; r < n_ranks; ++r) {
            if (pl.rank_off[r] == UINT64_MAX) continue;
            int64_t ne_local[4];
            compute_rank_ne_local(pl, n_ranks, r, ne_local);
            init_synthetic_tensor(pl.rank_views[r], pl.rec, ne_local,
                                  &rank_ggml_bufs[r], rank_bufs[r]->base_addr, pl.rank_off[r]);
#ifdef CV84X6_ENABLE_BMLIB
            if (is_weights && is_repackable_weight(&pl.rank_views[r])) {
                if ((std::strstr(pl.rec.name.c_str(), ".hc_attn_") ||
                     std::strstr(pl.rec.name.c_str(), ".ffn_gate_up_exps.")) &&
                    (env_flag("CV84X6_NO_HC_GATHER") || env_flag("CV84X6_NO_HC_SLICED"))) {
                    rank_bufs[r]->needs_expert_stride = true;
                }
                const auto sk = scale_group_key(&pl.rank_views[r]);
                if (!sk.empty()) {
                    rank_bufs[r]->scale_groups[sk].offsets.push_back(pl.rank_off[r]);
                }
            }
#endif
        }
    }

    if (env_flag("CV84X6_GGML_DEBUG")) {
        std::fprintf(stderr, "[cv84x6-multi] finalized %s buffer (mode=%s, ranks=%zu, layers=%zu):",
                     is_weights ? "WEIGHTS" : "CACHE",
                     resolved_mode == MultiChipMode::Tp ? (tp_ffn_only ? "TP-FFN" : "TP") : "PP",
                     n_ranks, n_layers);
        for (size_t r = 0; r < n_ranks; ++r) {
            std::fprintf(stderr, " rank%zu(dev=%d)=%.1fMiB",
                         r, vdev->multi_sub_devs[r]->dev_id,
                         static_cast<double>(rank_bufs[r]->size) / (1024.0 * 1024.0));
        }
        std::fprintf(stderr, "\n");
    }
    finalized = true;
}

bool MultiBufferState::set_tensor(const ggml_tensor* t,
                                  uint64_t virt_off,
                                  const void* data,
                                  size_t offset,
                                  size_t size) {
    if (size == 0) return true;
    if (vdev) vdev->drain_pp_async();
    finalize_layout();

    uint64_t rel_base = 0;
    const MultiTensorPlacement* pl = find_placement_containing(virt_off, rel_base);
    if (!pl) return false;
    const size_t eff_off = static_cast<size_t>(rel_base) + offset;

    const size_t n_ranks = rank_bufs.size();
    const bool is_weights = (usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto* raw = static_cast<const uint8_t*>(data);

    // StageOwned (PP mode): route directly to owner rank
    if (pl->kind == TensorShardKind::StageOwned) {
        const size_t r = pl->owner_rank;
        auto* rbuf = rank_bufs[r].get();
        ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
        if (is_weights && is_repackable_weight(rview)) {
            if (eff_off == 0 && size == pl->rec.orig_nbytes) {
                repack_and_upload_tensor(rbuf, rview, raw);
                return true;
            }
            return false;
        }
        rbuf->write_raw(pl->rank_off[r] + eff_off, data, size);
        return true;
    }

    // Replicated: upload identical tensor to all ranks
    if (pl->kind == TensorShardKind::Replicated) {
        for (size_t r = 0; r < n_ranks; ++r) {
            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview) && eff_off == 0 && size == pl->rec.orig_nbytes) {
                repack_and_upload_tensor(rbuf, rview, raw);
            } else {
                rbuf->write_raw(pl->rank_off[r] + eff_off, data, size);
            }
        }
        return true;
    }

    // Non-weight sharded state tensors (KV cache / GDN recurrent state checkpoint restore):
    // symmetric inverse of get_tensor partitioned evenly across slices (with optional KV group replication).
    if (!is_weights &&
        (pl->kind == TensorShardKind::KvHeadSplit || pl->kind == TensorShardKind::GdnStateSplit ||
         pl->kind == TensorShardKind::GdnConvSplit)) {
        const size_t rep = std::max<size_t>(1u, pl->kv_group_rep);
        const size_t n_slices = n_ranks / rep;
        const size_t chunk = size / n_slices;
        const size_t r_off = eff_off / n_slices;
        for (size_t r = 0; r < n_ranks; ++r) {
            if (pl->rank_off[r] == UINT64_MAX || r_off >= pl->rank_alloc_size[r]) continue;
            const size_t s_idx = r / rep;
            const size_t avail = std::min(chunk, pl->rank_alloc_size[r] - r_off);
            if (avail > 0) {
                rank_bufs[r]->write_raw(pl->rank_off[r] + r_off, raw + s_idx * chunk, avail);
            }
        }
        return true;
    }

    // Sharded weight tensors require full-tensor upload (standard llama.cpp weight load path)
    if (eff_off != 0 || size != pl->rec.orig_nbytes) {
        return false;
    }

    const uint32_t K = static_cast<uint32_t>(pl->rec.ne[0]);
    const uint32_t N = static_cast<uint32_t>(pl->rec.ne[1]);
    const uint32_t E = static_cast<uint32_t>(std::max<int64_t>(1, pl->rec.ne[2]));
    const size_t blck = std::max<size_t>(1u, static_cast<size_t>(ggml_blck_size(pl->rec.type)));
    const size_t tsz = ggml_type_size(pl->rec.type);
    const size_t row_b = (static_cast<size_t>(K) / blck) * tsz;

    if (pl->kind == TensorShardKind::ColSplit) {
        const size_t rep = std::max<size_t>(1u, pl->kv_group_rep);
        const uint32_t n_slices = static_cast<uint32_t>(n_ranks / rep);
        if (E == 1u && pl->gdn_ratio <= 1u) {
            // Zero-copy slice directly from raw_data (supports both equal and 16-aligned uneven splits)!
            for (size_t r = 0; r < n_ranks; ++r) {
                auto* rbuf = rank_bufs[r].get();
                ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
                const uint32_t s_idx = static_cast<uint32_t>(r / rep);
                const uint32_t row_off = aligned_shard_offset(N, n_slices, s_idx, pl->split_align);
                const uint32_t row_len = aligned_shard_len(N, n_slices, s_idx, pl->split_align);
                const uint8_t* slice_ptr = raw + static_cast<size_t>(row_off) * row_b;
                if (is_weights && is_repackable_weight(rview)) {
                    repack_and_upload_tensor(rbuf, rview, slice_ptr);
                } else {
                    rbuf->write_raw(pl->rank_off[r], slice_ptr, static_cast<size_t>(row_len) * row_b);
                }
            }
        } else if (E == 1u && pl->gdn_ratio > 1u) {
            const uint32_t N_r = N / n_slices;
            // GDN V-head tiled ColSplit: [ratio, block_full] -> rank r owns [rep, r*block_r..+block_r]
            const uint32_t ratio = pl->gdn_ratio;
            const uint32_t blk_full = N / ratio;
            const uint32_t blk_r = blk_full / static_cast<uint32_t>(n_ranks);
            std::vector<uint8_t> tmp(static_cast<size_t>(N_r) * row_b);
            for (size_t r = 0; r < n_ranks; ++r) {
                for (uint32_t rep = 0; rep < ratio; ++rep) {
                    std::memcpy(tmp.data() + static_cast<size_t>(rep) * blk_r * row_b,
                                raw + (static_cast<size_t>(rep) * blk_full + r * blk_r) * row_b,
                                static_cast<size_t>(blk_r) * row_b);
                }
                auto* rbuf = rank_bufs[r].get();
                ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
                if (is_weights && is_repackable_weight(rview)) {
                    repack_and_upload_tensor(rbuf, rview, tmp.data());
                } else {
                    rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
                }
            }
        } else {
            // 3D MoE [K, N, E]: slice N_r rows per expert into one bounded temp buffer per rank
            const size_t exp_src_b = static_cast<size_t>(N) * row_b;
            std::vector<uint8_t> tmp;
            for (size_t r = 0; r < n_ranks; ++r) {
                const uint32_t row_off = aligned_shard_offset(N, n_slices, static_cast<uint32_t>(r), pl->split_align);
                const uint32_t N_r = aligned_shard_len(N, n_slices, static_cast<uint32_t>(r), pl->split_align);
                const size_t exp_dst_b = static_cast<size_t>(N_r) * row_b;
                const size_t src_off_b = static_cast<size_t>(row_off) * row_b;
                tmp.resize(static_cast<size_t>(E) * exp_dst_b);
                for (uint32_t e = 0; e < E; ++e) {
                    std::memcpy(tmp.data() + static_cast<size_t>(e) * exp_dst_b,
                                raw + static_cast<size_t>(e) * exp_src_b + src_off_b,
                                exp_dst_b);
                }
                auto* rbuf = rank_bufs[r].get();
                ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
                if (is_weights && is_repackable_weight(rview)) {
                    repack_and_upload_tensor(rbuf, rview, tmp.data());
                } else {
                    rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
                }
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::RowSplit) {
        const bool is_equal = (K % static_cast<uint32_t>(n_ranks)) == 0 &&
                              ((K / static_cast<uint32_t>(n_ranks)) % pl->split_align) == 0;
        const uint32_t K_r0 = aligned_shard_len(K, static_cast<uint32_t>(n_ranks), 0u, pl->split_align);
        if (is_equal && (K_r0 % blck) != 0) {
            // Sub-superblock K-quant RowSplit: unpack full rows once to single-plane DQ2
            // (W4-g32 for Q4_K/IQ3_S, lossless W8-g32 for Q5_K/Q6_K) and slice per rank.
            std::vector<BufferContext*> rbufs(n_ranks);
            std::vector<ggml_tensor*> rviews(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                rbufs[r] = rank_bufs[r].get();
                rviews[r] = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            }
            repack_and_upload_row_k_slices(rbufs, rviews, raw, pl->rec.type, K, N, E);
            return true;
        }
        const size_t exp_src_b = static_cast<size_t>(N) * row_b;
        std::vector<uint8_t> tmp;
        std::vector<uint8_t> exp_tmp;
        for (size_t r = 0; r < n_ranks; ++r) {
            const uint32_t k_start = aligned_shard_offset(K, static_cast<uint32_t>(n_ranks),
                                                          static_cast<uint32_t>(r), pl->split_align);
            const uint32_t K_r = aligned_shard_len(K, static_cast<uint32_t>(n_ranks),
                                                   static_cast<uint32_t>(r), pl->split_align);
            const size_t dst_row_b = (static_cast<size_t>(K_r) / blck) * tsz;
            const size_t exp_dst_b = static_cast<size_t>(N) * dst_row_b;
            tmp.resize(static_cast<size_t>(E) * exp_dst_b);
            if (pl->gdn_ratio > 1u && E == 1u) {
                // GDN ssm_out tiled RowSplit: K = ratio * k_dim; rank r gathers rep*k_dim + r*k_dim_r
                const uint32_t ratio = pl->gdn_ratio;
                const uint32_t k_blk = K / ratio;
                const uint32_t k_blk_r = k_blk / static_cast<uint32_t>(n_ranks);
                const size_t sub_b = (static_cast<size_t>(k_blk_r) / blck) * tsz;
                for (uint32_t row = 0; row < N; ++row) {
                    const uint8_t* srow = raw + static_cast<size_t>(row) * row_b;
                    uint8_t* drow = tmp.data() + static_cast<size_t>(row) * dst_row_b;
                    for (uint32_t rep = 0; rep < ratio; ++rep) {
                        const size_t src_col_b =
                            (static_cast<size_t>(rep * k_blk + r * k_blk_r) / blck) * tsz;
                        std::memcpy(drow + static_cast<size_t>(rep) * sub_b, srow + src_col_b, sub_b);
                    }
                }
            } else {
                for (uint32_t e = 0; e < E; ++e) {
                    extract_row_k_slice(raw + static_cast<size_t>(e) * exp_src_b,
                                        pl->rec.type, K, N, k_start, K_r, exp_tmp);
                    std::memcpy(tmp.data() + static_cast<size_t>(e) * exp_dst_b,
                                exp_tmp.data(), exp_dst_b);
                }
            }
            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview)) {
                repack_and_upload_tensor(rbuf, rview, tmp.data());
            } else {
                rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::GdnQkvSplit || pl->kind == TensorShardKind::GdnConvSplit) {
        const uint32_t kd = pl->gdn_k_dim;
        const uint32_t vd = pl->gdn_v_dim;
        const uint32_t kd_r = kd / static_cast<uint32_t>(n_ranks);
        const uint32_t vd_r = vd / static_cast<uint32_t>(n_ranks);
        const uint32_t ratio = std::max<uint32_t>(1u, pl->gdn_ratio);
        const uint32_t conv_r = 2u * kd_r + vd_r;
        std::vector<uint8_t> tmp(static_cast<size_t>(conv_r) * row_b);
        for (size_t r = 0; r < n_ranks; ++r) {
            uint8_t* dst = tmp.data();
            // Q_r slice: [r * kd_r .. +kd_r)
            std::memcpy(dst, raw + (r * kd_r) * row_b, static_cast<size_t>(kd_r) * row_b);
            dst += static_cast<size_t>(kd_r) * row_b;
            // K_r slice: [kd + r * kd_r .. +kd_r)
            std::memcpy(dst, raw + (kd + r * kd_r) * row_b, static_cast<size_t>(kd_r) * row_b);
            dst += static_cast<size_t>(kd_r) * row_b;
            // V_r slices (tiled vh = rep * num_k_heads + kh): for each rep in [0..ratio), copy [2*kd + rep*kd + r*kd_r .. +kd_r)
            for (uint32_t rep = 0; rep < ratio; ++rep) {
                std::memcpy(dst, raw + (2u * kd + rep * kd + r * kd_r) * row_b,
                            static_cast<size_t>(kd_r) * row_b);
                dst += static_cast<size_t>(kd_r) * row_b;
            }

            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview)) {
                repack_and_upload_tensor(rbuf, rview, tmp.data());
            } else {
                rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::GateUpExpsSplit) {
        // 3D merged MoE [K, 2 * ffn_exp, E]: split both gate and up halves per expert across ranks
        const uint32_t half_N = N / 2u;
        const size_t exp_src_b = static_cast<size_t>(N) * row_b;
        std::vector<uint8_t> tmp;
        for (size_t r = 0; r < n_ranks; ++r) {
            const uint32_t half_off = aligned_shard_offset(half_N, static_cast<uint32_t>(n_ranks),
                                                           static_cast<uint32_t>(r), pl->split_align);
            const uint32_t half_N_r = aligned_shard_len(half_N, static_cast<uint32_t>(n_ranks),
                                                        static_cast<uint32_t>(r), pl->split_align);
            const size_t half_off_b = static_cast<size_t>(half_off) * row_b;
            const size_t half_dst_b = static_cast<size_t>(half_N_r) * row_b;
            const size_t exp_dst_b = 2u * half_dst_b;
            tmp.resize(static_cast<size_t>(E) * exp_dst_b);
            for (uint32_t e = 0; e < E; ++e) {
                const uint8_t* esrc = raw + static_cast<size_t>(e) * exp_src_b;
                uint8_t* edst = tmp.data() + static_cast<size_t>(e) * exp_dst_b;
                std::memcpy(edst, esrc + half_off_b, half_dst_b);
                std::memcpy(edst + half_dst_b, esrc + static_cast<size_t>(half_N) * row_b + half_off_b, half_dst_b);
            }
            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview)) {
                repack_and_upload_tensor(rbuf, rview, tmp.data());
            } else {
                rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::GdnQkvZSplit) {
        const uint32_t kd = pl->gdn_k_dim;
        const uint32_t vd = pl->gdn_v_dim;
        const uint32_t kd_r = kd / static_cast<uint32_t>(n_ranks);
        const uint32_t vd_r = vd / static_cast<uint32_t>(n_ranks);
        const uint32_t ratio = std::max<uint32_t>(1u, pl->gdn_ratio);
        const uint32_t tot_r = 2u * kd_r + 2u * vd_r;
        std::vector<uint8_t> tmp(static_cast<size_t>(tot_r) * row_b);
        for (size_t r = 0; r < n_ranks; ++r) {
            uint8_t* dst = tmp.data();
            // Q_r, K_r
            std::memcpy(dst, raw + (r * kd_r) * row_b, static_cast<size_t>(kd_r) * row_b);
            dst += static_cast<size_t>(kd_r) * row_b;
            std::memcpy(dst, raw + (kd + r * kd_r) * row_b, static_cast<size_t>(kd_r) * row_b);
            dst += static_cast<size_t>(kd_r) * row_b;
            // V_r (tiled by ratio)
            for (uint32_t rep = 0; rep < ratio; ++rep) {
                std::memcpy(dst, raw + (2u * kd + rep * kd + r * kd_r) * row_b,
                            static_cast<size_t>(kd_r) * row_b);
                dst += static_cast<size_t>(kd_r) * row_b;
            }
            // Z_r (tiled by ratio, starts at 2*kd + vd)
            for (uint32_t rep = 0; rep < ratio; ++rep) {
                std::memcpy(dst, raw + (2u * kd + vd + rep * kd + r * kd_r) * row_b,
                            static_cast<size_t>(kd_r) * row_b);
                dst += static_cast<size_t>(kd_r) * row_b;
            }
            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview)) {
                repack_and_upload_tensor(rbuf, rview, tmp.data());
            } else {
                rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::GdnBetaAlphaSplit) {
        const uint32_t nv = N / 2u;
        const uint32_t ratio = std::max<uint32_t>(1u, pl->gdn_ratio);
        const uint32_t blk_full = nv / ratio;
        const uint32_t blk_r = blk_full / static_cast<uint32_t>(n_ranks);
        const uint32_t nv_r = nv / static_cast<uint32_t>(n_ranks);
        std::vector<uint8_t> tmp(static_cast<size_t>(2u * nv_r) * row_b);
        for (size_t r = 0; r < n_ranks; ++r) {
            uint8_t* dst = tmp.data();
            // beta_r (tiled by ratio)
            for (uint32_t rep = 0; rep < ratio; ++rep) {
                std::memcpy(dst, raw + (static_cast<size_t>(rep) * blk_full + r * blk_r) * row_b,
                            static_cast<size_t>(blk_r) * row_b);
                dst += static_cast<size_t>(blk_r) * row_b;
            }
            // alpha_r (tiled by ratio, starts at nv)
            for (uint32_t rep = 0; rep < ratio; ++rep) {
                std::memcpy(dst, raw + (nv + static_cast<size_t>(rep) * blk_full + r * blk_r) * row_b,
                            static_cast<size_t>(blk_r) * row_b);
                dst += static_cast<size_t>(blk_r) * row_b;
            }
            auto* rbuf = rank_bufs[r].get();
            ggml_tensor* rview = const_cast<ggml_tensor*>(&pl->rank_views[r]);
            if (is_weights && is_repackable_weight(rview)) {
                repack_and_upload_tensor(rbuf, rview, tmp.data());
            } else {
                rbuf->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        }
        return true;
    }

    if (pl->kind == TensorShardKind::GdnHead1dSplit) {
        const size_t rep = std::max<size_t>(1u, pl->kv_group_rep);
        const size_t n_slices = n_ranks / rep;
        if (pl->gdn_ratio > 1u) {
            const size_t part_b = size / n_slices;
            const uint32_t ratio = pl->gdn_ratio;
            const size_t blk_b = size / ratio;
            const size_t blk_r_b = blk_b / n_ranks;
            std::vector<uint8_t> tmp(part_b);
            for (size_t r = 0; r < n_ranks; ++r) {
                for (uint32_t rep_i = 0; rep_i < ratio; ++rep_i) {
                    std::memcpy(tmp.data() + static_cast<size_t>(rep_i) * blk_r_b,
                                raw + static_cast<size_t>(rep_i) * blk_b + r * blk_r_b,
                                blk_r_b);
                }
                rank_bufs[r]->write_raw(pl->rank_off[r], tmp.data(), tmp.size());
            }
        } else {
            const uint32_t full_elems = static_cast<uint32_t>(pl->rec.ne[0]);
            const size_t elem_b = (full_elems > 0u) ? (size / full_elems) : 0u;
            for (size_t r = 0; r < n_ranks; ++r) {
                const uint32_t s_idx = static_cast<uint32_t>(r / rep);
                const uint32_t e_off = aligned_shard_offset(full_elems, static_cast<uint32_t>(n_slices),
                                                            s_idx, pl->split_align);
                const uint32_t e_len = aligned_shard_len(full_elems, static_cast<uint32_t>(n_slices),
                                                         s_idx, pl->split_align);
                rank_bufs[r]->write_raw(pl->rank_off[r], raw + static_cast<size_t>(e_off) * elem_b,
                                        static_cast<size_t>(e_len) * elem_b);
            }
        }
        return true;
    }

    (void)t;
    return false;
}

bool MultiBufferState::get_tensor(const ggml_tensor* t,
                                  uint64_t virt_off,
                                  void* data,
                                  size_t offset,
                                  size_t size) {
    (void)t;
    if (size == 0) return true;
    if (vdev) vdev->drain_pp_async();
    finalize_layout();
    uint64_t rel_base = 0;
    const MultiTensorPlacement* pl = find_placement_containing(virt_off, rel_base);
    if (!pl) {
        std::memset(data, 0, size);
        return true;
    }
    const size_t eff_off = static_cast<size_t>(rel_base) + offset;
    const size_t n_ranks = rank_bufs.size();
#ifdef CV84X6_ENABLE_BMLIB
    for (auto& rbuf : rank_bufs) {
        if (rbuf->dev_ctx && rbuf->dev_ctx->rt) {
            rbuf->dev_ctx->rt->sync_if_inflight();
        }
    }
#endif
    if (pl->kind == TensorShardKind::StageOwned) {
        const size_t r = pl->owner_rank;
        const size_t avail = (eff_off < pl->rank_alloc_size[r]) ? std::min(size, pl->rank_alloc_size[r] - eff_off) : 0;
        if (avail > 0) rank_bufs[r]->read_raw(pl->rank_off[r] + eff_off, data, avail);
        if (avail < size) std::memset(static_cast<uint8_t*>(data) + avail, 0, size - avail);
        return true;
    }
    if (pl->kind == TensorShardKind::Replicated) {
        const size_t avail = (eff_off < pl->rank_alloc_size[0]) ? std::min(size, pl->rank_alloc_size[0] - eff_off) : 0;
        if (avail > 0) rank_bufs[0]->read_raw(pl->rank_off[0] + eff_off, data, avail);
        if (avail < size) std::memset(static_cast<uint8_t*>(data) + avail, 0, size - avail);
        return true;
    }
    // Sharded KV / GDN state / 1D / 2D ColSplit tensors:
    // gather unique rank slices symmetrically with set_tensor.
    auto* dst = static_cast<uint8_t*>(data);
    std::memset(dst, 0, size);
    const size_t rep = std::max<size_t>(1u, pl->kv_group_rep);
    const size_t n_slices = n_ranks / rep;
    if ((pl->kind == TensorShardKind::ColSplit && pl->rec.ne[2] <= 1 && pl->gdn_ratio <= 1u) ||
        (pl->kind == TensorShardKind::GdnHead1dSplit && pl->gdn_ratio <= 1u)) {
        const uint32_t full_n = static_cast<uint32_t>(
            pl->kind == TensorShardKind::ColSplit ? pl->rec.ne[1] : pl->rec.ne[0]);
        const size_t unit_b = (full_n > 0u) ? (pl->rec.orig_nbytes / full_n) : 0u;
        const size_t req_lo = eff_off;
        const size_t req_hi = eff_off + size;
        for (uint32_t s = 0; s < static_cast<uint32_t>(n_slices); ++s) {
            const size_t r = static_cast<size_t>(s) * rep;
            if (pl->rank_off[r] == UINT64_MAX) continue;
            const size_t s_lo =
                static_cast<size_t>(aligned_shard_offset(full_n, static_cast<uint32_t>(n_slices), s, pl->split_align)) *
                unit_b;
            const size_t s_len =
                static_cast<size_t>(aligned_shard_len(full_n, static_cast<uint32_t>(n_slices), s, pl->split_align)) *
                unit_b;
            const size_t s_hi = s_lo + s_len;
            const size_t ov_lo = std::max(req_lo, s_lo);
            const size_t ov_hi = std::min(req_hi, s_hi);
            if (ov_lo < ov_hi) {
                const size_t r_off = ov_lo - s_lo;
                const size_t avail =
                    (r_off < pl->rank_alloc_size[r]) ? std::min(ov_hi - ov_lo, pl->rank_alloc_size[r] - r_off) : 0u;
                if (avail > 0) {
                    rank_bufs[r]->read_raw(pl->rank_off[r] + r_off, dst + (ov_lo - req_lo), avail);
                }
            }
        }
        return true;
    }
    const size_t chunk = size / n_slices;
    const size_t r_off = eff_off / n_slices;
    for (size_t s = 0; s < n_slices; ++s) {
        const size_t r = s * rep;
        if (pl->rank_off[r] == UINT64_MAX || r_off >= pl->rank_alloc_size[r]) continue;
        const size_t avail = std::min(chunk, pl->rank_alloc_size[r] - r_off);
        if (avail > 0) {
            rank_bufs[r]->read_raw(pl->rank_off[r] + r_off, dst + s * chunk, avail);
        }
    }
    return true;
}

void MultiBufferState::memset_tensor(const ggml_tensor* t,
                                     uint64_t virt_off,
                                     uint8_t value,
                                     size_t offset,
                                     size_t size) {
    (void)t;
    if (size == 0) return;
    if (vdev) vdev->drain_pp_async();
    finalize_layout();
    const MultiTensorPlacement* pl = find_placement(virt_off);
    if (!pl) {
        if (value == 0) clear(0);
        return;
    }
    const size_t n_ranks = rank_bufs.size();
    const size_t n_slices = n_ranks / std::max<size_t>(1u, pl->kv_group_rep);
    for (size_t r = 0; r < n_ranks; ++r) {
        if (pl->rank_off[r] == UINT64_MAX) continue;
        auto* rbuf = rank_bufs[r].get();
        const ShardedMemsetRange range = compute_sharded_memset_range(
            pl->kind, n_slices, pl->rank_alloc_size[r], offset, size);
        if (range.size == 0) continue;
        const size_t r_off = range.offset;
        const size_t r_sz = range.size;
#ifdef CV84X6_ENABLE_BMLIB
        if (rbuf->dev_ctx && rbuf->dev_ctx->rt) {
            rbuf->dev_ctx->rt->sync_if_inflight();
        }
        bool did_device_zero = false;
        if (value == 0 && rbuf->ion.valid()) {
            rbuf->ion.zero_range(static_cast<size_t>(pl->rank_off[r] + r_off), r_sz);
            did_device_zero = true;
        } else {
            std::vector<uint8_t> fill(std::min<size_t>(r_sz, 4ULL * 1024ULL * 1024ULL), value);
            size_t rem = r_sz;
            uint64_t cur = pl->rank_off[r] + r_off;
            while (rem > 0) {
                size_t chunk = std::min(rem, fill.size());
                rbuf->write_raw(cur, fill.data(), chunk);
                cur += chunk;
                rem -= chunk;
            }
        }
        {
            std::lock_guard<std::mutex> blk(rbuf->mu);
            if (value == 0) {
                if (rbuf->gdn_conv4_shadow.valid()) {
                    rbuf->gdn_conv4_shadow.zero();
                    did_device_zero = true;
                }
                if (rbuf->ple_conv_shadow.valid()) {
                    rbuf->ple_conv_shadow.zero();
                    did_device_zero = true;
                }
            }
            rbuf->kv_positions.clear();
        }
        if (did_device_zero && rbuf->dev_ctx && rbuf->dev_ctx->rt) {
            rbuf->dev_ctx->rt->sync_all();
        }
#else
        std::memset(rbuf->host_mem.data() + rbuf->host_align_pad + pl->rank_off[r] + r_off, value, r_sz);
        {
            std::lock_guard<std::mutex> blk(rbuf->mu);
            rbuf->kv_positions.clear();
        }
#endif
        rbuf->clear_epoch.fetch_add(1u);
    }
}

void MultiBufferState::clear(uint8_t value) {
    if (vdev) vdev->drain_pp_async();
    finalize_layout();
    for (auto& rbuf : rank_bufs) {
#ifdef CV84X6_ENABLE_BMLIB
        if (rbuf->dev_ctx && rbuf->dev_ctx->rt) {
            rbuf->dev_ctx->rt->sync_if_inflight();
        }
        bool did_device_zero = false;
        if (value == 0 && rbuf->ion.valid()) {
            rbuf->ion.zero();
            did_device_zero = true;
        } else if (rbuf->ion.valid()) {
            std::vector<uint8_t> fill(std::min<size_t>(rbuf->size, 4ULL * 1024ULL * 1024ULL), value);
            size_t rem = rbuf->size;
            uint64_t cur = 0;
            while (rem > 0) {
                size_t chunk = std::min(rem, fill.size());
                rbuf->write_raw(cur, fill.data(), chunk);
                cur += chunk;
                rem -= chunk;
            }
        }
        {
            std::lock_guard<std::mutex> blk(rbuf->mu);
            rbuf->host_shadows.clear();
            rbuf->pending_logits.clear();
            rbuf->half_terms.reset();
            rbuf->kv_positions.clear();
            if (rbuf->gdn_conv4_shadow.valid()) {
                rbuf->gdn_conv4_shadow.zero();
                did_device_zero = true;
            }
            if (rbuf->ple_conv_shadow.valid()) {
                rbuf->ple_conv_shadow.zero();
                did_device_zero = true;
            }
        }
        if (did_device_zero && rbuf->dev_ctx && rbuf->dev_ctx->rt) {
            rbuf->dev_ctx->rt->sync_all();
        }
#else
        std::memset(rbuf->host_mem.data(), value, rbuf->host_mem.size());
        std::lock_guard<std::mutex> blk(rbuf->mu);
        rbuf->host_shadows.clear();
#endif
        rbuf->clear_epoch.fetch_add(1u);
    }
}

void MultiBufferState::reset() {
    if (vdev) vdev->drain_pp_async();
    for (auto& rbuf : rank_bufs) {
        std::lock_guard<std::mutex> blk(rbuf->mu);
        rbuf->host_shadows.clear();
#ifdef CV84X6_ENABLE_BMLIB
        rbuf->pending_logits.clear();
#endif
    }
}

const MultiTensorPlacement* MultiBufferState::find_placement(uint64_t virt_off) const {
    auto it = placements.find(virt_off);
    return (it != placements.end()) ? &it->second : nullptr;
}

const MultiTensorPlacement* MultiBufferState::find_placement_containing(uint64_t virt_off,
                                                                        uint64_t& rel_base_off) const {
    auto it = placements.find(virt_off);
    if (it != placements.end()) {
        rel_base_off = 0;
        return &it->second;
    }
    for (const auto& kv : placements) {
        const auto& pl = kv.second;
        if (virt_off >= pl.rec.virt_off && virt_off < pl.rec.virt_off + pl.rec.orig_nbytes) {
            rel_base_off = virt_off - pl.rec.virt_off;
            return &pl;
        }
    }
    rel_base_off = 0;
    return nullptr;
}

const ggml_tensor* MultiBufferState::rank_tensor(const ggml_tensor* orig,
                                                 uint64_t virt_off,
                                                 size_t rank) const {
    const auto* pl = find_placement(virt_off);
    if (!pl || rank >= pl->rank_views.size() || pl->rank_off[rank] == UINT64_MAX) {
        return orig;
    }
    return &pl->rank_views[rank];
}

BufferContext* MultiBufferState::rank_buffer(size_t rank) const {
    return (rank < rank_bufs.size()) ? rank_bufs[rank].get() : nullptr;
}

} // namespace cv84x6::backend
