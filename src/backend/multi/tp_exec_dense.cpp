// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "tp_c2c_layer.hpp"
#include "tp_prefill.hpp"
#include "backend/conversion.hpp"
#include "backend/dense_prefill_rows.hpp"
#include "backend/next_token.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

struct TpDenseRankState {
    BareRuntime* rt = nullptr;
    BufferContext* wbuf = nullptr;
    LlmBatch batch{};
    RecurrentBatch state{};
    uint64_t gdn_conv_w_base = 0;
    std::vector<uint64_t> gdn_conv_w_offs;
    bool ok = false;
};

void set_recurrent_config(LlmPlanExecConfig& cfg, const RecurrentBatch& state, bool first, bool last) {
    cfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
    cfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
    cfg.gdn_is_replay = state.gdn_is_replay;
    cfg.gdn_replay_keep = state.gdn_replay_keep && last;
    cfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
    if (first) std::copy_n(state.gdn_replay_n_rep, GqaAttentionConfig::kMaxTagStreams, cfg.gdn_replay_n_rep);
    cfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
    cfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
    cfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
}

struct TpDenseExecContext {
    BackendContext& ctx;
    MultiDeviceGroup& group;
    const MatchedLlmGraph& g;
    const std::vector<MatchedLlmGraph>& rank_g;
    bool ffn_only = false;
    size_t n_ranks = 0;
    size_t n_layers = 0;
    MultiTpCache& cache;
    bool prof = false;
    std::chrono::steady_clock::time_point tp_prep0{};
    std::vector<TpDenseRankState> rs;
};

// ============================================================================
// Dense TP=N Plan Builder (Decode & Prefill)
// ============================================================================

// Each command group contains complete reductions. Consecutive layers of
// the same kind share a launch, and only GDN spans survive a KV bucket change.
// The image is immutable. It can be shifted only when every layer and every
// live tensor within each tag moves by the same page-aligned displacement.
TpDenseRankPlan::BoundSegment bind_tp_segment(BackendContext& sc, BareRuntime& rt,
        const TransformerLayerConfig* layers, size_t& count, const C2cPrefillChunkPolicy& policy,
        TpC2cTemplates& current, const TpC2cTemplates* previous, bool overlap) {
    using Bindings = detail::LayerBindings;
    using Bases = Bindings::Bases;
    auto match = [&](const TpC2cSegment& image, Bases& shift) {
        if (image.layers.size() != count) return false;
        for (size_t i = 0; i < count; ++i) {
            auto cfg = layers[i];
            auto binding = unbind_tp_prefill_layer(cfg);
            const auto& saved = image.layers[i];
            if (!saved.shape.matches(cfg, LayerPart::Whole)) return false;
            const auto origin = binding.rebase(image.usage, /*per_stream_kv=*/true);
            if (!(saved.binding == binding)) return false;
            for (size_t tag = 0; tag < shift.size(); ++tag) {
                if (origin[tag] < saved.origin[tag]) return false;
                const auto delta = origin[tag] - saved.origin[tag];
                if (i && shift[tag] != delta) return false;
                shift[tag] = delta;
            }
        }
        return true;
    };
    Bases shift{};
    for (const auto& segment : current.images) {
        if (match(*segment, shift)) return {segment->program, shift, count};
    }
    if (previous) {
        for (const auto& segment : previous->images) {
            if (!match(*segment, shift)) continue;
            current.images.push_back(segment);
            return {segment->program, shift, count};
        }
    }

    MultiCoreCmdBuffer cmd(rt.topology());
    uint16_t msg = 0x18;
    uint32_t seq = 0;
    for (size_t i = 0; i < count; ++i) {
        auto cfg = layers[i];
        cfg.skip_start_barrier = i > 0;
        append_tp_pair_layer(cmd, cfg, msg, seq, overlap);
        if (should_flush_c2c_prefill_segment(cmd, static_cast<uint32_t>(i + 1), policy)) {
            count = i + 1;
            break;
        }
    }
    cmd.finalize();
    auto image = std::make_shared<TpC2cSegment>();
    image->usage = Bindings::usage(cmd);
    image->layers.resize(count);
    for (size_t i = 0; i < count; ++i) {
        auto& saved = image->layers[i];
        saved.shape.cfg = layers[i];
        saved.binding = unbind_tp_prefill_layer(saved.shape.cfg);
        saved.origin = saved.binding.rebase(image->usage, /*per_stream_kv=*/true);
    }
    image->program = detail::StaticProgram::share(rt, cmd, sc.opt_mmap_ion);
    current.images.push_back(image);
    return {image->program, {}, count};
}

TpDenseRankPlan build_tp_dense_rank_plan(BackendContext& sc,
                                         BareRuntime& rt,
                                         const MatchedLlmGraph& sg,
                                         BufferContext* wbuf,
                                         BufferContext* kv_buf,
                                         BufferContext* rec_buf,
                                         const LlmPlanExecConfig& pcfg,
                                         const std::vector<uint64_t>& gdn_conv4_offs,
                                         const std::vector<uint64_t>& gdn_conv_w_offs,
                                         bool ffn_only,
                                         bool include_head,
                                         bool use_c2c,
                                         size_t n_ranks,
                                         uint32_t rank,
                                         C2cTopologyKind c2c_topo,
                                         const std::vector<uint8_t>& ffn_replicated,
                                         TpC2cTemplates* recurrent = nullptr,
                                         bool overlap = false,
                                         std::vector<TpDecodeHalfTpl>* decode_half_cache = nullptr) {
    TpDenseRankPlan plan;
    plan.M = pcfg.M;
    plan.kv_bucket = pcfg.kv_bucket;
    plan.ffn_only = ffn_only;
    plan.includes_head = include_head && sg.has_output_norm && sg.has_lm_head;
    plan.vocab_rank = sg.vocab_size;
    plan.c2c_fused = use_c2c;
    plan.ffn_replicated = ffn_replicated;
    const bool any_ffn_rep =
        std::any_of(ffn_replicated.begin(), ffn_replicated.end(), [](uint8_t v) { return v != 0u; });

    uint32_t max_ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false, any_sep_attn_gate = false;
    for (const auto& l : sg.layers) {
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_gdn) {
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
        }
    }
    const bool fused_swiglu = sc.opt_fused_swiglu &&
                              std::all_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
                                  return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                                         ggml_is_quantized(l.w_up->type);
                              });
    plan.neuron_layout = plan_neuron_layout(pcfg.M, sg.hidden_size, max_ffn,
                                            n_heads ? n_heads : 16u,
                                            n_kv_heads ? n_kv_heads : 4u,
                                            head_dim ? head_dim : 128u,
                                            any_attn_gate,
                                            gdn_nk, gdn_nv, gdn_hd,
                                            /*alloc_gate_up=*/!fused_swiglu,
                                            any_sep_attn_gate);
    uint32_t rotary_dim = head_dim ? head_dim : 128u;
    for (const auto& l : sg.layers) {
        if (!l.is_gdn && l.rope.n_dims > 0) {
            rotary_dim = static_cast<uint32_t>(l.rope.n_dims);
            break;
        }
    }
    plan.rope_layout = plan_rope_mask_layout(pcfg.M, rotary_dim, pcfg.kv_bucket, pcfg.fa_causal_suffix,
                                             pcfg.index_streams);

    const size_t n_layers = sg.layers.size();
    std::vector<uint64_t> layer_gdn_conv4(n_layers, 0);
    std::vector<uint64_t> layer_gdn_convw(n_layers, 0);
    for (size_t i = 0, gi = 0; i < n_layers; ++i) {
        if (sg.layers[i].is_gdn) {
            layer_gdn_conv4[i] = gdn_conv4_offs[gi];
            layer_gdn_convw[i] = gdn_conv_w_offs[gi];
            ++gi;
        }
    }

    auto make_head_cfg = [&](bool apply_prev_ffn_post_norm) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(sg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = pcfg.M;
        hc.hidden_size = sg.hidden_size;
        hc.vocab_size = sg.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits;
        hc.group_size = hmeta.group_size;
        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
        hc.rms_eps = sg.output_norm_eps;
        hc.has_output_bias = (sg.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = plan.neuron_layout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = plan.neuron_layout.norm;
        // Fuse final layer's AllReduced proj_tmp + hidden + output_norm directly in OutputHead!
        hc.skip_start_barrier = false;
        hc.fuse_input_res_norm = true;
        hc.offset_res_b = plan.neuron_layout.proj_tmp;
        if (apply_prev_ffn_post_norm && !sg.layers.empty() && sg.layers.back().ffn_post_norm_w != nullptr) {
            hc.has_prev_ffn_post_norm = true;
            hc.prev_ffn_post_norm_eps = (sg.layers.back().ffn_post_norm_eps > 0.0f)
                                            ? sg.layers.back().ffn_post_norm_eps
                                            : sg.layers.back().attn_norm_eps;
            hc.offset_prev_ffn_post_norm_w = wbuf->offset_of(sg.layers.back().ffn_post_norm_w);
        }
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf->offset_of(sg.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset;
        hc.offset_lm_head_q = hmeta.q_offset;
        if (sg.lm_head_b) hc.offset_output_b = wbuf->offset_of(sg.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_scale = sg.logit_scale;
        hc.logit_softcap = sg.logit_softcap;
        return hc;
    };

    if (use_c2c) {
        // Decode (M <= 8): single-launch fused all-layers + OutputHead with in-graph C2C AllReduce.
        // Prefill (M > 8): layer-chunked C2C segments bounded by layer count & 20-bit cmd_id watermark.
        const int env_chunk_layers = env_int("CV84X6_C2C_PREFILL_CHUNK_LAYERS", 0);
        // Reuse GDN spans across changing KV windows for both single-stream and
        // batched prefill. Avoiding full 64-layer recompilation on every new
        // kv_bucket (e.g. d=1024 / multi-turn) cuts JIT latency by ~30x while
        // keeping pipelined execution identical in throughput.
        const bool reuse_spans = (pcfg.fa_n_streams == 1u) || pcfg.fa_per_stream_kv_read;
        if (recurrent && !any_ffn_rep && env_chunk_layers <= 0 && n_ranks == 2 && !ffn_only && !include_head &&
            pcfg.M >= 128 && reuse_spans &&
            pcfg.fa_n_streams == pcfg.gdn_n_seqs && !pcfg.gdn_is_replay && gdn_nk &&
            !env_flag("CV84X6_NO_TP_LAYER_REBASE") &&
            std::none_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
                return l.ffn_post_norm_w || l.out_scale || l.has_gated_ple;
            })) {
            TpC2cTemplates next, attention;
            const auto& nl = plan.neuron_layout;
            next.owner = {sg.structural_hash, pcfg.M, pcfg.fa_n_streams, pcfg.gdn_conv_slot_stride,
                          pcfg.gdn_rec_slot_stride, nl.total_bytes, nl.attn_out, nl.gdn_qkv, rank,
                          static_cast<uint64_t>(c2c_topo), rt.num_cores(), rt.core_start(), overlap};
            const bool reuse = recurrent->owner == next.owner;
            const auto policy = resolve_c2c_prefill_chunk_policy(pcfg.M, n_layers, env_chunk_layers);
            std::vector<TransformerLayerConfig> layers(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                auto& tc = layers[i];
                uint64_t conv_w_off = 0;
                fill_tp_dense_layer_cfg(sc, sg, i, pcfg.M, pcfg.kv_bucket, pcfg.max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim, nl, plan.rope_layout,
                                        wbuf, kv_buf, rec_buf, layer_gdn_conv4[i], layer_gdn_convw[i],
                                        pcfg, fused_swiglu, tc, conv_w_off);
                tc.fuse_input_res_norm = i > 0;
            }
            struct PrefillFaTpl {
                DenseLayerTemplate shape;
                MultiCoreCmdBuffer raw;
                std::array<AppendableCoreTemplate, kCoreNum> cores;
            };
            std::vector<PrefillFaTpl> fa_tpls;
            for (size_t i = 0; i < n_layers; ) {
                const bool gdn = layers[i].is_gdn;
                size_t count = 1;
                while (i + count < n_layers && count < policy.max_layers_per_seg &&
                       layers[i + count].is_gdn == gdn) ++count;
                if (!gdn && count == 1u && !env_flag("CV84X6_NO_TP_DECODE_TPL")) {
                    // Single-layer FA segments do not share LayerBindings::rebase deltas
                    // when norms and repacked weights live in separate buffer regions.
                    // Deduplicate them via AppendableCoreTemplate + LayerBindings::apply
                    // so d=1024 and CB prefill compile ~2-3 FA templates instead of 16.
                    TransformerLayerConfig unbound = layers[i];
                    unbound.skip_start_barrier = false;
                    const auto binding = unbind_tp_prefill_layer(unbound);
                    PrefillFaTpl* hit = nullptr;
                    for (auto& tpl : fa_tpls) {
                        if (tpl.shape.matches(unbound, LayerPart::Whole)) {
                            hit = &tpl;
                            break;
                        }
                    }
                    if (!hit) {
                        PrefillFaTpl tpl;
                        tpl.shape.cfg = unbound;
                        tpl.shape.part = LayerPart::Whole;
                        tpl.raw = MultiCoreCmdBuffer(rt.topology());
                        for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                            tpl.raw.core(c).set_record_cmd_offsets(true);
                        }
                        uint16_t tmsg = 0x18;
                        uint32_t tseq = 0;
                        append_tp_pair_layer(tpl.raw, unbound, tmsg, tseq, overlap);
                        for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                            tpl.cores[c] = tpl.raw.core(c).extract_appendable_template();
                        }
                        fa_tpls.push_back(std::move(tpl));
                        hit = &fa_tpls.back();
                    }
                    MultiCoreCmdBuffer cmd(rt.topology());
                    for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                        uint8_t* gp = cmd.core(c).append_appendable_template(hit->cores[c]);
                        if (gp) binding.apply(hit->raw.core(c), gp);
                    }
                    cmd.cdma().append_raw(hit->raw.cdma());
                    cmd.finalize();
                    plan.c2c_segments.push_back({detail::StaticProgram::share(rt, cmd, sc.opt_mmap_ion), {}, 1u});
                } else {
                    plan.c2c_segments.push_back(bind_tp_segment(sc, rt, &layers[i], count, policy,
                            gdn ? next : attention, gdn && reuse ? recurrent : nullptr, overlap));
                }
                i += count;
            }
            // A standalone terminal attention layer needs only KV writes on
            // chunks without outputs. Build the lightweight KV-update image
            // unconditionally so later state-only hits on the same bucket reuse it.
            if (!layers.empty() && !layers.back().is_gdn &&
                !layers.back().is_shortconv && !layers.back().fa_skip_kv_write &&
                plan.c2c_segments.back().layers == 1) {
                auto update = jit_transformer_kv_update_4core(layers.back(), rt.num_cores(), rt.core_start());
                plan.cache_update = detail::StaticProgram::share(rt, update, sc.opt_mmap_ion);
            }
            *recurrent = std::move(next);
            return plan;
        }
        C2cPrefillChunkPolicy chunk_policy =
            resolve_c2c_prefill_chunk_policy(pcfg.M, n_layers, env_chunk_layers);
        const uint32_t ar_elems = pcfg.M * sg.hidden_size;
        if (c2c_topo == C2cTopologyKind::QuadCascade && (rank == 0u || rank == 3u) &&
            chunk_policy.max_cdma_cmds > 0u) {
            // Compute exact Cascade edge flush threshold so edge (0,3) and inner (1,2) ranks
            // always flush on identical layers regardless of block-pipelining chunk count.
            const uint32_t ars_per_layer = ffn_only ? 1u : 2u;
            const uint32_t inner_per_layer =
                ars_per_layer * c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, 1u, ar_elems);
            const uint32_t edge_per_layer =
                ars_per_layer * c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, 0u, ar_elems);
            if (inner_per_layer > 0u && edge_per_layer > 0u) {
                const uint32_t flush_layers = div_up(chunk_policy.max_cdma_cmds, inner_per_layer);
                chunk_policy.max_cdma_cmds = flush_layers * edge_per_layer;
            }
        }

        MultiCoreCmdBuffer cmd(rt.topology());
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        uint32_t seg_layers = 0;
        // For 4-chip PCIe-EP clusters, broadcast inputs on every M <= 8 step.
        // For 2-chip SoC+EP, M=1 simple causal decode uses 4-byte incremental
        // mask updates, while M >= 2 (CB / speculative verify) uploads full rows
        // and masks so C2C broadcast eliminates Rank 1's PCIe H2D staging cleanly.
        plan.c2c_bcast_inputs = ((n_ranks == 4u) || (n_ranks == 2u && pcfg.M >= 2u)) &&
                                (pcfg.M <= kC2cPrefillDecodeThresholdM) &&
                                !env_flag("CV84X6_NO_C2C_BCAST") &&
                                plan.rope_layout.total_bytes <= 512u * 1024u &&
                                (plan.rope_layout.total_bytes & 1u) == 0u;
        if (plan.c2c_bcast_inputs) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                     plan.neuron_layout.hidden,
                                     pcfg.M * sg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
            emit_c2c_broadcast_nchip(cmd, n_ranks, rank, c2c_topo, kTagRopeMask,
                                     0ULL, static_cast<uint32_t>(plan.rope_layout.total_bytes),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
        }
        TpProgramSlabBuilder slab_builder(rt, sc.opt_mmap_ion, plan.cmd_slabs);
        auto flush_seg = [&]() {
            cmd.finalize();
            slab_builder.push_back(std::move(cmd), plan.c2c_fused_segs);
            cmd = MultiCoreCmdBuffer(rt.topology());
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };
        auto emit_post_ar_ffn_norm = [&](MultiCoreCmdBuffer& dst, const TransformerLayerConfig& tc, uint16_t& cur_msg) {
            if (!tc.has_ffn_post_norm) return;
            RmsNormConfig rn;
            rn.M = tc.M;
            rn.hidden = tc.hidden_size;
            rn.eps = (tc.ffn_post_norm_eps > 0.0f) ? tc.ffn_post_norm_eps : tc.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = tc.neuron.proj_tmp;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = tc.weights.ffn_post_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = tc.neuron.proj_tmp;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = cur_msg;
            cur_msg = static_cast<uint16_t>(0x18 + ((cur_msg - 0x18 + 1) & 0x3F));
            emit_rmsnorm_4core(dst, rn);
        };
        const bool use_decode_tpl =
            (pcfg.M <= kC2cPrefillDecodeThresholdM) && n_layers > 2u &&
            !ffn_only && !overlap && !env_flag("CV84X6_NO_TP_DECODE_TPL") &&
            std::none_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
                return l.ffn_post_norm_w != nullptr || l.out_scale != nullptr || l.has_gated_ple;
            });

        std::vector<TpDecodeHalfTpl> local_half_tpls;
        auto& half_pool = decode_half_cache ? *decode_half_cache : local_half_tpls;
        const uint64_t layout_sig =
            (plan.neuron_layout.total_bytes * 0x9e3779b97f4a7c15ULL) ^
            (plan.neuron_layout.proj_tmp * 0xbf58476d1ce4e5b9ULL) ^
            (plan.neuron_layout.norm * 0x94d049bb133111ebULL) ^
            (static_cast<uint64_t>(n_ranks) << 40) ^
            (static_cast<uint64_t>(rank) << 44) ^
            (static_cast<uint64_t>(c2c_topo) << 48) ^
            (static_cast<uint64_t>(rt.num_cores()) << 52) ^
            (static_cast<uint64_t>(rt.core_start()) << 56) ^
            (static_cast<uint64_t>(pcfg.gdn_conv_slot_stride) << 1) ^
            (static_cast<uint64_t>(pcfg.gdn_rec_slot_stride) << 3) ^
            (static_cast<uint64_t>(pcfg.gdn_spk_slot_stride) << 5);

        auto pick_start_msg = [](uint16_t cur_msg) -> uint16_t {
            const uint16_t prev_last = static_cast<uint16_t>(
                0x18u + ((cur_msg >= 0x18u ? (cur_msg - 0x18u) : 0u) + 17u) % 18u);
            return (prev_last == 0x18u) ? uint16_t{0x19u} : uint16_t{0x18u};
        };

        auto get_or_build_half = [&](bool is_ffn,
                                     bool skip_ar,
                                     const TransformerLayerConfig& unbound,
                                     uint16_t start_msg,
                                     uint32_t seq_parity) -> const TpDecodeHalfTpl& {
            const LayerPart part = is_ffn ? LayerPart::Ffn
                                          : (unbound.is_gdn ? LayerPart::Recurrent : LayerPart::Whole);
            for (const auto& t : half_pool) {
                if (t.is_ffn != is_ffn || t.skip_ar != skip_ar || t.M != pcfg.M ||
                    t.layout_sig != layout_sig || t.start_msg != start_msg ||
                    t.seq_parity != seq_parity) {
                    continue;
                }
                if (!is_ffn) {
                    if (t.is_gdn != unbound.is_gdn) continue;
                    if (unbound.is_gdn) {
                        if (t.gdn_n_seqs != pcfg.gdn_n_seqs || t.gdn_is_replay != pcfg.gdn_is_replay ||
                            t.gdn_replay_keep != pcfg.gdn_replay_keep ||
                            t.gdn_replay_n_pend != pcfg.gdn_replay_n_pend ||
                            !std::equal(t.gdn_replay_n_rep.begin(), t.gdn_replay_n_rep.end(),
                                        pcfg.gdn_replay_n_rep)) {
                            continue;
                        }
                    } else {
                        if (t.fa_n_streams != pcfg.fa_n_streams ||
                            t.fa_per_stream_kv_read != pcfg.fa_per_stream_kv_read ||
                            t.fa_per_token_kv_write != pcfg.fa_per_token_kv_write ||
                            !std::equal(t.fa_sub256.begin(), t.fa_sub256.end(),
                                        pcfg.fa_kv_write_sub256_offs)) {
                            continue;
                        }
                    }
                }
                // For FA attention half, zero FFN quant bits before matching so
                // FA layers with identical attention weights reuse one template
                // even when their FFN quantization differs.
                if (!is_ffn && !unbound.is_gdn) {
                    TransformerLayerConfig fa_cmp = unbound;
                    fa_cmp.quant.gate_bits = fa_cmp.quant.up_bits = fa_cmp.quant.down_bits = 0;
                    fa_cmp.quant.gate_sym_zp = fa_cmp.quant.up_sym_zp = fa_cmp.quant.down_sym_zp = 0;
                    if (!t.shape.matches(fa_cmp, LayerPart::Whole)) continue;
                } else if (!t.shape.matches(unbound, part)) {
                    continue;
                }
                return t;
            }
            if (half_pool.size() >= MultiTpCache::kMaxDecodeHalfTpls) {
                half_pool.erase(half_pool.begin());
            }
            TpDecodeHalfTpl tpl;
            tpl.is_ffn = is_ffn;
            tpl.is_gdn = !is_ffn && unbound.is_gdn;
            tpl.skip_ar = skip_ar;
            tpl.shape.cfg = unbound;
            if (!is_ffn && !unbound.is_gdn) {
                tpl.shape.cfg.quant.gate_bits = tpl.shape.cfg.quant.up_bits = tpl.shape.cfg.quant.down_bits = 0;
                tpl.shape.cfg.quant.gate_sym_zp = tpl.shape.cfg.quant.up_sym_zp = tpl.shape.cfg.quant.down_sym_zp = 0;
            }
            tpl.shape.part = part;
            tpl.M = pcfg.M;
            tpl.layout_sig = layout_sig;
            tpl.start_msg = start_msg;
            tpl.seq_parity = seq_parity;
            if (!is_ffn) {
                if (unbound.is_gdn) {
                    tpl.gdn_n_seqs = pcfg.gdn_n_seqs;
                    tpl.gdn_is_replay = pcfg.gdn_is_replay;
                    tpl.gdn_replay_keep = pcfg.gdn_replay_keep;
                    tpl.gdn_replay_n_pend = pcfg.gdn_replay_n_pend;
                    std::copy_n(pcfg.gdn_replay_n_rep, GqaAttentionConfig::kMaxTagStreams,
                                tpl.gdn_replay_n_rep.begin());
                } else {
                    tpl.fa_n_streams = pcfg.fa_n_streams;
                    tpl.fa_per_stream_kv_read = pcfg.fa_per_stream_kv_read;
                    tpl.fa_per_token_kv_write = pcfg.fa_per_token_kv_write;
                    std::copy_n(pcfg.fa_kv_write_sub256_offs, GqaAttentionConfig::kMaxTagStreams,
                                tpl.fa_sub256.begin());
                }
            }
            tpl.raw = MultiCoreCmdBuffer(rt.topology());
            for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                tpl.raw.core(c).set_record_cmd_offsets(true);
            }
            uint16_t tmsg = start_msg;
            uint32_t tseq = seq_parity;
            if (!is_ffn) {
                TransformerLayerConfig acfg = unbound;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(tpl.raw, acfg, tmsg);
                emit_c2c_allreduce_bf16_nchip(tpl.raw, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, tmsg, tseq);
            } else {
                TransformerLayerConfig fcfg = unbound;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = false;
                emit_transformer_ffn_4core(tpl.raw, fcfg, tmsg);
                if (!skip_ar) {
                    emit_c2c_allreduce_bf16_nchip(tpl.raw, n_ranks, rank, c2c_topo, kTagActNeuron,
                                                  plan.neuron_layout.proj_tmp,
                                                  plan.neuron_layout.proj_tmp,
                                                  ar_elems, tmsg, tseq);
                }
            }
            tpl.end_msg = tmsg;
            tpl.seq_delta = tseq - seq_parity;
            for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                tpl.cores[c] = tpl.raw.core(c).extract_appendable_template();
            }
            half_pool.push_back(std::move(tpl));
            return half_pool.back();
        };

        auto emit_single_layer_into = [&](MultiCoreCmdBuffer& dst,
                                          const TransformerLayerConfig& tcfg,
                                          bool ffn_rep,
                                          uint16_t& cur_msg,
                                          uint32_t& cur_seq) {
            if (ffn_only) {
                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_post_attn_res_norm = false;
                fcfg.ffn_starts_with_res_norm = false;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
                emit_transformer_attn_and_resnorm_4core(dst, fcfg, cur_msg);
                emit_transformer_ffn_4core(dst, fcfg, cur_msg);
                if (!ffn_rep) {
                    emit_c2c_allreduce_bf16_nchip(dst, n_ranks, rank, c2c_topo, kTagActNeuron,
                                                  plan.neuron_layout.proj_tmp,
                                                  plan.neuron_layout.proj_tmp,
                                                  ar_elems, cur_msg, cur_seq);
                }
                emit_post_ar_ffn_norm(dst, fcfg, cur_msg);
            } else if (overlap && !ffn_rep) {
                append_tp_pair_layer(dst, tcfg, cur_msg, cur_seq, overlap);
            } else {
                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(dst, acfg, cur_msg);
                emit_c2c_allreduce_bf16_nchip(dst, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, cur_msg, cur_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
                emit_transformer_ffn_4core(dst, fcfg, cur_msg);
                if (!ffn_rep) {
                    emit_c2c_allreduce_bf16_nchip(dst, n_ranks, rank, c2c_topo, kTagActNeuron,
                                                  plan.neuron_layout.proj_tmp,
                                                  plan.neuron_layout.proj_tmp,
                                                  ar_elems, cur_msg, cur_seq);
                }
                emit_post_ar_ffn_norm(dst, fcfg, cur_msg);
            }
        };

        for (size_t i = 0; i < n_layers; ++i) {
            const bool ffn_rep = (i < ffn_replicated.size() && ffn_replicated[i] != 0u);
            TransformerLayerConfig tcfg;
            uint64_t conv_w_off = 0;
            fill_tp_dense_layer_cfg(sc, sg, i, pcfg.M, pcfg.kv_bucket, pcfg.max_seq,
                                    n_heads, n_kv_heads, head_dim, rotary_dim,
                                    plan.neuron_layout, plan.rope_layout,
                                    wbuf, kv_buf, rec_buf,
                                    layer_gdn_conv4[i], layer_gdn_convw[i],
                                    pcfg, fused_swiglu, tcfg, conv_w_off);

            const bool is_first_in_seg = (seg_layers == 0u);
            tcfg.skip_start_barrier = !is_first_in_seg || (i == 0u && plan.c2c_bcast_inputs);
            tcfg.fuse_input_res_norm = (i > 0u);
            if (use_decode_tpl) {
                TransformerLayerConfig unbound = tcfg;
                const auto binding = unbind_tp_prefill_layer(unbound);
                // 1) Attn/GDN + C2C AllReduce half
                const auto& attn_tpl = get_or_build_half(/*is_ffn=*/false, /*skip_ar=*/false, unbound,
                                                         pick_start_msg(msg), c2c_seq & 1u);
                for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                    uint8_t* gp = cmd.core(c).append_appendable_template(attn_tpl.cores[c]);
                    if (gp) binding.apply(attn_tpl.raw.core(c), gp);
                }
                cmd.cdma().append_raw(attn_tpl.raw.cdma());
                msg = attn_tpl.end_msg;
                c2c_seq += attn_tpl.seq_delta;

                // 2) FFN (+ C2C AllReduce only when FFN is sharded, never when replicated!)
                TransformerLayerConfig ffn_unbound = unbound;
                ffn_unbound.skip_start_barrier = true;
                ffn_unbound.ffn_starts_with_res_norm = true;
                ffn_unbound.skip_end_residual = true;
                ffn_unbound.defer_ffn_post_norm = false;
                const auto& ffn_tpl = get_or_build_half(/*is_ffn=*/true, /*skip_ar=*/ffn_rep, ffn_unbound,
                                                        pick_start_msg(msg), c2c_seq & 1u);
                for (uint32_t c = 0; c < rt.num_cores(); ++c) {
                    uint8_t* gp = cmd.core(c).append_appendable_template(ffn_tpl.cores[c]);
                    if (gp) binding.apply(ffn_tpl.raw.core(c), gp);
                }
                cmd.cdma().append_raw(ffn_tpl.raw.cdma());
                msg = ffn_tpl.end_msg;
                c2c_seq += ffn_tpl.seq_delta;
            } else {
                emit_single_layer_into(cmd, tcfg, ffn_rep, msg, c2c_seq);
            }
            ++seg_layers;
            if (i + 1u < n_layers && should_flush_c2c_prefill_segment(cmd, seg_layers, chunk_policy)) {
                flush_seg();
            }
        }
        if (plan.includes_head) {
            OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/false);
            hc.skip_start_barrier = (seg_layers > 0u);
            emit_output_head_4core(cmd, hc, msg);
        }
        if (seg_layers > 0u || plan.includes_head || plan.c2c_fused_segs.empty()) {
            cmd.finalize();
            slab_builder.push_back(std::move(cmd), plan.c2c_fused_segs);
        }
        slab_builder.finish();
        return plan;
    }

    plan.attn_cmds.resize(n_layers);
    if (!ffn_only) plan.ffn_cmds.resize(n_layers);
    TpProgramSlabBuilder slab_builder(rt, sc.opt_mmap_ion, plan.cmd_slabs);

    for (size_t i = 0; i < n_layers; ++i) {
        TransformerLayerConfig tcfg;
        uint64_t conv_w_off = 0;
        fill_tp_dense_layer_cfg(sc, sg, i, pcfg.M, pcfg.kv_bucket, pcfg.max_seq,
                                n_heads, n_kv_heads, head_dim, rotary_dim,
                                plan.neuron_layout, plan.rope_layout,
                                wbuf, kv_buf, rec_buf,
                                layer_gdn_conv4[i], layer_gdn_convw[i],
                                pcfg, fused_swiglu, tcfg, conv_w_off);

        const bool prev_has_fpn = (i > 0u && sg.layers[i - 1u].ffn_post_norm_w != nullptr);
        if (prev_has_fpn) {
            tcfg.has_prev_ffn_post_norm = true;
            tcfg.prev_ffn_post_norm_eps = (sg.layers[i - 1u].ffn_post_norm_eps > 0.0f)
                                              ? sg.layers[i - 1u].ffn_post_norm_eps
                                              : sg.layers[i - 1u].attn_norm_eps;
            tcfg.weights.prev_ffn_post_norm_w = wbuf->offset_of(sg.layers[i - 1u].ffn_post_norm_w);
        }

        if (ffn_only) {
            // Single launch per layer: full Attn/GDN + Post-Attn ResNorm + Sharded FFN -> proj_tmp!
            tcfg.skip_start_barrier = false;
            tcfg.fuse_input_res_norm = (i > 0u);
            tcfg.skip_post_attn_res_norm = false;
            tcfg.ffn_starts_with_res_norm = false;
            tcfg.skip_end_residual = true;
            tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer cmd(rt.topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_transformer_ffn_4core(cmd, tcfg, msg);
            cmd.finalize();
            slab_builder.add(std::move(cmd), plan.attn_cmds, i);
        } else {
            // Full-TP: Part A = Sharded Attn/GDN -> proj_tmp; Part B = ResNorm + Sharded FFN -> proj_tmp!
            TransformerLayerConfig acfg = tcfg;
            acfg.skip_start_barrier = false;
            acfg.fuse_input_res_norm = (i > 0u);
            acfg.skip_post_attn_res_norm = true;
            MultiCoreCmdBuffer acmd(rt.topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
            acmd.finalize();
            slab_builder.add(std::move(acmd), plan.attn_cmds, i);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = false;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer fcmd(rt.topology());
            msg = 0x18;
            emit_transformer_ffn_4core(fcmd, fcfg, msg);
            fcmd.finalize();
            slab_builder.add(std::move(fcmd), plan.ffn_cmds, i);
        }
    }

    if (plan.includes_head) {
        OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/true);
        MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        slab_builder.add(std::move(hcmd), plan.head_cmd);
    }
    slab_builder.finish();
    return plan;
}

void write_dense_hidden_to_rank(TpDenseExecContext& exec,
                                size_t r,
                                IonBuffer& neu_ion,
                                uint64_t hidden_off,
                                const std::vector<uint32_t>& tok_list,
                                bool contiguous,
                                uint32_t c0) {
    auto& sc0 = *exec.ctx.multi_sub_ctxs[0];
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    const auto& g = exec.g;
    const auto& b0 = exec.rs[0].batch;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(neu_ion.map()) : nullptr;
    if (mapped) {
        auto* dst = reinterpret_cast<uint16_t*>(mapped + hidden_off);
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            }
        } else if (contiguous) {
            std::memcpy(dst, sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        neu_ion.flush(hidden_off, bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            }
        } else if (contiguous) {
            std::memcpy(tmp.data(), sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        neu_ion.upload(tmp.data(), bytes, hidden_off);
    }
}

void write_dense_rope_mask_to_rank(TpDenseExecContext& exec,
                                   size_t r,
                                   IonBuffer& rm_ion,
                                   const RopeMaskLayout& rl,
                                   const int32_t* pos_ptr,
                                   const std::vector<uint32_t>& tok_list,
                                   uint32_t kv_bucket,
                                   const detail::PrefillRows* packed) {
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    auto& rs = exec.rs;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    auto fill_into = [&](uint8_t* base) {
        auto* cos_p = reinterpret_cast<float*>(base + rl.cos_off);
        auto* sin_p = reinterpret_cast<float*>(base + rl.sin_off);
        auto* mask_p = reinterpret_cast<float*>(base + rl.mask_off);
        if (sc.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, pos_ptr, cur_M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(rs[r].batch.first_fa->rope, pos_ptr, rs[r].batch.freq_factors_ptr,
                                      cur_M, rs[r].batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (packed && packed->view.rows) {
            packed->fill(tok_list, exec.ctx.multi_sub_ctxs[0]->host_mask_f16.data(), mask_p, kv_bucket,
                         reinterpret_cast<uint32_t*>(base + rl.kv_rows_off));
        } else if (rl.diagonal_mask) {
            detail::fill_diagonal_mask(mask_p);
        } else {
            rs[r].batch.fill_mask(tok_list, kv_bucket, mask_p);
        }
    };
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(rm_ion.map()) : nullptr;
    if (mapped) {
        fill_into(mapped);
        rm_ion.flush(0, rl.total_bytes);
    } else {
        sc.host_rope_buf.assign(rl.total_bytes, 0);
        fill_into(sc.host_rope_buf.data());
        rm_ion.upload(sc.host_rope_buf.data(), rl.total_bytes, 0);
    }
}

// ============================================================================
// Path 1: Dense TP=N Decode (M = 1..8) with PreparedLaunch + Profile
// ============================================================================

ggml_status execute_tp_dense_decode(TpDenseExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    auto compact = compact_decode_rows(sc0, g.M, b0.n_kv_streams, b0.max_seq, b0.mask_cols,
                                       b0.has_kv_rows, b0.kv_rows_slices, b0.shifted);
    if (b0.shifted) b0.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : b0.last_active_kv(all_toks) + 1u;
    // Speculative GDN-replay verify plans are keyed by per-round replay count
    // (0..K). Stepping KV buckets in 512-token increments avoids multiplying
    // cold compiles by 4x across 64->128->256->512 transitions while reading
    // <= 16 MiB extra KV across all FA layers (~0.1 ms).
    const uint32_t kv_bucket =
        st0.gdn_is_replay
            ? std::min(align_up(std::max<uint32_t>(need, 512u), 512u),
                       align_up(b0.max_seq, 64u))
            : choose_kv_bucket(need, b0.max_seq);

    const bool per_stream_read = (b0.n_kv_streams > 1u);
    const bool per_token_write = (g.M > 1u);
    const bool use_c2c = group.c2c_allreduce_ready();
    const bool want_c2c_bcast = use_c2c && ((n_ranks == 4u) || (n_ranks == 2u && g.M >= 2u)) &&
                                !env_flag("CV84X6_NO_C2C_BCAST");

    uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
    uint64_t kv_sub256_sig = 0;
    if (b0.kv_buf != nullptr && b0.first_fa != nullptr) {
        const uint32_t n_w_slots = per_token_write ? g.M : 1u;
        for (uint32_t s = 0; s < n_w_slots && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            const uint32_t strm = static_cast<uint32_t>(sc0.host_kidxs_buf[s] / b0.max_seq);
            const uint32_t lc = static_cast<uint32_t>(sc0.host_kidxs_buf[s] % b0.max_seq);
            const uint64_t w_shift = static_cast<uint64_t>(strm) * b0.kv_stream_bytes +
                                     static_cast<uint64_t>(lc) * b0.first_fa->head_dim * 2ULL;
            kv_w_sub256[s] = static_cast<uint32_t>(w_shift & 255ULL);
            kv_sub256_sig |= (static_cast<uint64_t>(kv_w_sub256[s] >> 4) << (s * 4u));
        }
    }

    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(g.M) << 32) ^
                        (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                        (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49) ^
                        (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                        (static_cast<uint64_t>(use_c2c ? 1u : 0u) << 51) ^
                        (static_cast<uint64_t>(want_c2c_bcast ? 1u : 0u) << 52) ^
                        0x54504445ULL ^
                        detail::recurrent_plan_key(st0.gdn_n_seqs, compact.rows, st0.gdn_replay_n_pend,
                                                   st0.gdn_replay_keep, st0.gdn_replay_n_rep);
    if (kv_sub256_sig != 0) {
        plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
    }

    if (use_c2c && cache.c2c_decode_half_tpls.size() != n_ranks) {
        cache.c2c_decode_half_tpls.resize(n_ranks);
    }
    std::vector<uint8_t> ffn_replicated(n_layers, 0u);
    for (size_t i = 0; i < n_layers; ++i) {
        if (g.layers[i].w_down && rank_g[0].layers[i].w_down &&
            rank_g[0].layers[i].w_down->ne[0] == g.layers[i].w_down->ne[0]) {
            ffn_replicated[i] = 1u;
        }
    }
    auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            LlmPlanExecConfig pcfg;
            pcfg.M = g.M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = rs[r].batch.max_seq;
            pcfg.fuse_head = true;
            pcfg.index_streams = compact.rows;
            pcfg.fa_n_streams = g.M;
            pcfg.fa_per_token_kv_write = per_token_write;
            pcfg.fa_per_stream_kv_read = per_stream_read;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
            }
            pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? rs[r].state.gdn_n_seqs : 1u;
            set_recurrent_config(pcfg, rs[r].state, true, true);
            built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/true,
                                                use_c2c, n_ranks, static_cast<uint32_t>(r),
                                                group.c2c_status().topology_kind, ffn_replicated,
                                                nullptr, false,
                                                use_c2c ? &cache.c2c_decode_half_tpls[r] : nullptr);
        });
    });

    // Size IONs, upload hidden + RoPE/mask, and build/patch PreparedLaunches.
    // On hot M <= 8 paths when peer ranks skip host input uploads (c2c_bcast_inputs)
    // or on 2-rank M=1 simple incremental decode, run inline to avoid ARM condvar
    // thread-pool wakeup overhead (~200-250 us per wake on Cortex-A55).
    auto prep_rank_decode = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& pl = (*plans)[r];
        auto& st = rs[r];
        sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes);
        sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
        if (pl.includes_head) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t));
        }
        const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
        if (!skip_host_inputs) {
            write_dense_hidden_to_rank(exec, r, sc.neuron_ion, pl.neuron_layout.hidden, all_toks, true, 0);

            // Fast RoPE + causal mask update (incremental when M=1 simple causal)
            const uint64_t kv_epoch = st.batch.kv_buf->clear_epoch.load(std::memory_order_relaxed);
            const uint32_t k0 = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
            const bool simple_m1 = g.M == 1u && !compact.rows && st.batch.n_kv_streams == 1u &&
                                   st.batch.mask().simple_decode(k0, sc.host_pos_buf[0]);
            uint8_t* mapped_rm = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
            if (mapped_rm && simple_m1) {
                auto* cos_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < kv_bucket;
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    flush_incr_rope_mask(sc.rope_mask_ion, pl.rope_layout, st.batch.half_R, k0);
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = kv_bucket;
                sc.last_mask_pos = k0;
            } else if (!mapped_rm && simple_m1) {
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < kv_bucket &&
                                      sc.host_rope_buf.size() >= pl.rope_layout.total_bytes;
                if (!can_incr) sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                auto* cos_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    if (pl.rope_layout.total_bytes <= 65536u) {
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                    } else {
                        const size_t cs_lo = std::min<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off);
                        const size_t cs_hi = std::max<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off) +
                                             static_cast<size_t>(st.batch.half_R) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + cs_lo, cs_hi - cs_lo, cs_lo);
                        const size_t m_off = static_cast<size_t>(pl.rope_layout.mask_off) +
                                             static_cast<size_t>(k0) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + m_off, sizeof(float), m_off);
                    }
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = kv_bucket;
                sc.last_mask_pos = k0;
            } else {
                sc.last_mask_kv_bucket = 0;
                if (compact.rows) {
                    if (mapped_rm) {
                        auto* cos_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.cos_off);
                        auto* sin_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.sin_off);
                        auto* mask_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.mask_off);
                        compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                        compact.fill(mask_p, kv_bucket,
                                     reinterpret_cast<uint32_t*>(mapped_rm + pl.rope_layout.kv_rows_off));
                        sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                    } else {
                        sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                        auto* cos_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.cos_off);
                        auto* sin_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.sin_off);
                        auto* mask_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.mask_off);
                        compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                        compact.fill(mask_p, kv_bucket,
                                     reinterpret_cast<uint32_t*>(sc.host_rope_buf.data() + pl.rope_layout.kv_rows_off));
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                    }
                } else {
                    write_dense_rope_mask_to_rank(exec, r, sc.rope_mask_ion, pl.rope_layout, sc.host_pos_buf.data(),
                                                  all_toks, kv_bucket, nullptr);
                }
            }
        } // !skip_host_inputs

        // Build or patch PreparedLaunches for O(1) zero-alloc dispatch
        const uint64_t gdn_c4_base =
            st.state.gdn_conv4_base + static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
        const uint64_t gdn_rec_base =
            (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
            static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
        uint64_t ahash = sc.neuron_ion.device_addr() ^
                         (sc.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
                         (st.wbuf->base_addr * 0xbf58476d1ce4e5b9ULL) ^
                         (st.batch.kv_buf ? st.batch.kv_buf->base_addr : 0ULL) ^
                         (gdn_c4_base * 0x94d049bb133111ebULL) ^
                         (gdn_rec_base ^ st.gdn_conv_w_base) ^
                         (pl.includes_head ? sc.logits_ion.device_addr() : 0ULL);

        // Compute current KV read/write addresses
        uint64_t kv_r_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        uint64_t kv_w_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        const uint32_t n_kv_r = per_stream_read ? g.M : 2u;
        const uint32_t n_kv_w = per_token_write ? g.M : 2u;
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                kv_r_addrs[s] = st.batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
            }
        } else {
            kv_r_addrs[0] = st.batch.kv_buf->base_addr;
            kv_r_addrs[1] = st.batch.kv_buf->base_addr;
        }
        if (per_token_write) {
            for (uint32_t s = 0; s < g.M; ++s) {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                const uint64_t w_shift = (static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                          static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                kv_w_addrs[s] = st.batch.kv_buf->base_addr + w_shift;
            }
        } else {
            const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[0] / st.batch.max_seq);
            const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
            const uint64_t w_shift = (static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                      static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
            const uint64_t wa = st.batch.kv_buf->base_addr + w_shift;
            kv_w_addrs[0] = wa;
            kv_w_addrs[1] = wa;
        }

        if (pl.c2c_fused) {
            if (pl.prep_addrs_hash != ahash || pl.fused_prep.empty()) {
                pl.prep_addrs_hash = ahash;
                pl.fused_kv_r_idx = -1;
                pl.fused_kv_w_idx = -1;
                pl.n_kv_r_slots = n_kv_r;
                pl.n_kv_w_slots = n_kv_w;

                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (st.batch.n_gdn_layers > 0) {
                    req.inputs.push_back({gdn_c4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                    st.state.bind_pending(req);
                }
                if (st.batch.kv_buf != nullptr) {
                    pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
                    if (per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                    if (per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                if (pl.includes_head) {
                    req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                }
                req.sccl = group.sccl_info(r);
                pl.c2c_fused_segs[0].fill_request(req);
                pl.fused_prep = make_tp_prepared_launch(req);
            } else {
                if (pl.fused_kv_r_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_r_idx + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.fused_kv_w_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_w_idx + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        } else if (pl.prep_addrs_hash != ahash || pl.attn_prep.size() != n_layers) {
            pl.prep_addrs_hash = ahash;
            pl.attn_prep.resize(n_layers);
            pl.attn_kv_r_idx.assign(n_layers, -1);
            pl.attn_kv_w_idx.assign(n_layers, -1);
            pl.n_kv_r_slots = n_kv_r;
            pl.n_kv_w_slots = n_kv_w;
            if (!ffn_only) pl.ffn_prep.resize(n_layers);

            for (size_t i = 0; i < n_layers; ++i) {
                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (rank_g[r].layers[i].is_gdn) {
                    req.inputs.push_back({gdn_c4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                    st.state.bind_pending(req);
                } else {
                    pl.attn_kv_r_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.attn_kv_w_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                pl.attn_cmds[i].fill_request(req);
                pl.attn_prep[i] = make_tp_prepared_launch(req);

                if (!ffn_only) {
                    MultiFullnetRequest freq;
                    freq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    freq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    pl.ffn_cmds[i].fill_request(freq);
                    pl.ffn_prep[i] = make_tp_prepared_launch(freq);
                }
            }
            if (pl.includes_head) {
                MultiFullnetRequest hreq;
                hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                hreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                pl.head_cmd.fill_request(hreq);
                pl.head_prep = make_tp_prepared_launch(hreq);
            }
        } else {
            // O(1) in-place patch of KV read/write addresses only!
            for (size_t i = 0; i < n_layers; ++i) {
                if (pl.attn_kv_r_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_r_idx[i] + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.attn_kv_w_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_w_idx[i] + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        }
    };
    const bool inline_decode_prep = (*plans)[0].c2c_bcast_inputs || (n_ranks == 2u && g.M == 1u);
    if (inline_decode_prep) {
        for (size_t r = 0; r < n_ranks; ++r) prep_rank_decode(r);
    } else {
        group.parallel_run(prep_rank_decode);
    }
    if (prof) cache.prof.dec_prep_us += us_since(exec.tp_prep0);

    auto publish_nextn = [&] {
        if (g.h_nextn_dev || (g.h_nextn_tensor && (g.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            NextTokenRows{sc0, rank_g[0], rs[0].wbuf}.materialize_h_nextn_from_ion_norm(
                (*plans)[0].neuron_layout, g.M);
        }
    };
    if ((*plans)[0].c2c_fused) {
        // Single-launch fused TP=N Decode with in-graph hardware C2C AllReduce!
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].fused_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        group.sync_all();
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }
        if ((*plans)[0].includes_head) {
            publish_nextn();
            publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/false);
            if (prof) cache.prof.dec_logits_us += us_since(t0);
        }
        if (prof) {
            cache.prof.dec_calls++;
            cache.prof.dec_tokens += g.M;
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Prepare AllReduce buffer list pointing to each rank's neuron_ion[proj_tmp]
    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
    const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
    const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

    // Per-layer synchronized TP execution (collect all rank syncs on error!)
    for (size_t i = 0; i < n_layers; ++i) {
        const bool ffn_rep = (i < (*plans)[0].ffn_replicated.size() && (*plans)[0].ffn_replicated[i] != 0u);
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].attn_prep[i]);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        group.sync_all();
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }

        if (ffn_only) {
            // Single AllReduce per layer (FFN output in proj_tmp) — skip when FFN is replicated!
            if (!ffn_rep) {
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            }
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        } else {
            // Sync 1: AllReduce Attention/GDN partial projection in proj_tmp
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) {
                cache.prof.dec_ar_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            // Part B: Fused Post-Attn ResNorm + FFN -> proj_tmp
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].ffn_prep[i]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            group.sync_all();
            if (prof) {
                cache.prof.dec_npu_ffn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            // Sync 2: AllReduce FFN partial projection in proj_tmp (skip when FFN is replicated!)
            if (!ffn_rep) {
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            }
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        }
    }

    // Parallel Sharded OutputHead (V/N per rank, fusing final hidden += proj_tmp + output_norm!)
    auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if ((*plans)[0].includes_head) {
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].head_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        group.sync_all();
        if (prof) {
            cache.prof.dec_npu_head_us += us_since(th0);
            th0 = std::chrono::steady_clock::now();
        }
        publish_nextn();
        publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/false);
        if (prof) cache.prof.dec_logits_us += us_since(th0);
    }
    if (prof) {
        cache.prof.dec_calls++;
        cache.prof.dec_tokens += g.M;
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Path 2: Dense TP=N Prefill (M > 8) with A/B Micro-Batch Async AllReduce Overlap!
// ============================================================================

ggml_status execute_tp_dense_prefill(TpDenseExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;

    for (size_t r = 0; r < n_ranks; ++r) ctx.multi_sub_ctxs[r]->last_mask_kv_bucket = 0;

    const bool need_nextn = g.h_nextn_dev || (st0.gdn_is_replay && g.h_nextn_tensor);
    const bool want_all = !g.inp_out_ids || need_nextn || g.final_hidden_tensor;
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    const bool use_c2c_pp = group.c2c_allreduce_ready();
    if (use_c2c_pp) cache.c2c_recurrent.resize(n_ranks);
    const bool overlap = use_c2c_pp && n_ranks == 2 && !ffn_only && !env_flag("CV84X6_NO_C2C_PINGPONG") &&
                         rs[0].rt->num_cores() == kCoreNum && rs[1].rt->num_cores() == kCoreNum &&
                         ctx.multi_sub_ctxs[0]->opt_k_outer == ctx.multi_sub_ctxs[1]->opt_k_outer &&
                         tp_same_projection_tiles(rank_g[0], rank_g[1]);
    const bool disable_ab = env_flag("CV84X6_TP_NO_OVERLAP") || use_c2c_pp || st0.gdn_is_replay;
    const int env_ab = env_int("CV84X6_TP_PREFILL_AB", 0);
    const bool is_equal_ms_pp = b0.equal_streams(sc0) &&
                                (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams);
    const uint32_t pp_streams = is_equal_ms_pp ? std::max<uint32_t>(1u, b0.graph_fa_streams) : 1u;
    const uint32_t ab_half_cap = use_c2c_pp
                                     ? choose_c2c_prefill_token_cap(g.M, pp_streams, n_layers, env_ab)
                                     : ((env_ab >= 32)
                                            ? static_cast<uint32_t>(std::clamp(env_ab, 32, 256))
                                            : ((g.M >= 512u) ? 256u : 128u));

    struct SubChunk {
        std::vector<uint32_t> tok_list;
        PrefillOutputRows outputs;
        bool contiguous = false;
        uint32_t c0 = 0;
        bool equal_ms = false;
        uint32_t streams = 1;
        uint32_t tps = 0;
    };

    // Collect output hidden rows (hidden += proj_tmp in BF16) from rank 0.
    auto collect_final_rows = [&](IonBuffer& neu_ion, const NeuronLayout& nl, const SubChunk& chunk) {
        if (!want_all && chunk.outputs.empty()) return;
        const uint32_t cur_M = static_cast<uint32_t>(chunk.tok_list.size());
        const size_t row_elems = g.hidden_size;
        const size_t row_bytes = row_elems * sizeof(uint16_t);
        const uint8_t* mapped = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(neu_ion.map()) : nullptr;
        std::vector<uint16_t> h_tmp, p_tmp;

        auto copy_add_row = [&](uint32_t local_idx, uint32_t dst_row) {
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(dst_row) * row_elems;
            const size_t hoff = static_cast<size_t>(nl.hidden) + static_cast<size_t>(local_idx) * row_bytes;
            const size_t poff = static_cast<size_t>(nl.proj_tmp) + static_cast<size_t>(local_idx) * row_bytes;
            if (mapped) {
                neu_ion.invalidate(hoff, row_bytes);
                neu_ion.invalidate(poff, row_bytes);
                std::memcpy(dst, mapped + hoff, row_bytes);
                bf16_add_inplace(dst, reinterpret_cast<const uint16_t*>(mapped + poff), row_elems);
            } else {
                p_tmp.resize(row_elems);
                neu_ion.download(dst, row_bytes, hoff);
                neu_ion.download(p_tmp.data(), row_bytes, poff);
                bf16_add_inplace(dst, p_tmp.data(), row_elems);
            }
        };

        if (want_all && chunk.contiguous) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(chunk.c0) * row_elems;
            if (mapped) {
                neu_ion.invalidate(nl.hidden, nbytes);
                neu_ion.invalidate(nl.proj_tmp, nbytes);
                std::memcpy(dst, mapped + nl.hidden, nbytes);
                bf16_add_inplace(dst, reinterpret_cast<const uint16_t*>(mapped + nl.proj_tmp),
                                 static_cast<size_t>(cur_M) * row_elems);
            } else {
                p_tmp.resize(static_cast<size_t>(cur_M) * row_elems);
                neu_ion.download(dst, nbytes, nl.hidden);
                neu_ion.download(p_tmp.data(), nbytes, nl.proj_tmp);
                bf16_add_inplace(dst, p_tmp.data(), static_cast<size_t>(cur_M) * row_elems);
            }
        } else if (want_all) {
            for (uint32_t i = 0; i < cur_M; ++i) copy_add_row(i, chunk.tok_list[i]);
        } else {
            for (const auto& row : chunk.outputs) copy_add_row(row.first, row.second);
        }
    };

    auto chunk_kv_sub256 = [&](const SubChunk& ck, uint32_t out_sub[GqaAttentionConfig::kMaxTagStreams]) -> uint64_t {
        uint64_t sig = 0;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) out_sub[s] = 0;
        if (b0.kv_buf == nullptr || b0.first_fa == nullptr) return 0;
        if (ck.equal_ms) {
            for (uint32_t s = 0; s < ck.streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                const uint32_t tok0 = ck.tok_list[s * ck.tps];
                const uint32_t strm = static_cast<uint32_t>(sc0.host_kidxs_buf[tok0] / b0.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc0.host_kidxs_buf[tok0] % b0.max_seq);
                const uint64_t w_shift = static_cast<uint64_t>(strm) * b0.kv_stream_bytes +
                                         static_cast<uint64_t>(lc) * b0.first_fa->head_dim * 2ULL;
                out_sub[s] = static_cast<uint32_t>(w_shift & 255ULL);
                sig |= (static_cast<uint64_t>(out_sub[s] >> 4) << (s * 4u));
            }
        } else {
            const uint64_t w_shift = static_cast<uint64_t>(sc0.host_kidxs_buf[ck.tok_list[0]]) *
                                     b0.first_fa->head_dim * 2ULL;
            out_sub[0] = static_cast<uint32_t>(w_shift & 255ULL);
            sig = out_sub[0];
        }
        return sig;
    };

    auto run_ab_pair = [&](const SubChunk& A, const SubChunk* B) -> ggml_status {
        const uint32_t cur_M = static_cast<uint32_t>(A.tok_list.size());
        const bool has_B = (B != nullptr && B->tok_list.size() == cur_M && !disable_ab);
        const bool equal_ms = A.equal_ms;
        // The final attention still updates KV or recurrent state for every
        // row. Only its reduction and the pointwise FFN can be dead.
        const bool output_a = want_all || !A.outputs.empty();
        const bool output_b = has_B && (want_all || !B->outputs.empty());

        uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
        const uint64_t kv_sub256_sig = chunk_kv_sub256(A, kv_w_sub256);

        // Compute shared kv_bucket covering both A and B so they share ONE compiled plan!
        uint32_t max_col = b0.last_active_kv(A.tok_list);
        if (has_B) max_col = std::max(max_col, b0.last_active_kv(B->tok_list));
        const bool single_contig_A = (!equal_ms) && (detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return sc0.host_kidxs_buf[A.tok_list[i]];
        }).size() == 1u);
        const bool single_contig_B = !has_B || ((!equal_ms) && (detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return sc0.host_kidxs_buf[B->tok_list[i]];
        }).size() == 1u));
        const bool use_256_bucket = single_contig_A && single_contig_B && !b0.has_kv_rows && st0.gdn_n_seqs == 1u;
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, b0.max_seq, use_256_bucket);
        // Paired chunks share one command image and a bucket, so only a
        // standalone, contiguous suffix can use the compact diagonal mask.
        const bool causal = !has_B && A.contiguous && use_256_bucket && !st0.gdn_is_replay &&
                            detail::causal_suffix(cur_M, sc0.host_kidxs_buf[A.c0], kv_bucket,
                                b0.has_kq_mask ? sc0.host_mask_f16.data() + size_t(A.c0) * b0.mask_cols : nullptr,
                                b0.mask_cols);

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(equal_ms ? A.streams : 1u) << 44) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                            (static_cast<uint64_t>(equal_ms ? 1u : 0u) << 51) ^
                            (static_cast<uint64_t>(use_c2c_pp ? 1u : 0u) << 52) ^
                            (static_cast<uint64_t>(causal) << 53) ^
                            (static_cast<uint64_t>(overlap) << 54) ^
                            0x54505050ULL;
        const bool first = A.tok_list.front() == 0u;
        const bool last = A.tok_list.back() + 1u == g.M;
        if (st0.gdn_is_replay) {
            plan_key ^= detail::recurrent_plan_key(st0.gdn_n_seqs, 0, st0.gdn_replay_n_pend,
                                                   st0.gdn_replay_keep && last,
                                                   first ? st0.gdn_replay_n_rep : nullptr);
        }
        if (kv_sub256_sig != 0) {
            plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
        }

        std::vector<uint8_t> pp_ffn_replicated(n_layers, 0u);
        for (size_t i = 0; i < n_layers; ++i) {
            if (g.layers[i].w_down && rank_g[0].layers[i].w_down &&
                rank_g[0].layers[i].w_down->ne[0] == g.layers[i].w_down->ne[0]) {
                pp_ffn_replicated[i] = 1u;
            }
        }
        auto* plans = cache.dense_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
            group.parallel_run([&](size_t r) {
                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = rs[r].batch.max_seq;
                pcfg.fa_causal_suffix = causal;
                pcfg.fuse_head = false;
                pcfg.state_only_last = !output_a && !st0.gdn_is_replay;
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
                }
                if (equal_ms) {
                    pcfg.fa_n_streams = A.streams;
                    pcfg.fa_per_token_kv_write = (A.streams > 1u);
                    pcfg.fa_per_stream_kv_read = true;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? A.streams : 1u;
                } else {
                    pcfg.fa_n_streams = 1u;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0 && !A.contiguous) ? rs[r].state.gdn_n_seqs : 1u;
                }
                set_recurrent_config(pcfg, rs[r].state, first, last);
                built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                    rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                    pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                    rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/false,
                                                    use_c2c_pp, n_ranks, static_cast<uint32_t>(r),
                                                    group.c2c_status().topology_kind, pp_ffn_replicated,
                                                    use_c2c_pp ? &cache.c2c_recurrent[r] : nullptr, overlap);
            });
        });

        // Gather only the current slot. The host scratch is reusable after each synchronous upload.
        auto tp_p0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto gather_pos = [&](const SubChunk& sc_k, std::vector<int32_t>& out_pos) {
            out_pos.resize(b0.mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) {
                const uint32_t m = sc_k.tok_list[i];
                if (!b0.mrope_used) {
                    out_pos[i] = sc0.host_pos_buf[m];
                } else {
                    for (uint32_t ax = 0; ax < 4u; ++ax) {
                        out_pos[ax * cur_M + i] = sc0.host_pos_buf[ax * g.M + m];
                    }
                }
            }
        };
        std::vector<int32_t> positions;
        std::vector<uint16_t> shared_embd;
        const bool reuse_r0_embd = n_ranks >= 2u && sc0.opt_mmap_ion;
        const bool reuse_host_embd = !reuse_r0_embd && n_ranks >= 2u && b0.input.use_fused_get_rows;
        auto dequant_chunk_to_host = [&](const SubChunk& ck, std::vector<uint16_t>& dst) {
            const uint32_t cm = static_cast<uint32_t>(ck.tok_list.size());
            dst.resize(static_cast<size_t>(cm) * g.hidden_size);
            if (ck.contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + ck.c0,
                                          cm, g.hidden_size, g.tok_embd_scale, dst.data());
            } else {
                std::vector<int32_t> gids(cm);
                for (uint32_t i = 0; i < cm; ++i) gids[i] = b0.input.tok_ids_ptr[ck.tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cm, g.hidden_size, g.tok_embd_scale, dst.data());
            }
        };
        auto stage_inputs = [&](const SubChunk& ck, bool slot_b) {
            gather_pos(ck, positions);
            const uint8_t* shared = nullptr;
            if (reuse_r0_embd) {
                const auto& nl = (*plans)[0].neuron_layout;
                auto& neu = slot_b ? sc0.neuron_ion_b : sc0.neuron_ion;
                sc0.ensure_ion(neu, nl.total_bytes);
                write_dense_hidden_to_rank(exec, 0u, neu, nl.hidden, ck.tok_list, ck.contiguous, ck.c0);
                if (const auto* ptr = static_cast<const uint8_t*>(neu.map())) shared = ptr + nl.hidden;
            } else if (reuse_host_embd) {
                dequant_chunk_to_host(ck, shared_embd);
                shared = reinterpret_cast<const uint8_t*>(shared_embd.data());
            }
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& pl = (*plans)[r];
                auto& neu = slot_b ? sc.neuron_ion_b : sc.neuron_ion;
                auto& rm = slot_b ? sc.rope_mask_ion_b : sc.rope_mask_ion;
                sc.ensure_ion(neu, pl.neuron_layout.total_bytes);
                sc.ensure_ion(rm, pl.rope_layout.total_bytes);
                if (!slot_b) {
                    rs[r].batch.upload_wy(sc, pl.neuron_layout);
                } else if (rs[r].batch.n_gdn_layers && !sc.cached_gdn_wy_bytes.empty()) {
                    neu.upload(sc.cached_gdn_wy_bytes.data(), sc.cached_gdn_wy_bytes.size(),
                               pl.neuron_layout.gdn_wy_const);
                }
                if (shared) {
                    if (!reuse_r0_embd || r != 0u) {
                        neu.upload(shared, ck.tok_list.size() * g.hidden_size * sizeof(uint16_t),
                                   pl.neuron_layout.hidden);
                    }
                } else if (!reuse_r0_embd || r != 0u) {
                    write_dense_hidden_to_rank(exec, r, neu, pl.neuron_layout.hidden,
                                               ck.tok_list, ck.contiguous, ck.c0);
                }
                write_dense_rope_mask_to_rank(exec, r, rm, pl.rope_layout, positions.data(),
                                              ck.tok_list, kv_bucket, nullptr);
            });
        };
        stage_inputs(A, false);
        if (prof) cache.prof.pp_prep_us += us_since(tp_p0);

        // Helper to build a layer request for slot 0 (A) or slot 1 (B) on rank r
        auto build_attn_req = [&](size_t r, size_t li, int slot, const SubChunk& ck) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& pl = (*plans)[r];
            IonBuffer& neu = (slot == 0) ? sc.neuron_ion : sc.neuron_ion_b;
            IonBuffer& rm = (slot == 0) ? sc.rope_mask_ion : sc.rope_mask_ion_b;
            MultiFullnetRequest req;
            req.inputs.push_back({neu.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({rm.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (rank_g[r].layers[li].is_gdn) {
                const uint64_t c4 = st.state.gdn_conv4_base +
                                    static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
                const uint64_t rec = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                                     static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
                req.inputs.push_back({c4, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({rec, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                st.state.bind_pending(req);
            } else if (equal_ms) {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const uint32_t tok0 = ck.tok_list[s * ck.tps];
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                    const uint64_t rb = st.batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    const uint64_t wb = (rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                    req.inputs.push_back({rb, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                    if (ck.streams > 1u) {
                        req.inputs.push_back({wb, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                    } else {
                        req.inputs.push_back({wb, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({wb, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
            } else {
                const uint64_t kv_w_shift =
                    (static_cast<uint64_t>(sc.host_kidxs_buf[ck.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL) &
                    ~255ULL;
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            pl.attn_cmds[li].fill_request(req);
            return req;
        };

        auto build_ffn_req = [&](size_t r, size_t li, int slot) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            IonBuffer& neu = (slot == 0) ? sc.neuron_ion : sc.neuron_ion_b;
            MultiFullnetRequest req;
            req.inputs.push_back({neu.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            (*plans)[r].ffn_cmds[li].fill_request(req);
            return req;
        };

        std::vector<IonBuffer*> bufs_A(n_ranks), bufs_B(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            bufs_A[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
            bufs_B[r] = &ctx.multi_sub_ctxs[r]->neuron_ion_b;
        }
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;

        auto launch_all_async = [&](const std::function<MultiFullnetRequest(size_t)>& mk) {
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req = mk(r);
                rs[r].rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
        };
        auto sync_all_ranks = [&]() {
            for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
        };

        auto tp_c0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if ((*plans)[0].c2c_fused) {
            // Layer-chunked fused TP=2 Prefill with hardware C2C AllReduce (L2 SRAM tiled).
            const bool rebased = !(*plans)[0].c2c_segments.empty();
            const size_t n_segs = rebased ? (*plans)[0].c2c_segments.size() : (*plans)[0].c2c_fused_segs.size();
            for (size_t r = 0; r < n_ranks; ++r) {
                const auto& pl = (*plans)[r];
                if ((rebased ? pl.c2c_segments.size() : pl.c2c_fused_segs.size()) != n_segs) {
                    return GGML_STATUS_FAILED;
                }
                // Rank-local command watermarks must agree on every boundary
                // before submitting either side of the first collective.
                if (rebased && r > 0) {
                    for (size_t i = 0; i < n_segs; ++i) {
                        if (pl.c2c_segments[i].layers != (*plans)[0].c2c_segments[i].layers)
                            return GGML_STATUS_FAILED;
                    }
                }
            }
            const bool update_only = rebased && !output_a && !st0.gdn_is_replay &&
                std::all_of(plans->begin(), plans->end(), [](const auto& p) { return bool(p.cache_update); });
            auto build_fused_pp_base_req = [&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                if (st.batch.n_gdn_layers > 0) {
                    const uint64_t c4 = st.state.gdn_conv4_base +
                                        static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
                    const uint64_t rec = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                                         static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
                    req.inputs.push_back({c4, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({rec, make_tagged_addr(kTagGdnRecState, 0), 0});
                    req.inputs.push_back({st.gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                    st.state.bind_pending(req);
                }
                if (st.batch.kv_buf != nullptr) {
                    if (equal_ms) {
                        for (uint32_t s = 0; s < A.streams; ++s) {
                            const uint32_t tok0 = A.tok_list[s * A.tps];
                            const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                            const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                            const uint64_t rb = st.batch.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                            const uint64_t wb =
                                (rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL) & ~255ULL;
                            req.inputs.push_back({rb, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                            if (A.streams > 1u) {
                                req.inputs.push_back({wb, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                            } else {
                                req.inputs.push_back({wb, make_tagged_addr(kTagKvKWrite, 0), 0});
                                req.inputs.push_back({wb, make_tagged_addr(kTagKvVWrite, 0), 0});
                            }
                        }
                    } else {
                        const uint64_t kv_w_shift =
                            (static_cast<uint64_t>(sc.host_kidxs_buf[A.tok_list[0]]) * st.batch.first_fa->head_dim *
                             2ULL) &
                            ~255ULL;
                        req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({st.batch.kv_buf->base_addr + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                req.sccl = group.sccl_info(r);
                return req;
            };
            std::vector<MultiFullnetRequest> base_reqs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                base_reqs[r] = build_fused_pp_base_req(r);
            }
            for (size_t seg = 0; seg < n_segs; ++seg) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = base_reqs[r];
                    const auto& pl = (*plans)[r];
                    if (update_only && seg + 1u == n_segs) {
                        // This image was emitted with the actual layer bindings.
                        pl.cache_update->fill_request(req);
                    } else if (rebased) {
                        const auto& segment = pl.c2c_segments[seg];
                        for (auto& in : req.inputs) in.user_addr += segment.bases[extract_tag(in.compiled_addr)];
                        segment.image->fill_request(req);
                    } else {
                        pl.c2c_fused_segs[seg].fill_request(req);
                    }
                    rs[r].rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                // Keep both queues in lockstep and drain before either reaches
                // its automatic per-device throttle.
                if ((seg + 1) % BareRuntime::kMaxInflight == 0 || seg + 1 == n_segs)
                    sync_all_ranks();
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A);
            return GGML_STATUS_SUCCESS;
        }
        if (!has_B) {
            // Single non-overlapped micro-batch (tail chunk or CV84X6_TP_NO_OVERLAP=1)
            for (size_t i = 0; i < n_layers; ++i) {
                const bool ffn_rep =
                    (i < (*plans)[0].ffn_replicated.size() && (*plans)[0].ffn_replicated[i] != 0u);
                group.parallel_run([&](size_t r) {
                    MultiFullnetRequest req = build_attn_req(r, i, 0, A);
                    rs[r].rt->launch_sync(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                });
                if (i + 1u == n_layers && !output_a) break;
                if (!ffn_only || !ffn_rep) {
                    allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                }
                if (!ffn_only) {
                    group.parallel_run([&](size_t r) {
                        MultiFullnetRequest req = build_ffn_req(r, i, 0);
                        rs[r].rt->launch_sync(req);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    });
                    if (!ffn_rep) {
                        allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                    }
                }
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A);
            return GGML_STATUS_SUCCESS;
        }

        // ====================================================================
        // A/B MICRO-BATCH ASYNC ALLREDUCE OVERLAP (100% causal, disjoint slots!)
        // ====================================================================
        launch_all_async([&](size_t r) { return build_attn_req(r, 0, 0, A); });
        // B owns separate activation and RoPE buffers. Only its *launch* needs
        // A's KV/recurrent writes, so stage B under A's first attention.
        try {
            stage_inputs(*B, true);
        } catch (...) {
            sync_all_ranks();
            throw;
        }
        sync_all_ranks();

        for (size_t i = 0; i < n_layers; ++i) {
            const bool ffn_rep =
                (i < (*plans)[0].ffn_replicated.size() && (*plans)[0].ffn_replicated[i] != 0u);
            const bool need_a = i + 1u < n_layers || output_a;
            const bool need_b = i + 1u < n_layers || output_b;
            // 1. NPU runs Attn_i(B) (or Layer_i(B)) while CPU+DMA AllReduces slot A!
            launch_all_async([&](size_t r) { return build_attn_req(r, i, 1, *B); });
            if (need_a && (!ffn_only || !ffn_rep)) {
                allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
            }
            sync_all_ranks();

            if (!ffn_only) {
                // 2. NPU runs FFN_i(A) while CPU+DMA AllReduces slot B!
                if (need_a) launch_all_async([&](size_t r) { return build_ffn_req(r, i, 0); });
                if (need_b) allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                if (need_a) sync_all_ranks();

                // 3. NPU runs FFN_i(B) while CPU+DMA AllReduces slot A!
                if (need_b) launch_all_async([&](size_t r) { return build_ffn_req(r, i, 1); });
                if (need_a && !ffn_rep) allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                if (need_b) sync_all_ranks();
            }

            // 4. NPU runs Attn_{i+1}(A) (or Layer_{i+1}(A)) while CPU+DMA AllReduces slot B!
            if (i + 1u < n_layers) {
                launch_all_async([&](size_t r) { return build_attn_req(r, i + 1u, 0, A); });
                if (!ffn_rep) allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                sync_all_ranks();
            }
        }
        if (prof) cache.prof.pp_compute_us += us_since(tp_c0);

        auto tp_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool last_ffn_rep =
            (n_layers > 0u && (n_layers - 1u) < (*plans)[0].ffn_replicated.size() &&
             (*plans)[0].ffn_replicated[n_layers - 1u] != 0u);
        if (output_b && !last_ffn_rep) allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
        if (prof) cache.prof.pp_ar_tail_us += us_since(tp_t0);

        collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A);
        collect_final_rows(sc0.neuron_ion_b, (*plans)[0].neuron_layout, *B);
        return GGML_STATUS_SUCCESS;
    };

    // Build micro-batch list (paired A, B of equal size ab_half_cap for full overlap!)
    std::vector<SubChunk> subchunks;
    if (b0.equal_streams(sc0) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams)) {
        const uint32_t streams = b0.graph_fa_streams;
        const uint32_t tps_total = b0.graph_fa_tps;
        const uint32_t tps_step = std::max<uint32_t>(1u, ab_half_cap / std::max<uint32_t>(1u, streams));
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_step) {
            const uint32_t cur_tps = std::min(tps_step, tps_total - t0);
            SubChunk ck;
            ck.equal_ms = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    ck.tok_list.push_back(s * tps_total + t0 + ii);
                }
            }
            subchunks.push_back(std::move(ck));
        }
    } else if (b0.n_kv_streams == 1u) {
        for (uint32_t c0 = 0; c0 < g.M; c0 += ab_half_cap) {
            const uint32_t cur_M = std::min(ab_half_cap, g.M - c0);
            SubChunk ck;
            ck.contiguous = true;
            ck.c0 = c0;
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            subchunks.push_back(std::move(ck));
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    if (!want_all) {
        for (auto& ck : subchunks) prefill_output_rows(ck.tok_list, sc0.host_outids_buf, &ck.outputs);
    }
    for (size_t idx = 0; idx < subchunks.size(); ) {
        uint32_t sub_a[GqaAttentionConfig::kMaxTagStreams] = {};
        uint32_t sub_b[GqaAttentionConfig::kMaxTagStreams] = {};
        const bool same_sub256 =
            (idx + 1u < subchunks.size()) &&
            (chunk_kv_sub256(subchunks[idx], sub_a) == chunk_kv_sub256(subchunks[idx + 1u], sub_b));
        if (idx + 1u < subchunks.size() &&
            subchunks[idx].tok_list.size() == subchunks[idx + 1u].tok_list.size() &&
            same_sub256 &&
            !disable_ab) {
            auto st = run_ab_pair(subchunks[idx], &subchunks[idx + 1u]);
            if (st != GGML_STATUS_SUCCESS) return st;
            idx += 2u;
        } else {
            auto st = run_ab_pair(subchunks[idx], nullptr);
            if (st != GGML_STATUS_SUCCESS) return st;
            idx += 1u;
        }
    }

    // All verification rows must reach the draft, even when the caller
    // requested only a subset of logits. Both chips hold the same residual.
    const bool norm_output = g.h_nextn_tensor && (g.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT);
    if (need_nextn || norm_output || (!g.has_lm_head && g.h_nextn_tensor)) {
        NextTokenRows{sc0, rank_g[0], rs[0].wbuf}.materialize_h_nextn_from_hidden_bf16(
            ctx.pending_hidden_bf16.data(), collect_rows);
    }

    // Run sharded OutputHead (V/N per rank) on collected output rows!
    auto tp_h0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (g.has_output_norm && g.has_lm_head) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r].wbuf;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && !b0.outids_identity) {
            gathered.resize(static_cast<size_t>(head_rows) * g.hidden_size);
            for (uint32_t oi = 0; oi < head_rows; ++oi) {
                const uint32_t tok = static_cast<uint32_t>(sc0.host_outids_buf[oi]);
                std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
            head_in = gathered.data();
        }
        run_tp_sharded_prefill_head(ctx, group, g, rank_g, rwbufs, head_in, head_rows, /*is_moe_head=*/false);
    }
    if (prof) {
        cache.prof.pp_head_us += us_since(tp_h0);
        cache.prof.pp_calls++;
        cache.prof.pp_tokens += g.M;
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

// ============================================================================
// Dense TP=N Execution (Decode + A/B Micro-Batched Overlapped Prefill)
// ============================================================================

ggml_status execute_tp_dense(BackendContext& ctx,
                             MultiDeviceGroup& group,
                             const MatchedLlmGraph& g,
                             const std::vector<MatchedLlmGraph>& rank_g,
                             bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;

    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    TpDenseExecContext exec{ctx, group, g, rank_g, ffn_only, n_ranks, g.layers.size(),
                            cache, prof, tp_prep0, std::vector<TpDenseRankState>(n_ranks)};
    auto& rs = exec.rs;

    // Rank 0 reads replicated attention/input/output metadata once; peer ranks
    // mirror those tiny host vectors instead of repeating PCIe D2S readbacks.
    {
        auto& sc0 = *ctx.multi_sub_ctxs[0];
        const auto& rg0 = rank_g[0];
        auto& st0 = rs[0];
        st0.rt = sc0.dev_ctx->ensure_runtime();
        if (!st0.rt) return GGML_STATUS_FAILED;
        st0.wbuf = find_buffer(rg0.layers[0].attn_norm_w->buffer);
        if (!st0.wbuf) return GGML_STATUS_FAILED;
        for (const auto& l : rg0.layers) st0.batch.observe(l);
        if (!st0.batch.prepare_attention(sc0, rg0)) return GGML_STATUS_FAILED;
        if (!st0.batch.input.prepare(sc0, rg0)) return GGML_STATUS_FAILED;
        if (!st0.batch.prepare_outputs(sc0, rg0)) return GGML_STATUS_FAILED;
    }

    auto finish_rank_prep = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        if (r > 0u) {
            st.rt = sc.dev_ctx->ensure_runtime();
            if (!st.rt) return;
            st.wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
            if (!st.wbuf) return;
            for (const auto& l : rg.layers) st.batch.observe(l);
            if (!st.batch.first_fa || !st.batch.kv_buf) return;
            if (st.batch.n_gdn_layers > 0 && (!st.batch.rec_buf || !st.batch.first_gdn)) return;
            // Register head-major KV cache layouts once on peer rank's KV buffer.
            {
                std::lock_guard<std::mutex> lk(st.batch.kv_buf->mu);
                if (st.batch.kv_buf->kv_layouts.empty()) {
                    const uint64_t sb = static_cast<uint64_t>(st.batch.first_fa->n_kv_heads) *
                                        rs[0].batch.max_seq * st.batch.first_fa->head_dim * 2ULL;
                    const uint64_t tot = static_cast<uint64_t>(rs[0].batch.n_kv_streams) * sb;
                    for (const auto& l : rg.layers) {
                        if (l.is_gdn || l.is_shortconv) continue;
                        for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                            if (!kt) continue;
                            const uint64_t boff = st.batch.kv_buf->offset_of(kt);
                            KvTensorLayout kvl;
                            kvl.base_off = boff;
                            kvl.end_off = boff + tot;
                            kvl.n_kv_heads = l.n_kv_heads;
                            kvl.max_seq = rs[0].batch.max_seq;
                            kvl.head_dim = l.head_dim;
                            kvl.n_streams = rs[0].batch.n_kv_streams;
                            st.batch.kv_buf->kv_layouts[boff] = kvl;
                        }
                    }
                }
            }
            st.batch.mirror_attention_from(sc, *ctx.multi_sub_ctxs[0], rs[0].batch, rg);
            st.batch.outids_identity = rs[0].batch.outids_identity;
            st.batch.graph_fa_streams = rs[0].batch.graph_fa_streams;
            st.batch.graph_fa_tps = rs[0].batch.graph_fa_tps;
            if (!rs[0].batch.outids_identity) {
                sc.host_outids_buf = ctx.multi_sub_ctxs[0]->host_outids_buf;
            }
        }
        if (!st.state.prepare(sc, st.rt, st.batch.rec_buf, rg, st.batch.first_gdn,
                              st.batch.n_gdn_layers, st.batch.gdn_conv_dim)) {
            return;
        }
        pack_rank_conv_weights(*st.rt, st.wbuf, rg, st.batch.n_gdn_layers, st.batch.gdn_conv_dim,
                               st.gdn_conv_w_base, st.gdn_conv_w_offs);
        const uint32_t rot = (st.batch.first_fa && st.batch.first_fa->rope.n_dims > 0)
                                 ? static_cast<uint32_t>(st.batch.first_fa->rope.n_dims)
                                 : (st.batch.first_fa ? st.batch.first_fa->head_dim : 128u);
        st.batch.prepare_rope(sc, rot);
        st.ok = true;
    };
    if (g.M <= GqaAttentionConfig::kMaxTagStreams) {
        for (size_t r = 0; r < n_ranks; ++r) finish_rank_prep(r);
    } else {
        group.parallel_run(finish_rank_prep);
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    ctx.begin_logits_generation();

    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (b0.n_kv_streams == 1u) &&
        (b0.n_gdn_layers == 0 || (st0.gdn_n_seqs == 1u && b0.first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        (g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && b0.outids_identity);

    if (eligible_decode) {
        return execute_tp_dense_decode(exec);
    }
    return execute_tp_dense_prefill(exec);
}

#endif

} // namespace cv84x6::backend
