#include "execute.hpp"
#include "sharding.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "backend/buffer.hpp"
#include "backend/conversion.hpp"
#include "backend/dense_request.hpp"
#include "expert_gather.hpp"
#include "backend/moe/request.hpp"
#include "backend/multidomain.hpp"
#include "backend/multidomain_request.hpp"
#include "recurrent_move.hpp"
#include "backend/sampling.hpp"
#include "backend/workers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

namespace {

// ============================================================================
// TP Profiling Accumulator (CV84X6_TP_PROFILE=1)
// ============================================================================

struct TpProfileStats {
    bool enabled = false;
    uint64_t dec_calls = 0;
    uint64_t dec_tokens = 0;
    double dec_prep_us = 0.0;
    double dec_npu_attn_us = 0.0;
    double dec_ar_attn_us = 0.0;
    double dec_npu_ffn_us = 0.0;
    double dec_ar_ffn_us = 0.0;
    double dec_npu_head_us = 0.0;
    double dec_logits_us = 0.0;

    uint64_t pp_calls = 0;
    uint64_t pp_tokens = 0;
    double pp_prep_us = 0.0;
    double pp_compute_us = 0.0;
    double pp_ar_tail_us = 0.0;
    double pp_head_us = 0.0;

    void dump_if_enabled() const {
        if (!enabled) return;
        if (dec_calls > 0) {
            const double n = static_cast<double>(dec_calls);
            const double tot = dec_prep_us + dec_npu_attn_us + dec_ar_attn_us +
                               dec_npu_ffn_us + dec_ar_ffn_us + dec_npu_head_us + dec_logits_us;
            std::fprintf(stderr,
                         "[cv84x6-tp-prof-dec] calls=%llu avg_M=%.2f | avg_us: total=%.1f "
                         "prep=%.1f npu_attn=%.1f ar_attn=%.1f npu_ffn=%.1f ar_ffn=%.1f "
                         "npu_head=%.1f logits=%.1f (ar_pct=%.1f%%)\n",
                         static_cast<unsigned long long>(dec_calls),
                         static_cast<double>(dec_tokens) / n,
                         tot / n,
                         dec_prep_us / n,
                         dec_npu_attn_us / n,
                         dec_ar_attn_us / n,
                         dec_npu_ffn_us / n,
                         dec_ar_ffn_us / n,
                         dec_npu_head_us / n,
                         dec_logits_us / n,
                         tot > 0.0 ? (100.0 * (dec_ar_attn_us + dec_ar_ffn_us) / tot) : 0.0);
        }
        if (pp_calls > 0) {
            const double n = static_cast<double>(pp_calls);
            std::fprintf(stderr,
                         "[cv84x6-tp-prof-pp] calls=%llu total_toks=%llu | avg_ms: "
                         "prep=%.2f compute_overlapped=%.2f ar_tail=%.2f head=%.2f\n",
                         static_cast<unsigned long long>(pp_calls),
                         static_cast<unsigned long long>(pp_tokens),
                         pp_prep_us / (n * 1000.0),
                         pp_compute_us / (n * 1000.0),
                         pp_ar_tail_us / (n * 1000.0),
                         pp_head_us / (n * 1000.0));
        }
    }
};

// ============================================================================
// Cached TP Plans (owned via BackendContext::tp_cache)
// ============================================================================

struct TpDenseRankPlan {
    NeuronLayout neuron_layout;
    RopeMaskLayout rope_layout;
    std::vector<RopeMaskLayout> domain_rope_layouts;
    uint64_t total_rope_bytes = 0;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    bool ffn_only = false;
    bool includes_head = false;
    uint32_t vocab_rank = 0;

    // Full-TP (!ffn_only): attn_cmds[i] + ffn_cmds[i] per layer
    // FFN-only (ffn_only): attn_cmds[i] holds whole fused layer [Attn+ResNorm+FFN]
    // C2C fused (c2c_fused): c2c_fused_segs holds 1 launch for Decode (M <= 8), or
    // layer-chunked C2C segments for Prefill (M > 8) to stay well below the 20-bit cmd_id ceiling.
    bool c2c_fused = false;
    bool c2c_bcast_inputs = false;
    std::vector<detail::StaticProgram> attn_cmds;
    std::vector<detail::StaticProgram> ffn_cmds;
    detail::StaticProgram head_cmd;
    std::vector<detail::StaticProgram> c2c_fused_segs;

    // Pre-encoded PreparedLaunch payloads for zero-alloc decode (rebuilt only if ION addresses change)
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> attn_prep;
    std::vector<PreparedLaunch> ffn_prep;
    PreparedLaunch head_prep;
    PreparedLaunch fused_prep;
    std::vector<int32_t> attn_kv_r_idx; // First KV read input index (-1 if GDN)
    std::vector<int32_t> attn_kv_w_idx; // First KV write input index (-1 if GDN)
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpMoeRankPlan {
    NeuronLayout neuron_layout;
    MoeScratchLayout moe_scratch;
    RopeMaskLayout rope_layout;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    bool ffn_only = false;
    bool gather_mode = false;
    bool includes_head = false;
    bool c2c_bcast_inputs = false;
    uint32_t vocab_rank = 0;
    size_t score_bytes = 0;
    size_t guard_stride = 0;

    // Full-TP gather_mode: attn_cmds[i] = sharded Attn/GDN (skip_post_attn_res_norm=true)
    //                      moe_cmds[i]  = FusedResNorm + RouterTopK + OnChipMoE(fuse_res=(r==0))
    // FFN-only gather_mode: attn_cmds[i] = full Attn/GDN + ResNorm + RouterTopK + OnChipMoE(fuse_res=(r==0))
    // Union / Prefill mode: attn_cmds[i] = Attn/GDN (+ C2C_AR + ResNorm + Router when c2c_prefill!)
    //                       moe_cmds[i]  = ResNorm+Router (when !ffn_only && !c2c_prefill)
    //                       ffn_ar_cmd   = C2C_AR(hidden) (when c2c_prefill)
    bool c2c_fused = false;
    bool c2c_prefill = false;
    std::vector<uint32_t> prefill_selection;
    size_t prefill_iota_offset = 0;
    std::vector<detail::StaticProgram> attn_cmds;
    std::vector<detail::StaticProgram> moe_cmds;
    std::vector<detail::StaticProgram> shexp_cmds;
    detail::StaticProgram ffn_ar_cmd;
    detail::StaticProgram head_cmd;
    detail::StaticProgram fused_cmd;

    // Pre-encoded PreparedLaunch payloads for zero-alloc gather decode
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> attn_prep;
    std::vector<PreparedLaunch> moe_prep;
    PreparedLaunch head_prep;
    PreparedLaunch fused_prep;
    std::vector<int32_t> attn_kv_r_idx;
    std::vector<int32_t> attn_kv_w_idx;
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpHeadRankPlan {
    detail::StaticProgram cmd;
    uint32_t M = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_rank = 0;
    uint64_t weight_hash = 0;
    bool fuse_res = false;
};

struct TpCachedGraphEntry {
    uint64_t structural_hash = 0;
    const void* wbuf_virt = nullptr;
    const void* attn_norm0_data = nullptr;
    const void* first_fa_k_data = nullptr;
    const void* first_fa_k_buf = nullptr;
    const void* first_gdn_s_data = nullptr;
    const void* first_gdn_s_buf = nullptr;
    const void* lm_head_data = nullptr;
    size_t n_layers = 0;
    bool ffn_only = false;
    bool has_lm_head = false;
    bool has_output_norm = false;
    bool has_fused_get_rows = false;
    bool has_moe_resolved = false;
    std::vector<MatchedLlmGraph> rank_g;
    std::vector<BufferContext*> rank_wbuf;
    std::vector<MoeLayers> rank_moe_layers;
    std::vector<LlmBatch> rank_moe_batch_tpl;
    std::vector<const MoeAuxPack*> rank_aux;
    bool has_rec_fast = false;
    std::vector<uint64_t> rank_gdn_conv4_base;
    std::vector<uint64_t> rank_gdn_conv4_slot_bytes;
    std::vector<uint64_t> rank_gdn_rec_slot_bytes;
    std::vector<uint32_t> rank_gdn_n_rows;
    std::vector<std::vector<uint64_t>> rank_gdn_conv4_layer_offs;
};

} // namespace

struct MultiTpCache {
    static constexpr size_t kMaxPlans = 24;
    std::unordered_map<uint64_t, std::vector<TpDenseRankPlan>> dense_plans;
    std::deque<uint64_t> dense_lru;
    std::unordered_map<uint64_t, std::vector<TpMoeRankPlan>> moe_plans;
    std::deque<uint64_t> moe_lru;
    std::vector<TpHeadRankPlan> head_plans;
    TpCachedGraphEntry graph_cache;
    TpProfileStats prof;

    bool c2c_probed = false;
    double remap_last_us = 0.0;
    double tp_resolve_us = 0.0;
    double tp_batch_attn_us = 0.0;
    double tp_aux_us = 0.0;
    double tp_state_us = 0.0;
    double tp_rope_io_us = 0.0;
    double tp_write_rm_us = 0.0;
    double tp_patch_us = 0.0;

    MultiTpCache() {
        prof.enabled = env_flag("CV84X6_TP_PROFILE");
    }
    ~MultiTpCache() {
        prof.dump_if_enabled();
        if (env_int("CV84X6_TP_PROFILE", 0) >= 2 && prof.dec_calls > 0) {
            const double n = static_cast<double>(prof.dec_calls);
            std::fprintf(stderr,
                         "[cv84x6-tp-prof-prep] calls=%llu | avg_us: remap=%.1f resolve=%.1f "
                         "batch_attn=%.1f aux=%.1f state=%.1f rope_io=%.1f write_rm=%.1f patch=%.1f\n",
                         static_cast<unsigned long long>(prof.dec_calls),
                         remap_last_us / n, tp_resolve_us / n, tp_batch_attn_us / n, tp_aux_us / n,
                         tp_state_us / n, tp_rope_io_us / n, tp_write_rm_us / n, tp_patch_us / n);
        }
    }
};

namespace {

MultiTpCache& ensure_tp_cache(BackendContext& ctx) {
    if (!ctx.tp_cache) {
        ctx.tp_cache = std::make_shared<MultiTpCache>();
    }
    return *ctx.tp_cache;
}

PreparedLaunch make_prepared_launch(const MultiFullnetRequest& req) {
    PreparedLaunch pl;
    build_multi_fullnet_payload_into(req, pl.fullnet_payload);
    pl.num_cores = req.num_cores;
    pl.fullnet_per_core_sz = req.num_cores ? (pl.fullnet_payload.size() / req.num_cores) : 0;
    return pl;
}

void allreduce_same_off(DeviceLink& link, const std::vector<IonBuffer*>& bufs, size_t off, size_t n_elems) {
    std::array<size_t, 16> offs{};
    const size_t n = bufs.size();
    for (size_t r = 0; r < n; ++r) offs[r] = off;
    link.allreduce_bf16_sum(bufs.data(), offs.data(), n, n_elems);
}

// Build TransformerLayerConfig for a single layer on rank `r` (Dense TP).
void fill_tp_dense_layer_cfg(const BackendContext& sc,
                             const MatchedLlmGraph& sg,
                             size_t i,
                             uint32_t M,
                             uint32_t kv_bucket,
                             uint32_t max_seq,
                             uint32_t n_heads,
                             uint32_t n_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             const NeuronLayout& nlayout,
                             const RopeMaskLayout& rlayout,
                             BufferContext* wbuf,
                             BufferContext* kv_buf,
                             BufferContext* rec_buf,
                             uint64_t gdn_conv4_off,
                             uint64_t gdn_conv_w_off,
                             const LlmPlanExecConfig& pcfg,
                             bool fused_swiglu,
                             TransformerLayerConfig& tcfg,
                             uint64_t& out_gdn_conv_w_off) {
    const auto& l = sg.layers[i];
    LayerQuantSpec qs;
    qs.is_gdn = l.is_gdn;
    LayerWeightOffsets woff;
    woff.attn_norm_w = wbuf->offset_of(l.attn_norm_w);
    woff.ffn_norm_w = wbuf->offset_of(l.ffn_norm_w);

    BufferContext* tmp_b = nullptr;
    RepackedTensorInfo mi;
    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
        if (t && t->type == GGML_TYPE_BF16) {
            ow = wbuf->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        if (!resolve_weight_meta(t, tmp_b, mi)) {
            throw std::runtime_error("cv84x6-tp: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        qs.group_size = mi.group_size;
    };

    bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
    bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
    bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = kv_bucket;
    tcfg.max_seq = max_seq;
    tcfg.hidden_size = sg.hidden_size;
    tcfg.ffn_size = l.ffn_size;
    tcfg.n_heads = n_heads ? n_heads : 16u;
    tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
    tcfg.head_dim = head_dim ? head_dim : 128u;
    tcfg.rotary_dim = rotary_dim;
    tcfg.rms_eps = l.attn_norm_eps;
    tcfg.is_gdn = l.is_gdn;
    tcfg.gdn_chunkwise_wy = true;
    tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(sg);
    tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
    tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
    tcfg.gdn_head_dim = l.gdn_head_dim;
    tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
    tcfg.fa_n_streams = pcfg.fa_n_streams;
    tcfg.fa_per_token_kv_write = pcfg.fa_per_token_kv_write;
    tcfg.fa_per_stream_kv_read = pcfg.fa_per_stream_kv_read;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.fa_kv_read_tags[s] = pcfg.fa_per_stream_kv_read ? kMultiKvReadTags[s] : kTagKvKRead;
        tcfg.fa_kv_write_tags[s] = pcfg.fa_per_token_kv_write ? kMultiKvWriteTags[s] : kTagKvKWrite;
    }
    tcfg.fa_kv_write_runs = pcfg.fa_kv_write_runs;
    tcfg.fa_causal_suffix = pcfg.fa_causal_suffix;
    tcfg.gdn_n_seqs = pcfg.gdn_n_seqs;
    tcfg.gdn_conv_slot_stride = pcfg.gdn_conv_slot_stride;
    tcfg.gdn_rec_slot_stride = pcfg.gdn_rec_slot_stride;
    tcfg.gdn_rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
    tcfg.gdn_is_replay = pcfg.gdn_is_replay;
    tcfg.gdn_replay_keep = pcfg.gdn_replay_keep;
    tcfg.gdn_replay_n_pend = pcfg.gdn_replay_n_pend;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.gdn_replay_n_rep[s] = pcfg.gdn_replay_n_rep[s];
    }
    tcfg.gdn_spk_slot_stride = pcfg.gdn_spk_slot_stride;
    tcfg.gdn_spv_slot_stride = pcfg.gdn_spv_slot_stride;
    tcfg.gdn_spgb_slot_stride = pcfg.gdn_spgb_slot_stride;
    tcfg.use_multi_proj = sc.opt_multi_proj;
    tcfg.use_fused_swiglu = fused_swiglu;
    tcfg.use_fused_res_norm = sc.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = sc.opt_k_outer;
    tcfg.ffn_glu_act = l.ffn_glu_act;
    tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
    tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
    tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
    tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
    tcfg.has_out_scale = (l.out_scale != nullptr);
    if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf->offset_of(l.attn_post_norm_w);
    if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf->offset_of(l.ffn_post_norm_w);
    if (l.out_scale) woff.out_scale = wbuf->offset_of(l.out_scale);
    tcfg.neuron = nlayout;
    tcfg.rope_mask = rlayout;

    out_gdn_conv_w_off = 0;
    if (l.is_gdn) {
        bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp);
        bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp);
        bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp);
        bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp);
        bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp);
        woff.neg_a = wbuf->offset_of(l.gdn_ssm_a);
        woff.dt_bias = wbuf->offset_of(l.gdn_dt_bias);
        woff.ssm_norm_w = wbuf->offset_of(l.gdn_ssm_norm);
        woff.conv_w = gdn_conv_w_off;
        tcfg.gdn_conv_w_tag = 16u;
        out_gdn_conv_w_off = gdn_conv_w_off;
        tcfg.gdn_conv_layer_offset = pcfg.gdn_is_replay ? rec_buf->offset_of(l.gdn_conv_states_all) : gdn_conv4_off;
        tcfg.gdn_rec_layer_offset = rec_buf->offset_of(l.gdn_ssm_states_all);
        if (pcfg.gdn_is_replay) {
            tcfg.gdn_spk_layer_offset = rec_buf->offset_of(l.gdn_spk);
            tcfg.gdn_spv_layer_offset = rec_buf->offset_of(l.gdn_spv);
            tcfg.gdn_spgb_layer_offset = rec_buf->offset_of(l.gdn_spgb);
        }
    } else {
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf->offset_of(l.attn_gate_b);
        }
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        if (!l.k_eq_v) {
            bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        }
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.q_norm_w) woff.q_norm_w = wbuf->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf->offset_of(l.wo_b);
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.has_v_norm = l.has_v_norm;
        tcfg.v_norm_eps = l.v_norm_eps;
        tcfg.k_eq_v = l.k_eq_v;
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_rope = l.has_rope;
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);
    }
    tcfg.quant = qs;
    tcfg.weights = woff;
}

} // namespace

// Publish sharded BF16 logits residing in each multi_sub_ctxs[r]->logits_ion ([n_rows, len(r)]).
void publish_tp_sharded_logits(BackendContext& ctx,
                               MultiDeviceGroup& group,
                               const MatchedLlmGraph& g,
                               uint32_t n_rows,
                               uint32_t vocab_rank,
                               bool is_moe_head) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    const uint32_t full_vocab = g.vocab_size;
    const bool replicated_head = (vocab_rank == full_vocab);
    const size_t active_ranks = replicated_head ? 1u : n_ranks;
    const uint32_t split_align = is_aligned_shardable(full_vocab, static_cast<uint32_t>(n_ranks), 16u) ? 16u : 1u;
    auto rank_vocab_len = [&](size_t r) -> uint32_t {
        if (replicated_head) return (r == 0u) ? full_vocab : 0u;
        return aligned_shard_len(full_vocab, static_cast<uint32_t>(n_ranks), static_cast<uint32_t>(r), split_align);
    };
    auto rank_vocab_off = [&](size_t r) -> uint32_t {
        if (replicated_head) return 0u;
        return aligned_shard_offset(full_vocab, static_cast<uint32_t>(n_ranks), static_cast<uint32_t>(r), split_align);
    };

    // 1. Fast parallel greedy sampling directly across active logits_ions (zero full-vocab gather!)
    const bool pure_greedy = !g.sampled_rows.empty() &&
                             (!g.sampling_tail.valid ||
                              (g.sampling_tail.stages.size() == 1u &&
                               g.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                              g.sampled_is_temp0_greedy);
    if (pure_greedy && n_rows > 0 && vocab_rank > 0) {
        const size_t n_targets = g.sampled_rows.size();
        std::vector<std::vector<uint32_t>> r_best_idx(active_ranks, std::vector<uint32_t>(n_targets, 0));
        std::vector<std::vector<float>> r_best_val(active_ranks, std::vector<float>(n_targets, -1e30f));

        auto scan_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const uint32_t v_len = rank_vocab_len(r);
            const uint32_t v_off = rank_vocab_off(r);
            if (v_len == 0u) return;
            const size_t rank_elems = static_cast<size_t>(n_rows) * v_len;
            const uint16_t* base = nullptr;
            const uint16_t* mapped = sc.opt_mmap_ion
                                         ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                         : nullptr;
            if (mapped) {
                sc.logits_ion.invalidate(0, rank_elems * sizeof(uint16_t));
                base = mapped;
            } else {
                sc.host_bf16_out.resize(rank_elems);
                sc.logits_ion.download(sc.host_bf16_out.data(), rank_elems * sizeof(uint16_t), 0);
                base = sc.host_bf16_out.data();
            }
            for (size_t t = 0; t < n_targets; ++t) {
                const uint32_t row = std::min(g.sampled_rows[t].row_idx, n_rows - 1u);
                const uint16_t* rp = base + static_cast<size_t>(row) * v_len;
                const uint32_t local_best = argmax_bf16_neon(rp, v_len);
                r_best_idx[r][t] = v_off + local_best;
                r_best_val[r][t] = (local_best < v_len) ? bf16_to_f32(rp[local_best]) : -1e30f;
            }
        };
        if (replicated_head) {
            scan_rank(0u);
        } else {
            group.parallel_run(scan_rank);
        }

        for (size_t t = 0; t < n_targets; ++t) {
            uint32_t best_id = r_best_idx[0][t];
            float best_val = r_best_val[0][t];
            for (size_t r = 1; r < active_ranks; ++r) {
                if (r_best_val[r][t] > best_val) {
                    best_val = r_best_val[r][t];
                    best_id = r_best_idx[r][t];
                }
            }
            const auto& sr = g.sampled_rows[t];
            int32_t tok = static_cast<int32_t>(best_id);
            if (sr.is_temp0_greedy) {
                if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &best_val, sizeof(float), true);
            } else if (sr.candidates) {
                const size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) && best_id < nc) {
                    tok = cands[best_id];
                }
            }
            if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            ctx.stats.backend_argmax_hits++;
        }
    } else if (g.sampling_tail.valid && ctx.opt_stoch_sampling && n_rows > 0) {
        // Gather full [n_rows, V] BF16 for host stochastic sampling tail
        const size_t total_elems = static_cast<size_t>(n_rows) * full_vocab;
        ctx.host_bf16_out.resize(total_elems);
        auto gather_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const uint32_t v_len = rank_vocab_len(r);
            const uint32_t v_off = rank_vocab_off(r);
            if (v_len == 0u) return;
            const size_t re = static_cast<size_t>(n_rows) * v_len;
            const uint16_t* mapped = sc.opt_mmap_ion
                                         ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                         : nullptr;
            const uint16_t* src = nullptr;
            if (mapped) {
                sc.logits_ion.invalidate(0, re * sizeof(uint16_t));
                src = mapped;
            } else {
                sc.host_bf16_out.resize(re);
                sc.logits_ion.download(sc.host_bf16_out.data(), re * sizeof(uint16_t), 0);
                src = sc.host_bf16_out.data();
            }
            for (uint32_t row = 0; row < n_rows; ++row) {
                std::memcpy(ctx.host_bf16_out.data() + static_cast<size_t>(row) * full_vocab + v_off,
                            src + static_cast<size_t>(row) * v_len,
                            static_cast<size_t>(v_len) * sizeof(uint16_t));
            }
        };
        if (replicated_head) {
            gather_rank(0u);
        } else {
            group.parallel_run(gather_rank);
        }
        const uint32_t ridx = g.sampled_rows.empty()
                                  ? (n_rows - 1u)
                                  : std::min(g.sampled_rows[0].row_idx, n_rows - 1u);
        const uint16_t* row_bf16 = ctx.host_bf16_out.data() + static_cast<size_t>(ridx) * full_vocab;
        (void)is_moe_head;
        execute_bf16_sampling_chain(ctx, g, row_bf16, full_vocab);
        ctx.stats.backend_stoch_hits++;
    }

    // 2. Attach zero-copy lazy PendingLogitsKind::ReadyMultiIon to g.logits_tensor!
    if (g.logits_tensor && g.logits_tensor->buffer) {
        if (auto* lb = find_buffer(g.logits_tensor->buffer)) {
            PendingLogitsEntry e;
            e.kind = PendingLogitsKind::ReadyMultiIon;
            e.backend_ctx = &ctx;
            e.gen = ctx.pending_logits_gen;
            e.n_outputs = n_rows;
            e.hidden_size = g.hidden_size;
            e.vocab_size = full_vocab;
            e.multi_vocab_rank = vocab_rank;
            e.structural_hash = g.structural_hash;
            const uint64_t loff = lb->offset_of(g.logits_tensor);
            std::lock_guard<std::mutex> lk(lb->mu);
            lb->host_shadows.erase(loff);
            lb->pending_logits[loff] = std::move(e);
        }
    }
}

namespace {

// Run sharded OutputHead (V/N per rank) on pre-collected [n_rows, H] BF16 hidden rows in parallel.
void run_tp_sharded_prefill_head(BackendContext& ctx,
                                 MultiDeviceGroup& group,
                                 const MatchedLlmGraph& g,
                                 const std::vector<MatchedLlmGraph>& rank_g,
                                 const std::vector<BufferContext*>& rank_wbuf,
                                 const uint16_t* hidden_bf16,
                                 uint32_t n_rows,
                                 bool is_moe_head) {
    if (!g.has_output_norm || !g.has_lm_head || n_rows == 0) return;
    auto& cache = ensure_tp_cache(ctx);
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (cache.head_plans.size() != n_ranks) cache.head_plans.resize(n_ranks);

    const uint32_t vocab_rank = rank_g[0].vocab_size;
    const size_t in_bytes = static_cast<size_t>(n_rows) * g.hidden_size * sizeof(uint16_t);
    const size_t norm_off = align_up_sz(in_bytes, 4096u);
    const size_t need_neu = norm_off + align_up_sz(in_bytes, 4096u);

    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& rg = rank_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        BufferContext* wb = rank_wbuf[r];

        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp: missing sharded lm_head repacked meta");
        }
        const uint64_t whash = rg.structural_hash ^ (hmeta.w_offset * 0x9e3779b97f4a7c15ULL);
        auto& hp = cache.head_plans[r];
        if (hp.M != n_rows || hp.hidden_size != rg.hidden_size ||
            hp.vocab_rank != rg.vocab_size || hp.weight_hash != whash || hp.fuse_res) {
            OutputHeadConfig hc;
            hc.M = n_rows;
            hc.hidden_size = rg.hidden_size;
            hc.vocab_size = rg.vocab_size;
            hc.lm_head_bits = hmeta.weight_bits;
            hc.group_size = hmeta.group_size;
            hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
            hc.rms_eps = rg.output_norm_eps;
            hc.has_output_bias = (rg.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = 0;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = norm_off;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wb->offset_of(rg.output_norm_w);
            hc.offset_lm_head_w = hmeta.w_offset;
            hc.offset_lm_head_q = hmeta.q_offset;
            if (rg.lm_head_b) hc.offset_output_b = wb->offset_of(rg.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_scale = rg.logit_scale;
            hc.logit_softcap = rg.logit_softcap;
            MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            hp.cmd = detail::StaticProgram::upload(*rt, hcmd, sc.opt_mmap_ion);
            hp.M = n_rows;
            hp.hidden_size = rg.hidden_size;
            hp.vocab_rank = rg.vocab_size;
            hp.weight_hash = whash;
            hp.fuse_res = false;
        }

        const size_t need_log = static_cast<size_t>(n_rows) * rg.vocab_size * sizeof(uint16_t);
        sc.ensure_ion(sc.neuron_ion, need_neu);
        sc.ensure_ion(sc.logits_ion, need_log);
        uint8_t* m_neu = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
        if (m_neu) {
            std::memcpy(m_neu, hidden_bf16, in_bytes);
            sc.neuron_ion.flush(0, in_bytes);
        } else {
            sc.neuron_ion.upload(hidden_bf16, in_bytes, 0);
        }

        MultiFullnetRequest hreq;
        hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({wb->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        hp.cmd.fill_request(hreq);
        rt->launch_sync(hreq);
        sc.stats.multi_fullnet_launches++;
    });

    publish_tp_sharded_logits(ctx, group, g, n_rows, vocab_rank, is_moe_head);
}

// ============================================================================
// Dense TP=N Plan Builder (Decode & Prefill)
// ============================================================================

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
                                         C2cTopologyKind c2c_topo) {
    TpDenseRankPlan plan;
    plan.M = pcfg.M;
    plan.kv_bucket = pcfg.kv_bucket;
    plan.ffn_only = ffn_only;
    plan.includes_head = include_head && sg.has_output_norm && sg.has_lm_head;
    plan.vocab_rank = sg.vocab_size;
    plan.c2c_fused = use_c2c;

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
        plan.c2c_bcast_inputs = (n_ranks == 4u) && (pcfg.M <= kC2cPrefillDecodeThresholdM) &&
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
        auto flush_seg = [&]() {
            cmd.finalize();
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt.topology());
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };
        auto emit_post_ar_ffn_norm = [&](const TransformerLayerConfig& tc) {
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
            rn.barrier_msg_id = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            emit_rmsnorm_4core(cmd, rn);
        };
        for (size_t i = 0; i < n_layers; ++i) {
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
            if (ffn_only) {
                tcfg.skip_post_attn_res_norm = false;
                tcfg.ffn_starts_with_res_norm = false;
                tcfg.skip_end_residual = true;
                tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
                emit_post_ar_ffn_norm(tcfg);
            } else {
                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
                emit_transformer_ffn_4core(cmd, fcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
                emit_post_ar_ffn_norm(fcfg);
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
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
        }
        return plan;
    }

    plan.attn_cmds.resize(n_layers);
    if (!ffn_only) plan.ffn_cmds.resize(n_layers);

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
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion);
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
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, acmd, sc.opt_mmap_ion);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = false;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer fcmd(rt.topology());
            msg = 0x18;
            emit_transformer_ffn_4core(fcmd, fcfg, msg);
            fcmd.finalize();
            plan.ffn_cmds[i] = detail::StaticProgram::upload(rt, fcmd, sc.opt_mmap_ion);
        }
    }

    if (plan.includes_head) {
        OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/true);
        MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        plan.head_cmd = detail::StaticProgram::upload(rt, hcmd, sc.opt_mmap_ion);
    }
    return plan;
}

// Helper: pack transposed GDN conv weights into wbuf->transposed_conv_w on rank `r`.
void pack_rank_conv_weights(BareRuntime& rt,
                            BufferContext* wbuf,
                            const MatchedLlmGraph& sg,
                            size_t n_gdn_layers,
                            uint32_t gdn_conv_dim,
                            uint64_t& out_base,
                            std::vector<uint64_t>& out_offs) {
    out_base = 0;
    out_offs.clear();
    if (n_gdn_layers == 0) return;
    const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ sg.structural_hash;
    std::lock_guard<std::mutex> lk(wbuf->mu);
    const size_t per_w = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
    auto it = wbuf->transposed_conv_w.find(pack_key);
    if (it == wbuf->transposed_conv_w.end()) {
        IonBuffer packed_ib = rt.alloc_ion(n_gdn_layers * per_w);
        std::vector<float> raw(4ULL * gdn_conv_dim);
        std::vector<float> tmaj(4ULL * gdn_conv_dim);
        size_t gi = 0;
        for (const auto& l : sg.layers) {
            if (!l.is_gdn) continue;
            wbuf->read_raw(wbuf->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
            for (uint32_t c = 0; c < gdn_conv_dim; ++c) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    tmaj[static_cast<size_t>(k) * gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                }
            }
            packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
            ++gi;
        }
        out_base = packed_ib.device_addr();
        wbuf->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
    } else {
        out_base = it->second.device_addr();
    }
    out_offs.reserve(n_gdn_layers);
    for (size_t gi = 0; gi < n_gdn_layers; ++gi) out_offs.push_back(gi * per_w);
}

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

    struct RankState {
        BareRuntime* rt = nullptr;
        BufferContext* wbuf = nullptr;
        LlmBatch batch{};
        RecurrentBatch state{};
        uint64_t gdn_conv_w_base = 0;
        std::vector<uint64_t> gdn_conv_w_offs;
        bool ok = false;
    };
    std::vector<RankState> rs(n_ranks);

    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        st.rt = sc.dev_ctx->ensure_runtime();
        if (!st.rt) continue;
        st.wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
        if (!st.wbuf) continue;
        for (const auto& l : rg.layers) st.batch.observe(l);
        if (!st.batch.prepare_attention(sc, rg)) continue;
        if (!st.state.prepare(sc, st.rt, st.batch.rec_buf, rg, st.batch.first_gdn,
                              st.batch.n_gdn_layers, st.batch.gdn_conv_dim)) {
            continue;
        }
        pack_rank_conv_weights(*st.rt, st.wbuf, rg, st.batch.n_gdn_layers, st.batch.gdn_conv_dim,
                               st.gdn_conv_w_base, st.gdn_conv_w_offs);
        if (r == 0u && !st.batch.input.prepare(sc, rg)) continue;
        if (!st.batch.prepare_outputs(sc, rg)) continue;
        const uint32_t rot = (st.batch.first_fa && st.batch.first_fa->rope.n_dims > 0)
                                 ? static_cast<uint32_t>(st.batch.first_fa->rope.n_dims)
                                 : (st.batch.first_fa ? st.batch.first_fa->head_dim : 128u);
        st.batch.prepare_rope(sc, rot);
        st.ok = true;
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    ctx.begin_logits_generation();

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_layers = g.layers.size();

    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (b0.n_kv_streams == 1u) &&
        (b0.n_gdn_layers == 0 || (st0.gdn_n_seqs == 1u && b0.first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        (g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && b0.outids_identity);

    auto write_hidden_to_rank = [&](size_t r, IonBuffer& neu_ion, uint64_t hidden_off,
                                    const std::vector<uint32_t>& tok_list, bool contiguous, uint32_t c0) {
        auto& sc = *ctx.multi_sub_ctxs[r];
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
    };

    auto write_rope_mask_to_rank = [&](size_t r, IonBuffer& rm_ion, const RopeMaskLayout& rl,
                                       const int32_t* pos_ptr, const std::vector<uint32_t>& tok_list,
                                       uint32_t kv_bucket, const detail::PrefillRows* packed) {
        auto& sc = *ctx.multi_sub_ctxs[r];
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
                packed->fill(tok_list, sc.host_mask_f16.data(), mask_p, kv_bucket,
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
    };

    // ========================================================================
    // Path 1: Dense TP=N Decode (M = 1..8) with PreparedLaunch + Profile
    // ========================================================================
    if (eligible_decode) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(sc0, g.M, b0.n_kv_streams, b0.max_seq, b0.mask_cols,
                                           b0.has_kv_rows, b0.kv_rows_slices, b0.shifted);
        if (b0.shifted) b0.kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : b0.last_active_kv(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, b0.max_seq);

        const bool per_stream_read = (b0.n_kv_streams > 1u);
        const bool per_token_write = (g.M > 1u);
        const bool use_c2c = group.c2c_allreduce_ready();
        const bool want_c2c_bcast = use_c2c && (n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");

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

        std::vector<TpDenseRankPlan>* plans = nullptr;
        auto it = cache.dense_plans.find(plan_key);
        if (it != cache.dense_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.dense_plans.size() >= MultiTpCache::kMaxPlans && !cache.dense_lru.empty()) {
                uint64_t ev = cache.dense_lru.front();
                cache.dense_lru.pop_front();
                cache.dense_plans.erase(ev);
            }
            std::vector<TpDenseRankPlan> built(n_ranks);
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
                pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? rs[r].state.gdn_n_seqs : 1u;
                pcfg.gdn_conv_slot_stride = rs[r].state.gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = rs[r].state.gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = rs[r].state.gdn_is_replay;
                pcfg.gdn_replay_keep = rs[r].state.gdn_replay_keep;
                pcfg.gdn_replay_n_pend = rs[r].state.gdn_replay_n_pend;
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = rs[r].state.gdn_replay_n_rep[s];
                }
                pcfg.gdn_spk_slot_stride = rs[r].state.gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = rs[r].state.gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = rs[r].state.gdn_spgb_slot_bytes;
                built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                    rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                    pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                    rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/true,
                                                    use_c2c, n_ranks, static_cast<uint32_t>(r),
                                                    group.c2c_status().topology_kind);
            });
            auto ins = cache.dense_plans.emplace(plan_key, std::move(built));
            cache.dense_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        // Size IONs, upload hidden + RoPE/mask, and build/patch PreparedLaunches in parallel across ranks
        group.parallel_run([&](size_t r) {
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
            write_hidden_to_rank(r, sc.neuron_ion, pl.neuron_layout.hidden, all_toks, true, 0);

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
                    write_rope_mask_to_rank(r, sc.rope_mask_ion, pl.rope_layout, sc.host_pos_buf.data(),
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
                    kv_w_addrs[s] = st.batch.kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                    static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                }
            } else {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[0] / st.batch.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
                const uint64_t wa = st.batch.kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                    static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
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
                        if (st.state.gdn_is_replay) {
                            const uint64_t spk = st.batch.rec_buf->base_addr +
                                                 static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spk_slot_bytes;
                            const uint64_t spv = st.batch.rec_buf->base_addr +
                                                 static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spv_slot_bytes;
                            const uint64_t spgb = st.batch.rec_buf->base_addr +
                                                  static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spgb_slot_bytes;
                            req.inputs.push_back({spk, make_tagged_addr(kTagGdnSpk, 0), 0});
                            req.inputs.push_back({spv, make_tagged_addr(kTagGdnSpv, 0), 0});
                            req.inputs.push_back({spgb, make_tagged_addr(kTagGdnSpgb, 0), 0});
                        }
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
                    pl.fused_prep = make_prepared_launch(req);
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
                        if (st.state.gdn_is_replay) {
                            const uint64_t spk = st.batch.rec_buf->base_addr +
                                                 static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spk_slot_bytes;
                            const uint64_t spv = st.batch.rec_buf->base_addr +
                                                 static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spv_slot_bytes;
                            const uint64_t spgb = st.batch.rec_buf->base_addr +
                                                  static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_spgb_slot_bytes;
                            req.inputs.push_back({spk, make_tagged_addr(kTagGdnSpk, 0), 0});
                            req.inputs.push_back({spv, make_tagged_addr(kTagGdnSpv, 0), 0});
                            req.inputs.push_back({spgb, make_tagged_addr(kTagGdnSpgb, 0), 0});
                        }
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
                    pl.attn_prep[i] = make_prepared_launch(req);

                    if (!ffn_only) {
                        MultiFullnetRequest freq;
                        freq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        freq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        pl.ffn_cmds[i].fill_request(freq);
                        pl.ffn_prep[i] = make_prepared_launch(freq);
                    }
                }
                if (pl.includes_head) {
                    MultiFullnetRequest hreq;
                    hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    hreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                    pl.head_cmd.fill_request(hreq);
                    pl.head_prep = make_prepared_launch(hreq);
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
        });
        if (prof) cache.prof.dec_prep_us += us_since(tp_prep0);

        if ((*plans)[0].c2c_fused) {
            // Single-launch fused TP=2 Decode with in-graph hardware C2C AllReduce!
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].fused_prep);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }
            if ((*plans)[0].includes_head) {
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

        // Per-layer synchronized TP execution (direct async+sync across N chips: zero thread-pool futex overhead!)
        for (size_t i = 0; i < n_layers; ++i) {
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].attn_prep[i]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            if (ffn_only) {
                // Single AllReduce per layer (FFN output in proj_tmp)
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
            } else {
                // Sync 1: AllReduce Attention/GDN partial projection in proj_tmp
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                if (prof) {
                    cache.prof.dec_ar_attn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }

                // Part B: Fused Post-Attn ResNorm + Sharded FFN -> proj_tmp
                for (size_t r = 0; r < n_ranks; ++r) {
                    rs[r].rt->launch_async((*plans)[r].ffn_prep[i]);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) {
                    rs[r].rt->sync();
                }
                if (prof) {
                    cache.prof.dec_npu_ffn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }

                // Sync 2: AllReduce FFN partial projection in proj_tmp
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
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
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_head_us += us_since(th0);
                th0 = std::chrono::steady_clock::now();
            }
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

    // ========================================================================
    // Path 2: Dense TP=N Prefill (M > 8) with A/B Micro-Batch Async AllReduce Overlap!
    // ========================================================================
    for (size_t r = 0; r < n_ranks; ++r) ctx.multi_sub_ctxs[r]->last_mask_kv_bucket = 0;

    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    const bool use_c2c_pp = group.c2c_allreduce_ready();
    const bool disable_ab = env_flag("CV84X6_TP_NO_OVERLAP") || use_c2c_pp;
    const int env_ab = env_int("CV84X6_TP_PREFILL_AB", 0);
    const bool is_equal_ms_pp = b0.equal_streams(sc0) &&
                                (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams);
    const uint32_t pp_streams = is_equal_ms_pp ? std::max<uint32_t>(1u, b0.graph_fa_streams) : 1u;
    const uint32_t ab_half_cap = use_c2c_pp
                                     ? choose_c2c_prefill_token_cap(g.M, pp_streams, n_layers, env_ab)
                                     : ((env_ab >= 32)
                                            ? static_cast<uint32_t>(std::clamp(env_ab, 32, 256))
                                            : ((g.M >= 512u) ? 256u : 128u));

    // Helper: collect output hidden rows (applying final hidden += proj_tmp in BF16!) from rank 0's slot.
    auto collect_final_rows = [&](IonBuffer& neu_ion, const NeuronLayout& nl,
                                  const std::vector<uint32_t>& tok_list, bool contiguous, uint32_t c0) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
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

        if (want_all && contiguous) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * row_elems;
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
            for (uint32_t i = 0; i < cur_M; ++i) copy_add_row(i, tok_list[i]);
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == target) {
                        copy_add_row(i, oi);
                        break;
                    }
                }
            }
        }
    };

    // Core runner for a pair of equal-size micro-batches (A, B) with 100% overlapped AllReduce,
    // or a single micro-batch (A only when B.empty()).
    struct SubChunk {
        std::vector<uint32_t> tok_list;
        bool contiguous = false;
        uint32_t c0 = 0;
        bool equal_ms = false;
        uint32_t streams = 1;
        uint32_t tps = 0;
        bool is_first = false;
        bool is_last = false;
    };

    auto run_ab_pair = [&](const SubChunk& A, const SubChunk* B) -> ggml_status {
        const uint32_t cur_M = static_cast<uint32_t>(A.tok_list.size());
        const bool has_B = (B != nullptr && B->tok_list.size() == cur_M && !disable_ab);
        const bool equal_ms = A.equal_ms;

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

        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(equal_ms ? A.streams : 1u) << 44) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                                  (static_cast<uint64_t>(equal_ms ? 1u : 0u) << 51) ^
                                  (static_cast<uint64_t>(use_c2c_pp ? 1u : 0u) << 52) ^
                                  0x54505050ULL;

        std::vector<TpDenseRankPlan>* plans = nullptr;
        auto it = cache.dense_plans.find(plan_key);
        if (it != cache.dense_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.dense_plans.size() >= MultiTpCache::kMaxPlans && !cache.dense_lru.empty()) {
                uint64_t ev = cache.dense_lru.front();
                cache.dense_lru.pop_front();
                cache.dense_plans.erase(ev);
            }
            std::vector<TpDenseRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = rs[r].batch.max_seq;
                pcfg.fuse_head = false;
                if (equal_ms) {
                    pcfg.fa_n_streams = A.streams;
                    pcfg.fa_per_token_kv_write = (A.streams > 1u);
                    pcfg.fa_per_stream_kv_read = true;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0) ? A.streams : 1u;
                } else {
                    pcfg.fa_n_streams = 1u;
                    pcfg.gdn_n_seqs = (rs[r].batch.n_gdn_layers > 0 && !A.contiguous) ? rs[r].state.gdn_n_seqs : 1u;
                }
                pcfg.gdn_conv_slot_stride = rs[r].state.gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = rs[r].state.gdn_rec_slot_bytes;
                built[r] = build_tp_dense_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r].rt, rank_g[r],
                                                    rs[r].wbuf, rs[r].batch.kv_buf, rs[r].batch.rec_buf,
                                                    pcfg, rs[r].state.gdn_conv4_layer_offs,
                                                    rs[r].gdn_conv_w_offs, ffn_only, /*include_head=*/false,
                                                    use_c2c_pp, n_ranks, static_cast<uint32_t>(r),
                                                    group.c2c_status().topology_kind);
            });
            auto ins = cache.dense_plans.emplace(plan_key, std::move(built));
            cache.dense_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        // Stage inputs & RoPE/mask for slot A (and slot B when overlapping) in parallel across ranks!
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
        std::vector<int32_t> pos_A, pos_B;
        gather_pos(A, pos_A);
        if (has_B) gather_pos(*B, pos_B);

        const bool reuse_r0_embd = (n_ranks >= 2u) && sc0.opt_mmap_ion;
        const bool reuse_host_embd = !reuse_r0_embd && (n_ranks >= 2u) && b0.input.use_fused_get_rows;
        std::vector<uint16_t> shared_embd_A;
        std::vector<uint16_t> shared_embd_B;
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
        if (reuse_r0_embd) {
            const auto& pl0 = (*plans)[0];
            sc0.ensure_ion(sc0.neuron_ion, pl0.neuron_layout.total_bytes);
            write_hidden_to_rank(0u, sc0.neuron_ion, pl0.neuron_layout.hidden, A.tok_list, A.contiguous, A.c0);
            if (has_B) {
                sc0.ensure_ion(sc0.neuron_ion_b, pl0.neuron_layout.total_bytes);
                write_hidden_to_rank(0u, sc0.neuron_ion_b, pl0.neuron_layout.hidden, B->tok_list, B->contiguous, B->c0);
            }
        } else if (reuse_host_embd) {
            dequant_chunk_to_host(A, shared_embd_A);
            if (has_B) dequant_chunk_to_host(*B, shared_embd_B);
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
            rs[r].batch.upload_wy(sc, pl.neuron_layout);
            if (reuse_r0_embd) {
                if (r > 0u) {
                    const size_t bytes = A.tok_list.size() * g.hidden_size * sizeof(uint16_t);
                    const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + (*plans)[0].neuron_layout.hidden;
                    sc.neuron_ion.upload(src0, bytes, pl.neuron_layout.hidden);
                }
            } else if (reuse_host_embd) {
                sc.neuron_ion.upload(shared_embd_A.data(), shared_embd_A.size() * sizeof(uint16_t),
                                     pl.neuron_layout.hidden);
            } else {
                write_hidden_to_rank(r, sc.neuron_ion, pl.neuron_layout.hidden, A.tok_list, A.contiguous, A.c0);
            }
            write_rope_mask_to_rank(r, sc.rope_mask_ion, pl.rope_layout, pos_A.data(), A.tok_list, kv_bucket, nullptr);
            if (has_B) {
                sc.ensure_ion(sc.neuron_ion_b, pl.neuron_layout.total_bytes);
                sc.ensure_ion(sc.rope_mask_ion_b, pl.rope_layout.total_bytes);
                // Upload GDN WY constants into slot B as well (only if GDN present)
                if (rs[r].batch.n_gdn_layers > 0 && !sc.cached_gdn_wy_bytes.empty()) {
                    sc.neuron_ion_b.upload(sc.cached_gdn_wy_bytes.data(), sc.cached_gdn_wy_bytes.size(),
                                           pl.neuron_layout.gdn_wy_const);
                }
                if (reuse_r0_embd) {
                    if (r > 0u) {
                        const size_t bytes = B->tok_list.size() * g.hidden_size * sizeof(uint16_t);
                        const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion_b.map()) + (*plans)[0].neuron_layout.hidden;
                        sc.neuron_ion_b.upload(src0, bytes, pl.neuron_layout.hidden);
                    }
                } else if (reuse_host_embd) {
                    sc.neuron_ion_b.upload(shared_embd_B.data(), shared_embd_B.size() * sizeof(uint16_t),
                                           pl.neuron_layout.hidden);
                } else {
                    write_hidden_to_rank(r, sc.neuron_ion_b, pl.neuron_layout.hidden, B->tok_list, B->contiguous, B->c0);
                }
                write_rope_mask_to_rank(r, sc.rope_mask_ion_b, pl.rope_layout, pos_B.data(), B->tok_list, kv_bucket, nullptr);
            }
        });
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
            } else if (equal_ms) {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const uint32_t tok0 = ck.tok_list[s * ck.tps];
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                    const uint64_t rb = st.batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    const uint64_t wb = rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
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
                    static_cast<uint64_t>(sc.host_kidxs_buf[ck.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL;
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
            const size_t n_segs = (*plans)[0].c2c_fused_segs.size();
            for (size_t r = 1; r < n_ranks; ++r) {
                if ((*plans)[r].c2c_fused_segs.size() != n_segs) {
                    return GGML_STATUS_FAILED;
                }
            }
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
                }
                if (st.batch.kv_buf != nullptr) {
                    if (equal_ms) {
                        for (uint32_t s = 0; s < A.streams; ++s) {
                            const uint32_t tok0 = A.tok_list[s * A.tps];
                            const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] / st.batch.max_seq);
                            const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[tok0] % st.batch.max_seq);
                            const uint64_t rb = st.batch.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                            const uint64_t wb = rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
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
                            static_cast<uint64_t>(sc.host_kidxs_buf[A.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL;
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
                    (*plans)[r].c2c_fused_segs[seg].fill_request(req);
                    rs[r].rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                sync_all_ranks();
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
            return GGML_STATUS_SUCCESS;
        }
        if (!has_B) {
            // Single non-overlapped micro-batch (tail chunk or CV84X6_TP_NO_OVERLAP=1)
            for (size_t i = 0; i < n_layers; ++i) {
                group.parallel_run([&](size_t r) {
                    MultiFullnetRequest req = build_attn_req(r, i, 0, A);
                    rs[r].rt->launch_sync(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                });
                allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                if (!ffn_only) {
                    group.parallel_run([&](size_t r) {
                        MultiFullnetRequest req = build_ffn_req(r, i, 0);
                        rs[r].rt->launch_sync(req);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    });
                    allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                }
            }
            if (prof) cache.prof.pp_compute_us += us_since(tp_c0);
            collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
            return GGML_STATUS_SUCCESS;
        }

        // ====================================================================
        // A/B MICRO-BATCH ASYNC ALLREDUCE OVERLAP (100% causal, disjoint slots!)
        //   Full-TP:
        //     Attn_0(A) [sync]
        //     for i = 0 .. L-1:
        //       Attn_i(B) [async] || AR(A.proj_tmp) -> sync
        //       FFN_i(A)  [async] || AR(B.proj_tmp) -> sync
        //       FFN_i(B)  [async] || AR(A.proj_tmp) -> sync
        //       if i+1<L: Attn_{i+1}(A) [async] || AR(B.proj_tmp) -> sync
        //     AR(B.proj_tmp) [tail]
        //   FFN-Only TP:
        //     Layer_0(A) [sync]
        //     for i = 0 .. L-1:
        //       Layer_i(B) [async] || AR(A.proj_tmp) -> sync
        //       if i+1<L: Layer_{i+1}(A) [async] || AR(B.proj_tmp) -> sync
        //     AR(B.proj_tmp) [tail]
        // ====================================================================
        launch_all_async([&](size_t r) { return build_attn_req(r, 0, 0, A); });
        sync_all_ranks();

        for (size_t i = 0; i < n_layers; ++i) {
            // 1. NPU runs Attn_i(B) (or Layer_i(B)) while CPU+DMA AllReduces slot A!
            launch_all_async([&](size_t r) { return build_attn_req(r, i, 1, *B); });
            allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
            sync_all_ranks();

            if (!ffn_only) {
                // 2. NPU runs FFN_i(A) while CPU+DMA AllReduces slot B!
                launch_all_async([&](size_t r) { return build_ffn_req(r, i, 0); });
                allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                sync_all_ranks();

                // 3. NPU runs FFN_i(B) while CPU+DMA AllReduces slot A!
                launch_all_async([&](size_t r) { return build_ffn_req(r, i, 1); });
                allreduce_same_off(ctx.multi_link, bufs_A, proj_off, ar_elems);
                sync_all_ranks();
            }

            // 4. NPU runs Attn_{i+1}(A) (or Layer_{i+1}(A)) while CPU+DMA AllReduces slot B!
            if (i + 1u < n_layers) {
                launch_all_async([&](size_t r) { return build_attn_req(r, i + 1u, 0, A); });
                allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
                sync_all_ranks();
            }
        }
        if (prof) cache.prof.pp_compute_us += us_since(tp_c0);

        auto tp_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        allreduce_same_off(ctx.multi_link, bufs_B, proj_off, ar_elems);
        if (prof) cache.prof.pp_ar_tail_us += us_since(tp_t0);

        collect_final_rows(sc0.neuron_ion, (*plans)[0].neuron_layout, A.tok_list, A.contiguous, A.c0);
        collect_final_rows(sc0.neuron_ion_b, (*plans)[0].neuron_layout, B->tok_list, B->contiguous, B->c0);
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
            ck.is_first = (t0 == 0u);
            ck.is_last = (t0 + cur_tps >= tps_total);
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
            ck.is_first = (c0 == 0u);
            ck.is_last = (c0 + cur_M >= g.M);
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            subchunks.push_back(std::move(ck));
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    for (size_t idx = 0; idx < subchunks.size(); ) {
        if (idx + 1u < subchunks.size() &&
            subchunks[idx].tok_list.size() == subchunks[idx + 1u].tok_list.size() &&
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

    // Run sharded OutputHead (V/N per rank) on collected output rows!
    auto tp_h0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (g.has_output_norm && g.has_lm_head) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r].wbuf;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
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

// ============================================================================
// MoE TP=N Execution (Decode M=1..8 + Prefill M>8, Full-TP & FFN-only)
//   Rank 0 runs MoE FFN with fuse_residual_add = true  (hidden = x + moe_0)
//   Ranks 1..N-1 run with   fuse_residual_add = false (hidden = moe_r)
//   AllReduce_sum(hidden) produces x + sum_r(moe_r) — zero extra buffer!
// ============================================================================

ggml_status execute_tp_moe(BackendContext& ctx,
                           MultiDeviceGroup& group,
                           const MatchedLlmGraph& g,
                           const std::vector<MatchedLlmGraph>& rank_g,
                           bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;

    struct RankMoeState {
        BareRuntime* rt = nullptr;
        BufferContext* wbuf = nullptr;
        MoeLayers layers_owned;
        const MoeLayers* layers_ptr = nullptr;
        LlmBatch batch{};
        RecurrentBatch state{};
        const MoeAuxPack* aux = nullptr;
        std::vector<uint64_t> gdn_conv4_layer_offs_owned;
        const std::vector<uint64_t>* gdn_conv4_layer_offs_ptr = nullptr;
        uint64_t gdn_conv4_run_base = 0;
        uint64_t gdn_rec_run_base = 0;
        bool ok = false;
    };
    std::vector<RankMoeState> rs(n_ranks);

    const bool prof2 = (env_int("CV84X6_TP_PROFILE", 0) >= 2);
    const auto fn_t0 = env_flag("CV84X6_MOE_PROFILE") ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool cached_moe = cache.graph_cache.has_moe_resolved &&
                            cache.graph_cache.rank_moe_layers.size() == n_ranks &&
                            cache.graph_cache.rank_g.size() == n_ranks;
    const bool cached_rec_fast = cached_moe && cache.graph_cache.has_rec_fast &&
                                 cache.graph_cache.rank_gdn_conv4_base.size() == n_ranks;
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        st.rt = sc.dev_ctx->ensure_runtime();
        if (!st.rt) continue;
        auto ts = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cached_moe) {
            st.wbuf = cache.graph_cache.rank_wbuf[r];
            st.layers_ptr = &cache.graph_cache.rank_moe_layers[r];
            st.batch = cache.graph_cache.rank_moe_batch_tpl[r];
            // Rebind pointers into this rank's current rg
            for (const auto& l : rg.layers) {
                if (l.is_gdn) { st.batch.first_gdn = &l; break; }
            }
            for (const auto& l : rg.layers) {
                if (!l.is_gdn) { st.batch.first_fa = &l; break; }
            }
        } else {
            st.wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
            if (!st.wbuf) continue;
            if (!st.layers_owned.resolve(sc, rg, st.wbuf, st.batch)) continue;
            st.layers_ptr = &st.layers_owned;
        }
        if (prof2 && g.M == 1u) { cache.tp_resolve_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        if (r == 0u || !cached_moe) {
            if (!st.batch.prepare_attention(sc, rg)) continue;
        } else {
            st.batch.mirror_attention_from(sc, *ctx.multi_sub_ctxs[0], rs[0].batch, rg);
        }
        if (prof2 && g.M == 1u) { cache.tp_batch_attn_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.aux = cached_moe ? cache.graph_cache.rank_aux[r] : &ensure_moe_aux_pack(st.wbuf, *st.rt, rg);
        if (prof2 && g.M == 1u) { cache.tp_aux_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.ok = true;
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    // Prepare recurrent state (and optional sync_recurrent_states clear) in parallel across ranks!
    auto prepare_rank_tail = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        auto ts = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const MatchedLlmLayer* fg = st.batch.first_gdn;
        const bool use_rec_fast =
            cached_rec_fast && fg && !fg->gdn_is_replay &&
            fg->gdn_rs_in_place && fg->gdn_rs_zero < 0 && !fg->gdn_s_copy &&
            fg->gdn_n_seqs == 1u && st.batch.rec_buf &&
            st.batch.rec_buf->gdn_conv4_shadow.valid() &&
            st.batch.rec_buf->gdn_conv4_shadow.device_addr() == cache.graph_cache.rank_gdn_conv4_base[r] &&
            fg->gdn_rs_head < cache.graph_cache.rank_gdn_n_rows[r] &&
            !(cache.graph_cache.rank_gdn_n_rows[r] == 1u && sc.host_kidxs_buf[0] == 0);
        if (use_rec_fast) {
            st.state.gdn_n_seqs = 1u;
            st.state.gdn_rs_head = fg->gdn_rs_head;
            st.state.gdn_conv4_base = cache.graph_cache.rank_gdn_conv4_base[r];
            st.state.gdn_conv4_slot_bytes = cache.graph_cache.rank_gdn_conv4_slot_bytes[r];
            st.state.gdn_rec_slot_bytes = cache.graph_cache.rank_gdn_rec_slot_bytes[r];
            st.gdn_conv4_layer_offs_ptr = &cache.graph_cache.rank_gdn_conv4_layer_offs[r];
        } else {
            if (!st.state.prepare(sc, st.rt, st.batch.rec_buf, rg, st.batch.first_gdn,
                                  st.batch.n_gdn_layers, st.batch.gdn_conv_dim)) {
                st.ok = false;
                return;
            }
            st.gdn_conv4_layer_offs_owned.resize(rg.layers.size(), 0);
            for (size_t i = 0, gi = 0; i < rg.layers.size(); ++i) {
                if (rg.layers[i].is_gdn) st.gdn_conv4_layer_offs_owned[i] = st.state.gdn_conv4_layer_offs[gi++];
            }
            st.gdn_conv4_layer_offs_ptr = &st.gdn_conv4_layer_offs_owned;
        }
        if (prof2 && g.M == 1u) { cache.tp_state_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.gdn_conv4_run_base =
            st.state.gdn_conv4_base + static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
        st.gdn_rec_run_base = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                              static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
        if (r == 0u && !st.batch.input.prepare(sc, rg)) { st.ok = false; return; }
        if (!st.batch.prepare_outputs(sc, rg)) { st.ok = false; return; }
        st.batch.prepare_rope(sc, st.layers_ptr->rotary_dim);
        if (prof2 && g.M == 1u) { cache.tp_rope_io_us += us_since(ts); }
    };
    if (g.M == 1u) {
        for (size_t r = 0; r < n_ranks; ++r) prepare_rank_tail(r);
    } else {
        group.parallel_run(prepare_rank_tail);
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    if (!cached_moe && cache.graph_cache.rank_g.size() == n_ranks) {
        cache.graph_cache.rank_wbuf.resize(n_ranks);
        cache.graph_cache.rank_moe_layers.resize(n_ranks);
        cache.graph_cache.rank_moe_batch_tpl.resize(n_ranks);
        cache.graph_cache.rank_aux.resize(n_ranks);
        bool all_rec_ok = true;
        cache.graph_cache.rank_gdn_conv4_base.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_conv4_slot_bytes.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_rec_slot_bytes.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_n_rows.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_conv4_layer_offs.resize(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            cache.graph_cache.rank_wbuf[r] = rs[r].wbuf;
            cache.graph_cache.rank_moe_layers[r] = *rs[r].layers_ptr;
            rs[r].layers_ptr = &cache.graph_cache.rank_moe_layers[r];
            LlmBatch b_tpl{};
            b_tpl.n_gdn_layers = rs[r].batch.n_gdn_layers;
            b_tpl.rec_buf = rs[r].batch.rec_buf;
            b_tpl.kv_buf = rs[r].batch.kv_buf;
            b_tpl.gdn_conv_dim = rs[r].batch.gdn_conv_dim;
            cache.graph_cache.rank_moe_batch_tpl[r] = b_tpl;
            cache.graph_cache.rank_aux[r] = rs[r].aux;
            if (rs[r].batch.n_gdn_layers > 0 && !rs[r].state.gdn_is_replay && rs[r].batch.first_gdn) {
                cache.graph_cache.rank_gdn_conv4_base[r] = rs[r].state.gdn_conv4_base;
                cache.graph_cache.rank_gdn_conv4_slot_bytes[r] = rs[r].state.gdn_conv4_slot_bytes;
                cache.graph_cache.rank_gdn_rec_slot_bytes[r] = rs[r].state.gdn_rec_slot_bytes;
                cache.graph_cache.rank_gdn_n_rows[r] =
                    static_cast<uint32_t>(std::max<int64_t>(1, rs[r].batch.first_gdn->gdn_ssm_states_all->ne[1]));
                cache.graph_cache.rank_gdn_conv4_layer_offs[r] = *rs[r].gdn_conv4_layer_offs_ptr;
                rs[r].gdn_conv4_layer_offs_ptr = &cache.graph_cache.rank_gdn_conv4_layer_offs[r];
            } else {
                all_rec_ok = false;
            }
        }
        cache.graph_cache.has_rec_fast = all_rec_ok;
        cache.graph_cache.has_moe_resolved = true;
    }
    ctx.begin_logits_generation();

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const auto& l0 = *rs[0].layers_ptr;
    const size_t n_layers = g.layers.size();

    auto write_hidden_to_rank = [&](size_t r, const NeuronLayout& nl,
                                    const std::vector<uint32_t>& tok_list, bool contiguous, uint32_t c0) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
        if (mapped) {
            auto* dst = reinterpret_cast<uint16_t*>(mapped + nl.hidden);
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
            sc.neuron_ion.flush(nl.hidden, bytes);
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
            sc.neuron_ion.upload(tmp.data(), bytes, nl.hidden);
        }
    };

    const bool has_full_head = g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && b0.outids_identity;
    const bool eligible_gather =
        l0.all_moe_sliced && !st0.gdn_is_replay && has_full_head &&
        (g.M == 1u || (g.M <= GqaAttentionConfig::kMaxTagStreams &&
                       (b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) &&
                       (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M)));

    // ========================================================================
    // MoE TP Path A: On-Chip Gather Decode (M = 1..4) — 1 or 2 launches/layer
    // ========================================================================
    if (eligible_gather) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(sc0, g.M, b0.n_kv_streams, b0.max_seq, b0.mask_cols,
                                           b0.has_kv_rows, b0.kv_rows_slices, b0.shifted);
        if (b0.shifted) b0.kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : b0.last_active_kv(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, b0.max_seq);
        const bool per_stream_read = (g.M > 1u && b0.n_kv_streams > 1u);
        const bool per_token_write = (g.M > 1u);
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const size_t score_bytes = align_up_sz(g.M * l0.max_experts * sizeof(float), 64u);
        const size_t guard_stride = score_bytes + align_up_sz(g.M * l0.max_top_k * kEuBytes, 64u);
        const bool all_layers_moe = std::all_of(g.layers.begin(), g.layers.end(),
                                                [](const auto& l) { return l.is_moe; });
        const bool use_c2c = group.c2c_allreduce_ready() && all_layers_moe;
        const bool want_c2c_bcast = use_c2c && (n_ranks == 2u || n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");
        const bool want_sharded_router = use_c2c && (n_ranks == 2u || n_ranks == 4u) && g.M == 1u &&
                                         !env_flag("CV84X6_NO_SHARDED_ROUTER");

        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(g.M) << 32) ^
                                  (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 38) ^
                                  (static_cast<uint64_t>(p2_tn) << 44) ^
                                  (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                                  (static_cast<uint64_t>(use_c2c ? 1u : 0u) << 51) ^
                                  (static_cast<uint64_t>(want_c2c_bcast ? 1u : 0u) << 52) ^
                                  (static_cast<uint64_t>(want_sharded_router ? 1u : 0u) << 53) ^
                                  (static_cast<uint64_t>(compact.rows != 0) << 60) ^
                                  0x54504D47ULL;

        std::vector<TpMoeRankPlan>* plans = nullptr;
        auto it = cache.moe_plans.find(plan_key);
        if (it != cache.moe_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.moe_plans.size() >= MultiTpCache::kMaxPlans && !cache.moe_lru.empty()) {
                uint64_t ev = cache.moe_lru.front();
                cache.moe_lru.pop_front();
                cache.moe_plans.erase(ev);
            }
            std::vector<TpMoeRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& rg = rank_g[r];
                auto& st = rs[r];
                auto& pl = built[r];
                pl.M = g.M;
                pl.kv_bucket = kv_bucket;
                pl.max_experts = st.layers_ptr->max_experts;
                pl.ffn_only = ffn_only;
                pl.gather_mode = true;
                pl.includes_head = true;
                pl.vocab_rank = rg.vocab_size;
                pl.score_bytes = score_bytes;
                pl.guard_stride = guard_stride;
                pl.neuron_layout = st.layers_ptr->neuron_layout(g.M, rg.hidden_size);
                pl.moe_scratch = plan_moe_scratch_layout(g.M, rg.hidden_size, st.layers_ptr->max_ffn_exp,
                                                         st.layers_ptr->max_top_k, st.layers_ptr->max_ffn_shexp);
                pl.rope_layout = plan_rope_mask_layout(g.M, st.layers_ptr->rotary_dim, kv_bucket, false, compact.rows);
                pl.c2c_fused = use_c2c;
                const uint64_t moe_base = pl.neuron_layout.total_bytes;

                auto make_moe_head_cfg = [&]() {
                    BufferContext* hb = nullptr;
                    RepackedTensorInfo hmeta;
                    if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
                        throw std::runtime_error("cv84x6-tp-moe: missing lm_head meta");
                    }
                    OutputHeadConfig hc;
                    hc.M = g.M;
                    hc.hidden_size = rg.hidden_size;
                    hc.vocab_size = rg.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits;
                    hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                    hc.rms_eps = rg.output_norm_eps;
                    hc.has_output_bias = (rg.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron;
                    hc.offset_input = pl.neuron_layout.hidden;
                    hc.tag_norm_tmp = kTagActNeuron;
                    hc.offset_norm_tmp = pl.neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = st.wbuf->offset_of(rg.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset;
                    hc.offset_lm_head_q = hmeta.q_offset;
                    if (rg.lm_head_b) hc.offset_output_b = st.wbuf->offset_of(rg.lm_head_b);
                    hc.tag_logits = kTagLogitsOut;
                    hc.offset_logits = 0;
                    hc.logit_scale = rg.logit_scale;
                    hc.logit_softcap = rg.logit_softcap;
                    return hc;
                };

                if (use_c2c) {
                    // Single-launch fused all-layers MoE Gather + OutputHead with hardware C2C AllReduce!
                    MultiCoreCmdBuffer cmd(st.rt->topology());
                    uint16_t msg = 0x18;
                    uint32_t c2c_seq = 0;
                    const uint32_t ar_elems = g.M * rg.hidden_size;
                    pl.c2c_bcast_inputs = want_c2c_bcast &&
                                          pl.rope_layout.total_bytes <= 512u * 1024u &&
                                          (pl.rope_layout.total_bytes & 1u) == 0u;
                    if (pl.c2c_bcast_inputs) {
                        emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                 group.c2c_status().topology_kind, kTagActNeuron,
                                                 pl.neuron_layout.hidden,
                                                 g.M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                                 msg, c2c_seq, /*skip_start_barrier=*/true);
                        emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                 group.c2c_status().topology_kind, kTagRopeMask,
                                                 0ULL, static_cast<uint32_t>(pl.rope_layout.total_bytes),
                                                 msg, c2c_seq, /*skip_start_barrier=*/true);
                    }

                    for (size_t i = 0; i < n_layers; ++i) {
                        MoeAttnCbParams cb;
                        cb.fa_n_streams = g.M;
                        cb.fa_per_stream_kv_read = per_stream_read;
                        cb.fa_per_token_kv_write = per_token_write;
                        cb.gdn_n_seqs = st.state.gdn_n_seqs;
                        cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
                        cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;

                        TransformerLayerConfig tcfg;
                        fill_moe_attn_layer_cfg(sc, rg, i, g.M, kv_bucket, st.batch.max_seq,
                                                st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                                st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                                st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                                *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
                        if (rg.layers[i].is_gdn) {
                            tcfg.gdn_conv_w_tag = 13u;
                            tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
                        }
                        tcfg.skip_start_barrier = (i > 0u) || pl.c2c_bcast_inputs;

                        auto emit_moe_body = [&]() {
                            auto rtk = make_router_topk(rg, *st.aux, i, pl.neuron_layout);
                            rtk.M = g.M;
                            rtk.tag_scratch = kTagActNeuron;
                            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                            rtk.offset_top_w_eu = rtk.offset_router_scores + score_bytes;
                            rtk.emit_end_barrier = true;
                            if (want_sharded_router) {
                                rtk.router_shard_count = static_cast<uint32_t>(n_ranks);
                                const bool cas_flag =
                                    (n_ranks == 4u &&
                                     group.c2c_status().topology_kind == C2cTopologyKind::QuadCascade);
                                rtk.router_shard_rank =
                                    static_cast<uint32_t>(r) | (cas_flag ? kRouterShardCascadeFlag : 0u);
                                rtk.router_c2c_seq = &c2c_seq;
                            }
                            auto omc = make_gather_ffn(rg, i, st.layers_ptr->moe_w[i], pl.neuron_layout,
                                                       pl.moe_scratch, rtk, p2_tn, /*fuse_residual=*/(r == 0u));
                            emit_moe_routed_rows(cmd, rtk, omc, msg);
                        };

                        if (ffn_only) {
                            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                            emit_moe_body();
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind, kTagActNeuron,
                                                          pl.neuron_layout.hidden,
                                                          pl.neuron_layout.hidden,
                                                          ar_elems, msg, c2c_seq,
                                                          /*skip_start_barrier=*/true);
                        } else {
                            tcfg.skip_post_attn_res_norm = true;
                            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind, kTagActNeuron,
                                                          pl.neuron_layout.proj_tmp,
                                                          pl.neuron_layout.proj_tmp,
                                                          ar_elems, msg, c2c_seq,
                                                          /*skip_start_barrier=*/true);

                            ResidualRmsNormConfig rrn;
                            rrn.M = g.M;
                            rrn.hidden = rg.hidden_size;
                            rrn.eps = rg.layers[i].ffn_norm_eps;
                            rrn.tag_a = kTagActNeuron;
                            rrn.tag_b = kTagActNeuron;
                            rrn.tag_weight = kTagLayerWeights;
                            rrn.tag_hidden_out = kTagActNeuron;
                            rrn.tag_norm_out = kTagActNeuron;
                            rrn.offset_a = pl.neuron_layout.hidden;
                            rrn.offset_b = pl.neuron_layout.proj_tmp;
                            rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
                            rrn.offset_hidden_out = pl.neuron_layout.hidden;
                            rrn.offset_norm_out = pl.neuron_layout.norm;
                            rrn.emit_end_barrier = true;
                            rrn.barrier_msg_id = msg++;
                            emit_residual_rmsnorm_4core(cmd, rrn);
                            emit_moe_body();
                            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind, kTagActNeuron,
                                                          pl.neuron_layout.hidden,
                                                          pl.neuron_layout.hidden,
                                                          ar_elems, msg, c2c_seq,
                                                          /*skip_start_barrier=*/true);
                        }
                    }

                    OutputHeadConfig hc = make_moe_head_cfg();
                    hc.skip_start_barrier = true;
                    emit_output_head_4core(cmd, hc, msg);
                    cmd.finalize();
                    pl.fused_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    return;
                }

                pl.attn_cmds.resize(n_layers);
                if (!ffn_only) pl.moe_cmds.resize(n_layers);

                for (size_t i = 0; i < n_layers; ++i) {
                    MoeAttnCbParams cb;
                    cb.fa_n_streams = g.M;
                    cb.fa_per_stream_kv_read = per_stream_read;
                    cb.fa_per_token_kv_write = per_token_write;
                    cb.gdn_n_seqs = st.state.gdn_n_seqs;
                    cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
                    cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;

                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(sc, rg, i, g.M, kv_bucket, st.batch.max_seq,
                                            st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                            st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                            st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                            *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
                    if (rg.layers[i].is_gdn) {
                        tcfg.gdn_conv_w_tag = 13u;
                        tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
                    }

                    auto emit_moe_body = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
                        if (!rg.layers[i].is_moe) {
                            tcfg.ffn_starts_with_res_norm = false;
                            tcfg.skip_end_residual = (r > 0u);
                            emit_transformer_ffn_4core(cmd, tcfg, msg);
                            return;
                        }
                        auto rtk = make_router_topk(rg, *st.aux, i, pl.neuron_layout);
                        rtk.M = g.M;
                        rtk.tag_scratch = kTagActNeuron;
                        rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                        rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                        rtk.offset_top_w_eu = rtk.offset_router_scores + score_bytes;
                        rtk.emit_end_barrier = true;
                        auto omc = make_gather_ffn(rg, i, st.layers_ptr->moe_w[i], pl.neuron_layout,
                                                   pl.moe_scratch, rtk, p2_tn, /*fuse_residual=*/(r == 0u));
                        emit_moe_routed_rows(cmd, rtk, omc, msg);
                    };

                    if (ffn_only) {
                        // Single launch per layer: Full Attn/GDN + ResNorm + RouterTopK + Sharded MoE FFN!
                        MultiCoreCmdBuffer cmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                        emit_moe_body(cmd, msg);
                        cmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    } else {
                        // Launch 1: Sharded Attn/GDN -> proj_tmp
                        tcfg.skip_post_attn_res_norm = true;
                        MultiCoreCmdBuffer acmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
                        acmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);

                        // Launch 2: Fused Post-Attn ResNorm + RouterTopK + Sharded MoE FFN -> hidden
                        MultiCoreCmdBuffer mcmd(st.rt->topology());
                        msg = 0x18;
                        mcmd.emit_all_cores_barrier(msg++);
                        ResidualRmsNormConfig rrn;
                        rrn.M = g.M;
                        rrn.hidden = rg.hidden_size;
                        rrn.eps = rg.layers[i].ffn_norm_eps;
                        rrn.tag_a = kTagActNeuron;
                        rrn.tag_b = kTagActNeuron;
                        rrn.tag_weight = kTagLayerWeights;
                        rrn.tag_hidden_out = kTagActNeuron;
                        rrn.tag_norm_out = kTagActNeuron;
                        rrn.offset_a = pl.neuron_layout.hidden;
                        rrn.offset_b = pl.neuron_layout.proj_tmp;
                        rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
                        rrn.offset_hidden_out = pl.neuron_layout.hidden;
                        rrn.offset_norm_out = pl.neuron_layout.norm;
                        rrn.emit_end_barrier = true;
                        rrn.barrier_msg_id = msg++;
                        emit_residual_rmsnorm_4core(mcmd, rrn);
                        emit_moe_body(mcmd, msg);
                        mcmd.finalize();
                        pl.moe_cmds[i] = detail::StaticProgram::upload(*st.rt, mcmd, sc.opt_mmap_ion);
                    }
                }

                // Sharded OutputHead (V/N per rank)
                OutputHeadConfig hc = make_moe_head_cfg();
                MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, st.rt->num_cores(), st.rt->core_start());
                pl.head_cmd = detail::StaticProgram::upload(*st.rt, hcmd, sc.opt_mmap_ion);
            });
            auto ins = cache.moe_plans.emplace(plan_key, std::move(built));
            cache.moe_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        // Upload hidden & RoPE/mask and prepare/patch PreparedLaunches on all ranks.
        // For M == 1 decode, dequantize the single token ONCE and run inline across ranks
        // to avoid worker-thread condvar wakeups (~180us) for ~4 KiB of host staging!
        auto tw_rm0 = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        bool m1_embd_staged = false;
        if (g.M == 1u && b0.input.use_fused_get_rows) {
            sc0.host_bf16_in.resize(g.hidden_size);
            dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr,
                                      1u, g.hidden_size, g.tok_embd_scale, sc0.host_bf16_in.data());
            m1_embd_staged = true;
        }
        const bool m1_simple0 = g.M == 1u && !compact.rows && b0.kv_buf != nullptr &&
                                b0.n_kv_streams == 1u &&
                                b0.mask().simple_decode(static_cast<uint32_t>(sc0.host_kidxs_buf[0] % b0.max_seq),
                                                        sc0.host_pos_buf[0]);
        auto stage_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& pl = (*plans)[r];
            auto& st = rs[r];
            const size_t need_neu = static_cast<size_t>(pl.neuron_layout.total_bytes + pl.moe_scratch.total_bytes +
                                                        pl.guard_stride);
            sc.ensure_ion(sc.neuron_ion, need_neu);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t));
            const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
            if (!skip_host_inputs) {
            if (m1_embd_staged) {
                const size_t bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
                uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
                if (mapped) {
                    std::memcpy(mapped + pl.neuron_layout.hidden, sc0.host_bf16_in.data(), bytes);
                    sc.neuron_ion.flush(pl.neuron_layout.hidden, bytes);
                } else {
                    sc.neuron_ion.upload(sc0.host_bf16_in.data(), bytes, pl.neuron_layout.hidden);
                }
            } else {
                write_hidden_to_rank(r, pl.neuron_layout, all_toks, true, 0);
            }

            const uint64_t kv_epoch = st.batch.kv_buf
                                          ? st.batch.kv_buf->clear_epoch.load(std::memory_order_relaxed)
                                          : 0ULL;
            const uint32_t k0 = st.batch.kv_buf
                                    ? static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq)
                                    : 0u;
            const bool simple_m1 = m1_simple0;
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
                    // On PCIe EP (non-mmap), a single contiguous DMA for rope_mask (<= 64 KiB)
                    // avoids 2 separate PCIe ioctl round-trips (~60us saved per token!).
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
                auto fill_rm = [&](uint8_t* base) {
                    auto* cos_p = reinterpret_cast<float*>(base + pl.rope_layout.cos_off);
                    auto* sin_p = reinterpret_cast<float*>(base + pl.rope_layout.sin_off);
                    auto* mask_p = reinterpret_cast<float*>(base + pl.rope_layout.mask_off);
                    compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                    if (compact.rows) {
                        compact.fill(mask_p, kv_bucket,
                                     reinterpret_cast<uint32_t*>(base + pl.rope_layout.kv_rows_off));
                    } else {
                        st.batch.fill_mask(all_toks, kv_bucket, mask_p);
                    }
                };
                if (mapped_rm) {
                    fill_rm(mapped_rm);
                    sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                } else {
                    sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                    fill_rm(sc.host_rope_buf.data());
                    sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                }
            }
            } // !skip_host_inputs

            uint64_t kv_r_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
            uint64_t kv_w_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
            const uint32_t n_kv_r = per_stream_read ? g.M : 2u;
            const uint32_t n_kv_w = per_token_write ? g.M : 2u;
            if (st.batch.kv_buf) {
                if (per_stream_read) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                        kv_r_addrs[s] = st.batch.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    }
                } else {
                    kv_r_addrs[0] = st.batch.kv_buf->base_addr;
                    kv_r_addrs[1] = st.batch.kv_buf->base_addr;
                }
                if (per_token_write) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                        const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                        kv_w_addrs[s] = st.batch.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                        static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    }
                } else {
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[0] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
                    const uint64_t wa = st.batch.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                        static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    kv_w_addrs[0] = wa;
                    kv_w_addrs[1] = wa;
                }
            }

            const uint64_t ahash = sc.neuron_ion.device_addr() ^
                                   (sc.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
                                   (st.wbuf->base_addr * 0xbf58476d1ce4e5b9ULL) ^
                                   (st.aux->aux_ion.device_addr() * 0x94d049bb133111ebULL) ^
                                   (st.gdn_conv4_run_base ^ st.gdn_rec_run_base) ^
                                   (sc.logits_ion.device_addr() * 0x517cc1b727220a95ULL);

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
                    req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                    if (st.batch.n_gdn_layers > 0) {
                        req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    }
                    if (st.batch.kv_buf != nullptr) {
                        pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
                        if (per_stream_read) {
                            for (uint32_t s = 0; s < g.M; ++s) {
                                req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                            }
                        } else {
                            req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                            req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                        }
                        pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                        if (per_token_write) {
                            for (uint32_t s = 0; s < g.M; ++s) {
                                req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                            }
                        } else {
                            req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                            req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                        }
                    }
                    req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                    req.sccl = group.sccl_info(r);
                    pl.fused_cmd.fill_request(req);
                    pl.fused_prep = make_prepared_launch(req);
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
                if (!ffn_only) pl.moe_prep.resize(n_layers);

                for (size_t i = 0; i < n_layers; ++i) {
                    MultiFullnetRequest req;
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                    req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                    if (rank_g[r].layers[i].is_gdn) {
                        req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    } else {
                        pl.attn_kv_r_idx[i] = static_cast<int32_t>(req.inputs.size());
                        if (per_stream_read) {
                            for (uint32_t s = 0; s < g.M; ++s) {
                                req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                            }
                        } else {
                            req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                            req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                        }
                        pl.attn_kv_w_idx[i] = static_cast<int32_t>(req.inputs.size());
                        if (per_token_write) {
                            for (uint32_t s = 0; s < g.M; ++s) {
                                req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                            }
                        } else {
                            req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                            req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                        }
                    }
                    pl.attn_cmds[i].fill_request(req);
                    pl.attn_prep[i] = make_prepared_launch(req);

                    if (!ffn_only) {
                        MultiFullnetRequest mreq;
                        mreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        mreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        mreq.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                        pl.moe_cmds[i].fill_request(mreq);
                        pl.moe_prep[i] = make_prepared_launch(mreq);
                    }
                }
                MultiFullnetRequest hreq;
                hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                hreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                pl.head_cmd.fill_request(hreq);
                pl.head_prep = make_prepared_launch(hreq);
            } else {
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
        if (g.M == 1u) {
            for (size_t r = 0; r < n_ranks; ++r) stage_rank(r);
        } else {
            group.parallel_run(stage_rank);
        }
        if (prof2 && g.M == 1u) cache.tp_write_rm_us += us_since(tw_rm0);
        if (prof) cache.prof.dec_prep_us += us_since(tp_prep0);

        if ((*plans)[0].c2c_fused) {
            // Single-launch fused TP=2 MoE Gather Decode with hardware C2C AllReduce!
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].fused_prep);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }
            publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/true);
            if (prof) {
                cache.prof.dec_logits_us += us_since(t0);
                cache.prof.dec_calls++;
                cache.prof.dec_tokens += g.M;
            }
            if (prof2 && g.M == 1u && !cache.c2c_probed && cache.prof.dec_calls >= 5u) {
                cache.c2c_probed = true;
                std::vector<IonBuffer> probe_logits(n_ranks);
                for (size_t r = 0; r < n_ranks; ++r) {
                    const size_t lsz = ctx.multi_sub_ctxs[r]->logits_ion.size();
                    if (lsz > 0) probe_logits[r] = rs[r].rt->alloc_ion(lsz);
                }
                auto bench_c2c = [&](auto build_fn, int reps) -> double {
                    std::vector<detail::StaticProgram> progs(n_ranks);
                    std::vector<PreparedLaunch> preps(n_ranks);
                    for (size_t r = 0; r < n_ranks; ++r) {
                        auto& sc = *ctx.multi_sub_ctxs[r];
                        auto& st = rs[r];
                        MultiCoreCmdBuffer cmd(st.rt->topology());
                        uint16_t m = 0x18;
                        build_fn(r, cmd, m);
                        cmd.finalize();
                        progs[r] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                        MultiFullnetRequest req;
                        req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                        req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                        if (st.batch.n_gdn_layers > 0) {
                            req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                            req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                        }
                        if (st.batch.kv_buf != nullptr) {
                            const uint64_t rb = st.batch.kv_buf->base_addr;
                            req.inputs.push_back({rb, make_tagged_addr(kTagKvKRead, 0), 0});
                            req.inputs.push_back({rb, make_tagged_addr(kTagKvVRead, 0), 0});
                            req.inputs.push_back({rb, make_tagged_addr(kTagKvKWrite, 0), 0});
                            req.inputs.push_back({rb, make_tagged_addr(kTagKvVWrite, 0), 0});
                        }
                        if (probe_logits[r].valid()) {
                            req.outputs.push_back({probe_logits[r].device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                        }
                        req.sccl = group.sccl_info(r);
                        progs[r].fill_request(req);
                        preps[r] = make_prepared_launch(req);
                    }
                    for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->launch_async(preps[r]);
                    for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
                    double best_us = 1e18;
                    for (int rep = 0; rep < reps; ++rep) {
                        auto ts0 = std::chrono::steady_clock::now();
                        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->launch_async(preps[r]);
                        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
                        double u = us_since(ts0);
                        if (u < best_us) best_us = u;
                    }
                    return best_us;
                };
                const double noop_us = bench_c2c([](size_t, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                    cmd.emit_all_cores_barrier(m++);
                }, 20);
                auto pure = [&](double raw) { return std::max(0.0, raw - noop_us); };
                const double ar80_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                    uint32_t seq = 0;
                    const uint64_t off = (*plans)[r].neuron_layout.proj_tmp;
                    for (int k = 0; k < 80; ++k) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind, kTagActNeuron,
                                                      off, off, g.hidden_size, m, seq,
                                                      /*skip_start_barrier=*/true);
                    }
                }, 10));
                size_t gdn_i = n_layers, fa_i = n_layers, moe_i = n_layers;
                for (size_t i = 0; i < n_layers; ++i) {
                    if (g.layers[i].is_gdn && gdn_i == n_layers) gdn_i = i;
                    if (!g.layers[i].is_gdn && fa_i == n_layers) fa_i = i;
                    if (g.layers[i].is_moe && moe_i == n_layers) moe_i = i;
                }
                auto make_tcfg = [&](size_t r, size_t li) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    const auto& rg = rank_g[r];
                    auto& st = rs[r];
                    auto& pl = (*plans)[r];
                    MoeAttnCbParams cb;
                    cb.fa_n_streams = 1u;
                    cb.gdn_n_seqs = st.state.gdn_n_seqs;
                    cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
                    cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;
                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(sc, rg, li, 1u, pl.kv_bucket, st.batch.max_seq,
                                            st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                            st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                            st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                            *st.aux, (*st.gdn_conv4_layer_offs_ptr)[li], cb, tcfg);
                    if (rg.layers[li].is_gdn) {
                        tcfg.gdn_conv_w_tag = 13u;
                        tcfg.weights.conv_w = st.aux->layers[li].gdn_conv_w_off;
                    }
                    tcfg.skip_post_attn_res_norm = true;
                    return tcfg;
                };
                double gdn_full_us = 0.0, gdn_qkvz_us = 0.0, gdn_core_us = 0.0, gdn_out_us = 0.0;
                double fa_full_us = 0.0, fa_qkv_us = 0.0, fa_gqa_tp2_us = 0.0, fa_out_us = 0.0;
                double rtk_us = 0.0, moe_r_us = 0.0, moe_sh_us = 0.0, moe_joint_us = 0.0;
                double moe_p1_t_us = 0.0, moe_p2_t_us = 0.0, resn_us = 0.0, head_us = 0.0;
                if (gdn_i < n_layers) {
                    gdn_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, gdn_i);
                        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, m);
                    }, 10));
                    gdn_qkvz_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, gdn_i);
                        auto& pl = (*plans)[r];
                        const uint32_t kd = tcfg.gdn_num_k_heads * tcfg.gdn_head_dim;
                        const uint32_t vd = tcfg.gdn_num_v_heads * tcfg.gdn_head_dim;
                        Dq2MultiMatMulConfig multi;
                        multi.M = 1u; multi.K = rank_g[r].hidden_size;
                        multi.tag_input = kTagActNeuron; multi.offset_input = pl.neuron_layout.norm;
                        multi.emit_barriers = false;
                        multi.projs = {
                            {2u * kd + vd, tcfg.quant.group_size, tcfg.quant.qkv_bits, false,
                             kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                             pl.neuron_layout.gdn_qkv, tcfg.weights.qkv_q, tcfg.weights.qkv_w, kSlotGdnQkvProj,
                             false, 9, 0, 0, 0, tcfg.quant.qkv_sym_zp},
                            {vd, tcfg.quant.group_size, tcfg.quant.z_bits, false,
                             kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                             pl.neuron_layout.gdn_z, tcfg.weights.z_q, tcfg.weights.z_w, kSlotGdnZProj,
                             false, 9, 0, 0, 0, tcfg.quant.z_sym_zp},
                        };
                        emit_dq2_multi_matmul_4core(cmd, multi);
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                    gdn_out_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, gdn_i);
                        auto& pl = (*plans)[r];
                        Dq2MatMulConfig mm;
                        mm.M = 1u; mm.K = tcfg.gdn_num_v_heads * tcfg.gdn_head_dim; mm.N = rank_g[r].hidden_size;
                        mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.ssm_out_bits;
                        mm.sym_zp_bf16 = tcfg.quant.ssm_out_sym_zp;
                        mm.tag_input = kTagActNeuron; mm.offset_input = pl.neuron_layout.attn_out;
                        mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
                        mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.ssm_out_w;
                        mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.ssm_out_q;
                        mm.emit_barriers = false;
                        emit_dq2_matmul_4core(cmd, mm);
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                    gdn_core_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, gdn_i);
                        auto& pl = (*plans)[r];
                        GdnCoreConfig gdn;
                        gdn.M = 1u; gdn.num_k_heads = tcfg.gdn_num_k_heads; gdn.num_v_heads = tcfg.gdn_num_v_heads;
                        gdn.head_dim = tcfg.gdn_head_dim; gdn.conv_kernel = tcfg.gdn_conv_kernel; gdn.rms_eps = tcfg.rms_eps;
                        gdn.tag_act = kTagActNeuron;
                        gdn.offset_qkv = pl.neuron_layout.gdn_qkv; gdn.offset_z = pl.neuron_layout.gdn_z;
                        gdn.offset_alpha = pl.neuron_layout.gdn_alpha; gdn.offset_beta = pl.neuron_layout.gdn_beta;
                        gdn.offset_conv_buf = pl.neuron_layout.gdn_conv_buf; gdn.offset_qkv_act = pl.neuron_layout.gdn_qkv_act;
                        gdn.offset_gb_buf = pl.neuron_layout.gdn_gb_buf; gdn.offset_o_buf = pl.neuron_layout.gdn_o_buf;
                        gdn.offset_out = pl.neuron_layout.attn_out;
                        gdn.tag_weights = kTagLayerWeights; gdn.tag_conv_w = tcfg.gdn_conv_w_tag;
                        gdn.offset_conv_w = tcfg.weights.conv_w; gdn.offset_neg_a = tcfg.weights.neg_a;
                        gdn.offset_dt_bias = tcfg.weights.dt_bias; gdn.offset_ssm_norm = tcfg.weights.ssm_norm_w;
                        gdn.tag_conv_state = kTagGdnConvState; gdn.tag_rec_state = kTagGdnRecState;
                        gdn.offset_conv_state = tcfg.gdn_conv_layer_offset; gdn.offset_rec_state = tcfg.gdn_rec_layer_offset;
                        gdn.offset_wy_const = pl.neuron_layout.gdn_wy_const;
                        gdn.n_seqs = tcfg.gdn_n_seqs;
                        gdn.conv_state_slot_stride = tcfg.gdn_conv_slot_stride;
                        gdn.rec_state_slot_stride = tcfg.gdn_rec_slot_stride;
                        gdn.rec_state_bf16 = tcfg.gdn_rec_state_bf16;
                        gdn.emit_end_barrier = true; gdn.barrier_msg_id = m++;
                        emit_gdn_core_4core(cmd, gdn);
                    }, 10));
                }
                if (fa_i < n_layers) {
                    fa_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, fa_i);
                        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, m);
                    }, 10));
                    fa_qkv_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, fa_i);
                        auto& pl = (*plans)[r];
                        const uint32_t qd = tcfg.n_heads * tcfg.head_dim;
                        const uint32_t qpd = tcfg.attn_output_gate ? (qd * 2u) : qd;
                        const uint32_t kvd = tcfg.n_kv_heads * tcfg.head_dim;
                        Dq2MultiMatMulConfig multi;
                        multi.M = 1u; multi.K = rank_g[r].hidden_size;
                        multi.tag_input = kTagActNeuron; multi.offset_input = pl.neuron_layout.norm;
                        multi.emit_barriers = false;
                        multi.projs = {
                            {qpd, tcfg.quant.group_size, tcfg.quant.q_bits, false,
                             kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                             pl.neuron_layout.q, tcfg.weights.q_q, tcfg.weights.q_w, kSlotQProj,
                             false, 9, 0, 0, 0, tcfg.quant.q_sym_zp},
                            {kvd, tcfg.quant.group_size, tcfg.quant.k_bits, false,
                             kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                             pl.neuron_layout.k, tcfg.weights.k_q, tcfg.weights.k_w, kSlotKProj,
                             false, 9, 0, 0, 0, tcfg.quant.k_sym_zp},
                            {kvd, tcfg.quant.group_size, tcfg.quant.v_bits, false,
                             kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                             pl.neuron_layout.v, tcfg.weights.v_q, tcfg.weights.v_w, kSlotVProj,
                             false, 9, 0, 0, 0, tcfg.quant.v_sym_zp},
                        };
                        emit_dq2_multi_matmul_4core(cmd, multi);
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                    fa_out_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, fa_i);
                        auto& pl = (*plans)[r];
                        Dq2MatMulConfig mm;
                        mm.M = 1u; mm.K = tcfg.n_heads * tcfg.head_dim; mm.N = rank_g[r].hidden_size;
                        mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.o_bits;
                        mm.sym_zp_bf16 = tcfg.quant.o_sym_zp;
                        mm.tag_input = kTagActNeuron; mm.offset_input = pl.neuron_layout.attn_out;
                        mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
                        mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.o_w;
                        mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.o_q;
                        mm.emit_barriers = false;
                        emit_dq2_matmul_4core(cmd, mm);
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                    fa_gqa_tp2_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto tcfg = make_tcfg(r, fa_i);
                        auto& pl = (*plans)[r];
                        GqaAttentionConfig ac;
                        ac.M = 1u; ac.kv_bucket = pl.kv_bucket; ac.max_seq = rs[r].batch.max_seq;
                        ac.n_heads = tcfg.n_heads; ac.n_kv_heads = tcfg.n_kv_heads;
                        ac.head_dim = tcfg.head_dim; ac.rotary_dim = tcfg.rotary_dim;
                        ac.has_qk_norm = tcfg.has_qk_norm; ac.attn_output_gate = tcfg.attn_output_gate;
                        ac.rms_eps = tcfg.rms_eps;
                        ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron_layout.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron_layout.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron_layout.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron_layout.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        ac.offset_q_norm_w = tcfg.weights.q_norm_w; ac.offset_k_norm_w = tcfg.weights.k_norm_w;
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = pl.rope_layout.cos_off; ac.offset_rope_sin = pl.rope_layout.sin_off;
                        ac.offset_attn_mask = pl.rope_layout.mask_off;
                        ac.tag_kv_k_read = kTagKvKRead; ac.tag_kv_v_read = kTagKvVRead;
                        ac.tag_kv_k_write = kTagKvKWrite; ac.tag_kv_v_write = kTagKvVWrite;
                        ac.offset_kv_k_read = tcfg.kv_k_layer_offset; ac.offset_kv_v_read = tcfg.kv_v_layer_offset;
                        ac.offset_kv_k_write = tcfg.kv_k_layer_offset; ac.offset_kv_v_write = tcfg.kv_v_layer_offset;
                        ac.offset_splitk_scratch = pl.neuron_layout.fa_splitk;
                        ac.kv_ready_msg_id = m++;
                        ac.splitk_ready_msg_id = m++;
                        ac.emit_end_barrier = true; ac.barrier_msg_id = m++;
                        emit_gqa_attention_4core(cmd, ac);
                    }, 10));
                }
                if (moe_i < n_layers) {
                    resn_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        ResidualRmsNormConfig rrn;
                        rrn.M = 1u; rrn.hidden = rank_g[r].hidden_size; rrn.eps = rank_g[r].layers[moe_i].ffn_norm_eps;
                        rrn.tag_a = kTagActNeuron; rrn.tag_b = kTagActNeuron;
                        rrn.tag_weight = kTagLayerWeights;
                        rrn.tag_hidden_out = kTagActNeuron; rrn.tag_norm_out = kTagActNeuron;
                        rrn.offset_a = pl.neuron_layout.hidden; rrn.offset_b = pl.neuron_layout.proj_tmp;
                        rrn.offset_weight = rs[r].wbuf->offset_of(rank_g[r].layers[moe_i].ffn_norm_w);
                        rrn.offset_hidden_out = pl.neuron_layout.hidden; rrn.offset_norm_out = pl.neuron_layout.norm;
                        rrn.emit_end_barrier = true; rrn.barrier_msg_id = m++;
                        emit_residual_rmsnorm_4core(cmd, rrn);
                    }, 15));
                    rtk_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
                        rtk.M = 1u; rtk.tag_scratch = kTagActNeuron;
                        rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                        rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                        rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
                        rtk.emit_end_barrier = true;
                        emit_moe_router_topk_4core(cmd, rtk, m);
                    }, 10));
                    const double moe_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
                        rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                        rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                        rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
                        auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                                   pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
                        emit_moe_ffn_decode_onchip_4core(cmd, omc, m);
                    }, 10));
                    moe_r_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
                        rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                        rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                        rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
                        auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                                   pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
                        omc.has_shared_expert = false;
                        omc.has_shared_gate = false;
                        emit_moe_ffn_decode_onchip_4core(cmd, omc, m);
                    }, 10));
                    moe_sh_us = std::max(0.0, moe_full_us - moe_r_us);
                    moe_joint_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
                        rtk.M = 1u; rtk.tag_scratch = kTagActNeuron;
                        rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                        rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                        rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
                        rtk.emit_end_barrier = true;
                        auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                                   pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
                        emit_moe_routed_rows(cmd, rtk, omc, m);
                    }, 10));
                    moe_p1_t_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const auto& mw = rs[r].layers_ptr->moe_w[moe_i];
                        const uint32_t k_exp = rank_g[r].layers[moe_i].moe.top_k;
                        const uint32_t e_ffn = rank_g[r].layers[moe_i].moe.ffn_exp_size;
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        for (uint32_t s = 0; s < k_exp; ++s) {
                            Dq2FusedSwiGluConfig fsg;
                            fsg.M = 1u; fsg.K = rank_g[r].hidden_size; fsg.N = e_ffn;
                            fsg.group_size = mw.group_size; fsg.gate_bits = mw.gate_bits; fsg.up_bits = mw.up_bits;
                            fsg.gate_sym_zp_bf16 = mw.gate_sym_zp; fsg.up_sym_zp_bf16 = mw.up_sym_zp;
                            fsg.tag_input = kTagActNeuron; fsg.offset_input = pl.neuron_layout.norm;
                            fsg.tag_output = kTagActNeuron; fsg.offset_output = moe_base + pl.moe_scratch.packed_swiglu + s * e_ffn * 2ULL;
                            fsg.tag_weight = kTagLayerWeights; fsg.tag_scale_zp = kTagLayerWeights;
                            fsg.offset_gate_w = mw.gate_sliced.w0_base; fsg.offset_gate_q = mw.gate_sliced.q_base;
                            fsg.offset_up_w = mw.up_sliced.w0_base; fsg.offset_up_q = mw.up_sliced.q_base;
                            fsg.weight_per_core_sliced = mw.gate_sliced.lane_major || mw.up_sliced.lane_major;
                            fsg.gate_w_core_stride = mw.gate_sliced.w0_slice_stride;
                            fsg.gate_q_core_stride = mw.gate_sliced.q_slice_stride;
                            fsg.up_w_core_stride = mw.up_sliced.w0_slice_stride;
                            fsg.up_q_core_stride = mw.up_sliced.q_slice_stride;
                            fsg.gate_lane_major_slice_n = mw.gate_sliced.lane_major ? mw.gate_sliced.slice_n : 0u;
                            fsg.up_lane_major_slice_n = mw.up_sliced.lane_major ? mw.up_sliced.slice_n : 0u;
                            fsg.emit_barriers = false;
                            emit_dq2_fused_swiglu_4core(cmd, fsg);
                        }
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                    moe_p2_t_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                        auto& pl = (*plans)[r];
                        const auto& mw = rs[r].layers_ptr->moe_w[moe_i];
                        const uint32_t k_exp = rank_g[r].layers[moe_i].moe.top_k;
                        const uint32_t e_ffn = rank_g[r].layers[moe_i].moe.ffn_exp_size;
                        const uint64_t moe_base = pl.neuron_layout.total_bytes;
                        for (uint32_t s = 0; s < k_exp; ++s) {
                            Dq2MatMulConfig mm;
                            mm.M = 1u; mm.K = e_ffn; mm.N = rank_g[r].hidden_size;
                            mm.group_size = mw.group_size; mm.weight_bits = mw.down_bits; mm.sym_zp_bf16 = mw.down_sym_zp;
                            mm.tag_input = kTagActNeuron; mm.offset_input = moe_base + pl.moe_scratch.packed_swiglu + s * e_ffn * 2ULL;
                            mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
                            mm.tag_weight = kTagLayerWeights; mm.offset_weight = mw.down_sliced.w0_base;
                            mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = mw.down_sliced.q_base;
                            mm.weight_per_core_sliced = mw.down_sliced.lane_major;
                            mm.weight_core_stride = mw.down_sliced.w0_slice_stride;
                            mm.scale_core_stride = mw.down_sliced.q_slice_stride;
                            mm.weight_lane_major_slice_n = mw.down_sliced.lane_major ? mw.down_sliced.slice_n : 0u;
                            mm.emit_barriers = false;
                            emit_dq2_matmul_4core(cmd, mm);
                        }
                        cmd.emit_all_cores_barrier(m++);
                    }, 10));
                }
                head_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
                    const auto& rg = rank_g[r];
                    auto& pl = (*plans)[r];
                    BufferContext* hb = nullptr; RepackedTensorInfo hmeta;
                    if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) return;
                    OutputHeadConfig hc;
                    hc.M = 1u; hc.hidden_size = rg.hidden_size; hc.vocab_size = rg.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16; hc.rms_eps = rg.output_norm_eps;
                    hc.has_output_bias = (rg.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron; hc.offset_input = pl.neuron_layout.hidden;
                    hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = pl.neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = rs[r].wbuf->offset_of(rg.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                    if (rg.lm_head_b) hc.offset_output_b = rs[r].wbuf->offset_of(rg.lm_head_b);
                    hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                    emit_output_head_4core(cmd, hc, m);
                }, 8));
                const size_t n_gdn = rs[0].batch.n_gdn_layers;
                const size_t n_fa = n_layers - n_gdn;
                const double sum_ms = (noop_us + ar80_us + head_us +
                                       n_gdn * gdn_full_us + n_fa * fa_full_us +
                                       n_layers * (resn_us + rtk_us + moe_r_us + moe_sh_us)) / 1000.0;
                std::fprintf(stderr,
                             "[cv84x6-tp-c2c-probe] kv_bkt=%u p2tn=%u | noop=%.1fus | 80xC2C_AR=%.1fus(%.2f/AR) | "
                             "gdn=%.1fus(qkvz=%.1f core=%.1f out=%.1f x%zu=%.2fms) | "
                             "fa=%.1fus(qkv=%.1f gqa=%.1f out=%.1f x%zu=%.2fms) | "
                             "resn=%.1fus rtk=%.1fus moe_r=%.1fus shexp=%.1fus joint=%.1fus(p1t=%.1f p2t=%.1f x%zu=%.2fms) | "
                             "head=%.1fus | sum=%.2fms\n",
                             (*plans)[0].kv_bucket, p2_tn, noop_us, ar80_us, ar80_us / 80.0,
                             gdn_full_us, gdn_qkvz_us, gdn_core_us, gdn_out_us, n_gdn, gdn_full_us * n_gdn / 1000.0,
                             fa_full_us, fa_qkv_us, fa_gqa_tp2_us, fa_out_us, n_fa, fa_full_us * n_fa / 1000.0,
                             resn_us, rtk_us, moe_r_us, moe_sh_us, moe_joint_us, moe_p1_t_us, moe_p2_t_us, n_layers,
                             (resn_us + moe_joint_us) * n_layers / 1000.0,
                             head_us, sum_ms);
            }
            ctx.stats.llm_fused_calls++;
            return GGML_STATUS_SUCCESS;
        }

        std::vector<IonBuffer*> ar_bufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t hid_off = static_cast<size_t>((*plans)[0].neuron_layout.hidden);
        const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

        for (size_t i = 0; i < n_layers; ++i) {
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].attn_prep[i]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            if (ffn_only) {
                allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
                if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
            } else {
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                if (prof) {
                    cache.prof.dec_ar_attn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }

                for (size_t r = 0; r < n_ranks; ++r) {
                    rs[r].rt->launch_async((*plans)[r].moe_prep[i]);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) {
                    rs[r].rt->sync();
                }
                if (prof) {
                    cache.prof.dec_npu_ffn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }

                allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
                if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
            }
        }

        // Parallel Sharded OutputHead
        auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].head_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
        if (prof) {
            cache.prof.dec_npu_head_us += us_since(th0);
            th0 = std::chrono::steady_clock::now();
        }
        publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/true);
        if (prof) {
            cache.prof.dec_logits_us += us_since(th0);
            cache.prof.dec_calls++;
            cache.prof.dec_tokens += g.M;
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // MoE TP Path B: Bucketed Union Decode (M = 2..8) & Prefill (M > 8)
    // ========================================================================
    for (size_t r = 0; r < n_ranks; ++r) ctx.multi_sub_ctxs[r]->last_mask_kv_bucket = 0;
    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    // Build chunk list (handles B=2..8 union decode, equal multi-stream prefill, and single-stream prefill!)
    struct MoeChunk {
        std::vector<uint32_t> tok_list;
        bool contiguous = false;
        uint32_t c0 = 0;
        bool equal_ms = false;
        bool union_cb = false;
        uint32_t streams = 1;
        uint32_t tps = 0;
    };
    std::vector<MoeChunk> chunks;
    const bool is_union_cb = !st0.gdn_is_replay &&
                             (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
                             (b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) &&
                             (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M) && has_full_head;
    if (is_union_cb) {
        MoeChunk ck;
        ck.contiguous = true;
        ck.c0 = 0;
        ck.union_cb = true;
        ck.tok_list.resize(g.M);
        for (uint32_t m = 0; m < g.M; ++m) ck.tok_list[m] = m;
        chunks.push_back(std::move(ck));
    } else if (b0.equal_streams(sc0) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams)) {
        const uint32_t streams = b0.graph_fa_streams;
        const uint32_t tps_total = b0.graph_fa_tps;
        const uint32_t tps_cap = std::max<uint32_t>(1u, 1024u / std::max<uint32_t>(1u, streams));
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_cap) {
            const uint32_t cur_tps = std::min(tps_cap, tps_total - t0);
            MoeChunk ck;
            ck.equal_ms = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    ck.tok_list.push_back(s * tps_total + t0 + ii);
                }
            }
            chunks.push_back(std::move(ck));
        }
    } else if (b0.n_kv_streams == 1u) {
        const uint32_t max_cap = static_cast<uint32_t>(
            std::clamp(env_int("CV84X6_TP_PREFILL_CHUNK_CAP", 2048), 64, 4096));
        const uint32_t cap = std::min<uint32_t>(g.M, max_cap);
        for (uint32_t c0 = 0; c0 < g.M; c0 += cap) {
            const uint32_t cur_M = std::min(cap, g.M - c0);
            MoeChunk ck;
            ck.contiguous = true;
            ck.c0 = c0;
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            chunks.push_back(std::move(ck));
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    const bool use_c2c_prefill = group.c2c_allreduce_ready() && !env_flag("CV84X6_NO_TP_C2C_PREFILL");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool do_moe_prof = env_flag("CV84X6_MOE_PROFILE");

    // Execute each MoE chunk in parallel across N ranks with Hardware C2C (or DeviceLink) AllReduce
    for (const auto& ck : chunks) {
        const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());
        const bool per_stream_read = ck.equal_ms || (ck.union_cb && b0.n_kv_streams > 1u);
        const bool per_token_write = ck.equal_ms || ck.union_cb;
        const uint32_t max_col = b0.last_active_kv(ck.tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, b0.max_seq, cur_M >= 256u && !b0.has_kv_rows);
        const bool single_contig_kv = ck.contiguous && !ck.equal_ms && !ck.union_cb && !b0.has_kv_rows &&
                                      (cur_M == 1u || [&]() {
                                          const int64_t k0 = sc0.host_kidxs_buf[ck.tok_list[0]];
                                          for (uint32_t ii = 1u; ii < cur_M; ++ii) {
                                              if (sc0.host_kidxs_buf[ck.tok_list[ii]] != k0 + static_cast<int64_t>(ii)) {
                                                  return false;
                                              }
                                          }
                                          return true;
                                      }());
        const bool causal_suf = single_contig_kv &&
                                detail::causal_suffix(
                                    cur_M,
                                    static_cast<uint32_t>(sc0.host_kidxs_buf[ck.tok_list[0]]),
                                    kv_bucket,
                                    b0.has_kq_mask
                                        ? sc0.host_mask_f16.data() + static_cast<size_t>(ck.c0) * b0.mask_cols
                                        : nullptr,
                                    b0.mask_cols);
        const bool want_select_rows = (cur_M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS"));

        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                                  (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49) ^
                                  (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                                  (static_cast<uint64_t>(use_c2c_prefill ? 1u : 0u) << 51) ^
                                  (static_cast<uint64_t>(ck.streams) << 52) ^
                                  (static_cast<uint64_t>(causal_suf ? 1u : 0u) << 57) ^
                                  (static_cast<uint64_t>(want_select_rows ? 1u : 0u) << 58) ^
                                  0x54504D55ULL;

        std::vector<TpMoeRankPlan>* plans = nullptr;
        auto it = cache.moe_plans.find(plan_key);
        if (it != cache.moe_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.moe_plans.size() >= MultiTpCache::kMaxPlans && !cache.moe_lru.empty()) {
                uint64_t ev = cache.moe_lru.front();
                cache.moe_lru.pop_front();
                cache.moe_plans.erase(ev);
            }
            std::vector<TpMoeRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& rg = rank_g[r];
                auto& st = rs[r];
                auto& pl = built[r];
                pl.M = cur_M;
                pl.kv_bucket = kv_bucket;
                pl.max_experts = st.layers_ptr->max_experts;
                pl.ffn_only = ffn_only;
                pl.gather_mode = false;
                pl.c2c_prefill = use_c2c_prefill;
                pl.vocab_rank = rg.vocab_size;
                pl.neuron_layout = st.layers_ptr->neuron_layout(cur_M, rg.hidden_size);
                pl.moe_scratch = plan_moe_scratch_layout(cur_M, rg.hidden_size, st.layers_ptr->max_ffn_exp,
                                                         st.layers_ptr->max_top_k, st.layers_ptr->max_ffn_shexp,
                                                         /*reuse_input_rows=*/true);
                pl.rope_layout = plan_rope_mask_layout(cur_M, st.layers_ptr->rotary_dim, kv_bucket, causal_suf, 0);
                pl.prefill_selection.assign(n_layers, 0u);
                if (want_select_rows) {
                    for (size_t i = 0; i < n_layers; ++i) {
                        if (!rg.layers[i].is_moe) continue;
                        const auto& moe = rg.layers[i].moe;
                        if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                            st.aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                            moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                            pl.prefill_selection[i] = moe.top_k;
                            pl.prefill_iota_offset = align_up_sz(static_cast<size_t>(cur_M) * pl.max_experts * 4u, 64u);
                        }
                    }
                }
                pl.attn_cmds.resize(n_layers);
                if (!ffn_only && !use_c2c_prefill) pl.moe_cmds.resize(n_layers);
                pl.shexp_cmds.resize(n_layers);

                const uint32_t ar_elems_plan = cur_M * rg.hidden_size;
                auto emit_router_with_select = [&](MultiCoreCmdBuffer& cmd, size_t li, uint16_t& msg) {
                    auto rcfg = moe_router_config(rg, li, cur_M, pl.neuron_layout, *st.aux);
                    rcfg.select_k = pl.prefill_selection[li];
                    rcfg.offset_iota_u32 = pl.prefill_iota_offset;
                    rcfg.barrier_msg_id = msg++;
                    emit_moe_router_4core(cmd, rcfg);
                };

                for (size_t i = 0; i < n_layers; ++i) {
                    MoeAttnCbParams cb;
                    cb.fa_n_streams = ck.union_cb ? cur_M : (ck.equal_ms ? ck.streams : 1u);
                    cb.fa_per_stream_kv_read = per_stream_read;
                    cb.fa_per_token_kv_write = per_token_write;
                    cb.fa_causal_suffix = causal_suf;
                    cb.gdn_n_seqs = (st.batch.n_gdn_layers > 0)
                                        ? (ck.equal_ms ? ck.streams : (ck.union_cb ? st.state.gdn_n_seqs : 1u))
                                        : 1u;
                    cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
                    cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;
                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(sc, rg, i, cur_M, kv_bucket, st.batch.max_seq,
                                            st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                            st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                            st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                            *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
                    if (rg.layers[i].is_gdn) {
                        tcfg.gdn_conv_w_tag = 13u;
                        tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
                    }
                    const bool prev_moe_c2c = use_c2c_prefill && (i > 0u) && rg.layers[i - 1u].is_moe;
                    if (use_c2c_prefill) {
                        // Fuse C2C_AR_ffn_{i-1} + ResidualRmsNorm(hidden, proj_tmp -> hidden, norm) into Attn_i!
                        // Eliminates 39 standalone ffn_ar launches + 39 ResidualAdd passes!
                        // On Rank 1 (r == 1): skip unused Router and fuse SharedExp_i directly instead!
                        tcfg.skip_post_attn_res_norm = !ffn_only;
                        tcfg.fuse_input_res_norm = prev_moe_c2c;
                        tcfg.skip_start_barrier = prev_moe_c2c;
                        MultiCoreCmdBuffer acmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        uint32_t c2c_seq = 0;
                        if (prev_moe_c2c) {
                            emit_c2c_allreduce_bf16_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind, kTagActNeuron,
                                                          pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                                          ar_elems_plan, msg, c2c_seq, /*skip_start_barrier=*/true);
                        }
                        emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
                        if (!ffn_only) {
                            emit_c2c_allreduce_bf16_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind, kTagActNeuron,
                                                          pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                                          ar_elems_plan, msg, c2c_seq, /*skip_start_barrier=*/true);
                            // C2C_AR ended with a full 8-engine barrier; reset msg to 0x18 so post-AR
                            // barriers (ResNorm / Router / SharedExp) never collide with C2C IDs 0x2A..0x2F.
                            msg = 0x18;
                            ResidualRmsNormConfig rrn;
                            rrn.M = cur_M;
                            rrn.hidden = rg.hidden_size;
                            rrn.eps = rg.layers[i].ffn_norm_eps;
                            rrn.tag_a = kTagActNeuron;
                            rrn.tag_b = kTagActNeuron;
                            rrn.tag_weight = kTagLayerWeights;
                            rrn.tag_hidden_out = kTagActNeuron;
                            rrn.tag_norm_out = kTagActNeuron;
                            rrn.offset_a = pl.neuron_layout.hidden;
                            rrn.offset_b = pl.neuron_layout.proj_tmp;
                            rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
                            rrn.offset_hidden_out = pl.neuron_layout.hidden;
                            rrn.offset_norm_out = pl.neuron_layout.norm;
                            rrn.emit_end_barrier = true;
                            rrn.barrier_msg_id = msg++;
                            emit_residual_rmsnorm_4core(acmd, rrn);
                        }
                        if (rg.layers[i].is_moe) {
                            if (r == 0u) {
                                emit_router_with_select(acmd, i, msg);
                            } else if (st.layers_ptr->moe_w[i].has_shared) {
                                auto scfg = shared_expert_config(rg, i, st.layers_ptr->moe_w[i], cur_M,
                                                                 pl.neuron_layout, pl.moe_scratch);
                                scfg.emit_start_barrier = false;
                                scfg.emit_end_barrier = true;
                                scfg.base_msg_id = msg;
                                emit_moe_shared_expert_prefill_4core(acmd, scfg);
                            }
                        }
                        acmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);
                    } else if (ffn_only) {
                        MultiCoreCmdBuffer cmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                        if (rg.layers[i].is_moe && r == 0u) emit_router_with_select(cmd, i, msg);
                        cmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    } else {
                        tcfg.skip_post_attn_res_norm = true;
                        MultiCoreCmdBuffer acmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
                        acmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);

                        MultiCoreCmdBuffer rcmd(st.rt->topology());
                        msg = 0x18;
                        rcmd.emit_all_cores_barrier(msg++);
                        ResidualRmsNormConfig rrn;
                        rrn.M = cur_M;
                        rrn.hidden = rg.hidden_size;
                        rrn.eps = rg.layers[i].ffn_norm_eps;
                        rrn.tag_a = kTagActNeuron;
                        rrn.tag_b = kTagActNeuron;
                        rrn.tag_weight = kTagLayerWeights;
                        rrn.tag_hidden_out = kTagActNeuron;
                        rrn.tag_norm_out = kTagActNeuron;
                        rrn.offset_a = pl.neuron_layout.hidden;
                        rrn.offset_b = pl.neuron_layout.proj_tmp;
                        rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
                        rrn.offset_hidden_out = pl.neuron_layout.hidden;
                        rrn.offset_norm_out = pl.neuron_layout.norm;
                        rrn.emit_end_barrier = true;
                        rrn.barrier_msg_id = msg++;
                        emit_residual_rmsnorm_4core(rcmd, rrn);
                        if (rg.layers[i].is_moe && r == 0u) emit_router_with_select(rcmd, i, msg);
                        rcmd.finalize();
                        pl.moe_cmds[i] = detail::StaticProgram::upload(*st.rt, rcmd, sc.opt_mmap_ion);
                    }

                    if (rg.layers[i].is_moe && st.layers_ptr->moe_w[i].has_shared && (!use_c2c_prefill || r == 0u)) {
                        const auto scfg = shared_expert_config(rg, i, st.layers_ptr->moe_w[i], cur_M,
                                                               pl.neuron_layout, pl.moe_scratch);
                        MultiCoreCmdBuffer shc(st.rt->topology());
                        emit_moe_shared_expert_prefill_4core(shc, scfg);
                        shc.finalize();
                        pl.shexp_cmds[i] = detail::StaticProgram::upload(*st.rt, shc, sc.opt_mmap_ion);
                    }
                }
                if (use_c2c_prefill) {
                    // Standalone C2C_AR + ResidualAdd ONLY used after the final layer (or before a non-MoE layer)!
                    MultiCoreCmdBuffer arcmd(st.rt->topology());
                    uint16_t amsg = 0x18;
                    uint32_t aseq = 0;
                    emit_c2c_allreduce_bf16_nchip(arcmd, n_ranks, static_cast<uint32_t>(r),
                                                  group.c2c_status().topology_kind, kTagActNeuron,
                                                  pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                                  ar_elems_plan, amsg, aseq, /*skip_start_barrier=*/true);
                    ResidualAddConfig ra;
                    ra.M = cur_M;
                    ra.hidden = rg.hidden_size;
                    ra.tag_a = kTagActNeuron;
                    ra.tag_b = kTagActNeuron;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_a = pl.neuron_layout.hidden;
                    ra.offset_b = pl.neuron_layout.proj_tmp;
                    ra.offset_output = pl.neuron_layout.hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = amsg++;
                    emit_residual_add_4core(arcmd, ra);
                    arcmd.finalize();
                    pl.ffn_ar_cmd = detail::StaticProgram::upload(*st.rt, arcmd, sc.opt_mmap_ion);
                }
            });
            auto ins = cache.moe_plans.emplace(plan_key, std::move(built));
            cache.moe_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        const auto stage_t0 = do_moe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Upload chunk hidden (dequant ONCE into r=0 mmap ION and DMA to r=1!) + RoPE/mask + GDN WY + iota
        std::vector<int32_t> chunk_pos(b0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) {
            const uint32_t m = ck.tok_list[i];
            if (!b0.mrope_used) {
                chunk_pos[i] = sc0.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + i] = sc0.host_pos_buf[ax * g.M + m];
            }
        }
        const bool reuse_r0_embd = (n_ranks >= 2u) && sc0.opt_mmap_ion;
        const bool reuse_host_embd = !reuse_r0_embd && (n_ranks >= 2u) && b0.input.use_fused_get_rows;
        std::vector<uint16_t> shared_embd_host;
        if (reuse_r0_embd) {
            const auto& pl0 = (*plans)[0];
            sc0.ensure_ion(sc0.neuron_ion, static_cast<size_t>(pl0.neuron_layout.total_bytes + pl0.moe_scratch.total_bytes));
            write_hidden_to_rank(0u, pl0.neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
        } else if (reuse_host_embd) {
            shared_embd_host.resize(static_cast<size_t>(cur_M) * g.hidden_size);
            if (ck.contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + ck.c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, shared_embd_host.data());
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[ck.tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, shared_embd_host.data());
            }
        }
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            auto& st = rs[r];
            const size_t need_neu = static_cast<size_t>(pl.neuron_layout.total_bytes + pl.moe_scratch.total_bytes);
            sc.ensure_ion(sc.neuron_ion, need_neu);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
            if (r == 0u) {
                if (pl.prefill_iota_offset > 0) {
                    std::vector<uint32_t> iota(pl.max_experts);
                    for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
                    sc.ensure_ion(sc.router_ion, pl.prefill_iota_offset + iota.size() * sizeof(uint32_t));
                    sc.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), pl.prefill_iota_offset);
                } else {
                    sc.ensure_ion(sc.router_ion, static_cast<size_t>(cur_M) * pl.max_experts * sizeof(float));
                }
            }
            st.batch.upload_wy(sc, pl.neuron_layout);
            if (reuse_r0_embd) {
                if (r > 0u) {
                    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
                    const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + (*plans)[0].neuron_layout.hidden;
                    sc.neuron_ion.upload(src0, bytes, pl.neuron_layout.hidden);
                }
            } else if (reuse_host_embd) {
                sc.neuron_ion.upload(shared_embd_host.data(), shared_embd_host.size() * sizeof(uint16_t),
                                     pl.neuron_layout.hidden);
            } else {
                write_hidden_to_rank(r, pl.neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
            }
            uint8_t* mapped_rm = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
            auto fill_rm = [&](uint8_t* base) {
                auto* cos_p = reinterpret_cast<float*>(base + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, chunk_pos.data(), cur_M, cos_p, sin_p);
                if (pl.rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
                else st.batch.fill_mask(ck.tok_list, kv_bucket, mask_p);
            };
            if (mapped_rm) {
                fill_rm(mapped_rm);
                sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
            } else {
                sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                fill_rm(sc.host_rope_buf.data());
                sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
            }
        });
        const double tp_stage_ms = do_moe_prof ? (us_since(stage_t0) / 1000.0) : 0.0;
        const double tp_prep_fn_ms = do_moe_prof ? (us_since(fn_t0) / 1000.0 - tp_stage_ms) : 0.0;

        std::vector<IonBuffer*> ar_bufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t hid_off = static_cast<size_t>((*plans)[0].neuron_layout.hidden);
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;

        auto make_attn_req = [&](size_t r, size_t li) -> MultiFullnetRequest {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& pl = (*plans)[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
            if (rank_g[r].layers[li].is_gdn) {
                req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else if (ck.equal_ms) {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const int64_t kf = sc.host_kidxs_buf[ck.tok_list[s * ck.tps]];
                    const uint32_t strm = static_cast<uint32_t>(kf / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(kf % st.batch.max_seq);
                    const uint64_t rb = st.batch.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    const uint64_t wb = rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    req.inputs.push_back({rb, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    req.inputs.push_back({wb, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else if (ck.union_cb) {
                if (per_stream_read) {
                    for (uint32_t s = 0; s < cur_M; ++s) {
                        const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                        req.inputs.push_back({st.batch.kv_buf->base_addr +
                                                  static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes,
                                              make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    }
                } else {
                    req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                }
                for (uint32_t s = 0; s < cur_M; ++s) {
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                    const uint64_t ws = static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                        static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    req.inputs.push_back({st.batch.kv_buf->base_addr + ws,
                                          make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else {
                const uint64_t ws =
                    static_cast<uint64_t>(sc.host_kidxs_buf[ck.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL;
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + ws, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + ws, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            req.outputs.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            pl.attn_cmds[li].fill_request(req);
            if (req.cdma_cmd_nums[0] > 0u) req.sccl = group.sccl_info(r);
            return req;
        };

        auto assemble_tp_wave = [&](size_t r, int buf_slot, const MoeFfnPrefillConfig& pc,
                                    const MoeRouteResult& route, MultiCoreCmdBuffer& cmd_tmp,
                                    MultiFullnetRequest& out_req) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const uint32_t nc = st.rt->num_cores();
            const bool use_direct_mmap = sc.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
            auto& bdc_pool = sc.moe_prefill_bdc[buf_slot];
            auto& gdma_pool = sc.moe_prefill_gdma[buf_slot];

            out_req = MultiFullnetRequest{};
            out_req.num_cores = nc;
            out_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            out_req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

            if (use_direct_mmap) {
                std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
                for (uint32_t c = 0; c < nc; ++c) {
                    sc.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                    sc.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                    uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
                    uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
                    cmd_tmp.core(c).bind_external_buffers(bp, bdc_pool[c].size(), gp, gdma_pool[c].size());
                }
                emit_moe_ffn_prefill_4core(
                    cmd_tmp, pc, route, /*finalize_in_workers=*/true,
                    [&](uint32_t c, size_t b_sz, size_t g_sz) {
                        bdc_pool[c].flush(0, b_sz);
                        gdma_pool[c].flush(0, g_sz);
                    });
                for (uint32_t c = 0; c < nc; ++c) {
                    const size_t b_sz = cmd_tmp.core(c).bdc_size();
                    const size_t g_sz = cmd_tmp.core(c).gdma_size();
                    out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                    out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                        static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                        static_cast<uint32_t>(b_sz),
                        static_cast<uint32_t>(g_sz),
                    });
                    cmd_tmp.core(c).unbind_external_buffers();
                }
            } else {
                for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
                cmd_tmp.reset();
                emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);

                std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                size_t total_pack = 0;
                for (uint32_t c = 0; c < nc; ++c) {
                    total_pack = align_up_sz(total_pack, 256u);
                    bdc_off[c] = total_pack;
                    total_pack += cmd_tmp.core(c).bdc_size();
                    total_pack = align_up_sz(total_pack, 256u);
                    gdma_off[c] = total_pack;
                    total_pack += cmd_tmp.core(c).gdma_size();
                }
                total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                if (sc.host_cmd_pack_buf.size() < total_pack) sc.host_cmd_pack_buf.resize(total_pack);
                uint8_t* dst = sc.host_cmd_pack_buf.data();
                for (uint32_t c = 0; c < nc; ++c) {
                    std::memcpy(dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), cmd_tmp.core(c).bdc_size());
                    std::memcpy(dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), cmd_tmp.core(c).gdma_size());
                }
                auto& packed_ion = sc.moe_prefill_cmd_packed[buf_slot];
                sc.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                packed_ion.upload(dst, total_pack, 0);
                const uint64_t cmd_base = packed_ion.device_addr();
                for (uint32_t c = 0; c < nc; ++c) {
                    out_req.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                    out_req.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                        static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                        static_cast<uint32_t>(cmd_tmp.core(c).bdc_size()),
                        static_cast<uint32_t>(cmd_tmp.core(c).gdma_size()),
                    });
                }
            }
        };

        std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
        rank_moe_cmds.reserve(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r].rt->topology());

        double tp_attn0_ms = 0.0, tp_route_ms = 0.0, tp_jit_w0_ms = 0.0, tp_jit_w1_ms = 0.0;
        double tp_cp_r1_ms = 0.0, tp_dma_r1_ms = 0.0, tp_sync_ms = 0.0;
        const auto now_tp_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Optional one-shot microsecond waterfall probe (CV84X6_TP_WATERFALL=1):
        // Measures exact NPU time of C2C_AR, ResidualAdd, SharedExp, and Layer 0 GDN / Layer 3 FA sub-stages!
        if (use_c2c_prefill && env_flag("CV84X6_TP_WATERFALL")) {
            auto run_both = [&](const std::vector<detail::StaticProgram>& progs,
                                const std::vector<std::vector<TensorBinding>>& ins,
                                bool use_sccl) -> double {
                const double t0 = now_tp_ms();
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req;
                    req.inputs = ins[r];
                    progs[r].fill_request(req);
                    if (use_sccl) req.sccl = group.sccl_info(r);
                    rs[r].rt->launch_async(req);
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
                return now_tp_ms() - t0;
            };
            std::vector<std::vector<TensorBinding>> neu_in(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                neu_in[r] = {{ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
            }
            // 1. Pure C2C AllReduce (no ResidualAdd)
            std::vector<detail::StaticProgram> ar_only(n_ranks);
            std::vector<detail::StaticProgram> res_only(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                auto& pl = (*plans)[r];
                MultiCoreCmdBuffer c1(rs[r].rt->topology());
                uint16_t m1 = 0x18; uint32_t s1 = 0;
                emit_c2c_allreduce_bf16_nchip(c1, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.proj_tmp,
                                              pl.neuron_layout.proj_tmp, cur_M * rank_g[r].hidden_size, m1, s1, true);
                c1.finalize();
                ar_only[r] = detail::StaticProgram::upload(*rs[r].rt, c1, ctx.multi_sub_ctxs[r]->opt_mmap_ion);

                MultiCoreCmdBuffer c2(rs[r].rt->topology());
                ResidualAddConfig ra;
                ra.M = cur_M; ra.hidden = rank_g[r].hidden_size;
                ra.tag_a = ra.tag_b = ra.tag_output = kTagActNeuron;
                ra.offset_a = pl.neuron_layout.hidden; ra.offset_b = pl.neuron_layout.proj_tmp;
                ra.offset_output = pl.neuron_layout.hidden;
                ra.emit_end_barrier = true; ra.barrier_msg_id = 0x18;
                emit_residual_add_4core(c2, ra);
                c2.finalize();
                res_only[r] = detail::StaticProgram::upload(*rs[r].rt, c2, ctx.multi_sub_ctxs[r]->opt_mmap_ion);
            }
            // Warmup + measure
            (void)run_both(ar_only, neu_in, true);
            const double t_ar = run_both(ar_only, neu_in, true);
            const double t_resadd = run_both(res_only, neu_in, false);
            // 2. ResNorm + Router (+ select_k) on layer 0
            std::vector<detail::StaticProgram> rr_only(n_ranks), rt_only(n_ranks);
            std::vector<std::vector<TensorBinding>> rr_in(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& pl = (*plans)[r];
                rr_in[r] = {
                    {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                    {rs[r].aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0},
                    {sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0},
                };
                MultiCoreCmdBuffer c3(rs[r].rt->topology());
                ResidualRmsNormConfig rrn;
                rrn.M = cur_M; rrn.hidden = rank_g[r].hidden_size; rrn.eps = rank_g[r].layers[0].ffn_norm_eps;
                rrn.tag_a = rrn.tag_b = rrn.tag_hidden_out = rrn.tag_norm_out = kTagActNeuron;
                rrn.tag_weight = kTagLayerWeights;
                rrn.offset_a = pl.neuron_layout.hidden; rrn.offset_b = pl.neuron_layout.proj_tmp;
                rrn.offset_weight = rs[r].wbuf->offset_of(rank_g[r].layers[0].ffn_norm_w);
                rrn.offset_hidden_out = pl.neuron_layout.hidden; rrn.offset_norm_out = pl.neuron_layout.norm;
                rrn.emit_end_barrier = true; rrn.barrier_msg_id = 0x18;
                emit_residual_rmsnorm_4core(c3, rrn);
                c3.finalize();
                rr_only[r] = detail::StaticProgram::upload(*rs[r].rt, c3, sc.opt_mmap_ion);

                MultiCoreCmdBuffer c4(rs[r].rt->topology());
                auto rcfg = moe_router_config(rank_g[r], 0, cur_M, pl.neuron_layout, *rs[r].aux);
                rcfg.select_k = pl.prefill_selection[0];
                rcfg.offset_iota_u32 = pl.prefill_iota_offset;
                rcfg.barrier_msg_id = 0x18;
                emit_moe_router_4core(c4, rcfg);
                c4.finalize();
                rt_only[r] = detail::StaticProgram::upload(*rs[r].rt, c4, sc.opt_mmap_ion);
            }
            const double t_rrn = run_both(rr_only, rr_in, false);
            const double t_router = run_both(rt_only, rr_in, false);
            // 3. SharedExp layer 0 (Rank 0 standalone)
            double t_sh = 0.0;
            if ((*plans)[0].shexp_cmds[0].storage.valid()) {
                const double ts0 = now_tp_ms();
                MultiFullnetRequest sreq;
                sreq.inputs = {
                    {ctx.multi_sub_ctxs[0]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                };
                (*plans)[0].shexp_cmds[0].fill_request(sreq);
                rs[0].rt->launch_sync(sreq);
                t_sh = now_tp_ms() - ts0;
            }
            // 4. Layer 0 GDN sub-stage breakdown (qkvz_proj, gdn_core, out_proj) & Layer 0 MoE Stage 4 probe
            double t_gdn_qkvz = 0.0, t_gdn_core = 0.0, t_gdn_out = 0.0;
            if (rank_g[0].layers[0].is_gdn) {
                auto& sc = *ctx.multi_sub_ctxs[0];
                auto& pl = (*plans)[0];
                const auto& l0 = rank_g[0].layers[0];
                std::vector<TensorBinding> g_in = {
                    {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                    {rs[0].aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0},
                    {rs[0].state.gdn_conv4_base + static_cast<uint64_t>(rs[0].state.gdn_rs_head) * rs[0].state.gdn_conv4_slot_bytes,
                     make_tagged_addr(kTagGdnConvState, 0), 0},
                    {rs[0].batch.rec_buf->base_addr + static_cast<uint64_t>(rs[0].state.gdn_rs_head) * rs[0].state.gdn_rec_slot_bytes,
                     make_tagged_addr(kTagGdnRecState, 0), 0},
                };
                MoeAttnCbParams cb0;
                cb0.fa_n_streams = 1u;
                cb0.gdn_n_seqs = 1u;
                cb0.gdn_conv_slot_stride = rs[0].state.gdn_conv4_slot_bytes;
                cb0.gdn_rec_slot_stride = rs[0].state.gdn_rec_slot_bytes;
                TransformerLayerConfig tc0;
                fill_moe_attn_layer_cfg(sc, rank_g[0], 0u, cur_M, kv_bucket, rs[0].batch.max_seq,
                                        rs[0].layers_ptr->n_heads, rs[0].layers_ptr->n_kv_heads,
                                        rs[0].layers_ptr->head_dim, rs[0].layers_ptr->rotary_dim,
                                        pl.neuron_layout, pl.rope_layout, rs[0].wbuf, rs[0].batch.kv_buf,
                                        rs[0].batch.rec_buf, *rs[0].aux, (*rs[0].gdn_conv4_layer_offs_ptr)[0], cb0, tc0);
                tc0.gdn_conv_w_tag = 13u;
                tc0.weights.conv_w = rs[0].aux->layers[0].gdn_conv_w_off;
                auto time_r0 = [&](MultiCoreCmdBuffer& cbuf) {
                    cbuf.finalize();
                    auto sp = detail::StaticProgram::upload(*rs[0].rt, cbuf, sc.opt_mmap_ion);
                    MultiFullnetRequest req;
                    req.inputs = g_in;
                    sp.fill_request(req);
                    const double t0 = now_tp_ms();
                    rs[0].rt->launch_sync(req);
                    return now_tp_ms() - t0;
                };
                {
                    MultiCoreCmdBuffer cg(rs[0].rt->topology());
                    GdnCoreConfig gc;
                    gc.M = cur_M; gc.num_k_heads = l0.gdn_num_k_heads; gc.num_v_heads = l0.gdn_num_v_heads;
                    gc.head_dim = l0.gdn_head_dim; gc.conv_kernel = l0.gdn_conv_kernel; gc.rms_eps = l0.gdn_norm_eps;
                    gc.tag_act = kTagActNeuron; gc.offset_qkv = pl.neuron_layout.gdn_qkv;
                    gc.offset_z = pl.neuron_layout.gdn_z; gc.offset_alpha = pl.neuron_layout.gdn_alpha;
                    gc.offset_beta = pl.neuron_layout.gdn_beta; gc.offset_conv_buf = pl.neuron_layout.gdn_conv_buf;
                    gc.offset_qkv_act = pl.neuron_layout.gdn_qkv_act; gc.offset_gb_buf = pl.neuron_layout.gdn_gb_buf;
                    gc.offset_o_buf = pl.neuron_layout.gdn_o_buf; gc.offset_out = pl.neuron_layout.attn_out;
                    gc.tag_weights = kTagLayerWeights; gc.tag_conv_w = 13u; gc.offset_conv_w = tc0.weights.conv_w;
                    gc.offset_neg_a = tc0.weights.neg_a; gc.offset_dt_bias = tc0.weights.dt_bias;
                    gc.offset_ssm_norm = tc0.weights.ssm_norm_w;
                    gc.tag_conv_state = kTagGdnConvState; gc.tag_rec_state = kTagGdnRecState;
                    gc.offset_conv_state = tc0.gdn_conv_layer_offset; gc.offset_rec_state = tc0.gdn_rec_layer_offset;
                    gc.offset_wy_const = pl.neuron_layout.gdn_wy_const; gc.use_chunkwise_wy = true;
                    gc.n_seqs = 1u; gc.conv_state_slot_stride = cb0.gdn_conv_slot_stride;
                    gc.rec_state_slot_stride = cb0.gdn_rec_slot_stride; gc.rec_state_bf16 = tc0.gdn_rec_state_bf16;
                    gc.emit_end_barrier = true; gc.barrier_msg_id = 0x18;
                    emit_gdn_core_4core(cg, gc);
                    t_gdn_core = time_r0(cg);
                }
                {
                    BufferContext* tb_o = nullptr;
                    RepackedTensorInfo mi_o;
                    if (resolve_weight_meta(l0.gdn_wout, tb_o, mi_o)) {
                        MultiCoreCmdBuffer co(rs[0].rt->topology());
                        Dq2MatMulConfig mo;
                        mo.M = cur_M; mo.K = l0.gdn_num_v_heads * l0.gdn_head_dim; mo.N = rank_g[0].hidden_size;
                        mo.group_size = mi_o.group_size; mo.weight_bits = mi_o.weight_bits;
                        mo.sym_zp_bf16 = mi_o.sym_zp_bf16;
                        mo.tag_input = kTagActNeuron; mo.offset_input = pl.neuron_layout.attn_out;
                        mo.tag_output = kTagActNeuron; mo.offset_output = pl.neuron_layout.proj_tmp;
                        mo.tag_weight = kTagLayerWeights; mo.tag_scale_zp = kTagLayerWeights;
                        mo.offset_weight = mi_o.w_offset; mo.offset_scale_zp = mi_o.q_offset;
                        mo.emit_barriers = false;
                        emit_dq2_matmul_4core(co, mo);
                        co.emit_all_cores_barrier(0x18);
                        t_gdn_out = time_r0(co);
                    }
                }
                {
                    MultiCoreCmdBuffer ca(rs[0].rt->topology());
                    uint16_t am = 0x18;
                    tc0.skip_post_attn_res_norm = true;
                    tc0.fuse_input_res_norm = false;
                    emit_transformer_attn_and_resnorm_4core(ca, tc0, am);
                    const double t_gdn_all = time_r0(ca);
                    t_gdn_qkvz = std::max(0.0, t_gdn_all - t_gdn_core - t_gdn_out);
                }
            }
            // Restore clean hidden state before real execution!
            group.parallel_run([&](size_t r) {
                write_hidden_to_rank(r, (*plans)[r].neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
            });
            std::fprintf(stderr,
                         "[cv84x6-tp-wf] M=%u (ar=%.2fMB): c2c_ar=%.2fms resadd=%.2fms rrn=%.2fms "
                         "router+sel=%.2fms shexp=%.2fms | 80*ar=%.1fms | "
                         "gdn_r0(qkvz+rmsnorm=%.2f core=%.2f out=%.2f sum=%.2fms)\n",
                         cur_M, (cur_M * g.hidden_size * 2.0) / (1024.0 * 1024.0),
                         t_ar, t_resadd, t_rrn, t_router, t_sh, 80.0 * t_ar,
                         t_gdn_qkvz, t_gdn_core, t_gdn_out, t_gdn_qkvz + t_gdn_core + t_gdn_out);
        }

        // Helper: check if Rank 0 and Rank 1 have identical MoE weight layouts for layer `li`
        // so we can compile each wave ONCE and share the exact BDC+GDMA bytes across both ranks!
        auto same_moe_layout_2rank = [&](size_t li) -> bool {
            if (!use_c2c_prefill || n_ranks != 2u || env_flag("CV84X6_NO_TP_SHARED_JIT")) return false;
            const auto& pl0 = (*plans)[0];
            const auto& pl1 = (*plans)[1];
            if (pl0.neuron_layout.total_bytes != pl1.neuron_layout.total_bytes ||
                pl0.neuron_layout.norm != pl1.neuron_layout.norm ||
                pl0.neuron_layout.proj_tmp != pl1.neuron_layout.proj_tmp ||
                pl0.moe_scratch.total_bytes != pl1.moe_scratch.total_bytes ||
                pl0.moe_scratch.packed_in != pl1.moe_scratch.packed_in ||
                pl0.moe_scratch.packed_swiglu != pl1.moe_scratch.packed_swiglu ||
                pl0.moe_scratch.packed_out != pl1.moe_scratch.packed_out ||
                pl0.moe_scratch.shexp_out != pl1.moe_scratch.shexp_out ||
                pl0.moe_scratch.shexp_gate_f != pl1.moe_scratch.shexp_gate_f) {
                return false;
            }
            const auto& m0 = rs[0].layers_ptr->moe_w[li];
            const auto& m1 = rs[1].layers_ptr->moe_w[li];
            auto sl_eq = [](const MoeSlicedWeightLayout& a, const MoeSlicedWeightLayout& b) {
                return a.n_slices == b.n_slices && a.slice_n == b.slice_n && a.lane_major == b.lane_major &&
                       a.p0_kb == b.p0_kb && a.p1_kb == b.p1_kb &&
                       a.w0_base == b.w0_base && a.w0_slice_stride == b.w0_slice_stride && a.w0_exp_stride == b.w0_exp_stride &&
                       a.w1_base == b.w1_base && a.w1_slice_stride == b.w1_slice_stride && a.w1_exp_stride == b.w1_exp_stride &&
                       a.q_base == b.q_base && a.q_slice_stride == b.q_slice_stride && a.q_exp_stride == b.q_exp_stride;
            };
            return rank_g[0].layers[li].moe.ffn_exp_size == rank_g[1].layers[li].moe.ffn_exp_size &&
                   m0.group_size == m1.group_size &&
                   m0.gate_bits == m1.gate_bits && m0.up_bits == m1.up_bits && m0.down_bits == m1.down_bits &&
                   m0.gate_sym_zp == m1.gate_sym_zp && m0.up_sym_zp == m1.up_sym_zp && m0.down_sym_zp == m1.down_sym_zp &&
                   m0.gate_w == m1.gate_w && m0.gate_q == m1.gate_q && m0.stride_gate == m1.stride_gate &&
                   m0.up_w == m1.up_w && m0.up_q == m1.up_q && m0.stride_up == m1.stride_up &&
                   m0.down_w == m1.down_w && m0.down_q == m1.down_q && m0.stride_down == m1.stride_down &&
                   m0.has_shared == m1.has_shared && m0.has_shared_gate == m1.has_shared_gate &&
                   sl_eq(m0.gate_sliced, m1.gate_sliced) &&
                   sl_eq(m0.up_sliced, m1.up_sliced) &&
                   sl_eq(m0.down_sliced, m1.down_sliced);
        };

        auto build_moe_pc = [&](size_t r, size_t li, const MoeRouteResult& route, bool upload_routes) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& rg = rank_g[r];
            const auto& pl = (*plans)[r];
            const auto& mw = rs[r].layers_ptr->moe_w[li];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;

            MoeFfnPrefillConfig pc;
            pc.M = cur_M;
            pc.hidden_size = rg.hidden_size;
            pc.ffn_exp_size = rg.layers[li].moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.up_bits = mw.up_bits;
            pc.down_bits = mw.down_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w;
            pc.base_gate_q = mw.gate_q;
            pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w;
            pc.base_up_q = mw.up_q;
            pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w;
            pc.base_down_q = mw.down_q;
            pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = rg.layers[li].moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w;
            pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w;
            pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w;
            pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = pl.neuron_layout.norm;
            pc.offset_hidden = use_c2c_prefill ? pl.neuron_layout.proj_tmp : pl.neuron_layout.hidden;
            pc.offset_packed_in = moe_base + pl.moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + pl.moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + pl.moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + pl.moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + pl.moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + pl.moe_scratch.shexp_gate_f;
            pc.emit_shared_expert = !(mw.has_shared && ((use_c2c_prefill && r > 0u) || pl.shexp_cmds[li].storage.valid()));
            pc.fuse_residual_add = (!use_c2c_prefill && r == 0u);
            pc.vectorize_scatter_64lane = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
            pc.cross_bucket_zero_bubble = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
            if (upload_routes && pc.vectorize_scatter_64lane && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                upload_moe_routes(sc, route, moe_base, pl.moe_scratch, pc);
            }
            return pc;
        };

        std::vector<float> host_scores;
        if (use_c2c_prefill) {
            // Launch Layer 0 Attention (+ C2C_AR_attn + ResNorm + Router_r0 / SharedExp_r1) across both ranks
            const double t0 = do_moe_prof ? now_tp_ms() : 0.0;
            for (size_t r = 0; r < n_ranks; ++r) {
                auto req0 = make_attn_req(r, 0u);
                rs[r].rt->launch_async(req0);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            // Only wait for Rank 0 to finish Router_0; Rank 1 finishes SharedExp_0 in parallel with Host routing!
            rs[0].rt->sync();
            if (do_moe_prof) tp_attn0_ms += now_tp_ms() - t0;
        }

        for (size_t i = 0; i < n_layers; ++i) {
            if (!use_c2c_prefill) {
                // C2C=0 fallback: Attn -> Host AllReduce -> ResNorm+Router
                group.parallel_run([&](size_t r) {
                    auto req = make_attn_req(r, i);
                    rs[r].rt->launch_sync(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                });
                if (!ffn_only) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                    group.parallel_run([&](size_t r) {
                        auto& sc = *ctx.multi_sub_ctxs[r];
                        auto& st = rs[r];
                        MultiFullnetRequest rreq;
                        rreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        rreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        rreq.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                        rreq.outputs.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                        (*plans)[r].moe_cmds[i].fill_request(rreq);
                        st.rt->launch_sync(rreq);
                        sc.stats.multi_fullnet_launches++;
                    });
                }
            }

            if (!g.layers[i].is_moe) {
                if (use_c2c_prefill) {
                    for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                    if (i + 1u < n_layers) {
                        for (size_t r = 0; r < n_ranks; ++r) {
                            auto nreq = make_attn_req(r, i + 1u);
                            rs[r].rt->launch_async(nreq);
                            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        }
                        rs[0].rt->sync();
                    }
                }
                continue;
            }

            // 1. Launch static SharedExp_i IMMEDIATELY on Rank 0 (Rank 1 already fused SharedExp_i inside attn_cmds[i]!)
            for (size_t r = 0; r < n_ranks; ++r) {
                if (use_c2c_prefill && r > 0u) continue;
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                const auto& pl = (*plans)[r];
                const auto& mw = st.layers_ptr->moe_w[i];
                if (mw.has_shared && pl.shexp_cmds[i].storage.valid()) {
                    MultiFullnetRequest sreq;
                    sreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    sreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    pl.shexp_cmds[i].fill_request(sreq);
                    st.rt->launch_async(sreq);
                    sc.stats.multi_fullnet_launches++;
                }
            }

            // 2. Host routes ONCE from rank 0's router output (guaranteed identical across all ranks)
            const double tr0 = do_moe_prof ? now_tp_ms() : 0.0;
            const auto& l_moe = g.layers[i].moe;
            const uint32_t E = l_moe.n_experts;
            const uint32_t select_k = (*plans)[0].prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? (2u * select_k + 1u) : E);
            const size_t sc_bytes = sc_cnt * sizeof(float);
            const float* score_ptr = nullptr;
            const float* m_router = sc0.opt_mmap_ion ? static_cast<const float*>(sc0.router_ion.map()) : nullptr;
            if (m_router) {
                sc0.router_ion.invalidate(0, sc_bytes);
                score_ptr = m_router;
            } else {
                host_scores.resize(sc_cnt);
                sc0.router_ion.download(host_scores.data(), sc_bytes, 0);
                score_ptr = host_scores.data();
            }
            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = l_moe.top_k;
            rp.gating_func = l_moe.gating_func;
            rp.normalize_weights = l_moe.normalize_weights;
            rp.norm_eps = l_moe.norm_eps;
            rp.clamp_min = l_moe.clamp_min;
            rp.weights_scale = l_moe.weights_scale;
            const bool already_probs =
                (l_moe.gating_func == MoeGatingFunc::Softmax || l_moe.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = rs[0].aux->layers[i].has_exp_probs_b
                                        ? rs[0].aux->layers[i].exp_probs_b_host.data()
                                        : nullptr;
            MoeRouteResult route = select_k
                                       ? moe_route_selected(score_ptr, cur_M, rp, 2048u)
                                       : moe_route_tokens(score_ptr, cur_M, rp, already_probs, bias_ptr, 2048u);
            if (do_moe_prof) tp_route_ms += now_tp_ms() - tr0;

            // 3. Execute 3-Wave (or 2-Wave) Split sharded MoE FFN + fused C2C_AR_ffn + next Attn_{i+1}!
            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            const bool do_3wave = do_wave_split && (route.buckets.size() >= 24u) && !env_flag("CV84X6_NO_TP_3WAVE");
            const bool shared_jit = same_moe_layout_2rank(i) &&
                                    sc0.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
            if (shared_jit) {
                auto pc = build_moe_pc(0u, i, route, /*upload_routes=*/true);
                if (pc.vectorize_scatter_64lane && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                    // Sync Rank 1 before writing its route tables / reusing packed wave slots from layer i-1!
                    rs[1].rt->sync();
                    MoeFfnPrefillConfig pc1_tmp = pc;
                    upload_moe_routes(*ctx.multi_sub_ctxs[1], route,
                                      (*plans)[1].neuron_layout.total_bytes, (*plans)[1].moe_scratch, pc1_tmp);
                } else {
                    rs[1].rt->sync();
                }

                const uint32_t nc = rs[0].rt->num_cores();
                auto& sc1 = *ctx.multi_sub_ctxs[1];
                struct SharedWaveMeta {
                    std::array<size_t, kCoreNum> b_sz{}, g_sz{};
                    std::array<int32_t, kCoreNum> b_cnt{}, g_cnt{};
                };
                auto compile_once_r0 = [&](int slot, const MoeFfnPrefillConfig& wpc,
                                           MultiFullnetRequest& out_r0, SharedWaveMeta& meta) {
                    auto& bdc_pool = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool = sc0.moe_prefill_gdma[slot];
                    auto& cmd_tmp = rank_moe_cmds[0];
                    std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                    estimate_moe_ffn_prefill_bytes(wpc, route, bdc_cap, gdma_cap, nc);
                    for (uint32_t c = 0; c < nc; ++c) {
                        sc0.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                        sc0.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                        cmd_tmp.core(c).bind_external_buffers(
                            static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                            static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
                    }
                    emit_moe_ffn_prefill_4core(
                        cmd_tmp, wpc, route, /*finalize_in_workers=*/true,
                        [&](uint32_t c, size_t b_sz, size_t g_sz) {
                            bdc_pool[c].flush(0, b_sz);
                            gdma_pool[c].flush(0, g_sz);
                        });
                    out_r0 = MultiFullnetRequest{};
                    out_r0.num_cores = nc;
                    out_r0.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r0.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        meta.b_sz[c] = cmd_tmp.core(c).bdc_size();
                        meta.g_sz[c] = cmd_tmp.core(c).gdma_size();
                        meta.b_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count());
                        meta.g_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count());
                        out_r0.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                        out_r0.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                        out_r0.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                        cmd_tmp.core(c).unbind_external_buffers();
                    }
                };
                auto upload_and_build_r1 = [&](int slot, const SharedWaveMeta& meta, bool parallel_pack,
                                               MultiFullnetRequest& out_r1, double* out_cp_ms = nullptr,
                                               double* out_dma_ms = nullptr) {
                    auto& bdc_pool0 = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool0 = sc0.moe_prefill_gdma[slot];
                    std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                    size_t total_pack = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        total_pack = align_up_sz(total_pack, 256u);
                        bdc_off[c] = total_pack;
                        total_pack += meta.b_sz[c];
                        total_pack = align_up_sz(total_pack, 256u);
                        gdma_off[c] = total_pack;
                        total_pack += meta.g_sz[c];
                    }
                    total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                    if (sc1.host_cmd_pack_buf.size() < total_pack) sc1.host_cmd_pack_buf.resize(total_pack);
                    uint8_t* dst = sc1.host_cmd_pack_buf.data();
                    const double tcp0 = out_cp_ms ? now_tp_ms() : 0.0;
                    if (parallel_pack && nc > 1u && total_pack >= 65536u) {
                        g_thread_pool().run_ncore(nc, [&](uint32_t c) {
                            std::memcpy(dst + bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        });
                    } else {
                        for (uint32_t c = 0; c < nc; ++c) {
                            std::memcpy(dst + bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        }
                    }
                    if (out_cp_ms) *out_cp_ms += now_tp_ms() - tcp0;
                    const double tdma0 = out_dma_ms ? now_tp_ms() : 0.0;
                    auto& packed_ion = sc1.moe_prefill_cmd_packed[slot];
                    sc1.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                    packed_ion.upload(dst, total_pack, 0);
                    if (out_dma_ms) *out_dma_ms += now_tp_ms() - tdma0;
                    const uint64_t cmd_base = packed_ion.device_addr();
                    out_r1 = MultiFullnetRequest{};
                    out_r1.num_cores = nc;
                    out_r1.inputs.push_back({sc1.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r1.inputs.push_back({rs[1].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        out_r1.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                        out_r1.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                        out_r1.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                    }
                };
                auto push_c2c_tail = [&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    const auto& pl = (*plans)[r];
                    if (i + 1u < n_layers) {
                        // Next layer attn_cmds[i+1] already fuses C2C_AR_ffn_i + ResidualRmsNorm!
                        auto nreq = make_attn_req(r, i + 1u);
                        rs[r].rt->launch_async(nreq);
                        sc.stats.multi_fullnet_launches++;
                    } else {
                        // Final layer: run standalone C2C_AR_ffn + ResidualAdd into hidden!
                        MultiFullnetRequest ar_req;
                        ar_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        pl.ffn_ar_cmd.fill_request(ar_req);
                        ar_req.sccl = group.sccl_info(r);
                        rs[r].rt->launch_async(ar_req);
                        sc.stats.multi_fullnet_launches++;
                    }
                };

                if (do_3wave) {
                    const uint32_t n_bks = static_cast<uint32_t>(route.buckets.size());
                    const uint32_t s1 = std::max<uint32_t>(2u, n_bks / 6u);
                    const uint32_t s2 = std::max<uint32_t>(s1 + 2u, (n_bks * 55u) / 100u);

                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u; w0.bucket_end = s1;
                    w0.emit_stage1_gather = true; w0.emit_stage4_scatter = false;

                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = s1; w1.bucket_end = s2;
                    w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = false;

                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw1 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(1, w1, req1_r0, meta1);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw1;
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                        } else {
                            MultiFullnetRequest req0_r1;
                            upload_and_build_r1(0, meta0, /*parallel_pack=*/false, req0_r1);
                            rs[1].rt->launch_async(req0_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MoeFfnPrefillConfig w2 = pc;
                    w2.bucket_begin = s2; w2.bucket_end = n_bks;
                    w2.emit_stage1_gather = false; w2.emit_shared_expert = false; w2.emit_stage4_scatter = true;

                    MultiFullnetRequest req2_r0;
                    SharedWaveMeta meta2;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw2 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(2, w2, req2_r0, meta2);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw2;
                            rs[0].rt->launch_async(req2_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_c2c_tail(0u);
                        } else {
                            MultiFullnetRequest req1_r1;
                            upload_and_build_r1(1, meta1, /*parallel_pack=*/false, req1_r1);
                            rs[1].rt->launch_async(req1_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MultiFullnetRequest req2_r1;
                    upload_and_build_r1(2, meta2, /*parallel_pack=*/true, req2_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req2_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    // Sync Rank 0 (Router_{i+1} ready); Rank 1 finishes SharedExp_{i+1} in parallel with Host route!
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                } else if (do_wave_split) {
                    const uint32_t split_idx = static_cast<uint32_t>(
                        std::max<size_t>(2u, route.buckets.size() / wave_div));
                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u;
                    w0.bucket_end = split_idx;
                    w0.emit_stage1_gather = true;
                    w0.emit_stage4_scatter = false;

                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = split_idx;
                    w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                    w1.emit_stage1_gather = false;
                    w1.emit_shared_expert = false;
                    w1.emit_stage4_scatter = true;

                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw1 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(1, w1, req1_r0, meta1);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw1;
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_c2c_tail(0u);
                        } else {
                            MultiFullnetRequest req0_r1;
                            upload_and_build_r1(0, meta0, /*parallel_pack=*/false, req0_r1);
                            rs[1].rt->launch_async(req0_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MultiFullnetRequest req1_r1;
                    upload_and_build_r1(1, meta1, /*parallel_pack=*/true, req1_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req1_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                } else {
                    const int slot = static_cast<int>(i & 1u);
                    MultiFullnetRequest req_r0, req_r1;
                    SharedWaveMeta meta;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(slot, pc, req_r0, meta);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req_r0);
                    sc0.stats.multi_fullnet_launches++;
                    push_c2c_tail(0u);

                    upload_and_build_r1(slot, meta, /*parallel_pack=*/true, req_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                }
            } else {
                const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                if (use_c2c_prefill) {
                    for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                }
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    auto& st = rs[r];
                    const auto& pl = (*plans)[r];
                    auto pc = build_moe_pc(r, i, route, /*upload_routes=*/true);

                    if (do_wave_split) {
                        const uint32_t split_idx = static_cast<uint32_t>(
                            std::max<size_t>(2u, route.buckets.size() / wave_div));
                        MoeFfnPrefillConfig w0 = pc;
                        w0.bucket_begin = 0u;
                        w0.bucket_end = split_idx;
                        w0.emit_stage1_gather = true;
                        w0.emit_stage4_scatter = false;

                        MultiFullnetRequest req0;
                        assemble_tp_wave(r, 0, w0, route, rank_moe_cmds[r], req0);
                        st.rt->launch_async(req0);
                        sc.stats.multi_fullnet_launches++;

                        MoeFfnPrefillConfig w1 = pc;
                        w1.bucket_begin = split_idx;
                        w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                        w1.emit_stage1_gather = false;
                        w1.emit_shared_expert = false;
                        w1.emit_stage4_scatter = true;

                        MultiFullnetRequest req1;
                        assemble_tp_wave(r, 1, w1, route, rank_moe_cmds[r], req1);
                        st.rt->launch_async(req1);
                        sc.stats.multi_fullnet_launches++;
                    } else {
                        MultiFullnetRequest mreq;
                        assemble_tp_wave(r, static_cast<int>(i & 1u), pc, route, rank_moe_cmds[r], mreq);
                        st.rt->launch_async(mreq);
                        sc.stats.multi_fullnet_launches++;
                    }

                    if (use_c2c_prefill) {
                        if (i + 1u < n_layers) {
                            auto nreq = make_attn_req(r, i + 1u);
                            st.rt->launch_async(nreq);
                            sc.stats.multi_fullnet_launches++;
                        } else {
                            MultiFullnetRequest ar_req;
                            ar_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                            pl.ffn_ar_cmd.fill_request(ar_req);
                            ar_req.sccl = group.sccl_info(r);
                            st.rt->launch_async(ar_req);
                            sc.stats.multi_fullnet_launches++;
                        }
                    }
                    st.rt->sync();
                });
                if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;

                // 4. C2C=0 fallback: Host AllReduce hidden across N ranks
                if (!use_c2c_prefill) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
                }
            }
        }
        if (do_moe_prof) {
            std::fprintf(stderr,
                         "[cv84x6-tp-moe-prof] prefill M=%u kv=%u c2c=%d wave=%d sel=%d causal=%d: "
                         "prep=%.2fms stage=%.2fms attn0=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms cp_r1=%.2fms dma_r1=%.2fms sync=%.2fms loop=%.2fms\n",
                         cur_M, kv_bucket, use_c2c_prefill ? 1 : 0, wave_split_en ? 1 : 0,
                         (*plans)[0].prefill_selection[0] ? 1 : 0, causal_suf ? 1 : 0,
                         tp_prep_fn_ms, tp_stage_ms,
                         tp_attn0_ms, tp_route_ms, tp_jit_w0_ms, tp_jit_w1_ms, tp_cp_r1_ms, tp_dma_r1_ms, tp_sync_ms,
                         tp_attn0_ms + tp_route_ms + tp_jit_w0_ms + tp_jit_w1_ms + tp_cp_r1_ms + tp_dma_r1_ms + tp_sync_ms);
        }

        // Collect output hidden rows for this chunk from rank 0
        const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(sc0.neuron_ion.map()) : nullptr;
        if (want_all && ck.contiguous) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            if (m_neu) {
                sc0.neuron_ion.invalidate(hid_off, nbytes);
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.c0) * g.hidden_size,
                            m_neu + hid_off, nbytes);
            } else {
                sc0.neuron_ion.download(
                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.c0) * g.hidden_size,
                    nbytes, hid_off);
            }
        } else if (want_all) {
            std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
            if (m_neu) {
                sc0.neuron_ion.invalidate(hid_off, static_cast<size_t>(cur_M) * row_bytes);
                std::memcpy(tmp.data(), m_neu + hid_off, static_cast<size_t>(cur_M) * row_bytes);
            } else {
                sc0.neuron_ion.download(tmp.data(), static_cast<size_t>(cur_M) * row_bytes, hid_off);
            }
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.tok_list[i]) * g.hidden_size,
                            tmp.data() + static_cast<size_t>(i) * g.hidden_size, row_bytes);
            }
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(ck.tok_list[i]) == target) {
                        const size_t soff = hid_off + static_cast<size_t>(i) * row_bytes;
                        if (m_neu) {
                            sc0.neuron_ion.invalidate(soff, row_bytes);
                            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                        m_neu + soff, row_bytes);
                        } else {
                            sc0.neuron_ion.download(
                                ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                row_bytes, soff);
                        }
                        break;
                    }
                }
            }
        }
    }

    // Parallel sharded OutputHead across N ranks
    if (g.has_output_norm && g.has_lm_head) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r].wbuf;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
            gathered.resize(static_cast<size_t>(head_rows) * g.hidden_size);
            for (uint32_t oi = 0; oi < head_rows; ++oi) {
                const uint32_t tok = static_cast<uint32_t>(sc0.host_outids_buf[oi]);
                std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
            head_in = gathered.data();
        }
        run_tp_sharded_prefill_head(ctx, group, g, rank_g, rwbufs, head_in, head_rows, /*is_moe_head=*/true);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Multi-Domain Dense TP=N (e.g. SWA + Full NoPE, 4-Norm, Separate Attn Gate)
// Supports both C2C=1 single-launch fused all-layers and C2C=0 DeviceLink!
// ============================================================================

void apply_bf16_rmsnorm_inplace(uint16_t* row, const float* w, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = bf16_to_f32(row[i]);
        ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) {
        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv * w[i]);
    }
}

TpDenseRankPlan build_tp_multidomain_rank_plan(BackendContext& sc,
                                               BareRuntime& rt,
                                               const MultiDomainRequest& md,
                                               const MultiDomainPlanReq& mreq,
                                               bool ffn_only,
                                               bool use_c2c,
                                               size_t n_ranks,
                                               uint32_t rank,
                                               C2cTopologyKind c2c_topo) {
    const auto& sg = md.g;
    BufferContext* wbuf = md.wbuf0;
    TpDenseRankPlan plan;
    plan.M = mreq.cur_M;
    plan.kv_bucket = mreq.dom_kv_buckets.empty() ? 64u : mreq.dom_kv_buckets[0];
    plan.ffn_only = ffn_only;
    plan.c2c_fused = use_c2c;
    plan.includes_head = mreq.include_head && sg.has_output_norm && sg.has_lm_head;
    plan.vocab_rank = sg.vocab_size;

    const bool fused_glu = sc.opt_fused_swiglu &&
        std::all_of(sg.layers.begin(), sg.layers.end(), [](const auto& l) {
            return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                   ggml_is_quantized(l.w_up->type);
        });

    plan.neuron_layout = plan_neuron_layout(
        mreq.cur_M, sg.hidden_size, md.max_ffn,
        md.max_n_heads ? md.max_n_heads : 8u,
        md.max_n_kv_heads ? md.max_n_kv_heads : 1u,
        md.max_head_dim ? md.max_head_dim : 128u,
        md.any_attn_gate,
        /*gdn=*/0u, 0u, 0u,
        /*allocate_gate_up=*/!fused_glu,
        md.any_sep_attn_gate);

    plan.domain_rope_layouts.resize(md.domains.size());
    uint64_t rope_cursor = 0;
    for (size_t d = 0; d < md.domains.size(); ++d) {
        RopeMaskLayout rl = plan_rope_mask_layout(mreq.cur_M, md.domains[d].rotary_dim, mreq.dom_kv_buckets[d]);
        rl.cos_off += rope_cursor;
        rl.sin_off += rope_cursor;
        rl.mask_off += rope_cursor;
        if (rl.kv_rows_off) rl.kv_rows_off += rope_cursor;
        plan.domain_rope_layouts[d] = rl;
        rope_cursor += align_up_sz(static_cast<size_t>(rl.total_bytes), 4096u);
    }
    plan.total_rope_bytes = rope_cursor;
    plan.rope_layout = plan.domain_rope_layouts[0];

    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq,
                      uint32_t& bits, uint16_t& sym_zp, uint32_t& gs) {
        if (t->type == GGML_TYPE_BF16) {
            ow = wbuf->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        BufferContext* tb = nullptr;
        RepackedTensorInfo mi;
        if (!resolve_weight_meta(t, tb, mi)) {
            throw std::runtime_error("cv84x6-tp-md: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        gs = mi.group_size;
    };

    auto make_layer_cfg = [&](size_t i) -> TransformerLayerConfig {
        const auto& l = sg.layers[i];
        const uint32_t d = md.layer_domain[i];
        const auto& dom = md.domains[d];

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf->offset_of(l.ffn_norm_w);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf->offset_of(l.out_scale);

        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, qs.group_size);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp, qs.group_size);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf->offset_of(l.attn_gate_b);
        }
        if (!l.kv_shared) {
            bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, qs.group_size);
            if (!l.k_eq_v) {
                bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, qs.group_size);
            }
        }
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, qs.group_size);
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, qs.group_size);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, qs.group_size);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, qs.group_size);

        if (l.q_norm_w) woff.q_norm_w = wbuf->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf->offset_of(l.wo_b);

        TransformerLayerConfig tcfg;
        tcfg.M = mreq.cur_M;
        tcfg.kv_bucket = mreq.dom_kv_buckets[d];
        tcfg.max_seq = dom.max_seq;
        tcfg.hidden_size = sg.hidden_size;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = l.n_heads;
        tcfg.n_kv_heads = l.n_kv_heads;
        tcfg.head_dim = l.head_dim;
        tcfg.rotary_dim = dom.rotary_dim;
        tcfg.has_rope = l.has_rope;
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.rms_eps = l.attn_norm_eps;
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.has_v_norm = l.has_v_norm;
        tcfg.v_norm_eps = l.v_norm_eps;
        tcfg.k_eq_v = l.k_eq_v;
        tcfg.fa_skip_kv_write = l.kv_shared;
        tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
        tcfg.attn_post_norm_eps = l.attn_post_norm_eps;
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.ffn_post_norm_eps = l.ffn_post_norm_eps;
        tcfg.has_out_scale = (l.out_scale != nullptr);
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);

        tcfg.fa_n_streams = mreq.fa_n_streams;
        tcfg.fa_per_token_kv_write = mreq.per_token_write && !l.kv_shared;
        tcfg.fa_per_stream_kv_read = mreq.per_stream_read;
        tcfg.fa_kv_read_stream_stride = (mreq.use_stride_read && dom.n_kv_streams > 1u) ? dom.kv_stream_bytes : 0ULL;
        tcfg.fa_tag_kv_k_read = MultiDomainRequest::kDomReadTags[d];
        tcfg.fa_tag_kv_v_read = MultiDomainRequest::kDomReadTags[d];
        tcfg.fa_tag_kv_k_write = MultiDomainRequest::kDomSingleWriteTags[d];
        tcfg.fa_tag_kv_v_write = MultiDomainRequest::kDomSingleWriteTags[d];
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tcfg.fa_kv_read_tags[s] = (mreq.per_stream_read && s < 4u)
                                          ? MultiDomainRequest::kDomMsReadTags[d][s]
                                          : MultiDomainRequest::kDomReadTags[d];
            tcfg.fa_kv_write_tags[s] = mreq.per_stream_read
                                           ? ((s < 4u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                       : MultiDomainRequest::kDomSingleWriteTags[d])
                                           : MultiDomainRequest::kDomUnifiedWriteTags[d][s];
        }
        if (!l.kv_shared && d < mreq.dom_write_runs.size()) {
            tcfg.fa_kv_write_runs = mreq.dom_write_runs[d];
        }

        tcfg.use_multi_proj = sc.opt_multi_proj;
        tcfg.use_fused_swiglu = fused_glu;
        tcfg.use_fused_res_norm = sc.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = sc.opt_k_outer;
        tcfg.quant = qs;
        tcfg.neuron = plan.neuron_layout;
        tcfg.rope_mask = plan.domain_rope_layouts[d];
        tcfg.weights = woff;
        tcfg.kv_k_layer_offset = dom.kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = dom.kv_buf->offset_of(l.v_cache);
        return tcfg;
    };

    auto make_head_cfg = [&](bool apply_prev_ffn_post_norm) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(sg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp-md: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = mreq.cur_M;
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

    const size_t n_layers = sg.layers.size();
    const bool do_embd_norm = mreq.include_embd_norm && sg.has_embd_norm;

    if (use_c2c) {
        const int env_chunk_layers = env_int("CV84X6_C2C_PREFILL_CHUNK_LAYERS", 0);
        C2cPrefillChunkPolicy chunk_policy =
            resolve_c2c_prefill_chunk_policy(mreq.cur_M, n_layers, env_chunk_layers);
        const uint32_t ar_elems = mreq.cur_M * sg.hidden_size;
        if (c2c_topo == C2cTopologyKind::QuadCascade && (rank == 0u || rank == 3u) &&
            chunk_policy.max_cdma_cmds > 0u) {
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
        auto adv_msg = [&]() -> uint16_t {
            uint16_t m = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            return m;
        };
        auto flush_seg = [&]() {
            cmd.finalize();
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt.topology());
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };
        if (do_embd_norm) {
            RmsNormConfig en;
            en.M = mreq.cur_M;
            en.hidden = sg.hidden_size;
            en.eps = sg.embd_norm_eps;
            en.has_weight = false;
            en.tag_input = kTagActNeuron;
            en.tag_output = kTagActNeuron;
            en.offset_input = plan.neuron_layout.hidden;
            en.offset_output = plan.neuron_layout.hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = adv_msg();
            emit_rmsnorm_4core(cmd, en);
        }
        auto emit_post_ar_ffn_norm = [&](const TransformerLayerConfig& tc) {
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
            rn.barrier_msg_id = adv_msg();
            emit_rmsnorm_4core(cmd, rn);
        };
        for (size_t i = 0; i < n_layers; ++i) {
            TransformerLayerConfig tcfg = make_layer_cfg(i);
            const bool is_first_in_seg = (seg_layers == 0u);
            tcfg.skip_start_barrier = (!is_first_in_seg) || (i == 0u && do_embd_norm);
            tcfg.fuse_input_res_norm = (i > 0u);
            if (ffn_only) {
                tcfg.skip_post_attn_res_norm = false;
                tcfg.ffn_starts_with_res_norm = false;
                tcfg.skip_end_residual = true;
                tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
                emit_post_ar_ffn_norm(tcfg);
            } else {
                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
                emit_transformer_ffn_4core(cmd, fcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, c2c_topo, kTagActNeuron,
                                              plan.neuron_layout.proj_tmp,
                                              plan.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq);
                emit_post_ar_ffn_norm(fcfg);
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
            plan.c2c_fused_segs.push_back(detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion));
        }
        return plan;
    }

    plan.attn_cmds.resize(n_layers);
    if (!ffn_only) plan.ffn_cmds.resize(n_layers);

    for (size_t i = 0; i < n_layers; ++i) {
        TransformerLayerConfig tcfg = make_layer_cfg(i);
        const bool prev_has_fpn = (i > 0u && sg.layers[i - 1u].ffn_post_norm_w != nullptr);
        if (prev_has_fpn) {
            tcfg.has_prev_ffn_post_norm = true;
            tcfg.prev_ffn_post_norm_eps = (sg.layers[i - 1u].ffn_post_norm_eps > 0.0f)
                                              ? sg.layers[i - 1u].ffn_post_norm_eps
                                              : sg.layers[i - 1u].attn_norm_eps;
            tcfg.weights.prev_ffn_post_norm_w = wbuf->offset_of(sg.layers[i - 1u].ffn_post_norm_w);
        }

        auto maybe_emit_embd_norm = [&](MultiCoreCmdBuffer& c, uint16_t& m) {
            if (i != 0u || !do_embd_norm) return false;
            RmsNormConfig en;
            en.M = mreq.cur_M;
            en.hidden = sg.hidden_size;
            en.eps = sg.embd_norm_eps;
            en.has_weight = false;
            en.tag_input = kTagActNeuron;
            en.tag_output = kTagActNeuron;
            en.offset_input = plan.neuron_layout.hidden;
            en.offset_output = plan.neuron_layout.hidden;
            en.emit_end_barrier = true;
            en.barrier_msg_id = m;
            m = static_cast<uint16_t>(0x18 + ((m - 0x18 + 1) & 0x3F));
            emit_rmsnorm_4core(c, en);
            return true;
        };

        if (ffn_only) {
            MultiCoreCmdBuffer cmd(rt.topology());
            uint16_t msg = 0x18;
            const bool did_en = maybe_emit_embd_norm(cmd, msg);
            tcfg.skip_start_barrier = did_en;
            tcfg.fuse_input_res_norm = (i > 0u);
            tcfg.skip_post_attn_res_norm = false;
            tcfg.ffn_starts_with_res_norm = false;
            tcfg.skip_end_residual = true;
            tcfg.defer_ffn_post_norm = tcfg.has_ffn_post_norm;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_transformer_ffn_4core(cmd, tcfg, msg);
            cmd.finalize();
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, cmd, sc.opt_mmap_ion);
        } else {
            MultiCoreCmdBuffer acmd(rt.topology());
            uint16_t msg = 0x18;
            const bool did_en = maybe_emit_embd_norm(acmd, msg);
            TransformerLayerConfig acfg = tcfg;
            acfg.skip_start_barrier = did_en;
            acfg.fuse_input_res_norm = (i > 0u);
            acfg.skip_post_attn_res_norm = true;
            emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
            acmd.finalize();
            plan.attn_cmds[i] = detail::StaticProgram::upload(rt, acmd, sc.opt_mmap_ion);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = false;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            fcfg.defer_ffn_post_norm = fcfg.has_ffn_post_norm;
            MultiCoreCmdBuffer fcmd(rt.topology());
            msg = 0x18;
            emit_transformer_ffn_4core(fcmd, fcfg, msg);
            fcmd.finalize();
            plan.ffn_cmds[i] = detail::StaticProgram::upload(rt, fcmd, sc.opt_mmap_ion);
        }
    }

    if (plan.includes_head) {
        OutputHeadConfig hc = make_head_cfg(/*apply_prev_ffn_post_norm=*/true);
        MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        plan.head_cmd = detail::StaticProgram::upload(rt, hcmd, sc.opt_mmap_ion);
    }
    return plan;
}

ggml_status execute_tp_multidomain(BackendContext& ctx,
                                   MultiDeviceGroup& group,
                                   const MatchedLlmGraph& g,
                                   const std::vector<MatchedLlmGraph>& rank_g,
                                   bool ffn_only) {
    if (g.has_gated_ple || g.prune_ids != nullptr || g.inp_prune_keep != nullptr) {
        return GGML_STATUS_FAILED;
    }
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;

    auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    std::vector<std::unique_ptr<MultiDomainRequest>> rs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        if (!rt) return GGML_STATUS_FAILED;
        BufferContext* wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
        if (!wbuf) return GGML_STATUS_FAILED;
        auto req = std::make_unique<MultiDomainRequest>(MultiDomainRequest{sc, rg, rt, wbuf});
        const bool saved_stage_in = sc.use_stage_in_ion;
        if (r > 0u) sc.use_stage_in_ion = true;
        const bool ok = req->discover() && req->prepare_masks() && req->stage_inputs();
        sc.use_stage_in_ion = saved_stage_in;
        if (!ok) return GGML_STATUS_FAILED;
        rs[r] = std::move(req);
    }
    ctx.begin_logits_generation();

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    auto& md0 = *rs[0];
    const size_t n_layers = g.layers.size();

    auto write_hidden_to_rank = [&](size_t r, IonBuffer& neu_ion, uint64_t hidden_off,
                                    const std::vector<uint32_t>& tok_list) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        std::vector<int32_t> gids;
        if (md0.input.use_fused_get_rows) {
            gids.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) gids[i] = md0.input.tok_ids_ptr[tok_list[i]];
        }
        uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(neu_ion.map()) : nullptr;
        if (mapped) {
            auto* dst = reinterpret_cast<uint16_t*>(mapped + hidden_off);
            if (md0.input.use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, md0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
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
            if (md0.input.use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, md0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(tmp.data() + static_cast<size_t>(i) * g.hidden_size,
                                sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            neu_ion.upload(tmp.data(), bytes, hidden_off);
        }
    };

    auto fill_rank_rope_mask = [&](size_t r, const TpDenseRankPlan& pl, const int32_t* pos_ptr,
                                   const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                   const std::vector<uint32_t>& dom_buckets) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& md = *rs[r];
        auto fill_into = [&](uint8_t* base_buf) {
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                const auto& rl = pl.domain_rope_layouts[d];
                auto* cos_p = reinterpret_cast<float*>(base_buf + rl.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base_buf + rl.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base_buf + rl.mask_off);
                if (dom.has_rope) {
                    compute_ggml_rope_cos_sin_fast(dom.rope_table, pos_ptr, cur_M, cos_p, sin_p);
                }
                const int64_t* ki_ptr = dom.k_idxs.empty() ? nullptr : dom.k_idxs.data();
                const uint16_t* mf16 = dom.has_full_mask ? dom.full_mask_f16.data() : nullptr;
                const int32_t* kvr = dom.has_full_kv_rows ? dom.full_kv_rows.data() : nullptr;
                const detail::AttentionMask mv(ki_ptr, mf16, kvr, dom.max_seq, dom.full_mask_cols,
                                               g.M, dom.full_kv_rows_slices);
                const uint32_t bkt = dom_buckets[d];
                if (cur_M >= 64u && bkt >= 256u) {
                    g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                        for (size_t i = mb; i < me; ++i) {
                            mv.fill(tok_list[i], bkt, mask_p + i * bkt);
                        }
                    });
                } else {
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        mv.fill(tok_list[i], bkt, mask_p + static_cast<size_t>(i) * bkt);
                    }
                }
            }
        };
        uint8_t* m_rope = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_into(m_rope);
            sc.rope_mask_ion.flush(0, pl.total_rope_bytes);
        } else {
            sc.host_rope_buf.resize(pl.total_rope_bytes);
            fill_into(sc.host_rope_buf.data());
            sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.total_rope_bytes, 0);
        }
        sc.last_mask_kv_bucket = 0;
    };

    bool all_write_shifts_aligned = true;
    for (const auto& dom : md0.domains) {
        if (!dom.has_owner) continue;
        for (uint32_t m = 0; m < g.M; ++m) {
            const uint32_t strm = static_cast<uint32_t>(dom.k_idxs[m] / dom.max_seq);
            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[m] % dom.max_seq);
            const uint64_t ws = static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
            if ((ws & 255ULL) != 0ULL) all_write_shifts_aligned = false;
        }
    }
    bool decode_streams_identity = !md0.all_unified_kv && (md0.graph_fa_streams == g.M) &&
                                   (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams);
    if (decode_streams_identity) {
        for (const auto& dom : md0.domains) {
            if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
            for (uint32_t s = 0; s < g.M; ++s) {
                if (static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) != s) {
                    decode_streams_identity = false;
                    break;
                }
            }
            if (!decode_streams_identity) break;
        }
    }

    const bool eligible_md_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (md0.all_unified_kv || (md0.graph_fa_streams == g.M && (decode_streams_identity || g.M <= 4u))) &&
        all_write_shifts_aligned &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && md0.outids_identity;

    const bool include_embd_norm = g.has_embd_norm && md0.input.use_fused_get_rows;

    // ========================================================================
    // Path 1: Multi-Domain Dense TP=N Decode (M = 1..8)
    // ========================================================================
    if (eligible_md_decode) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        const auto dom_bkts = md0.compute_dom_buckets(all_toks, false, /*use_256_align=*/false);
        const bool use_stride_read = !md0.all_unified_kv && decode_streams_identity;
        const bool per_stream_read = !md0.all_unified_kv && !use_stride_read;
        const bool per_token_write = (g.M > 1u);
        const bool use_c2c = group.c2c_allreduce_ready();

        uint64_t plan_key = g.structural_hash ^ 0x54504D44ULL;
        plan_key ^= (static_cast<uint64_t>(g.M) << 32);
        plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
        plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
        plan_key ^= (static_cast<uint64_t>(use_stride_read ? 1u : 0u) << 50);
        plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 51);
        plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 52);
        plan_key ^= (static_cast<uint64_t>(use_c2c ? 1u : 0u) << 53);
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
        }

        std::vector<TpDenseRankPlan>* plans = nullptr;
        auto it = cache.dense_plans.find(plan_key);
        if (it != cache.dense_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.dense_plans.size() >= MultiTpCache::kMaxPlans && !cache.dense_lru.empty()) {
                uint64_t ev = cache.dense_lru.front();
                cache.dense_lru.pop_front();
                cache.dense_plans.erase(ev);
            }
            std::vector<TpDenseRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                MultiDomainPlanReq mreq;
                mreq.layer_begin = 0;
                mreq.layer_end = n_layers;
                mreq.cur_M = g.M;
                mreq.fa_n_streams = g.M;
                mreq.per_token_write = per_token_write;
                mreq.per_stream_read = per_stream_read;
                mreq.use_stride_read = use_stride_read;
                mreq.include_embd_norm = include_embd_norm;
                mreq.include_ple_prologue = false;
                mreq.include_head = true;
                mreq.dom_kv_buckets = dom_bkts;
                built[r] = build_tp_multidomain_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r]->rt, *rs[r],
                                                          mreq, ffn_only, use_c2c, n_ranks,
                                                          static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind);
            });
            auto ins = cache.dense_plans.emplace(plan_key, std::move(built));
            cache.dense_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, pl.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            if (pl.includes_head) {
                sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t),
                              BackendContext::ScratchPolicy::AttentionOnly);
            }
            write_hidden_to_rank(r, sc.neuron_ion, pl.neuron_layout.hidden, all_toks);
            fill_rank_rope_mask(r, pl, sc.host_pos_buf.data(), all_toks, g.M, dom_bkts);
        });

        auto make_md_decode_req = [&](size_t r, bool with_logits) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                if (per_stream_read) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq) : s;
                        const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                        req.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                        if (dom.has_owner) {
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                            const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            req.inputs.push_back({wb, make_tagged_addr(MultiDomainRequest::kDomMsWriteTags[d][s], 0), 0});
                        }
                    }
                } else {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        if (per_token_write) {
                            for (uint32_t s = 0; s < g.M; ++s) {
                                const uint32_t strm = (dom.n_kv_streams > 1u)
                                                          ? static_cast<uint32_t>(dom.k_idxs[s] / dom.max_seq)
                                                          : 0u;
                                const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[s] % dom.max_seq);
                                const uint64_t wb = dom.kv_buf->base_addr +
                                                    static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                    static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                                req.inputs.push_back({wb, make_tagged_addr(MultiDomainRequest::kDomUnifiedWriteTags[d][s], 0), 0});
                            }
                        } else {
                            const uint32_t strm = (dom.n_kv_streams > 1u)
                                                      ? static_cast<uint32_t>(dom.k_idxs[0] / dom.max_seq)
                                                      : 0u;
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[0] % dom.max_seq);
                            const uint64_t wb = dom.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            req.inputs.push_back({wb, make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                        }
                    }
                }
            }
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (with_logits) {
                req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            }
            return req;
        };

        if (prof) cache.prof.dec_prep_us += us_since(tp_prep0);

        if ((*plans)[0].c2c_fused) {
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req = make_md_decode_req(r, (*plans)[r].includes_head);
                req.sccl = group.sccl_info(r);
                (*plans)[r].c2c_fused_segs[0].fill_request(req);
                rs[r]->rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r]->rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }
            if ((*plans)[0].includes_head) {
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

        // C2C=0 path: per-layer Attn + AR + FFN + AR + Head
        std::vector<IonBuffer*> ar_bufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

        for (size_t i = 0; i < n_layers; ++i) {
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req = make_md_decode_req(r, false);
                (*plans)[r].attn_cmds[i].fill_request(req);
                rs[r]->rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            if (prof) {
                cache.prof.dec_npu_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) {
                if (ffn_only) cache.prof.dec_ar_ffn_us += us_since(t0);
                else {
                    cache.prof.dec_ar_attn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }
            }
            if (!ffn_only) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req;
                    req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    (*plans)[r].ffn_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                if (prof) {
                    cache.prof.dec_npu_ffn_us += us_since(t0);
                    t0 = std::chrono::steady_clock::now();
                }
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
            }
        }

        auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if ((*plans)[0].includes_head) {
            for (size_t r = 0; r < n_ranks; ++r) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.outputs.push_back({ctx.multi_sub_ctxs[r]->logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                (*plans)[r].head_cmd.fill_request(req);
                rs[r]->rt->launch_async(req);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            if (prof) {
                cache.prof.dec_npu_head_us += us_since(th0);
                th0 = std::chrono::steady_clock::now();
            }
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

    // ========================================================================
    // Path 2: Multi-Domain Dense TP=N Prefill (M > 8)
    // ========================================================================
    const bool unified = md0.all_unified_kv;
    bool prefill_use_stride_read = false;
    if (!unified) {
        if ((g.M % md0.graph_fa_streams) != 0) return GGML_STATUS_FAILED;
        const uint32_t tps_chk = g.M / md0.graph_fa_streams;
        bool streams_id = (md0.graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
        if (streams_id) {
            for (const auto& dom : md0.domains) {
                if (dom.n_kv_streams <= 1u || !dom.has_owner) continue;
                for (uint32_t s = 0; s < md0.graph_fa_streams; ++s) {
                    if (static_cast<uint32_t>(dom.k_idxs[s * tps_chk] / dom.max_seq) != s) {
                        streams_id = false;
                        break;
                    }
                }
                if (!streams_id) break;
            }
        }
        prefill_use_stride_read = streams_id;
        if (!prefill_use_stride_read && md0.graph_fa_streams > 4u) return GGML_STATUS_FAILED;
    }

    const bool use_c2c_pp = group.c2c_allreduce_ready();
    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    // If C2C=0 and final layer has ffn_post_norm, read its F32 weight once for CPU post-AR norm before final add.
    std::vector<float> last_fpn_w;
    float last_fpn_eps = 1e-6f;
    if (!use_c2c_pp && !rank_g[0].layers.empty() && rank_g[0].layers.back().ffn_post_norm_w != nullptr) {
        const auto& last_l = rank_g[0].layers.back();
        last_fpn_w.resize(g.hidden_size);
        md0.wbuf0->read_raw(md0.wbuf0->offset_of(last_l.ffn_post_norm_w), last_fpn_w.data(),
                            g.hidden_size * sizeof(float));
        last_fpn_eps = (last_l.ffn_post_norm_eps > 0.0f) ? last_l.ffn_post_norm_eps : last_l.attn_norm_eps;
    }

    const uint32_t chunk_cap = unified ? 256u : std::max<uint32_t>(1u, 256u / md0.graph_fa_streams);
    const uint32_t total_steps = unified ? g.M : (g.M / md0.graph_fa_streams);
    const uint32_t streams = unified ? 1u : md0.graph_fa_streams;

    // Shared domain buckets across all tokens when unified (maximizes plan cache hits!)
    std::vector<uint32_t> shared_dom_bkts;
    if (unified) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t i = 0; i < g.M; ++i) all_toks[i] = i;
        shared_dom_bkts = md0.compute_dom_buckets(all_toks, false, /*use_256_align=*/true);
    }

    if (prof) cache.prof.pp_prep_us += us_since(tp_prep0);
    auto tp_comp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    for (uint32_t c0 = 0; c0 < total_steps; c0 += chunk_cap) {
        const uint32_t cur_tps = std::min(chunk_cap, total_steps - c0);
        const uint32_t cur_M = unified ? cur_tps : (streams * cur_tps);
        std::vector<uint32_t> tok_list;
        tok_list.reserve(cur_M);
        if (unified) {
            for (uint32_t i = 0; i < cur_M; ++i) tok_list.push_back(c0 + i);
        } else {
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) tok_list.push_back(s * total_steps + c0 + i);
            }
        }

        const auto dom_bkts = unified ? shared_dom_bkts
                                      : md0.compute_dom_buckets(tok_list, false, /*use_256_align=*/false);
        std::vector<std::vector<KvWriteRun>> dom_runs(md0.domains.size());
        bool all_single_contig = unified;
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            if (!md0.domains[d].has_owner) continue;
            if (unified) {
                auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
                const uint64_t ws0 = runs.empty() ? 0ULL : (runs[0].cell_offset * md0.domains[d].head_dim * 2ULL);
                if (!(runs.size() == 1u && (ws0 & 255ULL) == 0ULL)) {
                    all_single_contig = false;
                    dom_runs[d] = std::move(runs);
                }
            }
        }
        if (unified && !all_single_contig) {
            for (size_t d = 0; d < md0.domains.size(); ++d) {
                if (!md0.domains[d].has_owner || !dom_runs[d].empty()) continue;
                dom_runs[d] = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                    return md0.domains[d].k_idxs[tok_list[i]];
                });
            }
        }

        uint64_t plan_key = g.structural_hash ^ 0x54504D50ULL;
        plan_key ^= (static_cast<uint64_t>(cur_M) << 32) ^ (static_cast<uint64_t>(unified ? 0u : streams) << 44);
        plan_key ^= (static_cast<uint64_t>(prefill_use_stride_read ? 1u : 0u) << 52);
        plan_key ^= (static_cast<uint64_t>(include_embd_norm ? 1u : 0u) << 53);
        plan_key ^= (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 54);
        plan_key ^= (static_cast<uint64_t>(use_c2c_pp ? 1u : 0u) << 55);
        for (size_t d = 0; d < md0.domains.size(); ++d) {
            plan_key = (plan_key ^ dom_bkts[d]) * 0x9e3779b97f4a7c15ULL;
            for (const auto& r : dom_runs[d]) {
                plan_key = (plan_key ^ (static_cast<uint64_t>(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        std::vector<TpDenseRankPlan> temp_plans;
        std::vector<TpDenseRankPlan>* plans = nullptr;
        const bool use_cache = (all_single_contig && cur_tps == chunk_cap);
        if (use_cache) {
            auto it = cache.dense_plans.find(plan_key);
            if (it != cache.dense_plans.end()) {
                plans = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (cache.dense_plans.size() >= MultiTpCache::kMaxPlans && !cache.dense_lru.empty()) {
                    uint64_t ev = cache.dense_lru.front();
                    cache.dense_lru.pop_front();
                    cache.dense_plans.erase(ev);
                }
                std::vector<TpDenseRankPlan> built(n_ranks);
                group.parallel_run([&](size_t r) {
                    MultiDomainPlanReq mreq;
                    mreq.layer_begin = 0;
                    mreq.layer_end = n_layers;
                    mreq.cur_M = cur_M;
                    mreq.fa_n_streams = unified ? 1u : streams;
                    mreq.per_token_write = (!unified && streams > 1u);
                    mreq.per_stream_read = (!unified && !prefill_use_stride_read);
                    mreq.use_stride_read = (!unified && prefill_use_stride_read);
                    mreq.include_embd_norm = include_embd_norm;
                    mreq.include_ple_prologue = false;
                    mreq.include_head = false;
                    mreq.dom_kv_buckets = dom_bkts;
                    mreq.dom_write_runs = dom_runs;
                    built[r] = build_tp_multidomain_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r]->rt, *rs[r],
                                                              mreq, ffn_only, use_c2c_pp, n_ranks,
                                                              static_cast<uint32_t>(r),
                                                              group.c2c_status().topology_kind);
                });
                auto ins = cache.dense_plans.emplace(plan_key, std::move(built));
                cache.dense_lru.push_back(plan_key);
                plans = &ins.first->second;
            }
        } else {
            ctx.stats.plan_cache_misses++;
            temp_plans.resize(n_ranks);
            group.parallel_run([&](size_t r) {
                MultiDomainPlanReq mreq;
                mreq.layer_begin = 0;
                mreq.layer_end = n_layers;
                mreq.cur_M = cur_M;
                mreq.fa_n_streams = unified ? 1u : streams;
                mreq.per_token_write = (!unified && streams > 1u);
                mreq.per_stream_read = (!unified && !prefill_use_stride_read);
                mreq.use_stride_read = (!unified && prefill_use_stride_read);
                mreq.include_embd_norm = include_embd_norm;
                mreq.include_ple_prologue = false;
                mreq.include_head = false;
                mreq.dom_kv_buckets = dom_bkts;
                mreq.dom_write_runs = dom_runs;
                temp_plans[r] = build_tp_multidomain_rank_plan(*ctx.multi_sub_ctxs[r], *rs[r]->rt, *rs[r],
                                                               mreq, ffn_only, use_c2c_pp, n_ranks,
                                                               static_cast<uint32_t>(r),
                                                               group.c2c_status().topology_kind);
            });
            plans = &temp_plans;
        }

        std::vector<int32_t> chunk_pos(md0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            const uint32_t m = tok_list[idx];
            if (!md0.mrope_used) chunk_pos[idx] = sc0.host_pos_buf[m];
            else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + idx] = sc0.host_pos_buf[ax * g.M + m];
            }
        }

        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.neuron_layout.total_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            sc.ensure_ion(sc.rope_mask_ion, pl.total_rope_bytes, BackendContext::ScratchPolicy::AttentionOnly);
            write_hidden_to_rank(r, sc.neuron_ion, pl.neuron_layout.hidden, tok_list);
            fill_rank_rope_mask(r, pl, chunk_pos.data(), tok_list, cur_M, dom_bkts);
        });

        auto make_md_pp_req = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& md = *rs[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (size_t d = 0; d < md.domains.size(); ++d) {
                const auto& dom = md.domains[d];
                if (!unified && prefill_use_stride_read) {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        for (uint32_t s = 0; s < streams; ++s) {
                            const uint32_t t0 = s * total_steps + c0;
                            const uint32_t strm = (dom.n_kv_streams > 1u)
                                                      ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq)
                                                      : 0u;
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = dom.kv_buf->base_addr +
                                                static_cast<uint64_t>(strm) * dom.kv_stream_bytes +
                                                static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomUnifiedWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else if (!unified) {
                    for (uint32_t s = 0; s < streams; ++s) {
                        const uint32_t t0 = s * total_steps + c0;
                        const uint32_t strm = dom.has_owner ? static_cast<uint32_t>(dom.k_idxs[t0] / dom.max_seq) : s;
                        const uint64_t rb = dom.kv_buf->base_addr + static_cast<uint64_t>(strm) * dom.kv_stream_bytes;
                        req.inputs.push_back({rb, make_tagged_addr(MultiDomainRequest::kDomMsReadTags[d][s], 0), 0});
                        if (dom.has_owner) {
                            const uint32_t loc = static_cast<uint32_t>(dom.k_idxs[t0] % dom.max_seq);
                            const uint64_t wb = rb + static_cast<uint64_t>(loc) * dom.head_dim * 2ULL;
                            const uint8_t wtag = (streams > 1u) ? MultiDomainRequest::kDomMsWriteTags[d][s]
                                                                : MultiDomainRequest::kDomSingleWriteTags[d];
                            req.inputs.push_back({wb, make_tagged_addr(wtag, 0), 0});
                        }
                    }
                } else {
                    req.inputs.push_back({dom.kv_buf->base_addr, make_tagged_addr(MultiDomainRequest::kDomReadTags[d], 0), 0});
                    if (dom.has_owner) {
                        const uint64_t w_shift = all_single_contig
                                                     ? (static_cast<uint64_t>(dom.k_idxs[tok_list[0]] % dom.max_seq) * dom.head_dim * 2ULL)
                                                     : 0ULL;
                        req.inputs.push_back({dom.kv_buf->base_addr + w_shift,
                                              make_tagged_addr(MultiDomainRequest::kDomSingleWriteTags[d], 0), 0});
                    }
                }
            }
            req.inputs.push_back({md.wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            return req;
        };

        if (use_c2c_pp) {
            const size_t n_segs = (*plans)[0].c2c_fused_segs.size();
            for (size_t r = 1; r < n_ranks; ++r) {
                if ((*plans)[r].c2c_fused_segs.size() != n_segs) {
                    return GGML_STATUS_FAILED;
                }
            }
            std::vector<MultiFullnetRequest> base_reqs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                base_reqs[r] = make_md_pp_req(r);
                base_reqs[r].sccl = group.sccl_info(r);
            }
            for (size_t seg = 0; seg < n_segs; ++seg) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = base_reqs[r];
                    (*plans)[r].c2c_fused_segs[seg].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
            }
        } else {
            std::vector<IonBuffer*> ar_bufs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
            const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
            const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;
            for (size_t i = 0; i < n_layers; ++i) {
                for (size_t r = 0; r < n_ranks; ++r) {
                    MultiFullnetRequest req = make_md_pp_req(r);
                    (*plans)[r].attn_cmds[i].fill_request(req);
                    rs[r]->rt->launch_async(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                }
                for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                if (!ffn_only) {
                    for (size_t r = 0; r < n_ranks; ++r) {
                        MultiFullnetRequest req;
                        req.inputs.push_back({ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        req.inputs.push_back({rs[r]->wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        (*plans)[r].ffn_cmds[i].fill_request(req);
                        rs[r]->rt->launch_async(req);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                    for (size_t r = 0; r < n_ranks; ++r) rs[r]->rt->sync();
                    allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                }
            }
        }

        // Collect final rows (hidden + [optional CPU ffn_post_norm on C2C=0] proj_tmp) from rank 0
        const auto& nl0 = (*plans)[0].neuron_layout;
        const size_t row_elems = g.hidden_size;
        const size_t row_bytes = row_elems * sizeof(uint16_t);
        const uint8_t* mapped = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(sc0.neuron_ion.map()) : nullptr;
        std::vector<uint16_t> p_tmp(row_elems);
        auto copy_add_row = [&](uint32_t local_idx, uint32_t dst_row) {
            uint16_t* dst = ctx.pending_hidden_bf16.data() + static_cast<size_t>(dst_row) * row_elems;
            const size_t hoff = static_cast<size_t>(nl0.hidden) + static_cast<size_t>(local_idx) * row_bytes;
            const size_t poff = static_cast<size_t>(nl0.proj_tmp) + static_cast<size_t>(local_idx) * row_bytes;
            if (mapped) {
                sc0.neuron_ion.invalidate(hoff, row_bytes);
                sc0.neuron_ion.invalidate(poff, row_bytes);
                std::memcpy(dst, mapped + hoff, row_bytes);
                std::memcpy(p_tmp.data(), mapped + poff, row_bytes);
            } else {
                sc0.neuron_ion.download(dst, row_bytes, hoff);
                sc0.neuron_ion.download(p_tmp.data(), row_bytes, poff);
            }
            if (!last_fpn_w.empty()) {
                apply_bf16_rmsnorm_inplace(p_tmp.data(), last_fpn_w.data(), row_elems, last_fpn_eps);
            }
            bf16_add_inplace(dst, p_tmp.data(), row_elems);
        };
        if (want_all) {
            for (uint32_t i = 0; i < cur_M; ++i) copy_add_row(i, tok_list[i]);
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs && oi < sc0.host_outids_buf.size(); ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == target) {
                        copy_add_row(i, oi);
                        break;
                    }
                }
            }
        }
    }

    if (prof) cache.prof.pp_compute_us += us_since(tp_comp0);
    auto tp_h0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r]->wbuf0;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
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

ggml_status execute_multi_tp_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    if (!ctx.ensure_multi_sub_ctxs()) return GGML_STATUS_FAILED;
    MultiDeviceGroup* group = ctx.dev_ctx->ensure_multi_group();
    if (!group) return GGML_STATUS_FAILED;

    BufferContext* wbuf_virt = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf_virt || !wbuf_virt->multi) return GGML_STATUS_FAILED;
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (n_ranks < 2u) return GGML_STATUS_FAILED;

    const bool force_host = force_host_xfer_env();
    ctx.multi_link.set_force_host_xfer(force_host);
    if (force_host && group->c2c_allreduce_ready()) {
        group->refresh_c2c_topology(true);
    }
    const bool ffn_only = wbuf_virt->multi->tp_ffn_only;

    auto tp_rm0 = (env_int("CV84X6_TP_PROFILE", 0) >= 2 && g.M == 1u)
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
    auto& tp_cache = ensure_tp_cache(ctx);
    const void* fa_k_data = nullptr;
    const void* fa_k_buf = nullptr;
    const void* gdn_s_data = nullptr;
    const void* gdn_s_buf = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !fa_k_data && l.k_cache) {
            fa_k_data = l.k_cache->data;
            fa_k_buf = l.k_cache->buffer;
        }
        if (l.is_gdn && !gdn_s_data && l.gdn_ssm_states_all) {
            gdn_s_data = l.gdn_ssm_states_all->data;
            gdn_s_buf = l.gdn_ssm_states_all->buffer;
        }
        if (fa_k_data && gdn_s_data) break;
    }
    auto& gc = tp_cache.graph_cache;
    const bool graph_cache_hit =
        !env_flag("CV84X6_NO_TP_GRAPH_CACHE") &&
        gc.rank_g.size() == n_ranks &&
        gc.structural_hash == g.structural_hash &&
        gc.wbuf_virt == wbuf_virt &&
        gc.attn_norm0_data == g.layers[0].attn_norm_w->data &&
        gc.first_fa_k_data == fa_k_data &&
        gc.first_fa_k_buf == fa_k_buf &&
        gc.first_gdn_s_data == gdn_s_data &&
        gc.first_gdn_s_buf == gdn_s_buf &&
        gc.lm_head_data == (g.lm_head_w ? g.lm_head_w->data : nullptr) &&
        gc.n_layers == g.layers.size() &&
        gc.ffn_only == ffn_only &&
        gc.has_lm_head == g.has_lm_head &&
        gc.has_output_norm == g.has_output_norm &&
        gc.has_fused_get_rows == g.has_fused_get_rows;
    if (graph_cache_hit) {
        // Refresh all per-step dynamic runtime fields (zero placement hash lookups!)
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& rg = gc.rank_g[r];
            rg.M = g.M;
            rg.n_outputs = g.n_outputs;
            rg.has_fused_get_rows = g.has_fused_get_rows;
            rg.input_embd = g.input_embd;
            rg.tok_embd_weight = g.tok_embd_weight;
            rg.tok_embd_ids = g.tok_embd_ids;
            rg.tok_embd_scale = g.tok_embd_scale;
            rg.inp_out_ids = g.inp_out_ids;
            rg.prune_ids = g.prune_ids;
            rg.inp_prune_keep = g.inp_prune_keep;
            rg.prune_before_layer = g.prune_before_layer;
            rg.post_prune_M = g.post_prune_M;
            rg.crop_before_last_ffn = g.crop_before_last_ffn;
            rg.ple_rows_ids = g.ple_rows_ids;
            rg.gated_ple_tok_embd_ids = g.gated_ple_tok_embd_ids;
            rg.has_output_norm = g.has_output_norm;
            rg.has_lm_head = g.has_lm_head;
            rg.embedding_output = g.embedding_output;
            rg.logits_tensor = g.logits_tensor;
            rg.sampled_rows = g.sampled_rows;
            rg.sampling_tail = g.sampling_tail;
            rg.h_nextn_tensor = g.h_nextn_tensor;
            rg.h_nextn_dev = g.h_nextn_dev;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& sl = g.layers[i];
                auto& dl = rg.layers[i];
                dl.k_cache_view = sl.k_cache_view;
                dl.k_idxs = sl.k_idxs;
                dl.v_idxs = sl.v_idxs;
                dl.kq_mask = sl.kq_mask;
                dl.kv_rows = sl.kv_rows;
                dl.fa_n_streams = sl.fa_n_streams;
                dl.fa_n_tps = sl.fa_n_tps;
                dl.rope = sl.rope;
                dl.gdn_rs_head = sl.gdn_rs_head;
                dl.gdn_rs_zero = sl.gdn_rs_zero;
                dl.gdn_s_copy = sl.gdn_s_copy;
                dl.gdn_rs_in_place = sl.gdn_rs_in_place;
                dl.gdn_n_seqs = sl.gdn_n_seqs;
                dl.gdn_n_seq_tokens = sl.gdn_n_seq_tokens;
                dl.gdn_is_replay = sl.gdn_is_replay;
                dl.gdn_replay_keep = sl.gdn_replay_keep;
                dl.gdn_replay_n_pend = sl.gdn_replay_n_pend;
                dl.gdn_rep_n = sl.gdn_rep_n;
                dl.gdn_rep_cols = sl.gdn_rep_cols;
                if (dl.qsa.active) {
                    dl.qsa.idx_k_idxs = sl.qsa.idx_k_idxs;
                    dl.qsa.pool_cells = sl.qsa.pool_cells;
                    dl.qsa.pool_idxs = sl.qsa.pool_idxs;
                    dl.qsa.pool_mask = sl.qsa.pool_mask;
                    dl.qsa.tail_idxs = sl.qsa.tail_idxs;
                    dl.qsa.new_pool_idxs = sl.qsa.new_pool_idxs;
                    dl.qsa.new_pool_rep = sl.qsa.new_pool_rep;
                    dl.qsa.new_pool_pos = sl.qsa.new_pool_pos;
                    dl.qsa.rope = sl.qsa.rope;
                }
                dl.layer_out = sl.layer_out;
            }
        }
    } else {
        gc = TpCachedGraphEntry{};
        gc.structural_hash = g.structural_hash;
        gc.wbuf_virt = wbuf_virt;
        gc.attn_norm0_data = g.layers[0].attn_norm_w->data;
        gc.first_fa_k_data = fa_k_data;
        gc.first_fa_k_buf = fa_k_buf;
        gc.first_gdn_s_data = gdn_s_data;
        gc.first_gdn_s_buf = gdn_s_buf;
        gc.lm_head_data = g.lm_head_w ? g.lm_head_w->data : nullptr;
        gc.n_layers = g.layers.size();
        gc.ffn_only = ffn_only;
        gc.has_lm_head = g.has_lm_head;
        gc.has_output_norm = g.has_output_norm;
        gc.has_fused_get_rows = g.has_fused_get_rows;
        gc.rank_g.resize(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            gc.rank_g[r] = remap_matched_graph_for_rank(
                g, r, 0, g.layers.size(), /*include_head=*/true, 0x54504558ULL);
        }
    }
    if (env_int("CV84X6_TP_PROFILE", 0) >= 2 && g.M == 1u) {
        tp_cache.remap_last_us += us_since(tp_rm0);
    }
    const auto& rank_g = gc.rank_g;

    if (g.has_hc) {
        return execute_tp_hc(ctx, *group, g, rank_g, ffn_only);
    }
    if (g.has_moe) {
        return execute_tp_moe(ctx, *group, g, rank_g, ffn_only);
    }
    if (is_multidomain_llm(g)) {
        return execute_tp_multidomain(ctx, *group, g, rank_g, ffn_only);
    }
    return execute_tp_dense(ctx, *group, g, rank_g, ffn_only);
}

} // namespace cv84x6::backend
