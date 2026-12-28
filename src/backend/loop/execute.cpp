#include "execute.hpp"

#include "backend/buffer.hpp"
#include "backend/conversion.hpp"
#include "backend/sequence.hpp"
#include "backend/tensor.hpp"
#include "backend/weight_tags.hpp"
#include "cv84x6/jit_loop.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "command_buffer.hpp"
#include "recurrent_move.hpp"
#include "weight_key.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

namespace {

constexpr uint8_t kTagRouter = 11u;
constexpr uint8_t kTagAux = 13u;
constexpr uint8_t kTagConvState = 14u;
constexpr std::array<uint8_t, 4> kKvReadTags = {5u, 6u, 7u, 8u};
constexpr std::array<uint8_t, 4> kKvWriteTags = {16u, 17u, 18u, 19u};

constexpr uint32_t kDecodeVisitsPerSegment = 12u; // Keeps cmd_id_dep well below 20-bit HW limit even on 1-core

struct KvTagTable {
    std::vector<BufferContext*> read_bufs;

    bool register_read(BufferContext* b, uint8_t& out_tag) {
        if (!b) return false;
        for (size_t i = 0; i < read_bufs.size(); ++i) {
            if (read_bufs[i] == b) {
                out_tag = kKvReadTags[i];
                return true;
            }
        }
        if (read_bufs.size() >= kKvReadTags.size()) return false;
        out_tag = kKvReadTags[read_bufs.size()];
        read_bufs.push_back(b);
        return true;
    }
};

} // namespace

// Model-scoped auxiliary ION pack and host scalars.

struct LoopSharedPlanCache {
    detail::BoundedCache<BackendContext::SparseKey, detail::StaticProgram, BackendContext::ShapeHash>
        plans{256, 256u << 20};
    LoopCommandBuffer commands;
};

struct LoopCtrlAux {
    uint64_t down_cur_bf16_off = 0; // [rank, H] BF16
    uint64_t down_msg_bf16_off = 0; // [rank, H] BF16
    uint64_t gain_bf16_off = 0;     // [H, rank] BF16
    uint64_t forget_bf16_off = 0;   // [H, rank] BF16
};

struct LoopVisitAux {
    uint64_t attn_res_q_off = 0;
    uint64_t ffn_res_q_off = 0;
    uint64_t loop_msg_q_off = 0;
    std::array<LoopCtrlAux, 4> ctrl = {};

    uint64_t q_clip_off = 0;
    uint64_t rel_clip_off = 0;
    uint64_t rel_bias_bf16_off = 0; // [rel_extent + 1, n_rel] BF16 (last row zero)
    uint64_t sink_proj_bf16_off = 0; // [align16(n_heads), H] BF16
    uint32_t sink_proj_n_pad = 0;

    uint64_t k_conv_w_off = 0;       // Time-major [K, kv_dim] F32
    uint64_t v_conv_w_off = 0;       // Time-major [K, kv_dim] F32
    uint64_t attn_post_conv_off = 0; // Time-major [K, H] F32
    uint64_t ffn_post_conv_off = 0;  // Time-major [K, H] F32
    uint64_t k_conv_proj_bf16_off = 0;
    uint64_t v_conv_proj_bf16_off = 0;

    uint64_t router_bf16_off = 0;    // [n_experts, H] BF16
    bool has_exp_probs_b = false;
    uint64_t exp_probs_b_off = 0;
    std::vector<float> exp_probs_b_host;

    bool has_gate_up_scale = false;
    uint64_t gate_up_scale_off = 0;
    std::vector<float> gate_up_scale_host;

    bool has_down_scale = false;
    uint64_t down_scale_off = 0;
    std::vector<float> down_scale_host;

    // Raw F32 norm weights (in wtable if device-resident, else in aux_ion Tag 13)
    uint8_t attn_norm_tag[3] = {kTagAux, kTagAux, kTagAux};
    uint64_t attn_norm_off[3] = {0, 0, 0};
    uint8_t ffn_norm_tag = kTagAux;
    uint64_t ffn_norm_off = 0;
};

struct LoopAuxPack {
    IonBuffer aux_ion;
    uint64_t iota_u32_off = 0;
    uint32_t max_experts = 0;
    uint64_t output_res_q_off = 0;
    uint8_t tok_norm_tag = kTagAux;
    uint64_t tok_norm_off = 0;
    uint8_t output_norm_tag = kTagAux;
    uint64_t output_norm_off = 0;

    std::vector<LoopVisitAux> visits;
    WeightTagTable weights;
    std::unordered_map<const ggml_tensor*, uint64_t> bf16_proj_fallback;
    std::shared_ptr<LoopSharedPlanCache> shared_plans;
};

namespace {

std::shared_ptr<LoopAuxPack> build_loop_aux_pack(BareRuntime& rt, const MatchedLoopGraph& g) {
    auto pack = std::make_shared<LoopAuxPack>();
    auto& wtable = pack->weights;
    pack->visits.resize(g.visits.size());

    size_t total_bytes = 0;
    auto reserve = [&](size_t bytes) -> uint64_t {
        uint64_t off = total_bytes;
        total_bytes += align_up_sz(std::max<size_t>(bytes, 256u), 256u);
        return off;
    };

    // Deduplicate physical tensors shared across loop passes!
    enum class UploadKind : uint8_t {
        RawF32,
        Bf16MatrixPadded,
        RelBiasPaddedBf16,
        ConvTimeMajorF32,
        CtrlDownSplitBf16,
    };
    struct PendingUpload {
        const ggml_tensor* t = nullptr;
        UploadKind kind = UploadKind::RawF32;
        uint64_t off0 = 0;
        uint64_t off1 = 0;
        uint32_t d0 = 0;
        uint32_t d1 = 0;
        uint32_t d2 = 0;
    };
    std::vector<PendingUpload> uploads;
    std::unordered_map<const ggml_tensor*, uint64_t> dedup_f32;
    std::unordered_map<const ggml_tensor*, uint64_t> dedup_bf16;
    std::unordered_map<const ggml_tensor*, uint64_t> dedup_rel;
    std::unordered_map<const ggml_tensor*, uint64_t> dedup_conv;
    std::unordered_map<const ggml_tensor*, std::pair<uint64_t, uint64_t>> dedup_ctrl_down;

    auto add_f32 = [&](const ggml_tensor* t, size_t n_elems) -> uint64_t {
        auto it = dedup_f32.find(t);
        if (it != dedup_f32.end()) return it->second;
        uint64_t off = reserve(n_elems * sizeof(float));
        dedup_f32[t] = off;
        uploads.push_back({t, UploadKind::RawF32, off, 0, static_cast<uint32_t>(n_elems), 0, 0});
        return off;
    };
    auto resolve_norm = [&](const ggml_tensor* t, uint8_t& out_tag, uint64_t& out_off) {
        if (!t) return;
        if (wtable.resolve_raw(t, out_tag, out_off)) return;
        out_tag = kTagAux;
        out_off = add_f32(t, static_cast<size_t>(t->ne[0]));
    };
    auto add_bf16_mat = [&](const ggml_tensor* t, uint32_t K, uint32_t N, uint32_t N_pad) -> uint64_t {
        auto it = dedup_bf16.find(t);
        if (it != dedup_bf16.end()) return it->second;
        uint64_t off = reserve(static_cast<size_t>(N_pad) * K * sizeof(uint16_t));
        dedup_bf16[t] = off;
        uploads.push_back({t, UploadKind::Bf16MatrixPadded, off, 0, K, N, N_pad});
        return off;
    };
    auto add_rel_bias = [&](const ggml_tensor* t, uint32_t R, uint32_t extent) -> uint64_t {
        auto it = dedup_rel.find(t);
        if (it != dedup_rel.end()) return it->second;
        uint64_t off = reserve(static_cast<size_t>(extent + 1u) * R * sizeof(uint16_t));
        dedup_rel[t] = off;
        uploads.push_back({t, UploadKind::RelBiasPaddedBf16, off, 0, R, extent, 0});
        return off;
    };
    auto add_conv = [&](const ggml_tensor* t, uint32_t K, uint32_t C) -> uint64_t {
        auto it = dedup_conv.find(t);
        if (it != dedup_conv.end()) return it->second;
        uint64_t off = reserve(static_cast<size_t>(K) * C * sizeof(float));
        dedup_conv[t] = off;
        uploads.push_back({t, UploadKind::ConvTimeMajorF32, off, 0, K, C, 0});
        return off;
    };
    auto add_ctrl_down = [&](const ggml_tensor* t, uint32_t H, uint32_t rank) -> std::pair<uint64_t, uint64_t> {
        auto it = dedup_ctrl_down.find(t);
        if (it != dedup_ctrl_down.end()) return it->second;
        uint64_t o0 = reserve(static_cast<size_t>(rank) * H * sizeof(uint16_t));
        uint64_t o1 = reserve(static_cast<size_t>(rank) * H * sizeof(uint16_t));
        dedup_ctrl_down[t] = {o0, o1};
        uploads.push_back({t, UploadKind::CtrlDownSplitBf16, o0, o1, H, rank, 0});
        return {o0, o1};
    };

    // Register all quantized weight buffers first so wtable is complete;
    // unquantized BF16/F16/F32 projections fall back cleanly to aux_ion BF16 storage.
    auto reg_q = [&](const ggml_tensor* t, bool allow_bf16_fallback = true) {
        if (!t) return;
        uint8_t tg = 0;
        RepackedTensorInfo meta{};
        if (wtable.resolve_repacked(t, tg, meta)) return;
        if (allow_bf16_fallback &&
            (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32)) {
            const uint32_t K = static_cast<uint32_t>(t->ne[0]);
            const uint32_t N = static_cast<uint32_t>(t->ne[1]);
            pack->bf16_proj_fallback[t] = add_bf16_mat(t, K, N, N);
            return;
        }
        throw std::runtime_error("loop: quantized weight missing repacked metadata");
    };

    const uint32_t H = g.hidden_size;
    if (g.tok_norm_w) resolve_norm(g.tok_norm_w, pack->tok_norm_tag, pack->tok_norm_off);
    resolve_norm(g.output_norm_w, pack->output_norm_tag, pack->output_norm_off);
    pack->output_res_q_off = add_f32(g.output_res_mix.query, H);
    reg_q(g.lm_head_w);

    uint32_t max_e = 0;
    for (size_t vi = 0; vi < g.visits.size(); ++vi) {
        const auto& v = g.visits[vi];
        auto& va = pack->visits[vi];
        max_e = std::max(max_e, v.n_experts);

        reg_q(v.wq);
        reg_q(v.wk);
        reg_q(v.wv);
        reg_q(v.wo);
        reg_q(v.wqkv_gate);
        reg_q(v.attn_rel);
        reg_q(v.ffn_gate_up_exps, /*allow_bf16_fallback=*/false);
        reg_q(v.ffn_down_exps, /*allow_bf16_fallback=*/false);

        for (int j = 0; j < 3; ++j) {
            resolve_norm(v.attn_norm_w[j], va.attn_norm_tag[j], va.attn_norm_off[j]);
        }
        resolve_norm(v.ffn_norm_w, va.ffn_norm_tag, va.ffn_norm_off);

        if (v.attn_res_mix.active) {
            va.attn_res_q_off = add_f32(v.attn_res_mix.query, static_cast<size_t>(v.attn_res_mix.n_queries) * H);
        }
        va.ffn_res_q_off = add_f32(v.ffn_res_mix.query, H);
        if (v.loop_msg_mix.active) {
            va.loop_msg_q_off = add_f32(v.loop_msg_mix.query, static_cast<size_t>(v.loop_msg_mix.n_queries) * H);
            for (int c = 0; c < 4; ++c) {
                const auto& lc = v.loop_ctrl[c];
                auto [o0, o1] = add_ctrl_down(lc.ctrl_down, H, lc.gate_rank);
                va.ctrl[c].down_cur_bf16_off = o0;
                va.ctrl[c].down_msg_bf16_off = o1;
                va.ctrl[c].gain_bf16_off = add_bf16_mat(lc.ctrl_gain, lc.gate_rank, H, H);
                va.ctrl[c].forget_bf16_off = add_bf16_mat(lc.ctrl_forget, lc.gate_rank, H, H);
            }
        }

        va.q_clip_off = add_f32(v.attn_q_clip, static_cast<size_t>(v.n_heads) * v.head_dim);
        va.rel_clip_off = add_f32(v.attn_rel_clip, static_cast<size_t>(v.n_heads) * v.n_rel);
        va.rel_bias_bf16_off = add_rel_bias(v.attn_rel_bias, v.n_rel, v.rel_extent);
        va.sink_proj_n_pad = align_up(v.n_heads, 16u);
        va.sink_proj_bf16_off = add_bf16_mat(v.attn_sink_proj, H, v.n_heads, va.sink_proj_n_pad);

        va.k_conv_w_off = add_conv(v.k_conv.conv_w, v.k_conv.conv_kernel, v.k_conv.channels);
        va.v_conv_w_off = add_conv(v.v_conv.conv_w, v.v_conv.conv_kernel, v.v_conv.channels);
        va.attn_post_conv_off = add_conv(v.attn_post_conv.conv_w, v.attn_post_conv.conv_kernel, v.attn_post_conv.channels);
        va.ffn_post_conv_off = add_conv(v.ffn_post_conv.conv_w, v.ffn_post_conv.conv_kernel, v.ffn_post_conv.channels);
        if (v.k_conv.dyn_proj_w) {
            const uint32_t dn = v.k_conv.n_dyn_heads * v.k_conv.conv_kernel;
            va.k_conv_proj_bf16_off = add_bf16_mat(v.k_conv.dyn_proj_w, H, dn, align_up(dn, 16u));
        }
        if (v.v_conv.dyn_proj_w) {
            const uint32_t dn = v.v_conv.n_dyn_heads * v.v_conv.conv_kernel;
            va.v_conv_proj_bf16_off = add_bf16_mat(v.v_conv.dyn_proj_w, H, dn, align_up(dn, 16u));
        }

        va.router_bf16_off = add_bf16_mat(v.ffn_gate_inp, H, v.n_experts, align_up(v.n_experts, 16u));
        if (v.ffn_exp_probs_b) {
            va.has_exp_probs_b = true;
            va.exp_probs_b_off = add_f32(v.ffn_exp_probs_b, v.n_experts);
            va.exp_probs_b_host = fetch_tensor_as_f32_flat(v.ffn_exp_probs_b);
        }
        if (v.ffn_gate_up_scale) {
            va.has_gate_up_scale = true;
            va.gate_up_scale_off = add_f32(v.ffn_gate_up_scale, v.n_experts);
            va.gate_up_scale_host = fetch_tensor_as_f32_flat(v.ffn_gate_up_scale);
        }
        if (v.ffn_down_scale) {
            va.has_down_scale = true;
            va.down_scale_off = add_f32(v.ffn_down_scale, v.n_experts);
            va.down_scale_host = fetch_tensor_as_f32_flat(v.ffn_down_scale);
        }
    }

    pack->max_experts = max_e;
    pack->iota_u32_off = reserve(static_cast<size_t>(std::max(1u, max_e)) * sizeof(uint32_t));
    pack->aux_ion = rt.alloc_ion(std::max<size_t>(total_bytes, 4096u));

    {
        std::vector<uint32_t> iota(std::max(1u, max_e));
        for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
        pack->aux_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), static_cast<size_t>(pack->iota_u32_off));
    }

    std::vector<uint16_t> bf_tmp;
    for (const auto& u : uploads) {
        auto f32 = fetch_tensor_as_f32_flat(u.t);
        switch (u.kind) {
            case UploadKind::RawF32: {
                std::vector<float> buf(u.d0, 0.0f);
                const size_t n = std::min<size_t>(f32.size(), u.d0);
                std::memcpy(buf.data(), f32.data(), n * sizeof(float));
                pack->aux_ion.upload(buf.data(), buf.size() * sizeof(float), static_cast<size_t>(u.off0));
                break;
            }
            case UploadKind::Bf16MatrixPadded: {
                const uint32_t K = u.d0, N = u.d1, N_pad = u.d2;
                bf_tmp.assign(static_cast<size_t>(N_pad) * K, 0u);
                const size_t n = std::min<size_t>(f32.size(), static_cast<size_t>(N) * K);
                f32_to_bf16_vec(f32.data(), bf_tmp.data(), n);
                pack->aux_ion.upload(bf_tmp.data(), bf_tmp.size() * sizeof(uint16_t), static_cast<size_t>(u.off0));
                break;
            }
            case UploadKind::RelBiasPaddedBf16: {
                const uint32_t R = u.d0, extent = u.d1;
                bf_tmp.assign(static_cast<size_t>(extent + 1u) * R, 0u);
                const size_t n = std::min<size_t>(f32.size(), static_cast<size_t>(extent) * R);
                f32_to_bf16_vec(f32.data(), bf_tmp.data(), n);
                // Row `extent` remains 0u (exact zero padding for masked/out-of-range bins)
                pack->aux_ion.upload(bf_tmp.data(), bf_tmp.size() * sizeof(uint16_t), static_cast<size_t>(u.off0));
                break;
            }
            case UploadKind::ConvTimeMajorF32: {
                const uint32_t K = u.d0, C = u.d1;
                std::vector<float> tmaj(static_cast<size_t>(K) * C, 0.0f);
                for (uint32_t c = 0; c < C; ++c) {
                    for (uint32_t k = 0; k < K; ++k) {
                        const size_t si = static_cast<size_t>(c) * K + k;
                        if (si < f32.size()) tmaj[static_cast<size_t>(k) * C + c] = f32[si];
                    }
                }
                pack->aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(u.off0));
                break;
            }
            case UploadKind::CtrlDownSplitBf16: {
                // GGML tensor [2*H, rank]: row r has [cur_half(H), msg_half(H)]
                const uint32_t H0 = u.d0, rank = u.d1;
                std::vector<uint16_t> b0(static_cast<size_t>(rank) * H0, 0u);
                std::vector<uint16_t> b1(static_cast<size_t>(rank) * H0, 0u);
                for (uint32_t r = 0; r < rank; ++r) {
                    const float* row = f32.data() + static_cast<size_t>(r) * (2u * H0);
                    f32_to_bf16_vec(row, b0.data() + static_cast<size_t>(r) * H0, H0);
                    f32_to_bf16_vec(row + H0, b1.data() + static_cast<size_t>(r) * H0, H0);
                }
                pack->aux_ion.upload(b0.data(), b0.size() * sizeof(uint16_t), static_cast<size_t>(u.off0));
                pack->aux_ion.upload(b1.data(), b1.size() * sizeof(uint16_t), static_cast<size_t>(u.off1));
                break;
            }
        }
    }

    return pack;
}

// ----------------------------------------------------------------------------
// Scratch Layout in neuron_ion (Tag 4)
// ----------------------------------------------------------------------------

struct LoopScratch {
    std::vector<uint64_t> slots; // [n_slots], each [M, H] BF16
    uint64_t ffn_inp = 0;        // [M, H] BF16
    uint64_t loop_msgs[4] = {};  // [M, H] BF16 x4 (live across current visit when pass > 0)

    // Phase-aliased workspace (attention vs FFN vs loop control)
    uint64_t work_base = 0;

    // Loop control temporaries
    uint64_t ctrl_norm_a = 0;
    uint64_t ctrl_norm_b = 0;
    uint64_t ctrl_gate = 0;
    uint64_t ctrl_gain = 0;
    uint64_t ctrl_forget = 0;

    // Attention temporaries
    uint64_t attn_in[3] = {};
    uint64_t attn_normed[3] = {};
    uint64_t q_buf = 0;
    uint64_t k_buf = 0;
    uint64_t v_buf = 0;
    uint64_t r_buf = 0;
    uint64_t k_dyn = 0;
    uint64_t v_dyn = 0;
    uint64_t sink_buf = 0;
    uint64_t gate_buf = 0;
    uint64_t fa_out = 0;
    uint64_t wo_out = 0;
    uint64_t rel_tbl_scratch = 0;
    uint64_t rel_tbl_core_stride = 0;

    // FFN / MoE temporaries
    uint64_t ffn_mixed = 0;
    uint64_t ffn_normed = 0;
    uint64_t moe_out = 0;
    // Decode on-chip MoE
    uint64_t router_scores = 0;
    uint64_t top_idx_eu = 0;
    uint64_t top_w_eu = 0;
    uint64_t moe_act = 0;
    // Prefill bucketed MoE
    uint64_t packed_in = 0;
    uint64_t packed_act = 0;
    uint64_t packed_out = 0;
    uint64_t gather_tok = 0;

    uint64_t total_bytes = 0;
};

LoopScratch plan_loop_scratch(const MatchedLoopGraph& g, uint32_t M, bool is_onchip_decode) {
    LoopScratch s{};
    uint64_t off = 0;
    auto alloc = [&](uint64_t& cur, size_t bytes) -> uint64_t {
        uint64_t r = cur;
        cur += align_up_sz(std::max<size_t>(bytes, 256u), 256u);
        return r;
    };

    const uint32_t H = g.hidden_size;
    const size_t mh_b = static_cast<size_t>(M) * H * 2u;

    s.slots.resize(g.n_slots);
    for (uint32_t i = 0; i < g.n_slots; ++i) s.slots[i] = alloc(off, mh_b);
    s.ffn_inp = alloc(off, mh_b);
    for (int i = 0; i < 4; ++i) s.loop_msgs[i] = alloc(off, mh_b);
    s.work_base = off;

    uint32_t max_q_dim = 0, max_kv_dim = 0, max_r_dim = 0, max_sink_pad = 0, max_dyn_pad = 0;
    uint32_t max_rank = 64, max_e = 0, max_k = 0, max_exp = 0, max_rel_bins = 0;
    for (const auto& v : g.visits) {
        max_q_dim = std::max(max_q_dim, v.n_heads * v.head_dim);
        max_kv_dim = std::max(max_kv_dim, v.n_kv_heads * v.head_dim);
        max_r_dim = std::max(max_r_dim, v.n_heads * v.n_rel);
        max_sink_pad = std::max(max_sink_pad, align_up(v.n_heads, 16u));
        max_rel_bins = std::max(max_rel_bins, v.rel_extent + 1u);
        if (v.k_conv.dyn_proj_w) {
            max_dyn_pad = std::max(max_dyn_pad, align_up(v.k_conv.n_dyn_heads * v.k_conv.conv_kernel, 16u));
        }
        if (v.v_conv.dyn_proj_w) {
            max_dyn_pad = std::max(max_dyn_pad, align_up(v.v_conv.n_dyn_heads * v.v_conv.conv_kernel, 16u));
        }
        for (int c = 0; c < 4; ++c) {
            if (v.loop_ctrl[c].active) max_rank = std::max(max_rank, v.loop_ctrl[c].gate_rank);
        }
        max_e = std::max(max_e, v.n_experts);
        max_k = std::max(max_k, v.top_k);
        max_exp = std::max(max_exp, v.ffn_exp_size);
    }

    uint64_t peak = off;

    // Attention phase (note: ctrl temporaries sit AFTER attn_in[0..2] so ctrl can write attn_in[j] cleanly!)
    {
        uint64_t a = s.work_base;
        for (int j = 0; j < 3; ++j) s.attn_in[j] = alloc(a, mh_b);
        for (int j = 0; j < 3; ++j) s.attn_normed[j] = alloc(a, mh_b);
        s.ctrl_norm_a = alloc(a, mh_b);
        s.ctrl_norm_b = alloc(a, mh_b);
        s.ctrl_gate = alloc(a, static_cast<size_t>(M) * align_up(max_rank, 16u) * 2u);
        s.ctrl_gain = alloc(a, mh_b);
        s.ctrl_forget = alloc(a, mh_b);
        s.q_buf = alloc(a, static_cast<size_t>(M) * max_q_dim * 2u);
        s.k_buf = alloc(a, static_cast<size_t>(M) * max_kv_dim * 2u);
        s.v_buf = alloc(a, static_cast<size_t>(M) * max_kv_dim * 2u);
        s.r_buf = alloc(a, static_cast<size_t>(M) * max_r_dim * 2u);
        s.k_dyn = alloc(a, static_cast<size_t>(M) * std::max(16u, max_dyn_pad) * 2u);
        s.v_dyn = alloc(a, static_cast<size_t>(M) * std::max(16u, max_dyn_pad) * 2u);
        s.sink_buf = alloc(a, static_cast<size_t>(M) * max_sink_pad * 2u);
        s.gate_buf = alloc(a, static_cast<size_t>(M) * max_q_dim * 2u);
        s.fa_out = alloc(a, static_cast<size_t>(M) * max_q_dim * 2u);
        s.wo_out = alloc(a, mh_b);
        const uint32_t bq_cap = std::min<uint32_t>(kNpuNum, M);
        s.rel_tbl_core_stride = align_up_sz(static_cast<size_t>(bq_cap) * std::max(1u, max_rel_bins) * sizeof(float), 256u);
        s.rel_tbl_scratch = alloc(a, static_cast<size_t>(kCoreNum) * s.rel_tbl_core_stride);
        peak = std::max(peak, a);
    }

    // FFN + MoE phase (shares work_base; ctrl temporaries kept above ffn_mixed/ffn_normed)
    {
        uint64_t f = s.work_base;
        s.ffn_mixed = alloc(f, mh_b);
        s.ffn_normed = alloc(f, mh_b);
        s.moe_out = alloc(f, mh_b);
        // Reserve non-overlapping ctrl temps if FFN loop_ctrl[3] runs on ffn_mixed -> ffn_normed!
        // Note: ctrl_* are already placed after attn_normed[2] which is >= ffn_normed+mh_b;
        // ensure f starts past ctrl_forget for MoE buffers so ctrl_* never collides with ffn_mixed/ffn_normed!
        f = std::max(f, s.ctrl_forget + align_up_sz(mh_b, 256u));
        if (is_onchip_decode) {
            s.router_scores = alloc(f, static_cast<size_t>(align_up(max_e, 16u)) * sizeof(float));
            s.top_idx_eu = alloc(f, static_cast<size_t>(max_k) * kEuBytes);
            s.top_w_eu = alloc(f, static_cast<size_t>(max_k) * kEuBytes);
            s.moe_act = alloc(f, static_cast<size_t>(max_k) * max_exp * 2u);
        } else {
            const size_t P = static_cast<size_t>(M) * max_k;
            s.packed_in = alloc(f, P * H * 2u);
            s.packed_act = alloc(f, P * max_exp * 2u);
            s.packed_out = alloc(f, P * H * 2u);
            s.gather_tok = alloc(f, P * sizeof(uint32_t));
        }
        peak = std::max(peak, f);
    }

    s.total_bytes = peak;
    return s;
}

// ----------------------------------------------------------------------------
// Per-Domain KV & Dynamic Mask / Bias-Index Preparation (SWA vs Full)
// ----------------------------------------------------------------------------

struct KvDomainInfo {
    const ggml_tensor* k_idxs = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    const ggml_tensor* bias_idxs = nullptr;
    uint32_t max_seq = 0;
    uint32_t n_kv_streams = 1;
    uint64_t kv_stream_bytes = 0;
    uint32_t n_kv = 0;
    uint32_t kv_bucket = 64;
    uint32_t rel_extent = 0;
    uint32_t head_dim = 0;

    std::vector<KvWriteRun> write_runs;
    bool single_shifted_write = false;
    uint64_t shifted_write_bytes = 0; // strm * kv_stream_bytes + loc * head_dim * 2 (multiple of 256)

    uint64_t mask_dyn_off = 0;        // [M, kv_bucket] F32 in rope_mask_ion (Tag 10)
    uint64_t bias_idxs_dyn_off = 0;   // [M, kv_bucket] U32 in rope_mask_ion (Tag 10)
};

// ----------------------------------------------------------------------------
// Emitters (1/2/4-Core Pure-Topology Building Blocks)
// ----------------------------------------------------------------------------

void emit_bf16_proj(MultiCoreCmdBuffer& cmd, uint32_t M, uint32_t K, uint32_t N,
                    uint8_t tag_in, uint64_t off_in,
                    uint8_t tag_w, uint64_t off_w,
                    uint8_t tag_out, uint64_t off_out,
                    uint16_t& msg,
                    bool fuse_res = false, uint64_t off_res = 0) {
    Bf16MatMulConfig bc;
    bc.M = M;
    bc.K = K;
    bc.N = N;
    bc.tag_input = tag_in;
    bc.offset_input = off_in;
    bc.tag_weight = tag_w;
    bc.offset_weight = off_w;
    bc.tag_output = tag_out;
    bc.offset_output = off_out;
    bc.fuse_residual = fuse_res;
    bc.tag_residual = tag_in;
    bc.offset_residual = off_res;
    bc.emit_barriers = false;
    emit_bf16_matmul_4core(cmd, bc);
    cmd.emit_all_cores_barrier(msg++);
}

void emit_dq2_proj(MultiCoreCmdBuffer& cmd, WeightTagTable& wtable, const LoopAuxPack& aux,
                   const ggml_tensor* w, uint32_t M,
                   uint8_t tag_in, uint64_t off_in,
                   uint8_t tag_out, uint64_t off_out,
                   uint16_t& msg) {
    uint8_t wtag = 0;
    RepackedTensorInfo meta{};
    if (!wtable.resolve_repacked(w, wtag, meta)) {
        auto it = aux.bf16_proj_fallback.find(w);
        if (it != aux.bf16_proj_fallback.end()) {
            emit_bf16_proj(cmd, M, static_cast<uint32_t>(w->ne[0]), static_cast<uint32_t>(w->ne[1]),
                           tag_in, off_in, kTagAux, it->second, tag_out, off_out, msg);
            return;
        }
        throw std::runtime_error("loop: missing repacked weight for projection");
    }
    Dq2MatMulConfig mc;
    mc.M = M;
    mc.K = static_cast<uint32_t>(w->ne[0]);
    mc.N = static_cast<uint32_t>(w->ne[1]);
    mc.group_size = meta.group_size;
    mc.weight_bits = meta.weight_bits;
    mc.sym_zp_bf16 = meta.sym_zp_bf16;
    mc.tag_input = tag_in;
    mc.offset_input = off_in;
    mc.tag_output = tag_out;
    mc.offset_output = off_out;
    mc.tag_weight = wtag;
    mc.offset_weight = meta.w_offset;
    mc.tag_scale_zp = wtag;
    mc.offset_scale_zp = meta.q_offset;
    mc.emit_barriers = false;
    emit_dq2_matmul_4core(cmd, mc);
    cmd.emit_all_cores_barrier(msg++);
}

void emit_rmsnorm(MultiCoreCmdBuffer& cmd, uint32_t M, uint32_t H, float eps,
                  bool has_w, uint8_t tag_w, uint64_t off_w,
                  uint64_t off_in, uint64_t off_out, uint16_t& msg) {
    RmsNormConfig rc;
    rc.M = M;
    rc.hidden = H;
    rc.eps = eps;
    rc.has_weight = has_w;
    rc.tag_input = kTagActNeuron;
    rc.offset_input = off_in;
    rc.tag_output = kTagActNeuron;
    rc.offset_output = off_out;
    rc.tag_weight = tag_w;
    rc.offset_weight = off_w;
    rc.emit_end_barrier = true;
    rc.barrier_msg_id = msg++;
    emit_rmsnorm_4core(cmd, rc);
}

void emit_loop_ctrl(MultiCoreCmdBuffer& cmd, uint32_t M, uint32_t H,
                    const MatchedLoopControl& mc, const LoopCtrlAux& ca,
                    const LoopScratch& sc,
                    uint64_t off_cur, uint64_t off_msg, uint64_t off_out,
                    uint16_t& msg) {
    emit_rmsnorm(cmd, M, H, mc.rms_eps, false, kTagAux, 0, off_cur, sc.ctrl_norm_a, msg);
    emit_rmsnorm(cmd, M, H, mc.rms_eps, false, kTagAux, 0, off_msg, sc.ctrl_norm_b, msg);
    // gate = norm(cur) @ down_cur^T + norm(msg) @ down_msg^T
    emit_bf16_proj(cmd, M, H, mc.gate_rank, kTagActNeuron, sc.ctrl_norm_a,
                   kTagAux, ca.down_cur_bf16_off, kTagActNeuron, sc.ctrl_gate, msg);
    emit_bf16_proj(cmd, M, H, mc.gate_rank, kTagActNeuron, sc.ctrl_norm_b,
                   kTagAux, ca.down_msg_bf16_off, kTagActNeuron, sc.ctrl_gate, msg,
                   /*fuse_res=*/true, sc.ctrl_gate);
    emit_bf16_proj(cmd, M, mc.gate_rank, H, kTagActNeuron, sc.ctrl_gate,
                   kTagAux, ca.gain_bf16_off, kTagActNeuron, sc.ctrl_gain, msg);
    emit_bf16_proj(cmd, M, mc.gate_rank, H, kTagActNeuron, sc.ctrl_gate,
                   kTagAux, ca.forget_bf16_off, kTagActNeuron, sc.ctrl_forget, msg);

    LoopControlBlendConfig bc;
    bc.M = M;
    bc.hidden = H;
    bc.tag_act = kTagActNeuron;
    bc.offset_cur = off_cur;
    bc.offset_msg = off_msg;
    bc.offset_gain_pre = sc.ctrl_gain;
    bc.offset_forget_pre = sc.ctrl_forget;
    bc.offset_out = off_out;
    bc.emit_end_barrier = true;
    bc.barrier_msg_id = msg++;
    emit_loop_control_blend_4core(cmd, bc);
}

struct LoopVisitRuntimeBinding {
    size_t domain_idx = 0;
    uint8_t kv_k_read_tag = 5;
    uint8_t kv_v_read_tag = 6;
    uint8_t kv_k_write_tag = 5;
    uint8_t kv_v_write_tag = 6;
    uint64_t kv_k_off = 0;
    uint64_t kv_v_off = 0;
    uint64_t kv_read_base_off = 0;
    uint64_t kv_read_stream_stride_b = 0;
    uint64_t conv_state_base_off = 0;
    uint64_t conv_state_slot_stride = 0;
};

void emit_visit_pre_moe(MultiCoreCmdBuffer& cmd, WeightTagTable& wtable,
                        const MatchedLoopGraph& g, const LoopAuxPack& aux,
                        const LoopScratch& sc, const std::vector<KvDomainInfo>& domains,
                        const std::vector<LoopVisitRuntimeBinding>& vbinds,
                        uint64_t tau_dyn_off, size_t vi, uint32_t M,
                        bool onchip_moe_decode, uint16_t& msg) {
    const auto& v = g.visits[vi];
    const auto& va = aux.visits[vi];
    const auto& vb = vbinds[vi];
    const auto& dom = domains[vb.domain_idx];
    const uint32_t H = g.hidden_size;
    const uint64_t inp_sa_off = sc.slots[v.inp_slot];

    // 1. Optional cross-pass loop messages: mix(bank, bank_out, loop.msg_query) -> sc.loop_msgs[0..3]
    if (v.loop_msg_mix.active) {
        DepthMixConfig dm;
        dm.M = M;
        dm.hidden = H;
        dm.n_states = static_cast<uint32_t>(v.loop_msg_mix.state_slots.size());
        dm.n_queries = v.loop_msg_mix.n_queries;
        dm.rms_eps = v.loop_msg_mix.rms_eps;
        dm.score_scale = v.loop_msg_mix.score_scale;
        dm.tag_act = kTagActNeuron;
        dm.tag_aux = kTagAux;
        dm.offset_query = va.loop_msg_q_off;
        for (uint32_t s = 0; s < dm.n_states; ++s) {
            dm.state_offsets[s] = sc.slots[v.loop_msg_mix.state_slots[s]];
        }
        for (uint32_t q = 0; q < dm.n_queries; ++q) {
            dm.out_offsets[q] = sc.loop_msgs[q];
        }
        dm.emit_end_barrier = true;
        dm.barrier_msg_id = msg++;
        emit_depth_mix_4core(cmd, dm);
    }

    // 2. Pre-attention inputs: attn_res mix (or inpSA on visit 0) -> optional loop_ctrl[0..2] -> attn_norm
    uint64_t cur_in[3] = {inp_sa_off, inp_sa_off, inp_sa_off};
    if (v.attn_res_mix.active) {
        DepthMixConfig dm;
        dm.M = M;
        dm.hidden = H;
        dm.n_states = static_cast<uint32_t>(v.attn_res_mix.state_slots.size());
        dm.n_queries = v.attn_res_mix.n_queries;
        dm.rms_eps = v.attn_res_mix.rms_eps;
        dm.score_scale = v.attn_res_mix.score_scale;
        dm.tag_act = kTagActNeuron;
        dm.tag_aux = kTagAux;
        dm.offset_query = va.attn_res_q_off;
        for (uint32_t s = 0; s < dm.n_states; ++s) {
            dm.state_offsets[s] = sc.slots[v.attn_res_mix.state_slots[s]];
        }
        for (uint32_t q = 0; q < dm.n_queries; ++q) {
            dm.out_offsets[q] = sc.attn_in[q];
        }
        dm.emit_end_barrier = true;
        dm.barrier_msg_id = msg++;
        emit_depth_mix_4core(cmd, dm);
        if (dm.n_queries == 1u) {
            cur_in[0] = cur_in[1] = cur_in[2] = sc.attn_in[0];
        } else {
            cur_in[0] = sc.attn_in[0];
            cur_in[1] = sc.attn_in[1];
            cur_in[2] = sc.attn_in[2];
        }
    }

    if (v.loop_msg_mix.active) {
        // SWA layers have cur_in[0]==cur_in[1]==cur_in[2]==sc.attn_in[0]; write loop_ctrl out
        // into sc.attn_normed[j] temporarily, then copy or norm straight into sc.attn_normed[j]
        // (RmsNorm supports in-place offset_in == offset_out!).
        for (int j = 0; j < 3; ++j) {
            emit_loop_ctrl(cmd, M, H, v.loop_ctrl[j], va.ctrl[j], sc,
                           cur_in[j], sc.loop_msgs[j], sc.attn_normed[j], msg);
            cur_in[j] = sc.attn_normed[j];
        }
    }

    uint64_t norm_in[3] = {sc.attn_normed[0], sc.attn_normed[1], sc.attn_normed[2]};
    if (v.is_swa && !v.loop_msg_mix.active) {
        emit_rmsnorm(cmd, M, H, v.attn_norm_eps, true,
                     va.attn_norm_tag[0], va.attn_norm_off[0],
                     cur_in[0], sc.attn_normed[0], msg);
        norm_in[1] = norm_in[2] = sc.attn_normed[0];
    } else {
        for (int j = 0; j < 3; ++j) {
            emit_rmsnorm(cmd, M, H, v.attn_norm_eps, true,
                         va.attn_norm_tag[j], va.attn_norm_off[j],
                         cur_in[j], sc.attn_normed[j], msg);
        }
    }

    // 3. Attention projections: Q, K, V, R, attn_gate, sink_proj (+ full-layer k/v dynamic conv taps)
    emit_dq2_proj(cmd, wtable, aux, v.wq, M, kTagActNeuron, norm_in[0], kTagActNeuron, sc.q_buf, msg);
    emit_dq2_proj(cmd, wtable, aux, v.wk, M, kTagActNeuron, norm_in[1], kTagActNeuron, sc.k_buf, msg);
    emit_dq2_proj(cmd, wtable, aux, v.wv, M, kTagActNeuron, norm_in[2], kTagActNeuron, sc.v_buf, msg);
    emit_dq2_proj(cmd, wtable, aux, v.attn_rel, M, kTagActNeuron, norm_in[0], kTagActNeuron, sc.r_buf, msg);
    emit_dq2_proj(cmd, wtable, aux, v.wqkv_gate, M, kTagActNeuron, norm_in[0], kTagActNeuron, sc.gate_buf, msg);
    emit_bf16_proj(cmd, M, H, va.sink_proj_n_pad, kTagActNeuron, norm_in[0],
                   kTagAux, va.sink_proj_bf16_off, kTagActNeuron, sc.sink_buf, msg);

    if (v.k_conv.dyn_proj_w) {
        const uint32_t dn = align_up(v.k_conv.n_dyn_heads * v.k_conv.conv_kernel, 16u);
        emit_bf16_proj(cmd, M, H, dn, kTagActNeuron, norm_in[1],
                       kTagAux, va.k_conv_proj_bf16_off, kTagActNeuron, sc.k_dyn, msg);
    }
    if (v.v_conv.dyn_proj_w) {
        const uint32_t dn = align_up(v.v_conv.n_dyn_heads * v.v_conv.conv_kernel, 16u);
        emit_bf16_proj(cmd, M, H, dn, kTagActNeuron, norm_in[2],
                       kTagAux, va.v_conv_proj_bf16_off, kTagActNeuron, sc.v_dyn, msg);
    }

    // 4. K & V residual causal short convolutions
    auto emit_conv = [&](const MatchedResidualConv& mc, uint64_t w_off,
                         uint64_t in_off, uint64_t dyn_off, uint64_t out_off,
                         bool fuse_res, uint64_t res_off) {
        ResidualShortConvConfig cc;
        cc.channels = mc.channels;
        cc.conv_kernel = mc.conv_kernel;
        cc.n_seqs = v.conv_n_seqs;
        cc.n_seq_tokens = v.conv_n_seq_tokens;
        cc.has_state = (v.conv_states_all != nullptr);
        cc.has_dynamic = (mc.dyn_proj_w != nullptr);
        cc.n_dyn_heads = mc.n_dyn_heads;
        cc.dyn_stride = cc.has_dynamic ? align_up(mc.n_dyn_heads * mc.conv_kernel, 16u) : 0u;
        cc.out_scale = mc.out_scale;
        cc.fuse_residual_add = fuse_res;
        cc.tag_act = kTagActNeuron;
        cc.offset_in = in_off;
        cc.offset_dynamic = dyn_off;
        cc.offset_residual = res_off;
        cc.offset_out = out_off;
        cc.tag_aux = kTagAux;
        cc.offset_conv_w = w_off;
        cc.tag_conv_state = kTagConvState;
        cc.offset_conv_state = vb.conv_state_base_off +
                               static_cast<uint64_t>(v.conv_rs_head) * vb.conv_state_slot_stride +
                               mc.state_slice_bytes;
        cc.conv_state_slot_stride = vb.conv_state_slot_stride;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = msg++;
        emit_residual_shortconv_4core(cmd, cc);
    };

    emit_conv(v.k_conv, va.k_conv_w_off, sc.k_buf, sc.k_dyn, sc.k_buf, false, 0);
    emit_conv(v.v_conv, va.v_conv_w_off, sc.v_buf, sc.v_dyn, sc.v_buf, false, 0);

    // 5. L2 clips on Q, K, R (with tau on full layers) & unweighted per-head RMSNorm on V
    {
        L2ClipConfig qc;
        qc.M = M; qc.n_heads = v.n_heads; qc.head_dim = v.head_dim;
        qc.threshold = v.qk_clip; qc.has_scale = true; qc.has_tau = v.has_tau;
        qc.tag_act = kTagActNeuron; qc.offset_in = sc.q_buf; qc.offset_out = sc.q_buf;
        qc.tag_aux = kTagAux; qc.offset_scale = va.q_clip_off;
        qc.tag_dyn = kTagRopeMask; qc.offset_tau = tau_dyn_off;
        qc.emit_end_barrier = true; qc.barrier_msg_id = msg++;
        emit_l2_clip_4core(cmd, qc);

        L2ClipConfig kc;
        kc.M = M; kc.n_heads = v.n_kv_heads; kc.head_dim = v.head_dim;
        kc.threshold = v.qk_clip; kc.has_scale = false; kc.has_tau = false;
        kc.tag_act = kTagActNeuron; kc.offset_in = sc.k_buf; kc.offset_out = sc.k_buf;
        kc.emit_end_barrier = true; kc.barrier_msg_id = msg++;
        emit_l2_clip_4core(cmd, kc);

        L2ClipConfig vc;
        vc.M = M; vc.n_heads = v.n_kv_heads; vc.head_dim = v.head_dim;
        vc.is_rms_norm = true; vc.rms_eps = v.v_norm_eps;
        vc.tag_act = kTagActNeuron; vc.offset_in = sc.v_buf; vc.offset_out = sc.v_buf;
        vc.emit_end_barrier = true; vc.barrier_msg_id = msg++;
        emit_l2_clip_4core(cmd, vc);

        L2ClipConfig rc;
        rc.M = M; rc.n_heads = v.n_heads; rc.head_dim = v.n_rel;
        rc.threshold = v.rel_clip; rc.has_scale = true; rc.has_tau = v.has_tau;
        rc.tag_act = kTagActNeuron; rc.offset_in = sc.r_buf; rc.offset_out = sc.r_buf;
        rc.tag_aux = kTagAux; rc.offset_scale = va.rel_clip_off;
        rc.tag_dyn = kTagRopeMask; rc.offset_tau = tau_dyn_off;
        rc.emit_end_barrier = true; rc.barrier_msg_id = msg++;
        emit_l2_clip_4core(cmd, rc);
    }

    // 6. NoPE GQA Online FlashAttention + Indexed Relative Bias + Zero Sink + Sigmoid Gate
    {
        RelBiasFaConfig fa;
        fa.M = M;
        fa.n_streams = v.fa_n_streams;
        fa.kv_bucket = dom.kv_bucket;
        fa.max_seq = dom.max_seq;
        fa.n_heads = v.n_heads;
        fa.n_kv_heads = v.n_kv_heads;
        fa.head_dim = v.head_dim;
        fa.n_rel = v.n_rel;
        fa.rel_bins = v.rel_extent + 1u;
        fa.sink_proj_stride = va.sink_proj_n_pad;
        fa.attn_scale = v.attn_scale;
        fa.has_zero_sink = true;
        fa.has_output_gate = true;
        fa.write_kv_cache = true;
        if (dom.single_shifted_write) {
            fa.kv_write_runs = {KvWriteRun{0u, M, 0ULL}};
            fa.kv_stream_stride_b = 0ULL;
        } else {
            fa.kv_write_runs = dom.write_runs;
            fa.kv_stream_stride_b = dom.kv_stream_bytes;
        }
        fa.kv_read_base_off = vb.kv_read_base_off;
        fa.kv_read_stream_stride_b = vb.kv_read_stream_stride_b;
        fa.offset_rel_tbl_scratch = sc.rel_tbl_scratch;
        fa.rel_tbl_core_stride_b = sc.rel_tbl_core_stride;
        fa.tag_act = kTagActNeuron;
        fa.offset_q = sc.q_buf;
        fa.offset_k = sc.k_buf;
        fa.offset_v = sc.v_buf;
        fa.offset_r = sc.r_buf;
        fa.offset_sink_proj = sc.sink_buf;
        fa.offset_attn_gate = sc.gate_buf;
        fa.offset_out = sc.fa_out;
        fa.tag_aux = kTagAux;
        fa.offset_rel_bias_bf16 = va.rel_bias_bf16_off;
        fa.tag_kv_k_read = vb.kv_k_read_tag;
        fa.tag_kv_v_read = vb.kv_v_read_tag;
        fa.tag_kv_k_write = vb.kv_k_write_tag;
        fa.tag_kv_v_write = vb.kv_v_write_tag;
        fa.offset_kv_k = vb.kv_k_off;
        fa.offset_kv_v = vb.kv_v_off;
        fa.tag_dyn = kTagRopeMask;
        fa.offset_attn_mask = dom.mask_dyn_off;
        fa.offset_bias_idxs = dom.bias_idxs_dyn_off;
        fa.kv_ready_msg_id = msg++;
        fa.emit_end_barrier = true;
        fa.barrier_msg_id = msg++;
        emit_rel_bias_fa_4core(cmd, fa);
    }

    // 7. wo projection + attn_post_conv (+ fused residual add when !new_block) -> sc.ffn_inp
    emit_dq2_proj(cmd, wtable, aux, v.wo, M, kTagActNeuron, sc.fa_out, kTagActNeuron, sc.wo_out, msg);
    emit_conv(v.attn_post_conv, va.attn_post_conv_off, sc.wo_out, 0, sc.ffn_inp,
              v.attn_has_residual, inp_sa_off);

    // 8. Pre-FFN depth mix: mix(blocks, ffn_inp, ffn_res_query) -> sc.ffn_mixed
    {
        DepthMixConfig dm;
        dm.M = M;
        dm.hidden = H;
        const uint32_t nb = static_cast<uint32_t>(v.ffn_res_mix.state_slots.size());
        dm.n_states = nb + 1u;
        dm.n_queries = 1u;
        dm.rms_eps = v.ffn_res_mix.rms_eps;
        dm.score_scale = v.ffn_res_mix.score_scale;
        dm.tag_act = kTagActNeuron;
        dm.tag_aux = kTagAux;
        dm.offset_query = va.ffn_res_q_off;
        for (uint32_t s = 0; s < nb; ++s) {
            dm.state_offsets[s] = sc.slots[v.ffn_res_mix.state_slots[s]];
        }
        dm.state_offsets[nb] = sc.ffn_inp;
        dm.out_offsets[0] = sc.ffn_mixed;
        dm.emit_end_barrier = true;
        dm.barrier_msg_id = msg++;
        emit_depth_mix_4core(cmd, dm);
    }

    // 9. Optional FFN loop_ctrl[3] + ffn_norm -> sc.ffn_normed
    uint64_t ffn_pre_norm = sc.ffn_mixed;
    if (v.loop_msg_mix.active) {
        emit_loop_ctrl(cmd, M, H, v.loop_ctrl[3], va.ctrl[3], sc,
                       sc.ffn_mixed, sc.loop_msgs[3], sc.ffn_normed, msg);
        ffn_pre_norm = sc.ffn_normed;
    }
    emit_rmsnorm(cmd, M, H, v.ffn_norm_eps, true,
                 va.ffn_norm_tag, va.ffn_norm_off,
                 ffn_pre_norm, sc.ffn_normed, msg);

    // 10. MoE Router (+ on-chip SiTU MoE + ffn_post_conv + residual when M == 1 onchip_moe_decode)
    if (onchip_moe_decode) {
        MoeRouterTopKConfig rk;
        rk.M = 1u;
        rk.hidden_size = H;
        rk.n_experts = v.n_experts;
        rk.top_k = v.top_k;
        rk.weight_is_quantized = false;
        rk.tag_weight = kTagAux;
        rk.offset_weight = va.router_bf16_off;
        rk.gating_func = MoeGatingFunc::Sigmoid;
        rk.normalize_weights = true;
        rk.norm_eps = v.expert_norm_eps;
        rk.weights_scale = v.expert_weights_scale;
        rk.has_exp_probs_bias = va.has_exp_probs_b;
        rk.tag_input = kTagActNeuron;
        rk.offset_input = sc.ffn_normed;
        rk.tag_aux = kTagAux;
        rk.offset_iota_u32 = aux.iota_u32_off;
        rk.offset_exp_probs_bias = va.exp_probs_b_off;
        rk.tag_scratch = kTagActNeuron;
        rk.offset_router_scores = sc.router_scores;
        rk.offset_top_idx_eu = sc.top_idx_eu;
        rk.offset_top_w_eu = sc.top_w_eu;
        rk.emit_end_barrier = true;
        emit_moe_router_topk_4core(cmd, rk, msg);

        uint8_t gu_tag = 0, dn_tag = 0;
        RepackedTensorInfo gum{}, dnm{};
        wtable.resolve_repacked(v.ffn_gate_up_exps, gu_tag, gum);
        wtable.resolve_repacked(v.ffn_down_exps, dn_tag, dnm);

        SituMoeDecodeConfig mc;
        mc.hidden_size = H;
        mc.ffn_exp_size = v.ffn_exp_size;
        mc.n_experts = v.n_experts;
        mc.top_k = v.top_k;
        mc.gate_up_bits = gum.weight_bits;
        mc.gate_up_group_size = gum.group_size;
        mc.gate_up_sym_zp = gum.sym_zp_bf16;
        mc.gate_up_sliced = gum.moe_sliced;
        mc.down_bits = dnm.weight_bits;
        mc.down_group_size = dnm.group_size;
        mc.down_sym_zp = dnm.sym_zp_bf16;
        mc.down_sliced = dnm.moe_sliced;
        mc.situ_beta = v.situ_beta;
        mc.situ_linear_beta = v.situ_linear_beta;
        mc.has_gate_up_scale = va.has_gate_up_scale;
        mc.offset_gate_up_scale = va.gate_up_scale_off;
        mc.has_down_scale = va.has_down_scale;
        mc.offset_down_scale = va.down_scale_off;
        mc.tag_gate_up_weights = gu_tag;
        mc.tag_down_weights = dn_tag;
        mc.tag_aux = kTagAux;
        mc.tag_act = kTagActNeuron;
        mc.offset_norm_x = sc.ffn_normed;
        mc.offset_out = sc.moe_out;
        mc.offset_moe_act = sc.moe_act;
        mc.offset_top_idx_eu = sc.top_idx_eu;
        mc.offset_top_w_eu = sc.top_w_eu;
        mc.emit_start_barrier = false;
        mc.emit_end_barrier = true;
        emit_situ_moe_decode_4core(cmd, mc, msg);

        emit_conv(v.ffn_post_conv, va.ffn_post_conv_off, sc.moe_out, 0,
                  sc.slots[v.out_slot], /*fuse_res=*/true, sc.ffn_inp);
    } else {
        // Prefill: FP32 sigmoid router -> Tag 11 (router_ion; timing_only synthesize_router compatible!)
        MoeRouterConfig rc;
        rc.M = M;
        rc.hidden_size = H;
        rc.n_experts = v.n_experts;
        rc.weight_is_quantized = false;
        rc.apply_gating_on_npu = true;
        rc.gating_func = MoeGatingFunc::Sigmoid;
        rc.tag_input = kTagActNeuron;
        rc.offset_input = sc.ffn_normed;
        rc.tag_weight = kTagAux;
        rc.offset_weight = va.router_bf16_off;
        rc.tag_output = kTagRouter;
        rc.offset_output = 0;
        rc.emit_end_barrier = true;
        rc.barrier_msg_id = msg++;
        emit_moe_router_4core(cmd, rc);
    }
}

void emit_visit_post_moe_prefill(MultiCoreCmdBuffer& cmd, WeightTagTable& wtable,
                                 const MatchedLoopGraph& g, const LoopAuxPack& aux,
                                 const LoopScratch& sc, const LoopVisitRuntimeBinding& vb,
                                 size_t vi, uint32_t M, const MoeRouteResult& route,
                                 uint64_t routing_w_dyn_off, uint16_t& msg) {
    const auto& v = g.visits[vi];
    const auto& va = aux.visits[vi];
    const uint32_t H = g.hidden_size;

    uint8_t gu_tag = 0, dn_tag = 0;
    RepackedTensorInfo gum{}, dnm{};
    wtable.resolve_repacked(v.ffn_gate_up_exps, gu_tag, gum);
    wtable.resolve_repacked(v.ffn_down_exps, dn_tag, dnm);

    SituMoePrefillConfig pc;
    pc.M = M;
    pc.hidden_size = H;
    pc.ffn_exp_size = v.ffn_exp_size;
    pc.n_experts = v.n_experts;
    pc.top_k = v.top_k;
    pc.gate_up_bits = gum.weight_bits;
    pc.gate_up_group_size = gum.group_size;
    pc.gate_up_sym_zp = gum.sym_zp_bf16;
    pc.gate_up_sliced = gum.moe_sliced;
    pc.gate_up_w_base = gum.w_offset;
    pc.gate_up_q_base = gum.q_offset;
    pc.gate_up_exp_stride = gum.expert_stride;
    pc.down_bits = dnm.weight_bits;
    pc.down_group_size = dnm.group_size;
    pc.down_sym_zp = dnm.sym_zp_bf16;
    pc.down_sliced = dnm.moe_sliced;
    pc.down_w_base = dnm.w_offset;
    pc.down_q_base = dnm.q_offset;
    pc.down_exp_stride = dnm.expert_stride;
    pc.situ_beta = v.situ_beta;
    pc.situ_linear_beta = v.situ_linear_beta;
    pc.gate_up_scale_host = va.has_gate_up_scale ? va.gate_up_scale_host.data() : nullptr;
    pc.down_scale_host = va.has_down_scale ? va.down_scale_host.data() : nullptr;
    pc.tag_gate_up_weights = gu_tag;
    pc.tag_down_weights = dn_tag;
    pc.tag_act = kTagActNeuron;
    pc.offset_norm_x = sc.ffn_normed;
    pc.offset_packed_in = sc.packed_in;
    pc.offset_packed_act = sc.packed_act;
    pc.offset_packed_out = sc.packed_out;
    pc.offset_out = sc.moe_out;
    pc.offset_gather_tok = sc.gather_tok;
    pc.tag_dyn = kTagRopeMask;
    pc.offset_routing_w = routing_w_dyn_off;
    pc.emit_end_barrier = true;
    emit_situ_moe_prefill_4core(cmd, pc, route, msg);

    ResidualShortConvConfig cc;
    cc.channels = v.ffn_post_conv.channels;
    cc.conv_kernel = v.ffn_post_conv.conv_kernel;
    cc.n_seqs = v.conv_n_seqs;
    cc.n_seq_tokens = v.conv_n_seq_tokens;
    cc.has_state = (v.conv_states_all != nullptr);
    cc.has_dynamic = false;
    cc.out_scale = v.ffn_post_conv.out_scale;
    cc.fuse_residual_add = true;
    cc.tag_act = kTagActNeuron;
    cc.offset_in = sc.moe_out;
    cc.offset_residual = sc.ffn_inp;
    cc.offset_out = sc.slots[v.out_slot];
    cc.tag_aux = kTagAux;
    cc.offset_conv_w = va.ffn_post_conv_off;
    cc.tag_conv_state = kTagConvState;
    cc.offset_conv_state = vb.conv_state_base_off +
                           static_cast<uint64_t>(v.conv_rs_head) * vb.conv_state_slot_stride +
                           v.ffn_post_conv.state_slice_bytes;
    cc.conv_state_slot_stride = vb.conv_state_slot_stride;
    cc.emit_end_barrier = true;
    cc.barrier_msg_id = msg++;
    emit_residual_shortconv_4core(cmd, cc);
}

void launch_program(BackendContext& ctx, BareRuntime& rt, const detail::StaticProgram& prog,
                    const std::vector<TensorBinding>& bindings) {
    MultiFullnetRequest req;
    prog.fill_request(req);
    req.inputs = bindings;
    rt.launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
}

void launch_dynamic_cmd(BackendContext& ctx, BareRuntime& rt, LoopSharedPlanCache& cache,
                        const MultiCoreCmdBuffer& cmd, const std::vector<TensorBinding>& bindings) {
    cache.commands.launch(rt, cmd, bindings, ctx.opt_mmap_ion);
    ctx.stats.multi_fullnet_launches++;
}

// Pre-launch admission check across ALL visits and global dimensions so an unsupported
// core layout (e.g. 2 dynamic conv heads on 4 cores) or dimension mismatch declines with
// zero NPU launches and zero KV/conv state mutations.
bool validate_loop_graph_layout(const MatchedLoopGraph& g, uint32_t num_cores, const char*& why) {
    if (!CoreTopology::is_supported_width(num_cores)) {
        why = "unsupported_num_cores";
        return false;
    }
    const uint32_t M = g.M;
    const uint32_t H = g.hidden_size;
    if (M == 0 || H == 0 || (H % (num_cores * kNpuNum)) != 0 || (H % 64u) != 0) {
        why = "invalid_global_dims";
        return false;
    }
    if (g.n_slots == 0 || g.visits.empty()) {
        why = "empty_slots_or_visits";
        return false;
    }
    auto slots_valid = [&](const std::vector<int32_t>& slots, uint32_t max_states) -> bool {
        if (slots.empty() || slots.size() > max_states) return false;
        for (int32_t s : slots) {
            if (s < 0 || static_cast<uint32_t>(s) >= g.n_slots) return false;
        }
        return true;
    };
    if (g.n_outputs > 0) {
        if (!slots_valid(g.output_res_mix.state_slots, DepthMixConfig::kMaxStates) ||
            !g.output_res_mix.query || !g.output_norm_w || !g.lm_head_w || !g.logits_tensor ||
            g.vocab_unpadded > g.vocab_padded) {
            why = "invalid_output_head_layout";
            return false;
        }
    }

    auto conv_valid = [&](const MatchedResidualConv& mc, uint32_t n_seqs, uint32_t n_seq_tokens) -> bool {
        if (!mc.conv_w || static_cast<uint64_t>(n_seqs) * n_seq_tokens != M) {
            return false;
        }
        ResidualShortConvConfig cc;
        cc.channels = mc.channels;
        cc.conv_kernel = mc.conv_kernel;
        cc.n_seqs = n_seqs;
        cc.n_seq_tokens = n_seq_tokens;
        cc.has_dynamic = (mc.dyn_proj_w != nullptr);
        cc.n_dyn_heads = mc.n_dyn_heads;
        cc.dyn_stride = cc.has_dynamic ? align_up(mc.n_dyn_heads * mc.conv_kernel, 16u) : 0u;
        return validate_residual_shortconv_config(cc, num_cores);
    };

    for (const auto& v : g.visits) {
        if (v.inp_slot < 0 || static_cast<uint32_t>(v.inp_slot) >= g.n_slots ||
            v.out_slot < 0 || static_cast<uint32_t>(v.out_slot) >= g.n_slots) {
            why = "visit_slot_oob";
            return false;
        }
        if (!v.wq || !v.wk || !v.wv || !v.wo || !v.wqkv_gate || !v.attn_rel ||
            !v.attn_rel_bias || !v.attn_sink_proj || !v.k_cache || !v.v_cache ||
            !v.k_idxs || !v.kq_mask || !v.bias_idxs ||
            !v.ffn_gate_inp || !v.ffn_gate_up_exps || !v.ffn_down_exps ||
            !v.ffn_norm_w || !v.ffn_res_mix.query) {
            why = "visit_missing_tensor";
            return false;
        }
        if (v.n_heads == 0 || v.n_kv_heads == 0 || (v.n_heads % v.n_kv_heads) != 0 ||
            v.head_dim == 0 || (v.head_dim % 16u) != 0 ||
            v.n_rel == 0 || (v.n_rel % 16u) != 0 ||
            v.qk_clip <= 0.0f || v.rel_clip <= 0.0f ||
            v.fa_n_streams == 0 || (M % v.fa_n_streams) != 0) {
            why = "visit_invalid_attn_dims";
            return false;
        }
        if (v.n_experts == 0 || v.top_k == 0 || v.top_k > v.n_experts ||
            v.ffn_exp_size == 0 || (v.ffn_exp_size % 64u) != 0) {
            why = "visit_invalid_moe_dims";
            return false;
        }
        if (v.loop_msg_mix.active) {
            if (!v.loop_msg_mix.query || v.loop_msg_mix.n_queries != 4u ||
                !slots_valid(v.loop_msg_mix.state_slots, DepthMixConfig::kMaxStates)) {
                why = "visit_invalid_loop_msg_mix";
                return false;
            }
            for (int c = 0; c < 4; ++c) {
                const auto& lc = v.loop_ctrl[c];
                if (!lc.active || lc.gate_rank == 0 || (lc.gate_rank % 16u) != 0 ||
                    !lc.ctrl_down || !lc.ctrl_gain || !lc.ctrl_forget) {
                    why = "visit_invalid_loop_ctrl";
                    return false;
                }
            }
        }
        if (v.attn_res_mix.active) {
            if (!v.attn_res_mix.query ||
                (v.attn_res_mix.n_queries != 1u && v.attn_res_mix.n_queries != 3u) ||
                !slots_valid(v.attn_res_mix.state_slots, DepthMixConfig::kMaxStates)) {
                why = "visit_invalid_attn_res_mix";
                return false;
            }
        }
        if (v.ffn_res_mix.state_slots.size() + 1u > DepthMixConfig::kMaxStates) {
            why = "visit_invalid_ffn_res_mix";
            return false;
        }
        for (int32_t s : v.ffn_res_mix.state_slots) {
            if (s < 0 || static_cast<uint32_t>(s) >= g.n_slots) {
                why = "visit_ffn_res_slot_oob";
                return false;
            }
        }
        if (!conv_valid(v.k_conv, v.conv_n_seqs, v.conv_n_seq_tokens) ||
            !conv_valid(v.v_conv, v.conv_n_seqs, v.conv_n_seq_tokens) ||
            !conv_valid(v.attn_post_conv, v.conv_n_seqs, v.conv_n_seq_tokens) ||
            !conv_valid(v.ffn_post_conv, v.conv_n_seqs, v.conv_n_seq_tokens)) {
            why = "visit_invalid_conv_core_layout";
            return false;
        }
    }
    return true;
}

} // namespace

ggml_status execute_matched_loop_graph(BackendContext& ctx, const MatchedLoopGraph& g) {
    auto fail = [&](const char* why) -> ggml_status {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-loop] FAIL: %s\n", why);
        return GGML_STATUS_FAILED;
    };
    if (!ctx.dev_ctx || !ctx.dev_ctx->rt || g.visits.empty()) return fail("no_rt_or_visits");
    BareRuntime& rt = *ctx.dev_ctx->rt;

    const char* layout_err = nullptr;
    if (!validate_loop_graph_layout(g, rt.num_cores(), layout_err)) {
        return fail(layout_err);
    }

    BufferContext* wbuf0 = g.visits.front().wq ? find_buffer(g.visits.front().wq->buffer) : nullptr;
    if (!wbuf0) return fail("no_wbuf0");

    auto aux = wbuf0->loop_packs.get_or_build(loop_weight_key(g), [&] { return build_loop_aux_pack(rt, g); });
    WeightTagTable wtable = aux->weights;

    const uint32_t M = g.M;
    const uint32_t H = g.hidden_size;
    const uint32_t n_out = g.n_outputs;
    if (M == 0) return fail("zero_M");

    // Verify all MoE weights have sliced layout when M == 1 onchip decode
    bool can_onchip_decode = (M == 1u);
    if (can_onchip_decode) {
        for (const auto& v : g.visits) {
            uint8_t tg = 0;
            RepackedTensorInfo gum{}, dnm{};
            if (!wtable.resolve_repacked(v.ffn_gate_up_exps, tg, gum) || !gum.moe_sliced.enabled() ||
                (v.ffn_exp_size % gum.moe_sliced.slice_n) != 0 ||
                !wtable.resolve_repacked(v.ffn_down_exps, tg, dnm) || !dnm.moe_sliced.enabled() ||
                (H % dnm.moe_sliced.slice_n) != 0) {
                can_onchip_decode = false;
                break;
            }
        }
    }

    // 1. Group visits by unique KV domain (e.g., SWA vs Full) & prepare KV/Mask/BiasIdxs
    KvTagTable kv_table;
    std::vector<KvDomainInfo> domains;
    std::vector<LoopVisitRuntimeBinding> vbinds(g.visits.size());
    BufferContext* rec_buf = nullptr;

    // Write-tag allocation for single shifted contiguous write keyed by (buf, dom_i)
    // so tag assignments remain 100% invariant across decode steps even when shift_bytes change!
    struct ShiftWriteEntry {
        BufferContext* buf = nullptr;
        size_t dom_i = 0;
        uint64_t shift_bytes = 0;
        uint8_t tag = 0;
    };
    std::vector<ShiftWriteEntry> shift_writes;
    auto get_shift_write_tag = [&](BufferContext* b, size_t dom_i, uint64_t shift_bytes, uint8_t read_tag) -> uint8_t {
        if ((shift_bytes & 255ULL) != 0ULL) return read_tag;
        for (const auto& sw : shift_writes) {
            if (sw.buf == b && sw.dom_i == dom_i) return sw.tag;
        }
        if (shift_writes.size() >= kKvWriteTags.size()) return read_tag;
        uint8_t tg = kKvWriteTags[shift_writes.size()];
        shift_writes.push_back({b, dom_i, shift_bytes, tg});
        return tg;
    };

    for (size_t vi = 0; vi < g.visits.size(); ++vi) {
        const auto& v = g.visits[vi];
        auto& vb = vbinds[vi];

        BufferContext* kb = find_buffer(v.k_cache->buffer);
        BufferContext* vb_buf = find_buffer(v.v_cache->buffer);
        if (!kb || !vb_buf) return fail("no_kv_buf");
        if (!kv_table.register_read(kb, vb.kv_k_read_tag) ||
            !kv_table.register_read(vb_buf, vb.kv_v_read_tag)) {
            return fail("kv_read_tag_full");
        }
        vb.kv_k_off = kb->offset_of(v.k_cache);
        vb.kv_v_off = vb_buf->offset_of(v.v_cache);

        if (v.conv_states_all) {
            BufferContext* rb = find_buffer(v.conv_states_all->buffer);
            if (!rb) return fail("no_rec_buf");
            if (!rec_buf) rec_buf = rb;
            else if (rec_buf != rb) return fail("multi_rec_buf");
            vb.conv_state_base_off = rb->offset_of(v.conv_states_all);
            vb.conv_state_slot_stride = static_cast<uint64_t>(v.conv_states_all->nb[1]);
        }

        const uint32_t max_seq = static_cast<uint32_t>(v.k_cache->ne[1]);
        const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, v.k_cache->ne[2]));
        const uint64_t kv_stream_bytes =
            (n_kv_streams > 1u) ? (static_cast<uint64_t>(v.n_kv_heads) * max_seq * v.head_dim * 2ULL) : 0ULL;
        vb.kv_read_base_off =
            (v.k_cache_view && n_kv_streams > 1u && kb->offset_of(v.k_cache_view) >= vb.kv_k_off)
                ? (kb->offset_of(v.k_cache_view) - vb.kv_k_off)
                : 0ULL;
        vb.kv_read_stream_stride_b = (v.fa_n_streams > 1u && n_kv_streams > 1u) ? kv_stream_bytes : 0ULL;

        size_t dom_i = domains.size();
        for (size_t di = 0; di < domains.size(); ++di) {
            if (domains[di].k_idxs == v.k_idxs && domains[di].kq_mask == v.kq_mask &&
                domains[di].bias_idxs == v.bias_idxs && domains[di].max_seq == max_seq &&
                domains[di].n_kv_streams == n_kv_streams) {
                dom_i = di;
                break;
            }
        }
        if (dom_i == domains.size()) {
            KvDomainInfo d;
            d.k_idxs = v.k_idxs;
            d.kq_mask = v.kq_mask;
            d.bias_idxs = v.bias_idxs;
            d.max_seq = max_seq;
            d.n_kv_streams = n_kv_streams;
            d.kv_stream_bytes = kv_stream_bytes;
            d.n_kv = static_cast<uint32_t>(v.kq_mask->ne[0]);
            d.kv_bucket = align_up(std::max(64u, d.n_kv), 64u);
            d.rel_extent = v.rel_extent;
            d.head_dim = v.head_dim;

            ctx.host_kidxs_buf.resize(M);
            if (!read_tensor_to_host(v.k_idxs, ctx.host_kidxs_buf.data(), M * sizeof(int64_t))) {
                return fail("read_k_idxs");
            }
            for (uint32_t m = 0; m < M; ++m) {
                const uint64_t cell = static_cast<uint64_t>(ctx.host_kidxs_buf[m]);
                const bool same_stream =
                    d.write_runs.empty() || n_kv_streams <= 1u ||
                    ((d.write_runs.back().cell_offset / max_seq) == (cell / max_seq));
                if (!d.write_runs.empty() && same_stream &&
                    d.write_runs.back().cell_offset + d.write_runs.back().tok_len == cell &&
                    d.write_runs.back().tok_start + d.write_runs.back().tok_len == m) {
                    d.write_runs.back().tok_len++;
                } else {
                    d.write_runs.push_back(KvWriteRun{m, 1u, cell});
                }
            }
            if (d.write_runs.size() == 1u && d.write_runs[0].tok_start == 0u && d.write_runs[0].tok_len == M) {
                const uint64_t c0 = d.write_runs[0].cell_offset;
                const uint64_t strm0 = (n_kv_streams > 1u) ? (c0 / max_seq) : 0ULL;
                const uint64_t loc0 = (n_kv_streams > 1u) ? (c0 % max_seq) : c0;
                const uint64_t sh = strm0 * kv_stream_bytes + loc0 * static_cast<uint64_t>(d.head_dim) * 2ULL;
                if ((sh & 255ULL) == 0ULL) {
                    d.single_shifted_write = true;
                    d.shifted_write_bytes = sh;
                }
            }
            domains.push_back(std::move(d));
        }
        vb.domain_idx = dom_i;
        if (domains[dom_i].single_shifted_write) {
            vb.kv_k_write_tag = get_shift_write_tag(kb, dom_i, domains[dom_i].shifted_write_bytes, vb.kv_k_read_tag);
            vb.kv_v_write_tag = get_shift_write_tag(vb_buf, dom_i, domains[dom_i].shifted_write_bytes, vb.kv_v_read_tag);
            if (vb.kv_k_write_tag == vb.kv_k_read_tag || vb.kv_v_write_tag == vb.kv_v_read_tag) {
                domains[dom_i].single_shifted_write = false;
                vb.kv_k_write_tag = vb.kv_k_read_tag;
                vb.kv_v_write_tag = vb.kv_v_read_tag;
            }
        } else {
            vb.kv_k_write_tag = vb.kv_k_read_tag;
            vb.kv_v_write_tag = vb.kv_v_read_tag;
        }
    }

    // 2. Stage dynamic buffers in rope_mask_ion (Tag 10): masks, bias_idxs, tau, prefill routing_w
    size_t dyn_bytes = 0;
    auto alloc_dyn = [&](size_t bytes) -> uint64_t {
        uint64_t r = dyn_bytes;
        dyn_bytes += align_up_sz(std::max<size_t>(bytes, 256u), 256u);
        return r;
    };
    for (auto& d : domains) {
        d.mask_dyn_off = alloc_dyn(static_cast<size_t>(M) * d.kv_bucket * sizeof(float));
        d.bias_idxs_dyn_off = alloc_dyn(static_cast<size_t>(M) * d.kv_bucket * sizeof(uint32_t));
    }
    const uint64_t tau_dyn_off = alloc_dyn(static_cast<size_t>(M) * sizeof(float));
    uint32_t max_top_k = 1u;
    for (const auto& v : g.visits) max_top_k = std::max(max_top_k, v.top_k);
    const uint64_t routing_w_dyn_off = can_onchip_decode
                                           ? 0ULL
                                           : alloc_dyn(static_cast<size_t>(M) * max_top_k * sizeof(float));

    ctx.ensure_ion(ctx.rope_mask_ion, dyn_bytes);

    std::vector<float> tmp_mask;
    std::vector<uint32_t> tmp_bidx;
    std::vector<int32_t> raw_bidx;
    for (const auto& d : domains) {
        const size_t raw_elems = static_cast<size_t>(M) * d.n_kv;
        ctx.host_mask_f16.resize(raw_elems);
        if (!read_tensor_to_host(d.kq_mask, ctx.host_mask_f16.data(), raw_elems * sizeof(uint16_t))) {
            return fail("read_kq_mask");
        }
        tmp_mask.assign(static_cast<size_t>(M) * d.kv_bucket, -1e9f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < d.n_kv; ++k) {
                float mv = f16_to_f32(ctx.host_mask_f16[static_cast<size_t>(m) * d.n_kv + k]);
                if (!std::isfinite(mv) || mv < -1e8f) mv = -1e9f;
                tmp_mask[static_cast<size_t>(m) * d.kv_bucket + k] = mv;
            }
        }
        ctx.rope_mask_ion.upload(tmp_mask.data(), tmp_mask.size() * sizeof(float),
                                 static_cast<size_t>(d.mask_dyn_off));

        raw_bidx.resize(raw_elems);
        if (!read_tensor_to_host(d.bias_idxs, raw_bidx.data(), raw_elems * sizeof(int32_t))) {
            return fail("read_bias_idxs");
        }
        tmp_bidx.assign(static_cast<size_t>(M) * d.kv_bucket, d.rel_extent);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < d.n_kv; ++k) {
                int32_t bi = raw_bidx[static_cast<size_t>(m) * d.n_kv + k];
                if (bi >= 0 && static_cast<uint32_t>(bi) < d.rel_extent) {
                    tmp_bidx[static_cast<size_t>(m) * d.kv_bucket + k] = static_cast<uint32_t>(bi);
                }
            }
        }
        ctx.rope_mask_ion.upload(tmp_bidx.data(), tmp_bidx.size() * sizeof(uint32_t),
                                 static_cast<size_t>(d.bias_idxs_dyn_off));
    }

    // Compute log-scale tau [M] F32 from inp_pos
    std::vector<float> tau_f32(M, 1.0f);
    if (g.inp_pos) {
        ctx.host_pos_buf.resize(M);
        if (!read_tensor_to_host(g.inp_pos, ctx.host_pos_buf.data(), M * sizeof(int32_t))) {
            return fail("read_inp_pos");
        }
        for (uint32_t m = 0; m < M; ++m) {
            const float x = (static_cast<float>(ctx.host_pos_buf[m]) + 1.0f) / g.log_scale_floor;
            tau_f32[m] = 1.0f + g.log_scale_alpha * std::log(std::max(1.0f, x));
        }
    }
    ctx.rope_mask_ion.upload(tau_f32.data(), tau_f32.size() * sizeof(float), static_cast<size_t>(tau_dyn_off));

    // 3. Stage input embeddings -> sc.slots[0] in neuron_ion (Tag 4)
    const LoopScratch sc = plan_loop_scratch(g, M, can_onchip_decode);
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(sc.total_bytes));
    if (!can_onchip_decode) {
        ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(M) * aux->max_experts * sizeof(float));
    }
    if (n_out > 0) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(n_out) * g.vocab_padded * sizeof(uint16_t));
    }

    // Read inp_out_ids if present (validate bounds BEFORE first NPU launch!)
    std::vector<int32_t> out_ids;
    if (g.inp_out_ids && n_out > 0) {
        out_ids.resize(n_out);
        if (!read_tensor_to_host(g.inp_out_ids, out_ids.data(), n_out * sizeof(int32_t))) {
            return fail("read_out_ids");
        }
        for (uint32_t r = 0; r < n_out; ++r) {
            if (out_ids[r] < 0 || static_cast<uint32_t>(out_ids[r]) >= M) {
                return fail("out_id_oob");
            }
        }
    }

    // Prepare input embeddings [M, H] BF16
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight && g.tok_embd_ids &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(M) * H);
    if (use_fused_get_rows) {
        const int32_t* ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, ids_ptr, M, H, 1.0f, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t elems = static_cast<size_t>(M) * H;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), elems);
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
        }
    }
    ctx.neuron_ion.upload(ctx.host_bf16_in.data(), ctx.host_bf16_in.size() * sizeof(uint16_t),
                          static_cast<size_t>(sc.slots[0]));

    // Build shared TensorBindings for all launches
    auto make_bindings = [&](bool with_router, bool with_logits) {
        std::vector<TensorBinding> in;
        in.reserve(24);
        in.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        in.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        in.push_back({aux->aux_ion.device_addr(), make_tagged_addr(kTagAux, 0), 0});
        if (rec_buf) {
            in.push_back({rec_buf->base_addr, make_tagged_addr(kTagConvState, 0), 0});
        }
        for (size_t i = 0; i < kv_table.read_bufs.size(); ++i) {
            in.push_back({kv_table.read_bufs[i]->base_addr, make_tagged_addr(kKvReadTags[i], 0), 0});
        }
        for (const auto& sw : shift_writes) {
            in.push_back({sw.buf->base_addr + sw.shift_bytes, make_tagged_addr(sw.tag, 0), 0});
        }
        if (with_router && ctx.router_ion.valid()) {
            in.push_back({ctx.router_ion.device_addr(), make_tagged_addr(kTagRouter, 0), 0});
        }
        if (with_logits && ctx.logits_ion.valid()) {
            in.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }
        wtable.bind(in);
        return in;
    };

    // 4. Sync recurrent conv states (RecurrentMove for s_copy / rs_zero) + optional tok_norm
    {
        bool need_rs_move = false;
        const auto& v0 = g.visits.front();
        if (rec_buf && v0.conv_states_all && (!v0.conv_rs_in_place || v0.conv_rs_zero >= 0)) {
            need_rs_move = true;
        }
        if (need_rs_move || g.tok_norm_w) {
            MultiCoreCmdBuffer cmd(rt.topology());
            uint16_t msg = 0x18;
            if (need_rs_move) {
                std::vector<int32_t> scopy;
                if (v0.conv_s_copy && !v0.conv_rs_in_place && v0.conv_s_copy->ne[0] > 0) {
                    scopy.resize(static_cast<size_t>(v0.conv_s_copy->ne[0]));
                    if (!read_tensor_to_host(v0.conv_s_copy, scopy.data(), scopy.size() * sizeof(int32_t))) {
                        return fail("read_s_copy");
                    }
                }
                const uint32_t n_rows = static_cast<uint32_t>(v0.conv_states_all->ne[1]);
                detail::RecurrentMove mv(n_rows, v0.conv_rs_zero, v0.conv_rs_head,
                                         scopy.empty() ? nullptr : scopy.data(),
                                         static_cast<uint32_t>(scopy.size()));
                if (!mv.writes.empty()) {
                    for (size_t vi = 0; vi < g.visits.size(); ++vi) {
                        const auto& vb = vbinds[vi];
                        mv.emit(cmd, kTagConvState, vb.conv_state_base_off, rec_buf->size,
                                vb.conv_state_slot_stride, vb.conv_state_slot_stride);
                    }
                    cmd.emit_all_cores_barrier(msg++);
                }
            }
            if (g.tok_norm_w) {
                emit_rmsnorm(cmd, M, H, g.tok_norm_eps, true,
                             aux->tok_norm_tag, aux->tok_norm_off,
                             sc.slots[0], sc.slots[0], msg);
            }
            if (cmd.core(0).bdc_cmd_count() > 0 || cmd.core(0).gdma_cmd_count() > 0) {
                cmd.finalize();
                launch_dynamic_cmd(ctx, rt, *aux->shared_plans, cmd, make_bindings(false, false));
            }
        }
    }

    // 5. Execute all visits
    auto get_or_build = [&](const BackendContext::SparseKey& key,
                            const std::function<void(MultiCoreCmdBuffer&)>& emit) -> ProgramPtr {
        auto prog = aux->shared_plans->plans.find(key);
        if (!prog) {
            MultiCoreCmdBuffer cmd(rt.topology());
            emit(cmd);
            cmd.finalize();
            auto uploaded = std::make_shared<detail::StaticProgram>(
                detail::StaticProgram::upload(rt, cmd, ctx.opt_mmap_ion));
            const size_t bytes = uploaded->storage.size();
            prog = aux->shared_plans->plans.insert(key, std::move(uploaded), bytes);
        }
        return prog;
    };

    const auto base_bindings = make_bindings(!can_onchip_decode, false);
    const uint64_t dom0_b = domains.empty() ? 0ULL : domains[0].kv_bucket;
    const uint64_t dom1_b = domains.size() > 1 ? domains[1].kv_bucket : 0ULL;
    const uint64_t topo_id = (static_cast<uint64_t>(rt.topology().core_start) << 8) | rt.num_cores();

    if (can_onchip_decode) {
        // M == 1: 100% on-chip decode in bounded cached segments (zero per-token JIT recompile!)
        bool all_shifted = true;
        for (const auto& d : domains) {
            if (!d.single_shifted_write) { all_shifted = false; break; }
        }
        for (size_t seg_start = 0; seg_start < g.visits.size(); seg_start += kDecodeVisitsPerSegment) {
            const size_t seg_end = std::min(g.visits.size(), seg_start + kDecodeVisitsPerSegment);
            auto emit_seg = [&](MultiCoreCmdBuffer& cmd) {
                uint16_t msg = 0x18;
                for (size_t vi = seg_start; vi < seg_end; ++vi) {
                    emit_visit_pre_moe(cmd, wtable, g, *aux, sc, domains, vbinds,
                                       tau_dyn_off, vi, 1u, /*onchip_moe_decode=*/true, msg);
                }
            };
            if (all_shifted) {
                BackendContext::SparseKey key = {
                    0x4C4F4F5044454301ULL, g.structural_hash, topo_id,
                    seg_start, seg_end, dom0_b, dom1_b,
                    static_cast<uint64_t>(vbinds[seg_start].conv_state_base_off),
                    static_cast<uint64_t>(g.visits[seg_start].conv_rs_head),
                    vbinds[seg_start].kv_read_base_off,
                    vbinds[seg_start].kv_read_stream_stride_b, 0
                };
                auto prog = get_or_build(key, emit_seg);
                launch_program(ctx, rt, *prog, base_bindings);
            } else {
                MultiCoreCmdBuffer cmd(rt.topology());
                emit_seg(cmd);
                cmd.finalize();
                launch_dynamic_cmd(ctx, rt, *aux->shared_plans, cmd, base_bindings);
            }
        }
    } else {
        // M > 1 Prefill: per-visit Attention+Router (Tag 11 FP32) -> host Top-K route -> Bucketed SiTU MoE + Conv
        std::vector<float> router_probs;
        std::vector<float> flat_routing_w;
        for (size_t vi = 0; vi < g.visits.size(); ++vi) {
            const auto& v = g.visits[vi];
            const auto& va = aux->visits[vi];
            const auto& vb = vbinds[vi];

            // Part A: Attention + Pre-FFN + FP32 Sigmoid Router -> Tag 11
            // Prefill kv_bucket advances on every chunk, so use the fixed-slot reusable dynamic
            // command buffer instead of allocating one-shot cached StaticPrograms per (vi, kv_bucket).
            {
                MultiCoreCmdBuffer cmd_a(rt.topology());
                uint16_t msg = 0x18;
                emit_visit_pre_moe(cmd_a, wtable, g, *aux, sc, domains, vbinds,
                                   tau_dyn_off, vi, M, /*onchip_moe_decode=*/false, msg);
                cmd_a.finalize();
                launch_dynamic_cmd(ctx, rt, *aux->shared_plans, cmd_a, base_bindings);
            }

            // Host Top-K routing from FP32 sigmoid probs on Tag 11
            router_probs.resize(static_cast<size_t>(M) * v.n_experts);
            ctx.router_ion.download(router_probs.data(), router_probs.size() * sizeof(float), 0);

            MoeRoutingParams rp;
            rp.n_experts = v.n_experts;
            rp.top_k = v.top_k;
            rp.gating_func = MoeGatingFunc::Sigmoid;
            rp.normalize_weights = true;
            rp.norm_eps = v.expert_norm_eps;
            rp.weights_scale = v.expert_weights_scale;

            MoeRouteResult route = moe_route_tokens(
                router_probs.data(), M, rp, /*scores_are_probs=*/true,
                va.has_exp_probs_b ? va.exp_probs_b_host.data() : nullptr, /*max_bucket_tm=*/128u);
            ctx.neuron_ion.upload(route.gather_tok.data(), route.gather_tok.size() * sizeof(uint32_t),
                                  static_cast<size_t>(sc.gather_tok));
            ctx.rope_mask_ion.upload(route.expert_weights.data(), route.expert_weights.size() * sizeof(float),
                                     static_cast<size_t>(routing_w_dyn_off));

            // Part B: Bucketed SiTU Sparse MoE + ffn_post_conv (+ residual add) -> out_slot
            MultiCoreCmdBuffer cmd_b(rt.topology());
            uint16_t msg = 0x18;
            emit_visit_post_moe_prefill(cmd_b, wtable, g, *aux, sc, vb, vi, M, route, routing_w_dyn_off, msg);
            cmd_b.finalize();
            launch_dynamic_cmd(ctx, rt, *aux->shared_plans, cmd_b, base_bindings);
        }
    }

    // 6. Output Head: output_res_mix + output_norm -> [optional inp_out_ids gather] -> lm_head
    //    Skipped cleanly when n_out == 0 (e.g., first half of a perplexity chunk only filling KV/conv state)
    if (n_out > 0) {
        const auto head_bindings = make_bindings(false, true);
        {
            auto emit_head_norm = [&](MultiCoreCmdBuffer& cmd) {
                uint16_t msg = 0x18;
                DepthMixConfig dm;
                dm.M = M;
                dm.hidden = H;
                dm.n_states = static_cast<uint32_t>(g.output_res_mix.state_slots.size());
                dm.n_queries = 1u;
                dm.rms_eps = g.output_res_mix.rms_eps;
                dm.score_scale = g.output_res_mix.score_scale;
                dm.tag_act = kTagActNeuron;
                dm.tag_aux = kTagAux;
                dm.offset_query = aux->output_res_q_off;
                for (uint32_t s = 0; s < dm.n_states; ++s) {
                    dm.state_offsets[s] = sc.slots[g.output_res_mix.state_slots[s]];
                }
                dm.out_offsets[0] = sc.ffn_mixed;
                dm.emit_end_barrier = true;
                dm.barrier_msg_id = msg++;
                emit_depth_mix_4core(cmd, dm);

                emit_rmsnorm(cmd, M, H, g.output_norm_eps, true,
                             aux->output_norm_tag, aux->output_norm_off,
                             sc.ffn_mixed, sc.ffn_normed, msg);

                if (!g.inp_out_ids || (M == 1u && n_out == 1u && out_ids[0] == 0)) {
                    emit_dq2_proj(cmd, wtable, *aux, g.lm_head_w, n_out,
                                  kTagActNeuron, sc.ffn_normed, kTagLogitsOut, 0, msg);
                }
            };

            const bool fused_lm = (!g.inp_out_ids || (M == 1u && n_out == 1u && out_ids[0] == 0));
            BackendContext::SparseKey hkey = {
                0x4C4F4F5048454144ULL, g.structural_hash, topo_id,
                M, n_out, fused_lm ? 1ULL : 0ULL, 0, 0, 0, 0, 0, 0
            };
            auto hprog = get_or_build(hkey, emit_head_norm);
            launch_program(ctx, rt, *hprog, head_bindings);

            if (!fused_lm) {
                // Gather selected output rows [n_out, H] BF16 on host, upload to sc.ffn_mixed, run lm_head
                std::vector<uint16_t> all_h(static_cast<size_t>(M) * H);
                ctx.neuron_ion.download(all_h.data(), all_h.size() * sizeof(uint16_t),
                                        static_cast<size_t>(sc.ffn_normed));
                std::vector<uint16_t> sel_h(static_cast<size_t>(n_out) * H);
                for (uint32_t r = 0; r < n_out; ++r) {
                    const int32_t idx = out_ids[r];
                    if (idx < 0 || static_cast<uint32_t>(idx) >= M) return fail("out_id_oob");
                    std::memcpy(sel_h.data() + static_cast<size_t>(r) * H,
                                all_h.data() + static_cast<size_t>(idx) * H, H * sizeof(uint16_t));
                }
                ctx.neuron_ion.upload(sel_h.data(), sel_h.size() * sizeof(uint16_t),
                                      static_cast<size_t>(sc.ffn_mixed));

                BackendContext::SparseKey lkey = {
                    0x4C4F4F504C4D4844ULL, g.structural_hash, topo_id, n_out, 0, 0, 0, 0, 0, 0, 0, 0
                };
                auto lprog = get_or_build(lkey, [&](MultiCoreCmdBuffer& cmd) {
                    uint16_t msg = 0x18;
                    emit_dq2_proj(cmd, wtable, *aux, g.lm_head_w, n_out,
                                  kTagActNeuron, sc.ffn_mixed, kTagLogitsOut, 0, msg);
                });
                launch_program(ctx, rt, *lprog, head_bindings);
            }
        }

        // 7. Readback logits [n_out, vocab_padded] BF16 -> apply logit_softcap + unpadded vocab crop -> g.logits_tensor
        const size_t pad_elems = static_cast<size_t>(n_out) * g.vocab_padded;
        ctx.host_bf16_out.resize(pad_elems);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), pad_elems * sizeof(uint16_t), 0);

        const uint32_t vu = g.vocab_unpadded;
        const uint32_t vp = g.vocab_padded;
        ctx.host_f32_out.resize(static_cast<size_t>(n_out) * vu);
        if (g.logit_softcap > 0.0f) {
            const float cap = g.logit_softcap;
            const float inv_cap = 1.0f / cap;
            for (uint32_t r = 0; r < n_out; ++r) {
                const uint16_t* src = ctx.host_bf16_out.data() + static_cast<size_t>(r) * vp;
                float* dst = ctx.host_f32_out.data() + static_cast<size_t>(r) * vu;
                bf16_to_f32_vec(src, dst, vu);
                for (uint32_t j = 0; j < vu; ++j) {
                    dst[j] = cap * std::tanh(dst[j] * inv_cap);
                }
            }
        } else {
            for (uint32_t r = 0; r < n_out; ++r) {
                bf16_to_f32_vec(ctx.host_bf16_out.data() + static_cast<size_t>(r) * vp,
                                ctx.host_f32_out.data() + static_cast<size_t>(r) * vu, vu);
            }
        }
        write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(),
                               ctx.host_f32_out.size() * sizeof(float), /*keep_shadow=*/true);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
