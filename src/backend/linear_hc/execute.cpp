#include "execute.hpp"

#include "backend/buffer.hpp"
#include "backend/conversion.hpp"
#include "backend/sampling.hpp"
#include "backend/sequence.hpp"
#include "backend/tensor.hpp"
#include "backend/weight_tags.hpp"
#include "backend/workers.hpp"
#include "cv84x6/jit_linear_hc.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

namespace {

constexpr uint8_t kTagIdxKvRead = 16u;
constexpr uint8_t kTagIdxKvWrite = 17u;
constexpr uint8_t kTagSparseKv = 18u;
constexpr uint8_t kTagIdxScores = 19u;
constexpr uint8_t kTagIdxMask = 20u;

// Dedicated tag slots used exclusively inside layer-agnostic sub-chunked gdp_core launches
// (which never touch KV/indexer/wtable tags, so zero collision with kTagIdx* / kTagSparseKv).
constexpr uint8_t kTagGdpQIn = 16u;
constexpr uint8_t kTagGdpKIn = 17u;
constexpr uint8_t kTagGdpVIn = 18u;
constexpr uint8_t kTagGdpGOut = 19u;
constexpr uint8_t kTagGdpAlpha = 20u;
constexpr uint8_t kTagGdpBeta = 21u;
constexpr uint8_t kTagGdpOut = 22u;
constexpr uint8_t kTagGdpWyConst = 23u;

constexpr uint32_t kPrefillDefaultMaxChunk = 2048u;
constexpr uint32_t kGdpSubChunkMax = 512u; // Sub-chunk GDP WY core to 512 tok (1x 8 MiB shared plan + -140 MiB ION!)
constexpr uint32_t kPrefillWaveCapRows = 12288u; // 12288 * 4096 * 2B = 96 MiB bounded packed_act (fits M=2048 k=10 in 2 waves!)
constexpr uint32_t kIota1BasedDefaultCap = 16384u; // 64 KiB U32 [1..16384] for on-chip sparse bottom-K decode

} // namespace

// Model-scoped auxiliary ION pack and host scalars.

struct LinearWeightBinding {
    bool is_quantized = false;
    uint8_t tag = kTagLayerWeights;
    RepackedTensorInfo qmeta{};
    // When !is_quantized: BF16 [N_pad, K] in aux_ion (tag = 13)
    uint64_t bf16_off = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t N_pad = 0;
};

struct LinearHcLayerAux {
    std::array<float, kLinearHcMaxStreams> attn_read = {};
    std::array<float, kLinearHcMaxStreams> attn_write = {};
    std::array<float, kLinearHcMaxStreams * kLinearHcMaxStreams> attn_mix = {};
    std::array<float, kLinearHcMaxStreams> moe_read = {};
    std::array<float, kLinearHcMaxStreams> ffn_read = {};
    std::array<float, kLinearHcMaxStreams> ffn_write = {};
    std::array<float, kLinearHcMaxStreams * kLinearHcMaxStreams> ffn_mix = {};

    // GDP per-layer 256B-aligned aux pack in aux_ion (Tag 13):
    //   [0]              : transposed conv1d [4, channels] F32
    //   [gdp_ssm_a_rel]  : ssm_a [H] F32
    //   [gdp_dt_bias_rel]: dt_bias [H] F32
    //   [gdp_ssm_norm_rel]: ssm_norm [H * V] F32
    // Enables a single layer-agnostic gdp_core StaticProgram across all GDP layers via Tag-13 shift!
    uint64_t gdp_conv_w_off = 0;
    uint64_t gdp_ssm_a_rel = 0;
    uint64_t gdp_dt_bias_rel = 0;
    uint64_t gdp_ssm_norm_rel = 0;
    LinearWeightBinding gdp_alpha;
    LinearWeightBinding gdp_beta;

    // Direct indexer weights (may be quantized or float->BF16 in aux_ion)
    LinearWeightBinding idx_k_proj;
    LinearWeightBinding idx_q_proj;
    LinearWeightBinding idx_w_proj;

    // MoE router weight & optional bias
    LinearWeightBinding router_w;
    bool has_exp_probs_b = false;
    uint64_t exp_probs_b_off = 0;
    std::vector<float> exp_probs_b_host;
};

struct LinearHcSharedPlanCache {
    // Single model-scoped bounded plan cache shared across all structural_hash variants
    // (e.g., d=0 dense FA vs d=2048 sparse FA, -ub 512 vs -ub 2048) so switching contexts
    // never leaks duplicate ION plan caches and non-FA layers hit 100% across d=0 -> d=2048!
    detail::BoundedCache<BackendContext::SparseKey, detail::StaticProgram, BackendContext::ShapeHash>
        plans{512, 320u << 20};
};

struct LinearHcAuxPack {
    IonBuffer aux_ion;
    uint64_t iota_u32_off = 0;
    uint64_t iota_1based_u32_off = 0;
    uint32_t iota_1based_cap = 0;
    uint32_t max_experts = 0;
    std::array<float, kLinearHcMaxStreams> head_read = {};
    std::vector<LinearHcLayerAux> layers;

    // Model-scoped cached weight-buffer table & static topology metadata (eliminates
    // ~450 mutex locks + repacked_map hash lookups on every M==1 decode token!)
    WeightTagTable weights;
    size_t first_fa_idx = SIZE_MAX;
    size_t first_gdp_idx = SIZE_MAX;
    size_t n_gdp_layers = 0;
    uint32_t gdp_h = 0, gdp_d = 0, gdp_v = 0, gdp_r = 0, gdp_ch = 0;
    uint32_t fa_nh = 0, fa_nkv = 0, fa_hd = 0;
    uint32_t idx_hd = 0;
    uint32_t max_ffn_dense = 0, lat_dim = 0, max_ffn_exp = 0, max_ffn_shexp = 0;
    uint32_t max_top_k = 0;
    bool any_logit_bias = false;
    bool all_moe_sliced = true;

    uint64_t non_fa_aux_layout_hash = 0;

    std::shared_ptr<LinearHcSharedPlanCache> shared_plans;
};

namespace {

bool is_float_linear(const ggml_tensor* t) {
    return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
}

void fetch_small_f32(const ggml_tensor* t, float* dst, size_t max_elems) {
    if (!t) return;
    auto vals = fetch_tensor_as_f32_flat(t);
    const size_t n = std::min(vals.size(), max_elems);
    for (size_t i = 0; i < n; ++i) dst[i] = vals[i];
}

std::shared_ptr<LinearHcAuxPack> build_linear_hc_aux_pack(BareRuntime& rt, const MatchedLlmGraph& g,
                                                          WeightTagTable& wtable) {
    auto pack = std::make_shared<LinearHcAuxPack>();
    pack->layers.resize(g.layers.size());
    fetch_small_f32(g.lhc_head_read.w_read, pack->head_read.data(), g.hc_mult);

    size_t total_bytes = 0;
    auto reserve = [&](size_t bytes) -> uint64_t {
        uint64_t off = total_bytes;
        total_bytes += align_up_sz(bytes, 4096u);
        return off;
    };

    struct PendingBf16 {
        const ggml_tensor* t;
        uint64_t dst_off;
        uint32_t K;
        uint32_t N;
        uint32_t N_pad;
    };
    std::vector<PendingBf16> pending_bf16;

    auto plan_linear = [&](const ggml_tensor* t, LinearWeightBinding& out) -> bool {
        if (!t) return true;
        out.K = static_cast<uint32_t>(t->ne[0]);
        out.N = static_cast<uint32_t>(t->ne[1]);
        if (!is_float_linear(t) && (out.N % 16u) == 0 && wtable.resolve_repacked(t, out.tag, out.qmeta)) {
            out.is_quantized = true;
            out.N_pad = out.N;
            return true;
        }
        out.is_quantized = false;
        out.tag = 13u;
        out.N_pad = align_up(out.N, 16u);
        out.bf16_off = reserve(static_cast<size_t>(out.N_pad) * out.K * sizeof(uint16_t));
        pending_bf16.push_back({t, out.bf16_off, out.K, out.N, out.N_pad});
        return true;
    };

    uint32_t max_experts = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& la = pack->layers[i];
        fetch_small_f32(l.lhc_attn_read.w_read, la.attn_read.data(), g.hc_mult);
        fetch_small_f32(l.lhc_attn_write.w_write, la.attn_write.data(), g.hc_mult);
        fetch_small_f32(l.lhc_attn_write.w_mix, la.attn_mix.data(), static_cast<size_t>(g.hc_mult) * g.hc_mult);
        if (l.lhc_moe_read.active) {
            fetch_small_f32(l.lhc_moe_read.w_read, la.moe_read.data(), g.hc_mult);
        }
        if (l.has_ffn) {
            fetch_small_f32(l.lhc_ffn_read.w_read, la.ffn_read.data(), g.hc_mult);
            fetch_small_f32(l.lhc_ffn_write.w_write, la.ffn_write.data(), g.hc_mult);
            fetch_small_f32(l.lhc_ffn_write.w_mix, la.ffn_mix.data(), static_cast<size_t>(g.hc_mult) * g.hc_mult);
        }
        if (l.is_gdp) {
            const uint32_t ch = static_cast<uint32_t>(l.gdp.conv_w->ne[1]);
            const size_t conv_bytes = align_up_sz(static_cast<size_t>(l.gdp.conv_kernel) * ch * sizeof(float), 256u);
            const size_t ssm_a_bytes = align_up_sz(static_cast<size_t>(l.gdp.num_heads) * sizeof(float), 256u);
            const size_t dt_b_bytes = align_up_sz(static_cast<size_t>(l.gdp.num_heads) * sizeof(float), 256u);
            const size_t norm_bytes = align_up_sz(static_cast<size_t>(l.gdp.num_heads) * l.gdp.val_dim * sizeof(float), 256u);
            la.gdp_conv_w_off = reserve(conv_bytes + ssm_a_bytes + dt_b_bytes + norm_bytes);
            la.gdp_ssm_a_rel = conv_bytes;
            la.gdp_dt_bias_rel = conv_bytes + ssm_a_bytes;
            la.gdp_ssm_norm_rel = conv_bytes + ssm_a_bytes + dt_b_bytes;
            if (!plan_linear(l.gdp.walpha, la.gdp_alpha) || !plan_linear(l.gdp.wbeta, la.gdp_beta)) {
                throw std::runtime_error("linear_hc: failed to bind GDP alpha/beta weights");
            }
        } else if (l.direct_idx.active) {
            if (!plan_linear(l.direct_idx.k_proj, la.idx_k_proj)) {
                throw std::runtime_error("linear_hc: failed to bind indexer k_proj");
            }
        }
        if (l.is_moe) {
            max_experts = std::max(max_experts, l.moe.n_experts);
            if (!plan_linear(l.moe.gate_inp_w, la.router_w)) {
                throw std::runtime_error("linear_hc: failed to bind MoE router weight");
            }
            if (l.moe.exp_probs_b != nullptr) {
                la.has_exp_probs_b = true;
                la.exp_probs_b_off = reserve(static_cast<size_t>(l.moe.n_experts) * sizeof(float));
            }
        }
    }
    pack->max_experts = max_experts;
    pack->iota_u32_off = (max_experts > 0) ? reserve(static_cast<size_t>(max_experts) * sizeof(uint32_t)) : 0ULL;
    bool has_any_idx = false;
    for (const auto& l : g.layers) {
        if (!l.is_gdp && l.direct_idx.active) { has_any_idx = true; break; }
    }
    if (has_any_idx) {
        pack->iota_1based_cap = kIota1BasedDefaultCap;
        pack->iota_1based_u32_off = reserve(static_cast<size_t>(pack->iota_1based_cap) * sizeof(uint32_t));
    }
    // Hash all non-sparse Tag-13 offsets BEFORE reserving sparse-only idx_q/w projections, so
    // non-FA plans (GDP, Dense FFN, MoE router/shexp/post) stay 100% cache-identical across
    // sparse=0 (d=0) <-> sparse=1 (d=2048) transitions!
    {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(pack->iota_u32_off);
        mix(pack->iota_1based_u32_off);
        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& la = pack->layers[i];
            mix(la.gdp_conv_w_off);
            mix(la.gdp_alpha.bf16_off);
            mix(la.gdp_beta.bf16_off);
            mix(la.idx_k_proj.bf16_off);
            mix(la.router_w.bf16_off);
            mix(la.exp_probs_b_off);
        }
        pack->non_fa_aux_layout_hash = h;
    }
    // Reserve sparse-only indexer q/w projections at the tail of aux_ion so they never shift
    // any non-FA or idx_k offsets!
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& la = pack->layers[i];
        if (!l.is_gdp && l.direct_idx.active && l.direct_idx.sparse_active) {
            if (!plan_linear(l.direct_idx.q_proj, la.idx_q_proj) ||
                !plan_linear(l.direct_idx.w_proj, la.idx_w_proj)) {
                throw std::runtime_error("linear_hc: failed to bind indexer q/w proj");
            }
        }
    }

    pack->aux_ion = rt.alloc_ion(std::max<size_t>(total_bytes, 4096u));
    if (max_experts > 0) {
        std::vector<uint32_t> iota(max_experts);
        for (uint32_t e = 0; e < max_experts; ++e) iota[e] = e;
        pack->aux_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), static_cast<size_t>(pack->iota_u32_off));
    }
    if (pack->iota_1based_cap > 0) {
        std::vector<uint32_t> iota1(pack->iota_1based_cap);
        for (uint32_t i = 0; i < pack->iota_1based_cap; ++i) iota1[i] = i + 1u;
        pack->aux_ion.upload(iota1.data(), iota1.size() * sizeof(uint32_t),
                             static_cast<size_t>(pack->iota_1based_u32_off));
    }

    std::vector<uint16_t> bf_tmp;
    for (const auto& pb : pending_bf16) {
        auto f32 = fetch_tensor_as_f32_flat(pb.t);
        bf_tmp.assign(static_cast<size_t>(pb.N_pad) * pb.K, 0u);
        const size_t n_elems = std::min(f32.size(), static_cast<size_t>(pb.N) * pb.K);
        f32_to_bf16_vec(f32.data(), bf_tmp.data(), n_elems);
        pack->aux_ion.upload(bf_tmp.data(), bf_tmp.size() * sizeof(uint16_t), static_cast<size_t>(pb.dst_off));
    }

    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& la = pack->layers[i];
        if (l.is_gdp) {
            const uint32_t k = l.gdp.conv_kernel;
            const uint32_t ch = static_cast<uint32_t>(l.gdp.conv_w->ne[1]);
            auto raw = fetch_tensor_as_f32_flat(l.gdp.conv_w);
            std::vector<float> tmaj(static_cast<size_t>(k) * ch, 0.0f);
            for (uint32_t c = 0; c < ch; ++c) {
                for (uint32_t tap = 0; tap < k; ++tap) {
                    const size_t si = static_cast<size_t>(c) * k + tap;
                    if (si < raw.size()) tmaj[static_cast<size_t>(tap) * ch + c] = raw[si];
                }
            }
            pack->aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(la.gdp_conv_w_off));
            auto ssm_a_f = fetch_tensor_as_f32_flat(l.gdp.ssm_a);
            auto dt_b_f = fetch_tensor_as_f32_flat(l.gdp.dt_bias);
            auto ssm_n_f = fetch_tensor_as_f32_flat(l.gdp.ssm_norm);
            pack->aux_ion.upload(ssm_a_f.data(), static_cast<size_t>(l.gdp.num_heads) * sizeof(float),
                                 static_cast<size_t>(la.gdp_conv_w_off + la.gdp_ssm_a_rel));
            pack->aux_ion.upload(dt_b_f.data(), static_cast<size_t>(l.gdp.num_heads) * sizeof(float),
                                 static_cast<size_t>(la.gdp_conv_w_off + la.gdp_dt_bias_rel));
            pack->aux_ion.upload(ssm_n_f.data(), static_cast<size_t>(l.gdp.num_heads) * l.gdp.val_dim * sizeof(float),
                                 static_cast<size_t>(la.gdp_conv_w_off + la.gdp_ssm_norm_rel));
        }
        if (l.is_moe && l.moe.exp_probs_b != nullptr) {
            la.exp_probs_b_host = fetch_tensor_as_f32_flat(l.moe.exp_probs_b);
            if (la.exp_probs_b_host.size() < l.moe.n_experts ||
                !std::all_of(la.exp_probs_b_host.begin(), la.exp_probs_b_host.end(),
                             [](float v) { return std::isfinite(v); })) {
                throw std::domain_error("linear_hc: invalid MoE router bias");
            }
            pack->aux_ion.upload(la.exp_probs_b_host.data(),
                                 static_cast<size_t>(l.moe.n_experts) * sizeof(float),
                                 static_cast<size_t>(la.exp_probs_b_off));
        }
    }

    pack->weights = wtable;
    return pack;
}

// ----------------------------------------------------------------------------
// Scratch Layout in neuron_ion (Tag 4)
// ----------------------------------------------------------------------------

struct LinearHcScratch {
    // Persistent across a layer (live simultaneously)
    uint64_t streams = 0;      // [M, S * H] BF16
    uint64_t x_in = 0;         // [M, H] BF16
    uint64_t shortcut = 0;     // [M, H] BF16 (live across attention when MoE layer)
    uint64_t update = 0;       // [M, H] BF16
    uint64_t gdp_wy_const = 0; // Static WY constants (for M > 8)

    // Phase-aliased region (GDP / MQA+Indexer / Dense FFN / Latent MoE)
    uint64_t phase_base = 0;

    // GDP sub-layout
    uint64_t gdp_q_in = 0;
    uint64_t gdp_k_in = 0;
    uint64_t gdp_v_in = 0;
    uint64_t gdp_g_out = 0;
    uint64_t gdp_alpha = 0;
    uint64_t gdp_beta = 0;
    uint64_t gdp_alpha_pad = 0;
    uint64_t gdp_beta_pad = 0;
    uint64_t gdp_out = 0;
    // Relocatable GDP internal scratch (sized to gdp_core_M <= M; 256B-aligned base!)
    uint64_t gdp_scratch_base = 0;
    uint32_t gdp_core_M = 0;
    uint64_t gdp_conv_buf = 0;
    uint64_t gdp_q_act = 0;
    uint64_t gdp_k_act = 0;
    uint64_t gdp_v_act = 0;
    uint64_t gdp_g_buf = 0;
    uint64_t gdp_beta_buf = 0;
    uint64_t gdp_o_buf = 0;

    // MQA + Direct Indexer sub-layout
    uint64_t fa_q = 0;
    uint64_t fa_k = 0;
    uint64_t fa_v = 0;
    uint64_t fa_out = 0;
    uint64_t idx_k_raw = 0;
    uint64_t idx_k_norm = 0;
    uint64_t idx_q_norm = 0;
    uint64_t idx_q = 0;
    uint64_t idx_w_pad = 0;
    uint64_t idx_w = 0;

    // Dense ReLU^2 FFN sub-layout
    uint64_t ffn_mid = 0;

    // Latent MoE sub-layout
    uint64_t latent_in = 0;
    uint64_t latent_out = 0;
    uint64_t latent_norm = 0;
    uint64_t shexp_mid = 0;
    uint64_t shexp_out = 0;
    uint64_t routed_out = 0;
    // Decode on-chip MoE
    uint64_t router_scores = 0;
    uint64_t top_idx_eu = 0;
    uint64_t top_w_eu = 0;
    uint64_t exp_act = 0;
    // Prefill bucketed MoE
    uint64_t packed_in = 0;
    uint64_t packed_out = 0;
    uint64_t packed_act = 0;
    uint32_t wave_cap_rows = 0;

    uint64_t total_bytes = 0;
};

LinearHcScratch plan_linear_hc_scratch(uint32_t M, uint32_t H, uint32_t S,
                                       uint32_t gdp_h, uint32_t gdp_d, uint32_t gdp_v, uint32_t gdp_r,
                                       uint32_t fa_nh, uint32_t fa_nkv, uint32_t fa_hd,
                                       uint32_t idx_nh, uint32_t idx_hd,
                                       uint32_t max_ffn_dense, uint32_t lat_dim,
                                       uint32_t max_ffn_exp, uint32_t max_ffn_shexp,
                                       uint32_t max_experts, uint32_t max_top_k,
                                       bool is_onchip_decode, bool direct_gather = false,
                                       uint32_t gdp_core_M_in = 0) {
    LinearHcScratch s{};
    uint64_t off = 0;
    auto alloc = [&](uint64_t& cur, size_t bytes) -> uint64_t {
        uint64_t r = cur;
        cur += align_up_sz(bytes, 256u);
        return r;
    };

    s.streams = alloc(off, static_cast<size_t>(M) * S * H * 2u);
    s.x_in = alloc(off, static_cast<size_t>(M) * H * 2u);
    s.shortcut = alloc(off, static_cast<size_t>(M) * H * 2u);
    s.update = alloc(off, static_cast<size_t>(M) * H * 2u);
    if (gdp_h > 0 && M > 8u) {
        std::vector<uint8_t> tmp_wy;
        fill_gdn_wy_constants(tmp_wy, kGdnWyChunkSize);
        s.gdp_wy_const = alloc(off, tmp_wy.size());
    }
    s.phase_base = off;
    uint64_t peak = off;

    // 1. GDP phase: I/O sized to M (weights read once!), internal WY scratch sized to gM <= M
    if (gdp_h > 0) {
        uint64_t g = s.phase_base;
        const uint32_t gM = (gdp_core_M_in > 0u) ? std::min(M, gdp_core_M_in) : M;
        s.gdp_core_M = gM;
        const size_t core_cbuf = align_up_sz(static_cast<size_t>(3u + gM) * gdp_d * 2u, 256u);
        s.gdp_q_in = alloc(g, static_cast<size_t>(M) * gdp_h * gdp_d * 2u);
        s.gdp_k_in = alloc(g, static_cast<size_t>(M) * gdp_r * gdp_h * gdp_d * 2u);
        s.gdp_v_in = alloc(g, static_cast<size_t>(M) * gdp_r * gdp_h * gdp_v * 2u);
        s.gdp_g_out = alloc(g, static_cast<size_t>(M) * gdp_h * gdp_v * 2u);
        s.gdp_alpha = alloc(g, static_cast<size_t>(M) * align_up(gdp_h, 16u) * 2u);
        s.gdp_beta = alloc(g, static_cast<size_t>(M) * align_up(gdp_r * gdp_h, 16u) * 2u);
        s.gdp_alpha_pad = alloc(g, static_cast<size_t>(M) * align_up(gdp_h, 16u) * 2u);
        s.gdp_beta_pad = alloc(g, static_cast<size_t>(M) * align_up(gdp_r * gdp_h, 16u) * 2u);
        s.gdp_out = alloc(g, static_cast<size_t>(M) * gdp_h * gdp_v * 2u);
        s.gdp_scratch_base = g;
        s.gdp_conv_buf = alloc(g, static_cast<size_t>(kCoreNum) * core_cbuf);
        s.gdp_q_act = alloc(g, static_cast<size_t>(gdp_h) * gM * std::max<size_t>(4u, static_cast<size_t>(gdp_r) * 2u) * gdp_d);
        s.gdp_k_act = alloc(g, static_cast<size_t>(gdp_h) * gM * gdp_r * gdp_d * 4u);
        s.gdp_v_act = alloc(g, static_cast<size_t>(gdp_h) * gM * gdp_r * gdp_v * 4u);
        s.gdp_g_buf = alloc(g, static_cast<size_t>(gdp_h) * gM * gdp_r * 4u);
        s.gdp_beta_buf = alloc(g, static_cast<size_t>(gdp_h) * gM * gdp_r * 4u);
        s.gdp_o_buf = alloc(g, static_cast<size_t>(gdp_h) * gM * gdp_r * gdp_v * 4u);
        peak = std::max(peak, g);
    }

    // 2. MQA + Direct Indexer phase
    if (fa_nh > 0) {
        uint64_t f = s.phase_base;
        s.fa_q = alloc(f, static_cast<size_t>(M) * fa_nh * fa_hd * 2u);
        s.fa_k = alloc(f, static_cast<size_t>(M) * fa_nkv * fa_hd * 2u);
        s.fa_v = alloc(f, static_cast<size_t>(M) * fa_nkv * fa_hd * 2u);
        s.fa_out = alloc(f, static_cast<size_t>(M) * fa_nh * fa_hd * 2u);
        if (idx_hd > 0) {
            s.idx_k_raw = alloc(f, static_cast<size_t>(M) * idx_hd * 2u);
            s.idx_k_norm = alloc(f, static_cast<size_t>(M) * idx_hd * 2u);
            s.idx_q_norm = alloc(f, static_cast<size_t>(M) * H * 2u);
            s.idx_q = alloc(f, static_cast<size_t>(M) * std::max(1u, idx_nh) * idx_hd * 2u);
            s.idx_w_pad = alloc(f, static_cast<size_t>(M) * align_up(std::max(1u, idx_nh), 16u) * 2u);
            s.idx_w = alloc(f, static_cast<size_t>(M) * align_up(std::max(1u, idx_nh), 16u) * 2u);
        }
        peak = std::max(peak, f);
    }

    // 3. Dense ReLU^2 FFN phase
    if (max_ffn_dense > 0) {
        uint64_t d = s.phase_base;
        s.ffn_mid = alloc(d, static_cast<size_t>(M) * max_ffn_dense * 2u);
        peak = std::max(peak, d);
    }

    // 4. Latent MoE phase
    if (max_experts > 0 && lat_dim > 0) {
        uint64_t m = s.phase_base;
        s.latent_in = alloc(m, static_cast<size_t>(M) * lat_dim * 2u);
        s.latent_out = alloc(m, static_cast<size_t>(M) * lat_dim * 2u);
        s.latent_norm = alloc(m, static_cast<size_t>(M) * lat_dim * 2u);
        s.shexp_mid = alloc(m, static_cast<size_t>(M) * std::max(64u, max_ffn_shexp) * 2u);
        s.shexp_out = alloc(m, static_cast<size_t>(M) * H * 2u);
        s.routed_out = alloc(m, static_cast<size_t>(M) * H * 2u);
        if (is_onchip_decode) {
            s.router_scores = alloc(m, static_cast<size_t>(max_experts) * 4u);
            s.top_idx_eu = alloc(m, static_cast<size_t>(max_top_k) * kEuBytes);
            s.top_w_eu = alloc(m, static_cast<size_t>(max_top_k) * kEuBytes);
            s.exp_act = alloc(m, static_cast<size_t>(max_top_k) * max_ffn_exp * 2u);
        } else {
            const uint32_t P = M * max_top_k;
            const uint32_t cap = static_cast<uint32_t>(std::max(1024, env_int("CV84X6_LHC_WAVE_CAP", static_cast<int>(kPrefillWaveCapRows))));
            s.wave_cap_rows = std::min(P, cap);
            s.packed_in = direct_gather ? 0ULL : alloc(m, static_cast<size_t>(P) * lat_dim * 2u);
            s.packed_out = alloc(m, static_cast<size_t>(P) * lat_dim * 2u);
            s.packed_act = alloc(m, static_cast<size_t>(s.wave_cap_rows) * max_ffn_exp * 2u);
        }
        peak = std::max(peak, m);
    }

    s.total_bytes = align_up_sz(peak, 4096u);
    return s;
}

// ----------------------------------------------------------------------------
// Low-Level ISA Helper for 2D Strided BF16 Copy via Core 0 LMEM (S2L -> L2S)
// Avoids any hardware S2S c-dimension stride quirks across arbitrary row counts.
void emit_bf16_s2s_2d_core0(MultiCoreCmdBuffer& cmd, uint32_t rows, uint32_t cols,
                            uint32_t src_stride, uint32_t dst_stride,
                            uint8_t src_tag, uint64_t src_off,
                            uint8_t dst_tag, uint64_t dst_off, uint16_t& msg) {
    if (rows == 0 || cols == 0) return;
    if (src_stride < cols || dst_stride < cols) {
        throw std::invalid_argument("emit_bf16_s2s_2d_core0: stride < cols");
    }
    const uint32_t w_eu = align_up(cols, kEuBytes / 2u);
    if (cols > UINT16_MAX || static_cast<uint64_t>(w_eu) * 2ULL > kLaneSize) {
        throw std::invalid_argument("emit_bf16_s2s_2d_core0: row width exceeds LMEM lane capacity");
    }
    const uint32_t max_slices = kLaneSize / (w_eu * 2u);
    const uint32_t max_tile_rows = std::min<uint32_t>(max_slices, UINT16_MAX / kNpuNum) * kNpuNum;
    const uint32_t tile_rows = std::min<uint32_t>(rows, max_tile_rows);
    auto& st = cmd.core(0);
    for (uint32_t r0 = 0; r0 < rows; r0 += tile_rows) {
        const uint32_t tr = std::min(tile_rows, rows - r0);
        const uint32_t n_slices = div_up(tr, kNpuNum);
        if (static_cast<uint64_t>(n_slices) * w_eu * 2ULL > kLaneSize) {
            throw std::runtime_error("emit_bf16_s2s_2d_core0: LMEM tile overflow");
        }
        const uint64_t s_off = src_off + static_cast<uint64_t>(r0) * src_stride * 2ULL;
        const uint64_t d_off = dst_off + static_cast<uint64_t>(r0) * dst_stride * 2ULL;

        DmaTensorDesc s2l;
        s2l.stride_enable = 1;
        s2l.src_data_format = DmaFormat::Bf16;
        s2l.src_nsize = 1;
        s2l.src_csize = static_cast<uint16_t>(tr);
        s2l.src_hsize = 1;
        s2l.src_wsize = static_cast<uint16_t>(cols);
        s2l.src_nstride = tr * src_stride;
        s2l.src_cstride = src_stride;
        s2l.src_hstride = src_stride;
        s2l.src_wstride = 1;
        s2l.dst_nsize = 1;
        s2l.dst_csize = static_cast<uint16_t>(tr);
        s2l.dst_hsize = 1;
        s2l.dst_wsize = static_cast<uint16_t>(cols);
        s2l.dst_nstride = n_slices * w_eu;
        s2l.dst_cstride = w_eu;
        s2l.dst_hstride = w_eu;
        s2l.dst_wstride = 1;
        s2l.src_addr = make_tagged_addr(src_tag, s_off);
        s2l.dst_addr = make_lmem_dma_addr(0u);
        st.emit_dma_tensor(s2l);

        DmaTensorDesc l2s;
        l2s.stride_enable = 1;
        l2s.src_data_format = DmaFormat::Bf16;
        l2s.src_nsize = 1;
        l2s.src_csize = static_cast<uint16_t>(tr);
        l2s.src_hsize = 1;
        l2s.src_wsize = static_cast<uint16_t>(cols);
        l2s.src_nstride = n_slices * w_eu;
        l2s.src_cstride = w_eu;
        l2s.src_hstride = w_eu;
        l2s.src_wstride = 1;
        l2s.dst_nsize = 1;
        l2s.dst_csize = static_cast<uint16_t>(tr);
        l2s.dst_hsize = 1;
        l2s.dst_wsize = static_cast<uint16_t>(cols);
        l2s.dst_nstride = tr * dst_stride;
        l2s.dst_cstride = dst_stride;
        l2s.dst_hstride = dst_stride;
        l2s.dst_wstride = 1;
        l2s.src_addr = make_lmem_dma_addr(0u);
        l2s.dst_addr = make_tagged_addr(dst_tag, d_off);
        st.emit_dma_tensor(l2s);
    }
    cmd.emit_all_cores_barrier(msg++);
}

// Emit quantized or float->BF16 linear projection: [M, K] -> [M, N]
void emit_linear_proj(MultiCoreCmdBuffer& cmd, const LinearWeightBinding& wb,
                      uint32_t M, uint8_t tag_in, uint64_t off_in,
                      uint8_t tag_out, uint64_t off_out, uint64_t off_pad_tmp,
                      uint16_t& msg) {
    if (wb.is_quantized) {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = wb.K;
        mm.N = wb.N;
        mm.group_size = wb.qmeta.group_size;
        mm.weight_bits = wb.qmeta.weight_bits;
        mm.sym_zp_bf16 = wb.qmeta.sym_zp_bf16;
        mm.tag_input = tag_in;
        mm.offset_input = off_in;
        mm.tag_output = tag_out;
        mm.offset_output = off_out;
        mm.tag_weight = wb.tag;
        mm.tag_scale_zp = wb.tag;
        mm.offset_weight = wb.qmeta.w_offset;
        mm.offset_scale_zp = wb.qmeta.q_offset;
        mm.emit_barriers = true;
        mm.start_msg_id = msg++;
        mm.end_msg_id = msg++;
        emit_dq2_matmul_4core(cmd, mm);
    } else {
        const bool need_pack = (wb.N_pad != wb.N && M > 1u);
        Bf16MatMulConfig bm;
        bm.M = M;
        bm.K = wb.K;
        bm.N = wb.N_pad;
        bm.tag_input = tag_in;
        bm.offset_input = off_in;
        bm.tag_output = tag_out;
        bm.offset_output = need_pack ? off_pad_tmp : off_out;
        bm.tag_weight = wb.tag;
        bm.offset_weight = wb.bf16_off;
        bm.emit_barriers = true;
        bm.start_msg_id = msg++;
        bm.end_msg_id = msg++;
        emit_bf16_matmul_4core(cmd, bm);
        if (need_pack) {
            emit_bf16_s2s_2d_core0(cmd, M, wb.N, wb.N_pad, wb.N, tag_out, off_pad_tmp, tag_out, off_out, msg);
        }
    }
}

void emit_dq2_proj(MultiCoreCmdBuffer& cmd, WeightTagTable& wtable, const ggml_tensor* w_tensor,
                   uint32_t M, uint8_t tag_in, uint64_t off_in,
                   uint8_t tag_out, uint64_t off_out, uint16_t& msg) {
    uint8_t wtag = 0;
    RepackedTensorInfo meta{};
    if (!wtable.resolve_repacked(w_tensor, wtag, meta)) {
        throw std::runtime_error("linear_hc: missing repacked weight metadata");
    }
    Dq2MatMulConfig mm;
    mm.M = M;
    mm.K = static_cast<uint32_t>(w_tensor->ne[0]);
    mm.N = static_cast<uint32_t>(w_tensor->ne[1]);
    mm.group_size = meta.group_size;
    mm.weight_bits = meta.weight_bits;
    mm.sym_zp_bf16 = meta.sym_zp_bf16;
    mm.tag_input = tag_in;
    mm.offset_input = off_in;
    mm.tag_output = tag_out;
    mm.offset_output = off_out;
    mm.tag_weight = wtag;
    mm.tag_scale_zp = wtag;
    mm.offset_weight = meta.w_offset;
    mm.offset_scale_zp = meta.q_offset;
    mm.emit_barriers = true;
    mm.start_msg_id = msg++;
    mm.end_msg_id = msg++;
    emit_dq2_matmul_4core(cmd, mm);
}

void emit_dq2_relu_sqr_proj(MultiCoreCmdBuffer& cmd, WeightTagTable& wtable, const ggml_tensor* w_tensor,
                            uint32_t M, float cap_limit,
                            uint8_t tag_in, uint64_t off_in,
                            uint8_t tag_out, uint64_t off_out, uint16_t& msg) {
    uint8_t wtag = 0;
    RepackedTensorInfo meta{};
    if (!wtable.resolve_repacked(w_tensor, wtag, meta)) {
        throw std::runtime_error("linear_hc: missing repacked weight metadata");
    }
    Dq2ReluSqrConfig mm;
    mm.M = M;
    mm.K = static_cast<uint32_t>(w_tensor->ne[0]);
    mm.N = static_cast<uint32_t>(w_tensor->ne[1]);
    mm.group_size = meta.group_size;
    mm.weight_bits = meta.weight_bits;
    mm.sym_zp_bf16 = meta.sym_zp_bf16;
    mm.cap_limit = cap_limit;
    mm.tag_input = tag_in;
    mm.offset_input = off_in;
    mm.tag_output = tag_out;
    mm.offset_output = off_out;
    mm.tag_weight = wtag;
    mm.tag_scale_zp = wtag;
    mm.offset_weight = meta.w_offset;
    mm.offset_scale_zp = meta.q_offset;
    mm.emit_end_barrier = true;
    mm.barrier_msg_id = msg++;
    emit_dq2_relu_sqr_4core(cmd, mm);
}

// Helper: deterministic Top-K selection matching ggml_top_k (larger score wins; smaller index breaks ties)
void select_top_k_cells(const float* scores, uint32_t n_kv, uint32_t top_k,
                        std::vector<uint32_t>& out_indices) {
    const uint32_t k = std::min(top_k, n_kv);
    std::vector<uint32_t> order(n_kv);
    std::iota(order.begin(), order.end(), 0u);
    auto cmp = [&](uint32_t a, uint32_t b) {
        const float sa = scores[a];
        const float sb = scores[b];
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (k < n_kv) {
        std::nth_element(order.begin(), order.begin() + k, order.end(), cmp);
    }
    out_indices.assign(order.begin(), order.begin() + k);
    std::sort(out_indices.begin(), out_indices.end());
}

// Fast zero-alloc, zero-sort sparse causal mask builder for one prefill row.
// Bit-exact equivalent to select_top_k_cells + scatter onto base_row:
//   - When all valid causal entries fit in top_k (and all valid scores > -5e8f), copies base_row directly.
//   - When valid entries are contiguous [0..n_valid) and n_drop = n_valid - top_k < top_k,
//     copies base_row and drops ONLY the bottom n_drop entries (inverted tie-break: larger index dropped first!).
//   - Otherwise runs std::nth_element on reused scratch buffer without redundant std::sort.
void build_sparse_mask_row(const float* sc_row, const float* base_row, float* dst_row,
                           uint32_t n_kv_active, uint32_t kv_bucket, uint32_t top_k,
                           uint32_t n_valid, uint32_t max_valid_col,
                           std::vector<uint32_t>& order_scratch) {
    if (top_k >= n_kv_active) {
        std::memcpy(dst_row, base_row, static_cast<size_t>(kv_bucket) * sizeof(float));
        return;
    }

    const bool contiguous_valid = (n_valid > 0u && n_valid <= n_kv_active && max_valid_col + 1u == n_valid);
    if (contiguous_valid) {
        bool all_above_mask = true;
        for (uint32_t c = 0; c < n_valid; ++c) {
            if (!(sc_row[c] > -5e8f)) {
                all_above_mask = false;
                break;
            }
        }
        if (all_above_mask) {
            if (n_valid <= top_k) {
                std::memcpy(dst_row, base_row, static_cast<size_t>(kv_bucket) * sizeof(float));
                return;
            }
            const uint32_t n_drop = n_valid - top_k;
            if (n_drop < top_k) {
                std::memcpy(dst_row, base_row, static_cast<size_t>(kv_bucket) * sizeof(float));
                // Drop bottom n_drop: smaller score dropped first; larger index dropped first on tie!
                auto drop_better = [&](uint32_t a, uint32_t b) {
                    const float sa = sc_row[a];
                    const float sb = sc_row[b];
                    if (sa != sb) return sa < sb;
                    return a > b;
                };
                if (n_drop <= 32u) {
                    // Maintain max-heap of size n_drop containing the n_drop smallest elements
                    // (heap top is the LARGEST among the n_drop smallest, i.e. worst drop candidate)
                    uint32_t heap[32];
                    for (uint32_t i = 0; i < n_drop; ++i) heap[i] = i;
                    std::make_heap(heap, heap + n_drop, drop_better);
                    for (uint32_t c = n_drop; c < n_valid; ++c) {
                        if (drop_better(c, heap[0])) {
                            std::pop_heap(heap, heap + n_drop, drop_better);
                            heap[n_drop - 1u] = c;
                            std::push_heap(heap, heap + n_drop, drop_better);
                        }
                    }
                    for (uint32_t i = 0; i < n_drop; ++i) {
                        if (heap[i] < kv_bucket) dst_row[heap[i]] = -1e9f;
                    }
                } else {
                    order_scratch.resize(n_valid);
                    std::iota(order_scratch.begin(), order_scratch.end(), 0u);
                    std::nth_element(order_scratch.begin(), order_scratch.begin() + n_drop,
                                     order_scratch.end(), drop_better);
                    for (uint32_t i = 0; i < n_drop; ++i) {
                        const uint32_t c = order_scratch[i];
                        if (c < kv_bucket) dst_row[c] = -1e9f;
                    }
                }
                return;
            }
        }
    }

    // General exact fallback (handles arbitrary non-contiguous masks and extreme scores <= -5e8f)
    order_scratch.resize(n_kv_active);
    std::iota(order_scratch.begin(), order_scratch.end(), 0u);
    auto keep_better = [&](uint32_t a, uint32_t b) {
        const float sa = sc_row[a];
        const float sb = sc_row[b];
        if (sa != sb) return sa > sb;
        return a < b;
    };
    std::nth_element(order_scratch.begin(), order_scratch.begin() + top_k,
                     order_scratch.end(), keep_better);
    std::fill(dst_row, dst_row + kv_bucket, -1e9f);
    for (uint32_t i = 0; i < top_k; ++i) {
        const uint32_t c = order_scratch[i];
        if (c < kv_bucket) dst_row[c] = base_row[c];
    }
}

// Helper: GDP multi-slot recurrent state synchronization (mirrors sync_recurrent_states for GDP layers)
bool sync_gdp_states(BackendContext& ctx, BareRuntime& rt, BufferContext& rec_buf,
                     const MatchedLlmGraph& g, const MatchedLlmLayer& first_gdp,
                     uint32_t rows, uint64_t conv_pitch) {
    uint32_t count = 0;
    if (!first_gdp.gdp.rs_in_place && first_gdp.gdp.s_copy) {
        if (first_gdp.gdp.s_copy->ne[0] < 0 || first_gdp.gdp.s_copy->ne[0] > rows) return false;
        count = static_cast<uint32_t>(first_gdp.gdp.s_copy->ne[0]);
        ctx.host_scopy_buf.resize(count);
        if (count && !read_tensor_to_host(first_gdp.gdp.s_copy, ctx.host_scopy_buf.data(),
                                          static_cast<size_t>(count) * sizeof(int32_t))) {
            return false;
        }
    }
    if (!count && first_gdp.gdp.rs_zero < 0) {
        if (!first_gdp.gdp.s_copy && rows == 1 && !ctx.host_kidxs_buf.empty() && ctx.host_kidxs_buf[0] == 0) {
            rec_buf.gdn_conv4_shadow.zero();
        }
        return true;
    }
    const detail::RecurrentMove move(rows, first_gdp.gdp.rs_zero, first_gdp.gdp.rs_head,
                                     ctx.host_scopy_buf.data(), count);
    if (move.writes.empty()) return true;
    MultiCoreCmdBuffer cmd(rt.topology());
    cmd.emit_all_cores_barrier(0x18);
    uint64_t conv_offset = 0;
    for (const auto& layer : g.layers) {
        if (!layer.is_gdp) continue;
        const uint64_t s_pitch = static_cast<uint64_t>(layer.gdp.ssm_states_all->nb[1]);
        move.emit(cmd, 4, rec_buf.offset_of(layer.gdp.ssm_states_all), rec_buf.ion.size(), s_pitch, s_pitch);
        move.emit(cmd, 5, conv_offset, rec_buf.gdn_conv4_shadow.size(), conv_pitch, conv_pitch);
        conv_offset += static_cast<uint64_t>(rows) * conv_pitch;
    }
    cmd.emit_all_cores_barrier(0x19);
    cmd.finalize();
    const auto program = detail::StaticProgram::upload(rt, cmd, ctx.opt_mmap_ion);
    MultiFullnetRequest req;
    req.inputs.push_back({rec_buf.ion.device_addr(), make_tagged_addr(4, 0), 0});
    req.inputs.push_back({rec_buf.gdn_conv4_shadow.device_addr(), make_tagged_addr(5, 0), 0});
    program.fill_request(req);
    rt.launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    return true;
}

// ----------------------------------------------------------------------------
// Per-Request Execution Context
// ----------------------------------------------------------------------------

struct LinearHcRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    WeightTagTable wtable{};
    std::shared_ptr<const LinearHcAuxPack> aux{};
    uint64_t aux_base = 0;

    BufferContext* kv_buf = nullptr;
    BufferContext* idx_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdp = nullptr;
    size_t n_gdp_layers = 0;

    uint32_t gdp_h = 0, gdp_d = 0, gdp_v = 0, gdp_r = 0, gdp_ch = 0;
    uint32_t fa_nh = 0, fa_nkv = 0, fa_hd = 0;
    uint32_t idx_nh = 0, idx_hd = 0, idx_top_k = 0;
    uint32_t max_ffn_dense = 0, lat_dim = 0, max_ffn_exp = 0, max_ffn_shexp = 0;
    uint32_t max_experts = 0, max_top_k = 0;
    bool any_sparse_active = false;
    bool any_logit_bias = false;
    bool all_moe_sliced = true;

    uint32_t max_seq = 0, n_kv_streams = 1;
    uint64_t kv_stream_bytes = 0, idx_stream_bytes = 0;
    uint32_t n_kv_active = 0;

    // GDP recurrent state layout
    uint32_t gdp_n_seqs = 1, gdp_rs_head = 0, gdp_n_rows = 1;
    uint64_t gdp_conv4_slot_bytes = 0, gdp_rec_slot_bytes = 0;
    uint64_t gdp_conv4_run_base = 0, gdp_rec_run_base = 0;
    std::vector<uint64_t> gdp_conv4_layer_offs{};

    LinearHcRequest(BackendContext& c, const MatchedLlmGraph& gr, BareRuntime* r, BufferContext* wb0)
        : ctx(c), g(gr), rt(r), wbuf0(wb0) {}

    bool resolve_and_stage();
    void emit_gdp_layer(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M, uint32_t cur_n_seqs,
                        const LinearHcScratch& sc, uint16_t& msg);
    void emit_gdp_pre_proj(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                           const LinearHcScratch& sc, uint16_t& msg);
    void emit_gdp_post_proj(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                            const LinearHcScratch& sc, uint16_t& msg);
    void emit_fa_prefix(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                        const LinearHcScratch& sc, bool is_decode_m1,
                        const std::vector<KvWriteRun>& kv_runs, uint16_t& msg,
                        uint32_t idx_score_n_kv = 0, bool use_shifted_kv_write = false,
                        bool emit_indexer_score = true, bool idx_kv_base_shifted = false);
    void emit_fa_attention_and_o(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                 const LinearHcScratch& sc, uint32_t kv_bucket, bool sparse_gathered,
                                 bool is_decode_m1, const std::vector<KvWriteRun>& kv_runs, uint16_t& msg,
                                 bool use_shifted_kv_write = false, uint8_t attn_mask_tag = kTagRopeMask);
    void emit_dense_ffn(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                        const LinearHcScratch& sc, uint16_t& msg);
    void emit_static_shexp(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                           const LinearHcScratch& sc, uint16_t& msg);
    void emit_post_moe_ffn_write(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                 const LinearHcScratch& sc, uint16_t& msg);
    void emit_shexp_and_ffn_write(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                  const LinearHcScratch& sc, uint16_t& msg);
    void emit_latent_moe_onchip_decode(MultiCoreCmdBuffer& cmd, size_t il,
                                       const LinearHcScratch& sc, uint16_t& msg);
    void emit_head_and_lm(MultiCoreCmdBuffer& cmd, uint32_t n_out,
                          const LinearHcScratch& sc, uint16_t& msg);

    void assemble_moe_wave(int buf_slot, const LatentMoePrefillConfig& pc, const MoeRouteResult& route,
                           uint64_t kv_stream_off, uint64_t idx_stream_off,
                           MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req,
                           double& out_jit_ms, size_t& out_bdc_b, size_t& out_gdma_b, bool do_prof);

    std::vector<TensorBinding> make_bindings(uint64_t kv_stream_off, uint64_t idx_stream_off,
                                             uint64_t kv_w_shift, uint64_t idx_w_shift,
                                             bool with_router, bool with_logits,
                                             bool with_sparse_kv, bool with_idx_scores,
                                             uint64_t kv_k_base_shift = 0, uint64_t kv_v_base_shift = 0,
                                             uint64_t idx_base_shift = 0) const;
    std::vector<TensorBinding> make_gdp_core_bindings(size_t il, uint32_t sub_off,
                                                      const LinearHcScratch& sc) const;

    ProgramPtr get_or_build_program(const BackendContext::SparseKey& key,
                                    const std::function<void(MultiCoreCmdBuffer&)>& emit);

    ggml_status run_decode_m1();
    void run_decode_waterfall(const LinearHcScratch& sc, uint64_t kv_stream_off,
                              uint64_t idx_stream_off, uint64_t kv_w_shift,
                              uint64_t idx_w_shift, uint32_t kv_bucket);
    ggml_status run_prefill();
    ggml_status publish_logits(uint32_t n_out);
};

bool LinearHcRequest::resolve_and_stage() {
    // Fast path: reuse model-scoped cached weight-buffer table & static topology metadata
    // (eliminates ~450 mutex locks + repacked_map hash lookups on every M==1 decode token!)
    aux = wbuf0->linear_hc_packs.find(g.structural_hash);
    if (aux) {
        n_gdp_layers = aux->n_gdp_layers;
        gdp_h = aux->gdp_h; gdp_d = aux->gdp_d; gdp_v = aux->gdp_v; gdp_r = aux->gdp_r; gdp_ch = aux->gdp_ch;
        fa_nh = aux->fa_nh; fa_nkv = aux->fa_nkv; fa_hd = aux->fa_hd;
        idx_hd = aux->idx_hd;
        max_ffn_dense = aux->max_ffn_dense; lat_dim = aux->lat_dim;
        max_ffn_exp = aux->max_ffn_exp; max_ffn_shexp = aux->max_ffn_shexp;
        max_experts = aux->max_experts; max_top_k = aux->max_top_k;
        any_logit_bias = aux->any_logit_bias;
        all_moe_sliced = aux->all_moe_sliced;
        if (aux->first_gdp_idx < g.layers.size()) {
            first_gdp = &g.layers[aux->first_gdp_idx];
            rec_buf = find_buffer(first_gdp->gdp.ssm_states_all->buffer);
            if (!rec_buf) return false;
        }
        if (aux->first_fa_idx < g.layers.size()) {
            first_fa = &g.layers[aux->first_fa_idx];
            kv_buf = find_buffer(first_fa->k_cache->buffer);
            if (!kv_buf) return false;
            if (first_fa->direct_idx.active && first_fa->direct_idx.idx_cache) {
                idx_buf = find_buffer(first_fa->direct_idx.idx_cache->buffer);
                if (!idx_buf) return false;
            }
            for (const auto& l : g.layers) {
                if (!l.is_gdp && l.direct_idx.active && l.direct_idx.sparse_active) {
                    any_sparse_active = true;
                    idx_nh = l.direct_idx.idx_n_heads;
                    idx_top_k = l.direct_idx.top_k_tokens;
                    break;
                }
            }
        }
    } else {
        size_t first_fa_idx = SIZE_MAX, first_gdp_idx = SIZE_MAX;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& l = g.layers[il];
            if (!l.is_linear_hc) return false;
            uint8_t tag = 0;
            uint64_t off = 0;
            RepackedTensorInfo meta{};
            if (!wtable.resolve_raw(l.attn_norm_w, tag, off)) return false;
            if (l.is_gdp) {
                ++n_gdp_layers;
                if (!first_gdp) { first_gdp = &l; first_gdp_idx = il; }
                if (!rec_buf) rec_buf = find_buffer(l.gdp.ssm_states_all->buffer);
                if (!rec_buf) return false;
                gdp_h = l.gdp.num_heads;
                gdp_d = l.gdp.state_dim;
                gdp_v = l.gdp.val_dim;
                gdp_r = l.gdp.householder;
                gdp_ch = gdp_h * (gdp_d + gdp_r * (gdp_d + gdp_v));
                if (!wtable.resolve_repacked(l.gdp.wq, tag, meta) ||
                    !wtable.resolve_repacked(l.gdp.wk, tag, meta) ||
                    !wtable.resolve_repacked(l.gdp.wv, tag, meta) ||
                    !wtable.resolve_repacked(l.gdp.wg, tag, meta) ||
                    !wtable.resolve_repacked(l.gdp.wo, tag, meta) ||
                    !wtable.resolve_raw(l.gdp.ssm_a, tag, off) ||
                    !wtable.resolve_raw(l.gdp.dt_bias, tag, off) ||
                    !wtable.resolve_raw(l.gdp.ssm_norm, tag, off)) {
                    return false;
                }
            } else {
                if (!first_fa) { first_fa = &l; first_fa_idx = il; }
                if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
                if (!kv_buf) return false;
                fa_nh = l.n_heads;
                fa_nkv = l.n_kv_heads;
                fa_hd = l.head_dim;
                if (!wtable.resolve_repacked(l.wq, tag, meta) ||
                    !wtable.resolve_repacked(l.wk, tag, meta) ||
                    !wtable.resolve_repacked(l.wv, tag, meta) ||
                    !wtable.resolve_repacked(l.wo, tag, meta)) {
                    return false;
                }
                if (l.direct_idx.active) {
                    if (!idx_buf) idx_buf = find_buffer(l.direct_idx.idx_cache->buffer);
                    if (!idx_buf) return false;
                    idx_hd = l.direct_idx.idx_head_dim;
                    if (!wtable.resolve_raw(l.direct_idx.k_norm_w, tag, off)) return false;
                    if (l.direct_idx.k_norm_b && !wtable.resolve_raw(l.direct_idx.k_norm_b, tag, off)) return false;
                    if (l.direct_idx.sparse_active) {
                        any_sparse_active = true;
                        idx_nh = l.direct_idx.idx_n_heads;
                        idx_top_k = l.direct_idx.top_k_tokens;
                        if (!wtable.resolve_raw(l.direct_idx.q_norm_w, tag, off)) return false;
                        if (l.direct_idx.q_norm_b && !wtable.resolve_raw(l.direct_idx.q_norm_b, tag, off)) return false;
                    }
                }
            }
            if (l.has_ffn) {
                if (!wtable.resolve_raw(l.ffn_norm_w, tag, off)) return false;
                if (!l.is_moe) {
                    max_ffn_dense = std::max(max_ffn_dense, l.ffn_size);
                    if (!wtable.resolve_repacked(l.w_up, tag, meta) ||
                        !wtable.resolve_repacked(l.w_down, tag, meta)) {
                        return false;
                    }
                } else {
                    if (l.lhc_moe_read.active && !wtable.resolve_raw(l.lhc_moe_read.norm_w, tag, off)) return false;
                    lat_dim = std::max(lat_dim, l.moe.latent_dim);
                    max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
                    max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
                    max_experts = std::max(max_experts, l.moe.n_experts);
                    max_top_k = std::max(max_top_k, l.moe.top_k);
                    any_logit_bias |= l.moe.router_bias_on_logits;
                    RepackedTensorInfo um{}, dm{};
                    if (!wtable.resolve_repacked(l.moe.up_exps_w, tag, um) ||
                        !wtable.resolve_repacked(l.moe.down_exps_w, tag, dm) ||
                        !wtable.resolve_repacked(l.moe.latent_down_w, tag, meta) ||
                        !wtable.resolve_repacked(l.moe.latent_up_w, tag, meta) ||
                        !wtable.resolve_raw(l.moe.routed_norm_w, tag, off) ||
                        !wtable.resolve_repacked(l.moe.shexp_up_w, tag, meta) ||
                        !wtable.resolve_repacked(l.moe.shexp_down_w, tag, meta)) {
                        return false;
                    }
                    if (!um.moe_sliced.enabled() || !dm.moe_sliced.enabled()) {
                        all_moe_sliced = false;
                    }
                }
            }
        }
        if (g.has_output_norm) {
            uint8_t tag = 0;
            uint64_t off = 0;
            if (!wtable.resolve_raw(g.output_norm_w, tag, off)) return false;
        }
        if (g.has_lm_head) {
            uint8_t tag = 0;
            RepackedTensorInfo meta{};
            if (!wtable.resolve_repacked(g.lm_head_w, tag, meta)) return false;
        }

        // Another backend may have published this shape while we resolved
        // its weights. Recheck before uploading, and never mutate a cache hit.
        aux = wbuf0->linear_hc_packs.get_or_build(g.structural_hash, [&] {
            auto pack = build_linear_hc_aux_pack(*rt, g, wtable);
            pack->first_fa_idx = first_fa_idx;
            pack->first_gdp_idx = first_gdp_idx;
            pack->n_gdp_layers = n_gdp_layers;
            pack->gdp_h = gdp_h; pack->gdp_d = gdp_d; pack->gdp_v = gdp_v; pack->gdp_r = gdp_r; pack->gdp_ch = gdp_ch;
            pack->fa_nh = fa_nh; pack->fa_nkv = fa_nkv; pack->fa_hd = fa_hd;
            pack->idx_hd = idx_hd;
            pack->max_ffn_dense = max_ffn_dense; pack->lat_dim = lat_dim;
            pack->max_ffn_exp = max_ffn_exp; pack->max_ffn_shexp = max_ffn_shexp;
            pack->max_experts = max_experts; pack->max_top_k = max_top_k;
            pack->any_logit_bias = any_logit_bias;
            pack->all_moe_sliced = all_moe_sliced;
            return pack;
        });
    }
    wtable = aux->weights;
    aux_base = aux->aux_ion.device_addr();

    // Register KV + Direct Indexer cache layouts
    if (first_fa && kv_buf) {
        max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
        n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
        kv_stream_bytes = static_cast<uint64_t>(fa_nkv) * max_seq * fa_hd * 2ULL;
        idx_stream_bytes = static_cast<uint64_t>(max_seq) * idx_hd * 2ULL;
        n_kv_active = (first_fa->k_cache_view && first_fa->k_cache_view->ne[1] > 0)
                          ? std::min<uint32_t>(static_cast<uint32_t>(first_fa->k_cache_view->ne[1]), max_seq)
                          : max_seq;
        {
            std::lock_guard<std::mutex> lk(kv_buf->mu);
            if (kv_buf->kv_layouts.empty()) {
                const uint64_t tot_kv = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
                for (const auto& l : g.layers) {
                    if (l.is_gdp) continue;
                    for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                        if (!kt) continue;
                        const uint64_t boff = kv_buf->offset_of(kt);
                        KvTensorLayout kvl{boff, boff + tot_kv, l.n_kv_heads, max_seq, l.head_dim, n_kv_streams};
                        kv_buf->kv_layouts[boff] = kvl;
                    }
                    if (l.direct_idx.active && l.direct_idx.idx_cache &&
                        find_buffer(l.direct_idx.idx_cache->buffer) == kv_buf) {
                        const uint64_t boff = kv_buf->offset_of(l.direct_idx.idx_cache);
                        const uint64_t tot_idx = static_cast<uint64_t>(n_kv_streams) * idx_stream_bytes;
                        KvTensorLayout ivl{boff, boff + tot_idx, 1u, max_seq, idx_hd, n_kv_streams};
                        kv_buf->kv_layouts[boff] = ivl;
                    }
                }
            }
        }
        if (idx_buf && idx_buf != kv_buf) {
            std::lock_guard<std::mutex> lk(idx_buf->mu);
            if (idx_buf->kv_layouts.empty()) {
                const uint64_t tot_idx = static_cast<uint64_t>(n_kv_streams) * idx_stream_bytes;
                for (const auto& l : g.layers) {
                    if (l.is_gdp || !l.direct_idx.active || !l.direct_idx.idx_cache) continue;
                    const uint64_t boff = idx_buf->offset_of(l.direct_idx.idx_cache);
                    KvTensorLayout ivl{boff, boff + tot_idx, 1u, max_seq, idx_hd, n_kv_streams};
                    idx_buf->kv_layouts[boff] = ivl;
                }
            }
        }

        // Read k_idxs [M] I64
        ctx.host_kidxs_buf.resize(g.M);
        if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
            return false;
        }
    }

    // Prepare GDP conv4 shadow + multi-slot state sync
    gdp_conv4_layer_offs.assign(g.layers.size(), 0ULL);
    if (n_gdp_layers > 0 && first_gdp && rec_buf) {
        gdp_n_seqs = first_gdp->gdp.n_seqs;
        gdp_rs_head = first_gdp->gdp.rs_head;
        gdp_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_gdp->gdp.ssm_states_all->ne[1]));
        gdp_rec_slot_bytes = static_cast<uint64_t>(first_gdp->gdp.ssm_states_all->nb[1]);
        gdp_conv4_slot_bytes = align_up_sz(4ULL * gdp_ch * sizeof(float), 4096u);
        const size_t per_layer_conv4 = static_cast<size_t>(gdp_n_rows) * gdp_conv4_slot_bytes;
        const size_t total_conv4 = n_gdp_layers * per_layer_conv4;
        if (gdp_rs_head + gdp_n_seqs > gdp_n_rows) return false;

        {
            std::lock_guard<std::mutex> lk(rec_buf->mu);
            if (ctx.opt_mmap_ion && !rec_buf->ion.is_mapped()) rec_buf->ion.map();
            if (!rec_buf->gdn_conv4_shadow.valid() || rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
                if (ctx.opt_mmap_ion) rec_buf->gdn_conv4_shadow.map();
                rec_buf->gdn_conv4_shadow.zero();
            } else if (ctx.opt_mmap_ion && !rec_buf->gdn_conv4_shadow.is_mapped()) {
                rec_buf->gdn_conv4_shadow.map();
            }
            size_t gi = 0;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                if (!g.layers[i].is_gdp) continue;
                const auto& l = g.layers[i];
                const uint64_t off = gi * per_layer_conv4;
                gdp_conv4_layer_offs[i] = off;
                const uint64_t r_boff = rec_buf->offset_of(l.gdp.conv_states_all);
                rec_buf->gdn_conv4_offsets[r_boff] = off;
                if (rec_buf->gdn_conv_layouts.find(r_boff) == rec_buf->gdn_conv_layouts.end()) {
                    GdnConvTensorLayout gcl;
                    gcl.base_off = r_boff;
                    gcl.r_row_bytes = static_cast<uint64_t>(l.gdp.conv_states_all->nb[1]);
                    gcl.end_off = r_boff + static_cast<uint64_t>(gdp_n_rows) * gcl.r_row_bytes;
                    gcl.shadow_base_off = off;
                    gcl.shadow_slot_bytes = gdp_conv4_slot_bytes;
                    gcl.conv_dim = gdp_ch;
                    gcl.n_rows = gdp_n_rows;
                    rec_buf->gdn_conv_layouts[r_boff] = gcl;
                }
                ++gi;
            }
        }
        if (!sync_gdp_states(ctx, *rt, *rec_buf, g, *first_gdp, gdp_n_rows, gdp_conv4_slot_bytes)) {
            return false;
        }
        gdp_conv4_run_base =
            rec_buf->gdn_conv4_shadow.device_addr() + static_cast<uint64_t>(gdp_rs_head) * gdp_conv4_slot_bytes;
        gdp_rec_run_base =
            rec_buf->base_addr + static_cast<uint64_t>(gdp_rs_head) * gdp_rec_slot_bytes;
    }

    // Stage input embeddings [M, H] BF16 (direct fused GET_ROWS on host tok_embd when available)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
    if (use_fused_get_rows) {
        const int32_t* tok_ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return false;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                  g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return false;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    return true;
}

std::vector<TensorBinding> LinearHcRequest::make_bindings(uint64_t kv_stream_off, uint64_t idx_stream_off,
                                                          uint64_t kv_w_shift, uint64_t idx_w_shift,
                                                          bool with_router, bool with_logits,
                                                          bool with_sparse_kv, bool with_idx_scores,
                                                          uint64_t kv_k_base_shift, uint64_t kv_v_base_shift,
                                                          uint64_t idx_base_shift) const {
    std::vector<TensorBinding> in;
    in.reserve(24);
    in.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    wtable.bind(in);
    in.push_back({aux_base, make_tagged_addr(13u, 0), 0});
    in.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    if (kv_buf) {
        in.push_back({kv_buf->base_addr + kv_stream_off + kv_k_base_shift, make_tagged_addr(kTagKvKRead, 0), 0});
        in.push_back({kv_buf->base_addr + kv_stream_off + kv_v_base_shift, make_tagged_addr(kTagKvVRead, 0), 0});
        in.push_back({kv_buf->base_addr + kv_stream_off + kv_k_base_shift + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        in.push_back({kv_buf->base_addr + kv_stream_off + kv_v_base_shift + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
    }
    if (idx_buf) {
        in.push_back({idx_buf->base_addr + idx_stream_off + idx_base_shift, make_tagged_addr(kTagIdxKvRead, 0), 0});
        in.push_back({idx_buf->base_addr + idx_stream_off + idx_base_shift + idx_w_shift, make_tagged_addr(kTagIdxKvWrite, 0), 0});
    }
    if (rec_buf && n_gdp_layers > 0) {
        in.push_back({gdp_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        in.push_back({gdp_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
    }
    if (with_router && ctx.router_ion.valid()) {
        in.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
    }
    if (with_logits && ctx.logits_ion.valid()) {
        in.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    if (with_sparse_kv && ctx.qsa_sparse_kv_ion.valid()) {
        in.push_back({ctx.qsa_sparse_kv_ion.device_addr(), make_tagged_addr(kTagSparseKv, 0), 0});
    }
    if (with_idx_scores && ctx.qsa_scores_ion.valid() && ctx.qsa_mask_ion.valid()) {
        in.push_back({ctx.qsa_scores_ion.device_addr(), make_tagged_addr(kTagIdxScores, 0), 0});
        in.push_back({ctx.qsa_mask_ion.device_addr(), make_tagged_addr(kTagIdxMask, 0), 0});
    }
    return in;
}

std::vector<TensorBinding> LinearHcRequest::make_gdp_core_bindings(size_t il, uint32_t sub_off,
                                                                   const LinearHcScratch& sc) const {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];
    const uint64_t nbase = ctx.neuron_ion.device_addr();
    const uint64_t q_dim = static_cast<uint64_t>(l.gdp.num_heads) * l.gdp.state_dim;
    const uint64_t k_dim = static_cast<uint64_t>(l.gdp.householder) * q_dim;
    const uint64_t v_dim = static_cast<uint64_t>(l.gdp.householder) * l.gdp.num_heads * l.gdp.val_dim;
    const uint64_t hv_dim = static_cast<uint64_t>(l.gdp.num_heads) * l.gdp.val_dim;
    const uint64_t a_dim = l.gdp.num_heads;
    const uint64_t b_dim = static_cast<uint64_t>(l.gdp.householder) * l.gdp.num_heads;
    std::vector<TensorBinding> in;
    in.reserve(12);
    in.push_back({nbase + sc.gdp_scratch_base, make_tagged_addr(kTagActNeuron, 0), 0});
    in.push_back({aux_base + la.gdp_conv_w_off, make_tagged_addr(13u, 0), 0});
    in.push_back({gdp_conv4_run_base + gdp_conv4_layer_offs[il], make_tagged_addr(kTagGdnConvState, 0), 0});
    in.push_back({gdp_rec_run_base + rec_buf->offset_of(l.gdp.ssm_states_all), make_tagged_addr(kTagGdnRecState, 0), 0});
    in.push_back({nbase + sc.gdp_q_in + static_cast<uint64_t>(sub_off) * q_dim * 2ULL, make_tagged_addr(kTagGdpQIn, 0), 0});
    in.push_back({nbase + sc.gdp_k_in + static_cast<uint64_t>(sub_off) * k_dim * 2ULL, make_tagged_addr(kTagGdpKIn, 0), 0});
    in.push_back({nbase + sc.gdp_v_in + static_cast<uint64_t>(sub_off) * v_dim * 2ULL, make_tagged_addr(kTagGdpVIn, 0), 0});
    in.push_back({nbase + sc.gdp_g_out + static_cast<uint64_t>(sub_off) * hv_dim * 2ULL, make_tagged_addr(kTagGdpGOut, 0), 0});
    in.push_back({nbase + sc.gdp_alpha + static_cast<uint64_t>(sub_off) * a_dim * 2ULL, make_tagged_addr(kTagGdpAlpha, 0), 0});
    in.push_back({nbase + sc.gdp_beta + static_cast<uint64_t>(sub_off) * b_dim * 2ULL, make_tagged_addr(kTagGdpBeta, 0), 0});
    in.push_back({nbase + sc.gdp_out + static_cast<uint64_t>(sub_off) * hv_dim * 2ULL, make_tagged_addr(kTagGdpOut, 0), 0});
    in.push_back({nbase + sc.gdp_wy_const, make_tagged_addr(kTagGdpWyConst, 0), 0});
    return in;
}

ProgramPtr LinearHcRequest::get_or_build_program(const BackendContext::SparseKey& key,
                                                 const std::function<void(MultiCoreCmdBuffer&)>& emit) {
    auto prog = aux->shared_plans->plans.find(key);
    if (!prog) {
        MultiCoreCmdBuffer cmd(rt->topology());
        emit(cmd);
        cmd.finalize();
        auto uploaded = std::make_shared<detail::StaticProgram>(
            detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        const size_t bytes = uploaded->storage.size();
        prog = aux->shared_plans->plans.insert(key, std::move(uploaded), bytes);
    }
    return prog;
}

// ----------------------------------------------------------------------------
// Per-Block 4-Core NPU Emitters
// ----------------------------------------------------------------------------

void LinearHcRequest::emit_gdp_layer(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M, uint32_t cur_n_seqs,
                                     const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    // 1. Fused Q/K/V/G (+ quantized alpha/beta) shared-input projection
    Dq2MultiMatMulConfig mcfg;
    mcfg.M = cur_M;
    mcfg.K = g.hidden_size;
    mcfg.tag_input = kTagActNeuron;
    mcfg.offset_input = sc.x_in;
    mcfg.emit_barriers = true;
    mcfg.start_msg_id = msg++;
    mcfg.end_msg_id = msg++;

    auto add_qproj = [&](const ggml_tensor* wt, uint64_t out_off) {
        uint8_t wtag = 0;
        RepackedTensorInfo meta{};
        if (!wtable.resolve_repacked(wt, wtag, meta)) {
            throw std::runtime_error("linear_hc: missing GDP projection weight");
        }
        Dq2MultiProjSpec sp;
        sp.N = static_cast<uint32_t>(wt->ne[1]);
        sp.group_size = meta.group_size;
        sp.weight_bits = meta.weight_bits;
        sp.sym_zp_bf16 = meta.sym_zp_bf16;
        sp.tag_output = kTagActNeuron;
        sp.offset_output = out_off;
        sp.tag_weight = wtag;
        sp.tag_scale_zp = wtag;
        sp.offset_weight = meta.w_offset;
        sp.offset_scale_zp = meta.q_offset;
        mcfg.projs.push_back(sp);
    };

    add_qproj(l.gdp.wq, sc.gdp_q_in);
    add_qproj(l.gdp.wk, sc.gdp_k_in);
    add_qproj(l.gdp.wv, sc.gdp_v_in);
    add_qproj(l.gdp.wg, sc.gdp_g_out);
    if (la.gdp_alpha.is_quantized) add_qproj(l.gdp.walpha, sc.gdp_alpha);
    if (la.gdp_beta.is_quantized) add_qproj(l.gdp.wbeta, sc.gdp_beta);
    emit_dq2_multi_matmul_4core(cmd, mcfg);

    if (!la.gdp_alpha.is_quantized) {
        emit_linear_proj(cmd, la.gdp_alpha, cur_M, kTagActNeuron, sc.x_in,
                         kTagActNeuron, sc.gdp_alpha, sc.gdp_alpha_pad, msg);
    }
    if (!la.gdp_beta.is_quantized) {
        emit_linear_proj(cmd, la.gdp_beta, cur_M, kTagActNeuron, sc.x_in,
                         kTagActNeuron, sc.gdp_beta, sc.gdp_beta_pad, msg);
    }

    // 2. Gated DeltaProduct Core (conv4 + SiLU + L2-norm + r-step Householder + pre-norm SiLU gate + RMSNorm)
    GdpCoreConfig gc;
    gc.M = cur_M;
    gc.n_seqs = cur_n_seqs;
    gc.num_heads = l.gdp.num_heads;
    gc.head_k_dim = l.gdp.state_dim;
    gc.head_v_dim = l.gdp.val_dim;
    gc.r_steps = l.gdp.householder;
    gc.conv_kernel = l.gdp.conv_kernel;
    gc.rms_eps = l.gdp.norm_eps;
    gc.l2_eps = l.gdp.l2_eps;
    gc.has_decay_clamp = (l.gdp.decay_min < 0.0f);
    gc.decay_min = l.gdp.decay_min;
    gc.use_chunkwise_wy = ((cur_M / std::max(1u, cur_n_seqs)) > 8u);
    gc.use_fused_decode_m1 = (cur_M == 1u && cur_n_seqs == 1u && !env_flag("CV84X6_LHC_NO_FUSED_GDP"));

    gc.tag_act = kTagActNeuron;
    gc.offset_q_in = sc.gdp_q_in;
    gc.offset_k_in = sc.gdp_k_in;
    gc.offset_v_in = sc.gdp_v_in;
    gc.offset_g_out = sc.gdp_g_out;
    gc.offset_alpha = sc.gdp_alpha;
    gc.offset_beta = sc.gdp_beta;
    gc.offset_conv_buf = sc.gdp_conv_buf;
    gc.offset_q_act = sc.gdp_q_act;
    gc.offset_k_act = sc.gdp_k_act;
    gc.offset_v_act = sc.gdp_v_act;
    gc.offset_g_buf = sc.gdp_g_buf;
    gc.offset_beta_buf = sc.gdp_beta_buf;
    gc.offset_o_buf = sc.gdp_o_buf;
    gc.offset_out = sc.gdp_out;
    gc.offset_wy_const = sc.gdp_wy_const;

    gc.tag_conv_w = 13u;
    gc.offset_conv_w = la.gdp_conv_w_off;
    wtable.resolve_raw(l.gdp.ssm_a, gc.tag_ssm_a, gc.offset_ssm_a);
    wtable.resolve_raw(l.gdp.dt_bias, gc.tag_dt_bias, gc.offset_dt_bias);
    wtable.resolve_raw(l.gdp.ssm_norm, gc.tag_ssm_norm, gc.offset_ssm_norm);

    gc.tag_conv_state = kTagGdnConvState;
    gc.offset_conv_state = gdp_conv4_layer_offs[il];
    gc.conv_state_slot_stride = gdp_conv4_slot_bytes;
    gc.tag_rec_state = kTagGdnRecState;
    gc.offset_rec_state = rec_buf->offset_of(l.gdp.ssm_states_all);
    gc.rec_state_slot_stride = gdp_rec_slot_bytes;
    gc.rec_head_stride_bytes = static_cast<uint64_t>(l.gdp.state_dim) * l.gdp.state_dim * sizeof(float);
    gc.emit_end_barrier = true;
    gc.barrier_msg_id = msg++;
    emit_gdp_core_4core(cmd, gc);

    // 3. Output projection wo -> sc.update
    emit_dq2_proj(cmd, wtable, l.gdp.wo, cur_M, kTagActNeuron, sc.gdp_out, kTagActNeuron, sc.update, msg);
}

void LinearHcRequest::emit_gdp_pre_proj(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                        const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    LinearHcReadConfig ar;
    ar.M = cur_M;
    ar.hidden_size = g.hidden_size;
    ar.n_stream = g.hc_mult;
    ar.w_read = la.attn_read;
    ar.rms_eps = l.lhc_attn_read.norm_eps;
    ar.tag_act = kTagActNeuron;
    ar.offset_streams = sc.streams;
    ar.offset_out = sc.x_in;
    wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
    if (l.lhc_moe_read.active) {
        ar.has_second_read = true;
        ar.w_read2 = la.moe_read;
        ar.rms_eps2 = l.lhc_moe_read.norm_eps;
        ar.offset_out2 = sc.shortcut;
        wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
    }
    ar.emit_end_barrier = true;
    ar.barrier_msg_id = msg++;
    emit_linear_hc_read_rmsnorm_4core(cmd, ar);

    // Fused Q/K/V/G (+ quantized alpha/beta) shared-input projection
    Dq2MultiMatMulConfig mcfg;
    mcfg.M = cur_M;
    mcfg.K = g.hidden_size;
    mcfg.tag_input = kTagActNeuron;
    mcfg.offset_input = sc.x_in;
    mcfg.emit_barriers = true;
    mcfg.start_msg_id = msg++;
    mcfg.end_msg_id = msg++;

    auto add_qproj = [&](const ggml_tensor* wt, uint64_t out_off) {
        uint8_t wtag = 0;
        RepackedTensorInfo meta{};
        if (!wtable.resolve_repacked(wt, wtag, meta)) {
            throw std::runtime_error("linear_hc: missing GDP projection weight");
        }
        Dq2MultiProjSpec sp;
        sp.N = static_cast<uint32_t>(wt->ne[1]);
        sp.group_size = meta.group_size;
        sp.weight_bits = meta.weight_bits;
        sp.sym_zp_bf16 = meta.sym_zp_bf16;
        sp.tag_output = kTagActNeuron;
        sp.offset_output = out_off;
        sp.tag_weight = wtag;
        sp.tag_scale_zp = wtag;
        sp.offset_weight = meta.w_offset;
        sp.offset_scale_zp = meta.q_offset;
        mcfg.projs.push_back(sp);
    };

    add_qproj(l.gdp.wq, sc.gdp_q_in);
    add_qproj(l.gdp.wk, sc.gdp_k_in);
    add_qproj(l.gdp.wv, sc.gdp_v_in);
    add_qproj(l.gdp.wg, sc.gdp_g_out);
    if (la.gdp_alpha.is_quantized) add_qproj(l.gdp.walpha, sc.gdp_alpha);
    if (la.gdp_beta.is_quantized) add_qproj(l.gdp.wbeta, sc.gdp_beta);
    emit_dq2_multi_matmul_4core(cmd, mcfg);

    if (!la.gdp_alpha.is_quantized) {
        emit_linear_proj(cmd, la.gdp_alpha, cur_M, kTagActNeuron, sc.x_in,
                         kTagActNeuron, sc.gdp_alpha, sc.gdp_alpha_pad, msg);
    }
    if (!la.gdp_beta.is_quantized) {
        emit_linear_proj(cmd, la.gdp_beta, cur_M, kTagActNeuron, sc.x_in,
                         kTagActNeuron, sc.gdp_beta, sc.gdp_beta_pad, msg);
    }
}

void LinearHcRequest::emit_gdp_post_proj(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                         const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    // Output projection wo -> sc.update + HC write (+ fused Dense FFN when !is_moe)
    emit_dq2_proj(cmd, wtable, l.gdp.wo, cur_M, kTagActNeuron, sc.gdp_out, kTagActNeuron, sc.update, msg);

    LinearHcWriteConfig aw;
    aw.M = cur_M;
    aw.hidden_size = g.hidden_size;
    aw.n_stream = g.hc_mult;
    aw.mix = la.attn_mix;
    aw.w_write = la.attn_write;
    aw.tag_act = kTagActNeuron;
    aw.offset_streams_in = sc.streams;
    aw.offset_update = sc.update;
    aw.offset_streams_out = sc.streams;
    aw.emit_end_barrier = true;
    aw.barrier_msg_id = msg++;
    emit_linear_hc_write_4core(cmd, aw);

    if (l.has_ffn && !l.is_moe) {
        LinearHcReadConfig fr;
        fr.M = cur_M;
        fr.hidden_size = g.hidden_size;
        fr.n_stream = g.hc_mult;
        fr.w_read = la.ffn_read;
        fr.rms_eps = l.lhc_ffn_read.norm_eps;
        fr.tag_act = kTagActNeuron;
        fr.offset_streams = sc.streams;
        fr.offset_out = sc.x_in;
        wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
        fr.emit_end_barrier = true;
        fr.barrier_msg_id = msg++;
        emit_linear_hc_read_rmsnorm_4core(cmd, fr);

        emit_dense_ffn(cmd, il, cur_M, sc, msg);

        LinearHcWriteConfig fw;
        fw.M = cur_M;
        fw.hidden_size = g.hidden_size;
        fw.n_stream = g.hc_mult;
        fw.mix = la.ffn_mix;
        fw.w_write = la.ffn_write;
        fw.tag_act = kTagActNeuron;
        fw.offset_streams_in = sc.streams;
        fw.offset_update = sc.update;
        fw.offset_streams_out = sc.streams;
        fw.emit_end_barrier = true;
        fw.barrier_msg_id = msg++;
        emit_linear_hc_write_4core(cmd, fw);
    }
}

void LinearHcRequest::emit_fa_prefix(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                     const LinearHcScratch& sc, bool is_decode_m1,
                                     const std::vector<KvWriteRun>& kv_runs, uint16_t& msg,
                                     uint32_t idx_score_n_kv, bool use_shifted_kv_write,
                                     bool emit_indexer_score, bool idx_kv_base_shifted) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    // 1. Fused Q/K/V (+ quantized idx_k_proj, idx_w_proj)
    Dq2MultiMatMulConfig mcfg;
    mcfg.M = cur_M;
    mcfg.K = g.hidden_size;
    mcfg.tag_input = kTagActNeuron;
    mcfg.offset_input = sc.x_in;
    mcfg.emit_barriers = true;
    mcfg.start_msg_id = msg++;
    mcfg.end_msg_id = msg++;

    auto add_qproj = [&](const ggml_tensor* wt, uint64_t out_off) {
        uint8_t wtag = 0;
        RepackedTensorInfo meta{};
        if (!wtable.resolve_repacked(wt, wtag, meta)) {
            throw std::runtime_error("linear_hc: missing FA projection weight");
        }
        Dq2MultiProjSpec sp;
        sp.N = static_cast<uint32_t>(wt->ne[1]);
        sp.group_size = meta.group_size;
        sp.weight_bits = meta.weight_bits;
        sp.sym_zp_bf16 = meta.sym_zp_bf16;
        sp.tag_output = kTagActNeuron;
        sp.offset_output = out_off;
        sp.tag_weight = wtag;
        sp.tag_scale_zp = wtag;
        sp.offset_weight = meta.w_offset;
        sp.offset_scale_zp = meta.q_offset;
        mcfg.projs.push_back(sp);
    };

    add_qproj(l.wq, sc.fa_q);
    add_qproj(l.wk, sc.fa_k);
    add_qproj(l.wv, sc.fa_v);
    if (l.direct_idx.active && la.idx_k_proj.is_quantized) {
        add_qproj(l.direct_idx.k_proj, sc.idx_k_raw);
    }
    if (l.direct_idx.sparse_active && la.idx_w_proj.is_quantized) {
        add_qproj(l.direct_idx.w_proj, sc.idx_w);
    }
    emit_dq2_multi_matmul_4core(cmd, mcfg);

    if (l.direct_idx.active) {
        if (!la.idx_k_proj.is_quantized) {
            emit_linear_proj(cmd, la.idx_k_proj, cur_M, kTagActNeuron, sc.x_in,
                             kTagActNeuron, sc.idx_k_raw, sc.idx_k_raw, msg);
        }
        // LayerNorm on indexer K and write directly to persistent idx_cache when contiguous/decode!
        const uint64_t idx_base_off = idx_kv_base_shifted ? 0ULL : idx_buf->offset_of(l.direct_idx.idx_cache);
        LayerNormConfig lnk;
        lnk.M = cur_M;
        lnk.hidden = l.direct_idx.idx_head_dim;
        lnk.eps = l.direct_idx.k_norm_eps;
        lnk.has_bias = (l.direct_idx.k_norm_b != nullptr);
        lnk.tag_input = kTagActNeuron;
        lnk.offset_input = sc.idx_k_raw;
        wtable.resolve_raw(l.direct_idx.k_norm_w, lnk.tag_weight, lnk.offset_weight);
        if (lnk.has_bias) wtable.resolve_raw(l.direct_idx.k_norm_b, lnk.tag_bias, lnk.offset_bias);
        const bool direct_4core_write = is_decode_m1 || use_shifted_kv_write;
        if (direct_4core_write) {
            lnk.tag_output = kTagIdxKvWrite;
            lnk.offset_output = idx_base_off;
        } else {
            lnk.tag_output = kTagActNeuron;
            lnk.offset_output = sc.idx_k_norm;
        }
        lnk.emit_end_barrier = true;
        lnk.barrier_msg_id = msg++;
        emit_layernorm_4core(cmd, lnk);

        if (!direct_4core_write) {
            for (const auto& run : kv_runs) {
                emit_bf16_s2s_2d_core0(
                    cmd, run.tok_len, l.direct_idx.idx_head_dim,
                    l.direct_idx.idx_head_dim, l.direct_idx.idx_head_dim,
                    kTagActNeuron, sc.idx_k_norm + static_cast<uint64_t>(run.tok_start) * l.direct_idx.idx_head_dim * 2ULL,
                    kTagIdxKvRead, idx_base_off + run.cell_offset * l.direct_idx.idx_head_dim * 2ULL,
                    msg);
            }
        }

        // If sparse indexer active: compute idx_q & idx_w (and optionally score against idx_cache)
        if (l.direct_idx.sparse_active) {
            LayerNormConfig lnq;
            lnq.M = cur_M;
            lnq.hidden = g.hidden_size;
            lnq.eps = l.direct_idx.q_norm_eps;
            lnq.has_bias = (l.direct_idx.q_norm_b != nullptr);
            lnq.tag_input = kTagActNeuron;
            lnq.offset_input = sc.x_in;
            wtable.resolve_raw(l.direct_idx.q_norm_w, lnq.tag_weight, lnq.offset_weight);
            if (lnq.has_bias) wtable.resolve_raw(l.direct_idx.q_norm_b, lnq.tag_bias, lnq.offset_bias);
            lnq.tag_output = kTagActNeuron;
            lnq.offset_output = sc.idx_q_norm;
            lnq.emit_end_barrier = true;
            lnq.barrier_msg_id = msg++;
            emit_layernorm_4core(cmd, lnq);

            emit_linear_proj(cmd, la.idx_q_proj, cur_M, kTagActNeuron, sc.idx_q_norm,
                             kTagActNeuron, sc.idx_q, sc.idx_q, msg);
            if (!la.idx_w_proj.is_quantized) {
                emit_linear_proj(cmd, la.idx_w_proj, cur_M, kTagActNeuron, sc.x_in,
                                 kTagActNeuron, sc.idx_w, sc.idx_w_pad, msg);
            }

            if (emit_indexer_score) {
                WeightedIndexerScoreConfig scfg;
                scfg.M = cur_M;
                scfg.n_kv = (idx_score_n_kv > 0u) ? idx_score_n_kv : n_kv_active;
                scfg.idx_n_heads = l.direct_idx.idx_n_heads;
                scfg.idx_head_dim = l.direct_idx.idx_head_dim;
                scfg.w_scale = l.direct_idx.w_scale;
                scfg.tag_q_idx = kTagActNeuron;
                scfg.offset_q_idx = sc.idx_q;
                scfg.tag_w_idx = kTagActNeuron;
                scfg.offset_w_idx = sc.idx_w;
                scfg.tag_k_cache = kTagIdxKvRead;
                scfg.offset_k_cache = idx_base_off;
                scfg.tag_mask = kTagIdxMask;
                scfg.offset_mask = 0;
                scfg.tag_scores = kTagIdxScores;
                scfg.offset_scores = 0;
                scfg.emit_end_barrier = true;
                scfg.barrier_msg_id = msg++;
                emit_weighted_indexer_score_4core(cmd, scfg);
            }
        }
    }
}

void LinearHcRequest::emit_fa_attention_and_o(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                              const LinearHcScratch& sc, uint32_t kv_bucket,
                                              bool sparse_gathered, bool is_decode_m1,
                                              const std::vector<KvWriteRun>& kv_runs, uint16_t& msg,
                                              bool use_shifted_kv_write, uint8_t attn_mask_tag) {
    const auto& l = g.layers[il];
    const uint64_t k_base_off = kv_buf->offset_of(l.k_cache);
    const uint64_t v_base_off = kv_buf->offset_of(l.v_cache);

    GqaAttentionConfig gqa;
    gqa.M = cur_M;
    gqa.kv_bucket = kv_bucket;
    gqa.max_seq = sparse_gathered ? kv_bucket : max_seq;
    gqa.n_heads = l.n_heads;
    gqa.n_kv_heads = l.n_kv_heads;
    gqa.head_dim = l.head_dim;
    gqa.has_rope = false;
    gqa.has_qk_norm = false;
    gqa.attn_scale = l.attn_scale;
    gqa.tag_q = kTagActNeuron;
    gqa.tag_k = kTagActNeuron;
    gqa.tag_v = kTagActNeuron;
    gqa.tag_out = kTagActNeuron;
    gqa.offset_q = sc.fa_q;
    gqa.offset_k = sc.fa_k;
    gqa.offset_v = sc.fa_v;
    gqa.offset_out = sc.fa_out;
    gqa.tag_rope_mask = attn_mask_tag;
    gqa.offset_attn_mask = 0;

    if (sparse_gathered) {
        // KV write already occurred during prefix or via dedicated kv_write_only step before gather
        const uint64_t sp_v_off = align_up_sz(static_cast<uint64_t>(l.n_kv_heads) * kv_bucket * l.head_dim * 2ULL, 4096u);
        gqa.skip_kv_write = true;
        gqa.tag_kv_k_read = kTagSparseKv;
        gqa.tag_kv_v_read = kTagSparseKv;
        gqa.offset_kv_k_read = 0;
        gqa.offset_kv_v_read = sp_v_off;
    } else {
        gqa.tag_kv_k_read = kTagKvKRead;
        gqa.tag_kv_v_read = kTagKvVRead;
        gqa.tag_kv_k_write = (is_decode_m1 || use_shifted_kv_write) ? kTagKvKWrite : kTagKvKRead;
        gqa.tag_kv_v_write = (is_decode_m1 || use_shifted_kv_write) ? kTagKvVWrite : kTagKvVRead;
        gqa.offset_kv_k_read = k_base_off;
        gqa.offset_kv_v_read = v_base_off;
        gqa.offset_kv_k_write = k_base_off;
        gqa.offset_kv_v_write = v_base_off;
        if (!is_decode_m1) {
            if (use_shifted_kv_write) {
                gqa.kv_write_runs = {{0u, cur_M, 0ULL}};
            } else {
                gqa.kv_write_runs = kv_runs;
            }
        }
    }
    if (gqa.can_shard_queries(rt->num_cores())) {
        gqa.kv_ready_msg_id = msg++;
    }
    gqa.emit_end_barrier = true;
    gqa.barrier_msg_id = msg++;
    emit_gqa_attention_4core(cmd, gqa);

    emit_dq2_proj(cmd, wtable, l.wo, cur_M, kTagActNeuron, sc.fa_out, kTagActNeuron, sc.update, msg);
}

void LinearHcRequest::emit_dense_ffn(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                     const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    if (!env_flag("CV84X6_LHC_NO_FUSED_RELU2")) {
        emit_dq2_relu_sqr_proj(cmd, wtable, l.w_up, cur_M, l.ffn_relu_cap_limit,
                               kTagActNeuron, sc.x_in, kTagActNeuron, sc.ffn_mid, msg);
    } else {
        emit_dq2_proj(cmd, wtable, l.w_up, cur_M, kTagActNeuron, sc.x_in, kTagActNeuron, sc.ffn_mid, msg);
        ReluSqrConfig rc;
        rc.M = cur_M;
        rc.N = l.ffn_size;
        rc.cap_limit = l.ffn_relu_cap_limit;
        rc.tag_input = kTagActNeuron;
        rc.tag_output = kTagActNeuron;
        rc.offset_input = sc.ffn_mid;
        rc.offset_output = sc.ffn_mid;
        rc.emit_end_barrier = true;
        rc.barrier_msg_id = msg++;
        emit_relu_sqr_4core(cmd, rc);
    }
    emit_dq2_proj(cmd, wtable, l.w_down, cur_M, kTagActNeuron, sc.ffn_mid, kTagActNeuron, sc.update, msg);
}

void LinearHcRequest::emit_static_shexp(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                        const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    // Shared expert on x_in: fused (shexp_up + ReLU^2) -> shexp_down -> shexp_out
    if (!env_flag("CV84X6_LHC_NO_FUSED_RELU2")) {
        emit_dq2_relu_sqr_proj(cmd, wtable, l.moe.shexp_up_w, cur_M, l.moe.shexp_relu_cap_limit,
                               kTagActNeuron, sc.x_in, kTagActNeuron, sc.shexp_mid, msg);
    } else {
        emit_dq2_proj(cmd, wtable, l.moe.shexp_up_w, cur_M,
                      kTagActNeuron, sc.x_in, kTagActNeuron, sc.shexp_mid, msg);
        ReluSqrConfig rc;
        rc.M = cur_M;
        rc.N = l.moe.ffn_shexp_size;
        rc.cap_limit = l.moe.shexp_relu_cap_limit;
        rc.tag_input = kTagActNeuron;
        rc.tag_output = kTagActNeuron;
        rc.offset_input = sc.shexp_mid;
        rc.offset_output = sc.shexp_mid;
        rc.emit_end_barrier = true;
        rc.barrier_msg_id = msg++;
        emit_relu_sqr_4core(cmd, rc);
    }
    emit_dq2_proj(cmd, wtable, l.moe.shexp_down_w, cur_M,
                  kTagActNeuron, sc.shexp_mid, kTagActNeuron, sc.shexp_out, msg);
}

void LinearHcRequest::emit_post_moe_ffn_write(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                              const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    // 1. RMSNorm on latent_out -> latent_norm, then latent_up -> routed_out
    RmsNormConfig rn;
    rn.M = cur_M;
    rn.hidden = l.moe.latent_dim;
    rn.eps = l.moe.routed_norm_eps;
    rn.tag_input = kTagActNeuron;
    rn.offset_input = sc.latent_out;
    rn.tag_output = kTagActNeuron;
    rn.offset_output = sc.latent_norm;
    wtable.resolve_raw(l.moe.routed_norm_w, rn.tag_weight, rn.offset_weight);
    rn.emit_end_barrier = true;
    rn.barrier_msg_id = msg++;
    emit_rmsnorm_4core(cmd, rn);

    emit_dq2_proj(cmd, wtable, l.moe.latent_up_w, cur_M,
                  kTagActNeuron, sc.latent_norm, kTagActNeuron, sc.routed_out, msg);

    // 2. Fused dual-update Linear HC FFN write: streams = mix @ streams + w_write * (shexp_out + routed_out)
    LinearHcWriteConfig wc;
    wc.M = cur_M;
    wc.hidden_size = g.hidden_size;
    wc.n_stream = g.hc_mult;
    wc.mix = la.ffn_mix;
    wc.w_write = la.ffn_write;
    wc.tag_act = kTagActNeuron;
    wc.offset_streams_in = sc.streams;
    wc.offset_update = sc.shexp_out;
    wc.has_second_update = true;
    wc.offset_update2 = sc.routed_out;
    wc.offset_streams_out = sc.streams;
    wc.vectorize_m1 = (cur_M == 1u);
    wc.emit_end_barrier = true;
    wc.barrier_msg_id = msg++;
    emit_linear_hc_write_4core(cmd, wc);
}

void LinearHcRequest::emit_shexp_and_ffn_write(MultiCoreCmdBuffer& cmd, size_t il, uint32_t cur_M,
                                               const LinearHcScratch& sc, uint16_t& msg) {
    emit_static_shexp(cmd, il, cur_M, sc, msg);
    emit_post_moe_ffn_write(cmd, il, cur_M, sc, msg);
}

void LinearHcRequest::emit_latent_moe_onchip_decode(MultiCoreCmdBuffer& cmd, size_t il,
                                                    const LinearHcScratch& sc, uint16_t& msg) {
    const auto& l = g.layers[il];
    const auto& la = aux->layers[il];

    // 1. On-chip router + Top-K + renorm + scale on `shortcut`
    MoeRouterTopKConfig rk;
    rk.M = 1u;
    rk.hidden_size = g.hidden_size;
    rk.n_experts = l.moe.n_experts;
    rk.top_k = l.moe.top_k;
    rk.weight_is_quantized = la.router_w.is_quantized;
    if (la.router_w.is_quantized) {
        rk.weight_bits = la.router_w.qmeta.weight_bits;
        rk.group_size = la.router_w.qmeta.group_size;
        rk.sym_zp_bf16 = la.router_w.qmeta.sym_zp_bf16;
        rk.tag_weight = la.router_w.tag;
        rk.tag_scale_zp = la.router_w.tag;
        rk.offset_weight = la.router_w.qmeta.w_offset;
        rk.offset_scale_zp = la.router_w.qmeta.q_offset;
    } else {
        rk.tag_weight = 13u;
        rk.offset_weight = la.router_w.bf16_off;
    }
    rk.gating_func = l.moe.gating_func;
    rk.normalize_weights = l.moe.normalize_weights;
    rk.norm_eps = l.moe.norm_eps;
    rk.clamp_min = l.moe.clamp_min;
    rk.weights_scale = l.moe.weights_scale;
    rk.has_exp_probs_bias = la.has_exp_probs_b;
    rk.tag_input = kTagActNeuron;
    rk.offset_input = sc.shortcut;
    rk.tag_aux = 13u;
    rk.offset_iota_u32 = aux->iota_u32_off;
    rk.offset_exp_probs_bias = la.exp_probs_b_off;
    rk.tag_scratch = kTagActNeuron;
    rk.offset_router_scores = sc.router_scores;
    rk.offset_top_idx_eu = sc.top_idx_eu;
    rk.offset_top_w_eu = sc.top_w_eu;
    rk.emit_end_barrier = true;
    emit_moe_router_topk_4core(cmd, rk, msg);

    // 2. latent_in = shortcut @ latent_down^T
    emit_dq2_proj(cmd, wtable, l.moe.latent_down_w, 1u,
                  kTagActNeuron, sc.shortcut, kTagActNeuron, sc.latent_in, msg);

    // 3. On-chip GDMA_gather non-gated ReLU^2 Sparse MoE (supports split up/down weight tags!)
    uint8_t up_tag = 0, down_tag = 0;
    RepackedTensorInfo um{}, dm{};
    wtable.resolve_repacked(l.moe.up_exps_w, up_tag, um);
    wtable.resolve_repacked(l.moe.down_exps_w, down_tag, dm);

    LatentMoeOnChipDecodeConfig mc;
    mc.latent_dim = l.moe.latent_dim;
    mc.ffn_exp_size = l.moe.ffn_exp_size;
    mc.n_experts = l.moe.n_experts;
    mc.top_k = l.moe.top_k;
    mc.group_size = um.group_size;
    mc.up_bits = um.weight_bits;
    mc.down_bits = dm.weight_bits;
    mc.up_sym_zp = um.sym_zp_bf16;
    mc.down_sym_zp = dm.sym_zp_bf16;
    mc.relu_cap_limit = l.moe.relu_cap_limit;
    mc.up_sliced = um.moe_sliced;
    mc.down_sliced = dm.moe_sliced;
    mc.tag_act = kTagActNeuron;
    mc.tag_up_weights = up_tag;
    mc.tag_down_weights = down_tag;
    mc.offset_latent_in = sc.latent_in;
    mc.offset_top_idx_eu = sc.top_idx_eu;
    mc.offset_top_w_eu = sc.top_w_eu;
    mc.offset_exp_act = sc.exp_act;
    mc.offset_latent_out = sc.latent_out;
    mc.emit_start_barrier = false;
    mc.emit_end_barrier = true;
    mc.flatten_phase2 = !env_flag("CV84X6_LHC_NO_FLAT_MOE");
    mc.max_phase1_tn = env_flag("CV84X6_LHC_NO_TN512") ? 256u : 512u;
    emit_latent_moe_decode_onchip_4core(cmd, mc, msg);

    // 4. Routed norm + latent_up + shared expert + residual add + HC write
    emit_shexp_and_ffn_write(cmd, il, 1u, sc, msg);
}

void LinearHcRequest::emit_head_and_lm(MultiCoreCmdBuffer& cmd, uint32_t n_out,
                                       const LinearHcScratch& sc, uint16_t& msg) {
    LinearHcReadConfig hr;
    hr.M = n_out;
    hr.hidden_size = g.hidden_size;
    hr.n_stream = g.hc_mult;
    hr.w_read = aux->head_read;
    hr.rms_eps = g.lhc_head_read.norm_eps;
    hr.tag_act = kTagActNeuron;
    hr.offset_streams = sc.streams;
    hr.offset_out = sc.x_in;
    hr.vectorize_m1 = (n_out == 1u);
    wtable.resolve_raw(g.lhc_head_read.norm_w, hr.tag_norm_w, hr.offset_norm_w);
    hr.emit_end_barrier = true;
    hr.barrier_msg_id = msg++;
    emit_linear_hc_read_rmsnorm_4core(cmd, hr);

    if (g.has_lm_head) {
        emit_dq2_proj(cmd, wtable, g.lm_head_w, n_out, kTagActNeuron, sc.x_in, kTagLogitsOut, 0, msg);
    }
}

void LinearHcRequest::assemble_moe_wave(int buf_slot, const LatentMoePrefillConfig& pc,
                                        const MoeRouteResult& route,
                                        uint64_t kv_stream_off, uint64_t idx_stream_off,
                                        MultiCoreCmdBuffer& cmd_tmp, MultiFullnetRequest& out_req,
                                        double& out_jit_ms, size_t& out_bdc_b, size_t& out_gdma_b,
                                        bool do_prof) {
    const double t0 = do_prof ? now_ms() : 0.0;
    const bool use_direct_mmap = ctx.opt_mmap_ion && !env_flag("CV84X6_LHC_NO_MMAP_CMD");
    const uint32_t nc = rt->num_cores();
    auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
    auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];

    out_req = MultiFullnetRequest{};
    out_req.num_cores = nc;
    out_req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);

    uint16_t msg = 0x18;
    if (use_direct_mmap) {
        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_latent_moe_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
        for (uint32_t c = 0; c < nc; ++c) {
            ctx.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
            ctx.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
            uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
            uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
            cmd_tmp.core(c).bind_external_buffers(bp, bdc_pool[c].size(), gp, gdma_pool[c].size());
        }
        emit_latent_moe_prefill_4core(
            cmd_tmp, pc, route, msg, /*finalize_in_workers=*/true,
            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            });
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_bdc_b += b_sz;
            out_gdma_b += g_sz;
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
        if (do_prof) out_jit_ms += now_ms() - t0;
    } else {
        for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
        cmd_tmp.reset();
        emit_latent_moe_prefill_4core(cmd_tmp, pc, route, msg, /*finalize_in_workers=*/true);

        std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
        size_t total_pack = 0;
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = cmd_tmp.core(c).bdc_size();
            const size_t g_sz = cmd_tmp.core(c).gdma_size();
            out_bdc_b += b_sz;
            out_gdma_b += g_sz;
            total_pack = align_up_sz(total_pack, 256u);
            bdc_off[c] = total_pack;
            total_pack += b_sz;
            total_pack = align_up_sz(total_pack, 256u);
            gdma_off[c] = total_pack;
            total_pack += g_sz;
        }
        total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
        if (ctx.host_cmd_pack_buf.size() < total_pack) {
            ctx.host_cmd_pack_buf.resize(total_pack);
        }
        uint8_t* pack_dst = ctx.host_cmd_pack_buf.data();
        if (nc > 1u && total_pack >= 65536u) {
            g_thread_pool().run_ncore(nc, [&](uint32_t c) {
                std::memcpy(pack_dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), cmd_tmp.core(c).bdc_size());
                std::memcpy(pack_dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), cmd_tmp.core(c).gdma_size());
            });
        } else {
            for (uint32_t c = 0; c < nc; ++c) {
                std::memcpy(pack_dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), cmd_tmp.core(c).bdc_size());
                std::memcpy(pack_dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), cmd_tmp.core(c).gdma_size());
            }
        }
        auto& packed_ion = ctx.moe_prefill_cmd_packed[buf_slot];
        ctx.ensure_ion(packed_ion, total_pack);
        packed_ion.upload(pack_dst, total_pack, 0);
        for (uint32_t c = 0; c < nc; ++c) {
            out_req.bdc_cmd_addrs[c] = packed_ion.device_addr() + bdc_off[c];
            out_req.gdma_cmd_addrs[c] = packed_ion.device_addr() + gdma_off[c];
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(cmd_tmp.core(c).bdc_size()),
                static_cast<uint32_t>(cmd_tmp.core(c).gdma_size()),
            });
        }
        if (do_prof) out_jit_ms += now_ms() - t0;
    }
}

// ----------------------------------------------------------------------------
// Fast Decode M == 1 (1-launch when !any_sparse_active; 9-stage cached when sparse)
// ----------------------------------------------------------------------------

ggml_status LinearHcRequest::run_decode_m1() {
    const uint64_t cell0 = first_fa ? static_cast<uint64_t>(ctx.host_kidxs_buf[0]) : 0ULL;
    const uint32_t strm0 = first_fa ? static_cast<uint32_t>(cell0 / max_seq) : 0u;
    const uint32_t kv_pos0 = first_fa ? static_cast<uint32_t>(cell0 % max_seq) : 0u;
    const uint64_t kv_stream_off = static_cast<uint64_t>(strm0) * kv_stream_bytes;
    const uint64_t idx_stream_off = static_cast<uint64_t>(strm0) * idx_stream_bytes;
    const uint64_t kv_w_shift = static_cast<uint64_t>(kv_pos0) * fa_hd * 2ULL;
    const uint64_t idx_w_shift = static_cast<uint64_t>(kv_pos0) * idx_hd * 2ULL;

    const LinearHcScratch sc = plan_linear_hc_scratch(
        1u, g.hidden_size, g.hc_mult, gdp_h, gdp_d, gdp_v, gdp_r,
        fa_nh, fa_nkv, fa_hd, idx_nh, idx_hd,
        max_ffn_dense, lat_dim, max_ffn_exp, max_ffn_shexp, max_experts, max_top_k,
        /*is_onchip_decode=*/true);

    const uint32_t sp_kv_bucket = first_fa ? std::min(max_seq, align_up(n_kv_active, 128u)) : 64u;
    const bool can_onchip_sparse =
        any_sparse_active && first_fa && !env_flag("CV84X6_LHC_NO_ONCHIP_SPARSE") &&
        (sp_kv_bucket % 64u) == 0 && sp_kv_bucket > idx_top_k &&
        (sp_kv_bucket - idx_top_k) <= 512u && sp_kv_bucket <= aux->iota_1based_cap &&
        (sp_kv_bucket * 4u) <= 40960u;

    // Build causal mask for dense decode (or sparse gathered decode)
    uint32_t kv_bucket = 64u;
    std::vector<float> hmask;
    if (first_fa) {
        if (!any_sparse_active) {
            // Read raw F16 mask [n_kv_active, 1] from ggml
            const ggml_tensor* raw_m = first_fa->direct_idx.active && first_fa->direct_idx.raw_mask
                                           ? first_fa->direct_idx.raw_mask
                                           : first_fa->kq_mask;
            const uint32_t m_cols = raw_m ? static_cast<uint32_t>(raw_m->ne[0]) : (kv_pos0 + 1u);
            ctx.host_mask_f16.resize(m_cols);
            if (raw_m && read_tensor_to_host(raw_m, ctx.host_mask_f16.data(), m_cols * sizeof(uint16_t))) {
                uint32_t max_vis = kv_pos0;
                for (uint32_t c = 0; c < m_cols; ++c) {
                    if (f16_to_f32(ctx.host_mask_f16[c]) > -1e4f) max_vis = std::max(max_vis, c);
                }
                kv_bucket = choose_kv_bucket(max_vis + 1u, max_seq, /*is_prefill=*/false);
                hmask.assign(kv_bucket, -1e9f);
                for (uint32_t c = 0; c < std::min(m_cols, kv_bucket); ++c) {
                    const float mv = f16_to_f32(ctx.host_mask_f16[c]);
                    hmask[c] = (mv > -1e4f) ? mv : -1e9f;
                }
            } else {
                kv_bucket = choose_kv_bucket(kv_pos0 + 1u, max_seq, /*is_prefill=*/false);
                hmask.assign(kv_bucket, -1e9f);
                for (uint32_t c = 0; c <= kv_pos0 && c < kv_bucket; ++c) hmask[c] = 0.0f;
            }
        } else if (can_onchip_sparse) {
            kv_bucket = sp_kv_bucket;
        } else {
            kv_bucket = align_up(idx_top_k, 64u);
            hmask.assign(kv_bucket, -1e9f);
            for (uint32_t c = 0; c < std::min(idx_top_k, n_kv_active); ++c) hmask[c] = 0.0f;
        }
    }

    const size_t mask_bytes = align_up_sz(static_cast<size_t>(kv_bucket) * sizeof(float), 256u);
    const uint64_t idx_sel_off = mask_bytes;
    const size_t idx_sel_bytes =
        (any_sparse_active && !can_onchip_sparse)
            ? align_up_sz(static_cast<size_t>(kv_bucket) * sizeof(uint32_t), 256u)
            : 0u;
    ctx.ensure_ion(ctx.neuron_ion, sc.total_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, std::max<size_t>(mask_bytes + idx_sel_bytes, 4096u));
    if (g.has_lm_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * sizeof(uint16_t));
    }

    // Upload input embedding [1, H] BF16 -> sc.x_in
    const size_t in_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
    if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
        std::memcpy(static_cast<uint8_t*>(ctx.neuron_ion.map()) + sc.x_in, ctx.host_bf16_in.data(), in_bytes);
        ctx.neuron_ion.flush(static_cast<size_t>(sc.x_in), in_bytes);
    } else {
        ctx.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(sc.x_in));
    }

    // Upload attention mask -> rope_mask_ion[0] (dense & gathered-sparse paths)
    if (!hmask.empty()) {
        const size_t mb = hmask.size() * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
            std::memcpy(ctx.rope_mask_ion.map(), hmask.data(), mb);
            ctx.rope_mask_ion.flush(0, mb);
        } else {
            ctx.rope_mask_ion.upload(hmask.data(), mb, 0);
        }
    }

    auto emit_full_1launch = [&](MultiCoreCmdBuffer& cmd, bool onchip_sparse) {
        uint16_t msg = 0x18;
        HcInitConfig hic;
        hic.M = 1u;
        hic.hidden_size = g.hidden_size;
        hic.hc_mult = g.hc_mult;
        hic.tag_input = kTagActNeuron;
        hic.tag_output = kTagActNeuron;
        hic.offset_input = sc.x_in;
        hic.offset_output = sc.streams;
        hic.emit_end_barrier = true;
        hic.barrier_msg_id = msg++;
        emit_hc_init_4core(cmd, hic);

        const std::vector<KvWriteRun> no_runs;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& l = g.layers[il];
            const auto& la = aux->layers[il];

            LinearHcReadConfig ar;
            ar.M = 1u;
            ar.hidden_size = g.hidden_size;
            ar.n_stream = g.hc_mult;
            ar.w_read = la.attn_read;
            ar.rms_eps = l.lhc_attn_read.norm_eps;
            ar.tag_act = kTagActNeuron;
            ar.offset_streams = sc.streams;
            ar.offset_out = sc.x_in;
            ar.vectorize_m1 = true;
            wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
            if (l.lhc_moe_read.active) {
                ar.has_second_read = true;
                ar.w_read2 = la.moe_read;
                ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                ar.offset_out2 = sc.shortcut;
                wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
            }
            ar.emit_end_barrier = true;
            ar.barrier_msg_id = msg++;
            emit_linear_hc_read_rmsnorm_4core(cmd, ar);

            if (l.is_gdp) {
                emit_gdp_layer(cmd, il, 1u, 1u, sc, msg);
            } else if (onchip_sparse && l.direct_idx.sparse_active) {
                emit_fa_prefix(cmd, il, 1u, sc, /*is_decode_m1=*/true, no_runs, msg,
                               /*idx_score_n_kv=*/sp_kv_bucket);
                IndexerBottomKMaskConfig bk;
                bk.kv_bucket = sp_kv_bucket;
                bk.top_k = l.direct_idx.top_k_tokens;
                bk.tag_scores = kTagIdxScores;
                bk.offset_scores = 0;
                bk.tag_base_mask = kTagIdxMask;
                bk.offset_base_mask = 0;
                bk.tag_out_mask = kTagRopeMask;
                bk.offset_out_mask = 0;
                bk.tag_aux = 13u;
                bk.offset_iota_u32 = aux->iota_1based_u32_off;
                bk.emit_end_barrier = true;
                bk.barrier_msg_id = msg++;
                emit_indexer_bottomk_mask_4core(cmd, bk);
                emit_fa_attention_and_o(cmd, il, 1u, sc, sp_kv_bucket, /*sparse_gathered=*/false,
                                        /*is_decode_m1=*/true, no_runs, msg, false, kTagRopeMask);
            } else {
                emit_fa_prefix(cmd, il, 1u, sc, /*is_decode_m1=*/true, no_runs, msg);
                emit_fa_attention_and_o(cmd, il, 1u, sc, kv_bucket, /*sparse_gathered=*/false,
                                        /*is_decode_m1=*/true, no_runs, msg, false,
                                        onchip_sparse ? kTagIdxMask : kTagRopeMask);
            }

            LinearHcWriteConfig aw;
            aw.M = 1u;
            aw.hidden_size = g.hidden_size;
            aw.n_stream = g.hc_mult;
            aw.mix = la.attn_mix;
            aw.w_write = la.attn_write;
            aw.tag_act = kTagActNeuron;
            aw.offset_streams_in = sc.streams;
            aw.offset_update = sc.update;
            aw.offset_streams_out = sc.streams;
            aw.vectorize_m1 = true;
            aw.emit_end_barrier = true;
            aw.barrier_msg_id = msg++;
            emit_linear_hc_write_4core(cmd, aw);

            if (l.has_ffn) {
                LinearHcReadConfig fr;
                fr.M = 1u;
                fr.hidden_size = g.hidden_size;
                fr.n_stream = g.hc_mult;
                fr.w_read = la.ffn_read;
                fr.rms_eps = l.lhc_ffn_read.norm_eps;
                fr.tag_act = kTagActNeuron;
                fr.offset_streams = sc.streams;
                fr.offset_out = sc.x_in;
                fr.vectorize_m1 = true;
                wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                fr.emit_end_barrier = true;
                fr.barrier_msg_id = msg++;
                emit_linear_hc_read_rmsnorm_4core(cmd, fr);

                if (!l.is_moe) {
                    emit_dense_ffn(cmd, il, 1u, sc, msg);
                    LinearHcWriteConfig fw;
                    fw.M = 1u;
                    fw.hidden_size = g.hidden_size;
                    fw.n_stream = g.hc_mult;
                    fw.mix = la.ffn_mix;
                    fw.w_write = la.ffn_write;
                    fw.tag_act = kTagActNeuron;
                    fw.offset_streams_in = sc.streams;
                    fw.offset_update = sc.update;
                    fw.offset_streams_out = sc.streams;
                    fw.vectorize_m1 = true;
                    fw.emit_end_barrier = true;
                    fw.barrier_msg_id = msg++;
                    emit_linear_hc_write_4core(cmd, fw);
                } else {
                    emit_latent_moe_onchip_decode(cmd, il, sc, msg);
                }
            }
        }

        emit_head_and_lm(cmd, 1u, sc, msg);
    };

    // Case A: 1-LAUNCH DECODE FOR ENTIRE MODEL (n_kv <= indexer_top_k)!
    if (!any_sparse_active) {
        if (env_flag("CV84X6_LINEAR_HC_DECODE_WATERFALL")) {
            static bool waterfall_done = false;
            if (!waterfall_done) {
                waterfall_done = true;
                run_decode_waterfall(sc, kv_stream_off, idx_stream_off, kv_w_shift, idx_w_shift, kv_bucket);
            }
        }
        const BackendContext::SparseKey key{
            g.structural_hash, 0x4C484301ULL, 1u, kv_bucket, max_seq,
            g.has_lm_head ? 1u : 0u, g.vocab_size, 0, 0, 0, 0, 0};
        auto prog = get_or_build_program(key, [&](MultiCoreCmdBuffer& cmd) {
            emit_full_1launch(cmd, /*onchip_sparse=*/false);
        });

        auto req = prog->request;
        req.inputs = make_bindings(kv_stream_off, idx_stream_off, kv_w_shift, idx_w_shift,
                                   /*with_router=*/false, /*with_logits=*/g.has_lm_head,
                                   /*with_sparse_kv=*/false, /*with_idx_scores=*/false);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        return publish_logits(1u);
    }

    // Prepare raw causal base mask [sp_kv_bucket] F32 in qsa_mask_ion (Tag 20)
    ctx.ensure_ion(ctx.qsa_scores_ion, align_up_sz(static_cast<size_t>(sp_kv_bucket) * sizeof(float), 4096u));
    ctx.ensure_ion(ctx.qsa_mask_ion, align_up_sz(static_cast<size_t>(sp_kv_bucket) * sizeof(float), 4096u));
    std::vector<float> imask(sp_kv_bucket, -1e9f);
    {
        const ggml_tensor* raw_m = first_fa->direct_idx.raw_mask;
        if (raw_m && static_cast<uint32_t>(raw_m->ne[0]) >= n_kv_active) {
            ctx.host_mask_f16.resize(raw_m->ne[0]);
            if (read_tensor_to_host(raw_m, ctx.host_mask_f16.data(),
                                    static_cast<size_t>(raw_m->ne[0]) * sizeof(uint16_t))) {
                for (uint32_t c = 0; c < n_kv_active; ++c) {
                    const float mv = f16_to_f32(ctx.host_mask_f16[c]);
                    imask[c] = (mv > -1e4f) ? mv : -1e9f;
                }
            }
        } else {
            for (uint32_t c = 0; c <= kv_pos0 && c < n_kv_active; ++c) imask[c] = 0.0f;
        }
        const size_t ib = imask.size() * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.qsa_mask_ion.is_mapped()) {
            std::memcpy(ctx.qsa_mask_ion.map(), imask.data(), ib);
            ctx.qsa_mask_ion.flush(0, ib);
        } else {
            ctx.qsa_mask_ion.upload(imask.data(), ib, 0);
        }
    }

    // Case B1: 1-LAUNCH ON-CHIP SPARSE DECODE (eliminates all 9 stages & host round-trips!)
    if (can_onchip_sparse) {
        const BackendContext::SparseKey key{
            g.structural_hash, 0x4C484303ULL, 1u, sp_kv_bucket, max_seq,
            idx_top_k, g.has_lm_head ? 1u : 0u, g.vocab_size, 0, 0, 0, 0};
        auto prog = get_or_build_program(key, [&](MultiCoreCmdBuffer& cmd) {
            emit_full_1launch(cmd, /*onchip_sparse=*/true);
        });
        auto req = prog->request;
        req.inputs = make_bindings(kv_stream_off, idx_stream_off, kv_w_shift, idx_w_shift,
                                   /*with_router=*/false, /*with_logits=*/g.has_lm_head,
                                   /*with_sparse_kv=*/false, /*with_idx_scores=*/true);
        const bool do_prof = env_flag("CV84X6_LINEAR_HC_PROFILE");
        const double t0 = do_prof ? now_ms() : 0.0;
        rt->launch_sync(req);
        if (do_prof) {
            static uint32_t onchip_sp_cnt = 0;
            if (onchip_sp_cnt++ < 3u) {
                std::fprintf(stderr,
                             "[cv84x6-lhc-prof] onchip_1launch_sparse_decode n_kv=%u sp_bkt=%u n_drop=%u: total=%.2fms\n",
                             n_kv_active, sp_kv_bucket, sp_kv_bucket - idx_top_k, now_ms() - t0);
            }
        }
        ctx.stats.multi_fullnet_launches++;
        return publish_logits(1u);
    }

    // Case B2: SPARSE DIRECT INDEXER DECODE FALLBACK (n_drop > 512) — cached by sp_kv_bucket (100% cache hit!)
    const size_t sp_v_off = align_up_sz(static_cast<size_t>(fa_nkv) * kv_bucket * fa_hd * 2ULL, 4096u);
    ctx.ensure_ion(ctx.qsa_sparse_kv_ion, sp_v_off * 2u);

    std::vector<size_t> sparse_fa_layers;
    for (size_t il = 0; il < g.layers.size(); ++il) {
        if (!g.layers[il].is_gdp && g.layers[il].direct_idx.sparse_active) {
            sparse_fa_layers.push_back(il);
        }
    }

    std::vector<float> host_scores(n_kv_active, 0.0f);
    std::vector<uint32_t> sel_indices;
    const std::vector<KvWriteRun> no_runs;

    const bool do_prof = env_flag("CV84X6_LINEAR_HC_PROFILE");
    double sp_npu_ms = 0.0, sp_host_ms = 0.0;
    for (size_t st = 0; st <= sparse_fa_layers.size(); ++st) {
        const size_t start_il = (st == 0) ? 0 : sparse_fa_layers[st - 1];
        const bool resume_fa = (st > 0);
        const bool ends_at_fa = (st < sparse_fa_layers.size());
        const size_t end_il = ends_at_fa ? sparse_fa_layers[st] : g.layers.size();

        const BackendContext::SparseKey skey{
            g.structural_hash, 0x4C484302ULL, st, kv_bucket, sp_kv_bucket, max_seq,
            idx_top_k, g.has_lm_head ? 1u : 0u, 0, 0, 0, 0};

        auto prog = get_or_build_program(skey, [&](MultiCoreCmdBuffer& cmd) {
            uint16_t msg = 0x18;
            if (st == 0) {
                HcInitConfig hic;
                hic.M = 1u;
                hic.hidden_size = g.hidden_size;
                hic.hc_mult = g.hc_mult;
                hic.tag_input = kTagActNeuron;
                hic.tag_output = kTagActNeuron;
                hic.offset_input = sc.x_in;
                hic.offset_output = sc.streams;
                hic.emit_end_barrier = true;
                hic.barrier_msg_id = msg++;
                emit_hc_init_4core(cmd, hic);
            }

            if (resume_fa) {
                const auto& fl = g.layers[start_il];
                const auto& fla = aux->layers[start_il];
                QsaSparseGatherKvConfig gcfg;
                gcfg.n_kv_heads = fl.n_kv_heads;
                gcfg.head_dim = fl.head_dim;
                gcfg.src_max_seq = max_seq;
                gcfg.dst_max_seq = kv_bucket;
                gcfg.tag_src_k = kTagKvKRead;
                gcfg.tag_src_v = kTagKvVRead;
                gcfg.offset_src_k = kv_buf->offset_of(fl.k_cache);
                gcfg.offset_src_v = kv_buf->offset_of(fl.v_cache);
                gcfg.tag_dst_k = kTagSparseKv;
                gcfg.tag_dst_v = kTagSparseKv;
                gcfg.offset_dst_k = 0;
                gcfg.offset_dst_v = sp_v_off;
                gcfg.emit_end_barrier = true;
                gcfg.barrier_msg_id = msg++;
                emit_qsa_indexed_gather_kv(cmd, gcfg, kTagRopeMask, idx_sel_off);

                emit_fa_attention_and_o(cmd, start_il, 1u, sc, kv_bucket, /*sparse_gathered=*/true,
                                        /*is_decode_m1=*/true, no_runs, msg);

                LinearHcWriteConfig aw;
                aw.M = 1u;
                aw.hidden_size = g.hidden_size;
                aw.n_stream = g.hc_mult;
                aw.mix = fla.attn_mix;
                aw.w_write = fla.attn_write;
                aw.tag_act = kTagActNeuron;
                aw.offset_streams_in = sc.streams;
                aw.offset_update = sc.update;
                aw.offset_streams_out = sc.streams;
                aw.vectorize_m1 = true;
                aw.emit_end_barrier = true;
                aw.barrier_msg_id = msg++;
                emit_linear_hc_write_4core(cmd, aw);

                if (fl.has_ffn) {
                    LinearHcReadConfig fr;
                    fr.M = 1u;
                    fr.hidden_size = g.hidden_size;
                    fr.n_stream = g.hc_mult;
                    fr.w_read = fla.ffn_read;
                    fr.rms_eps = fl.lhc_ffn_read.norm_eps;
                    fr.tag_act = kTagActNeuron;
                    fr.offset_streams = sc.streams;
                    fr.offset_out = sc.x_in;
                    fr.vectorize_m1 = true;
                    wtable.resolve_raw(fl.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                    fr.emit_end_barrier = true;
                    fr.barrier_msg_id = msg++;
                    emit_linear_hc_read_rmsnorm_4core(cmd, fr);
                    if (!fl.is_moe) {
                        emit_dense_ffn(cmd, start_il, 1u, sc, msg);
                        LinearHcWriteConfig fw;
                        fw.M = 1u;
                        fw.hidden_size = g.hidden_size;
                        fw.n_stream = g.hc_mult;
                        fw.mix = fla.ffn_mix;
                        fw.w_write = fla.ffn_write;
                        fw.tag_act = kTagActNeuron;
                        fw.offset_streams_in = sc.streams;
                        fw.offset_update = sc.update;
                        fw.offset_streams_out = sc.streams;
                        fw.vectorize_m1 = true;
                        fw.emit_end_barrier = true;
                        fw.barrier_msg_id = msg++;
                        emit_linear_hc_write_4core(cmd, fw);
                    } else {
                        emit_latent_moe_onchip_decode(cmd, start_il, sc, msg);
                    }
                }
            }

            const size_t loop_begin = resume_fa ? (start_il + 1) : start_il;
            for (size_t il = loop_begin; il < end_il; ++il) {
                const auto& l = g.layers[il];
                const auto& la = aux->layers[il];

                LinearHcReadConfig ar;
                ar.M = 1u;
                ar.hidden_size = g.hidden_size;
                ar.n_stream = g.hc_mult;
                ar.w_read = la.attn_read;
                ar.rms_eps = l.lhc_attn_read.norm_eps;
                ar.tag_act = kTagActNeuron;
                ar.offset_streams = sc.streams;
                ar.offset_out = sc.x_in;
                ar.vectorize_m1 = true;
                wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                if (l.lhc_moe_read.active) {
                    ar.has_second_read = true;
                    ar.w_read2 = la.moe_read;
                    ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                    ar.offset_out2 = sc.shortcut;
                    wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                }
                ar.emit_end_barrier = true;
                ar.barrier_msg_id = msg++;
                emit_linear_hc_read_rmsnorm_4core(cmd, ar);

                emit_gdp_layer(cmd, il, 1u, 1u, sc, msg);

                LinearHcWriteConfig aw;
                aw.M = 1u;
                aw.hidden_size = g.hidden_size;
                aw.n_stream = g.hc_mult;
                aw.mix = la.attn_mix;
                aw.w_write = la.attn_write;
                aw.tag_act = kTagActNeuron;
                aw.offset_streams_in = sc.streams;
                aw.offset_update = sc.update;
                aw.offset_streams_out = sc.streams;
                aw.vectorize_m1 = true;
                aw.emit_end_barrier = true;
                aw.barrier_msg_id = msg++;
                emit_linear_hc_write_4core(cmd, aw);

                if (l.has_ffn) {
                    LinearHcReadConfig fr;
                    fr.M = 1u;
                    fr.hidden_size = g.hidden_size;
                    fr.n_stream = g.hc_mult;
                    fr.w_read = la.ffn_read;
                    fr.rms_eps = l.lhc_ffn_read.norm_eps;
                    fr.tag_act = kTagActNeuron;
                    fr.offset_streams = sc.streams;
                    fr.offset_out = sc.x_in;
                    fr.vectorize_m1 = true;
                    wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                    fr.emit_end_barrier = true;
                    fr.barrier_msg_id = msg++;
                    emit_linear_hc_read_rmsnorm_4core(cmd, fr);
                    if (!l.is_moe) {
                        emit_dense_ffn(cmd, il, 1u, sc, msg);
                        LinearHcWriteConfig fw;
                        fw.M = 1u;
                        fw.hidden_size = g.hidden_size;
                        fw.n_stream = g.hc_mult;
                        fw.mix = la.ffn_mix;
                        fw.w_write = la.ffn_write;
                        fw.tag_act = kTagActNeuron;
                        fw.offset_streams_in = sc.streams;
                        fw.offset_update = sc.update;
                        fw.offset_streams_out = sc.streams;
                        fw.vectorize_m1 = true;
                        fw.emit_end_barrier = true;
                        fw.barrier_msg_id = msg++;
                        emit_linear_hc_write_4core(cmd, fw);
                    } else {
                        emit_latent_moe_onchip_decode(cmd, il, sc, msg);
                    }
                }
            }

            if (ends_at_fa) {
                const auto& fl = g.layers[end_il];
                const auto& fla = aux->layers[end_il];

                LinearHcReadConfig ar;
                ar.M = 1u;
                ar.hidden_size = g.hidden_size;
                ar.n_stream = g.hc_mult;
                ar.w_read = fla.attn_read;
                ar.rms_eps = fl.lhc_attn_read.norm_eps;
                ar.tag_act = kTagActNeuron;
                ar.offset_streams = sc.streams;
                ar.offset_out = sc.x_in;
                ar.vectorize_m1 = true;
                wtable.resolve_raw(fl.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                if (fl.lhc_moe_read.active) {
                    ar.has_second_read = true;
                    ar.w_read2 = fla.moe_read;
                    ar.rms_eps2 = fl.lhc_moe_read.norm_eps;
                    ar.offset_out2 = sc.shortcut;
                    wtable.resolve_raw(fl.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                }
                ar.emit_end_barrier = true;
                ar.barrier_msg_id = msg++;
                emit_linear_hc_read_rmsnorm_4core(cmd, ar);

                emit_fa_prefix(cmd, end_il, 1u, sc, /*is_decode_m1=*/true, no_runs, msg,
                               /*idx_score_n_kv=*/sp_kv_bucket);

                GqaAttentionConfig kw;
                kw.M = 1u;
                kw.kv_bucket = 64u;
                kw.max_seq = max_seq;
                kw.n_heads = fl.n_heads;
                kw.n_kv_heads = fl.n_kv_heads;
                kw.head_dim = fl.head_dim;
                kw.has_rope = false;
                kw.has_qk_norm = false;
                kw.kv_write_only = true;
                kw.tag_q = kTagActNeuron;
                kw.tag_k = kTagActNeuron;
                kw.tag_v = kTagActNeuron;
                kw.tag_out = kTagActNeuron;
                kw.offset_q = sc.fa_q;
                kw.offset_k = sc.fa_k;
                kw.offset_v = sc.fa_v;
                kw.offset_out = sc.fa_out;
                kw.tag_kv_k_write = kTagKvKWrite;
                kw.tag_kv_v_write = kTagKvVWrite;
                kw.offset_kv_k_write = kv_buf->offset_of(fl.k_cache);
                kw.offset_kv_v_write = kv_buf->offset_of(fl.v_cache);
                kw.emit_end_barrier = true;
                kw.barrier_msg_id = msg++;
                emit_gqa_attention_4core(cmd, kw);
            } else {
                emit_head_and_lm(cmd, 1u, sc, msg);
            }
        });

        auto req = prog->request;
        req.inputs = make_bindings(kv_stream_off, idx_stream_off, kv_w_shift, idx_w_shift,
                                   /*with_router=*/false, /*with_logits=*/(!ends_at_fa && g.has_lm_head),
                                   /*with_sparse_kv=*/resume_fa, /*with_idx_scores=*/ends_at_fa);
        const double t_launch0 = do_prof ? now_ms() : 0.0;
        rt->launch_sync(req);
        if (do_prof) sp_npu_ms += now_ms() - t_launch0;
        ctx.stats.multi_fullnet_launches++;

        if (ends_at_fa) {
            const double t_h0 = do_prof ? now_ms() : 0.0;
            const float* sc_ptr = nullptr;
            if (ctx.opt_mmap_ion && ctx.qsa_scores_ion.is_mapped()) {
                ctx.qsa_scores_ion.invalidate(0, static_cast<size_t>(n_kv_active) * sizeof(float));
                sc_ptr = static_cast<const float*>(ctx.qsa_scores_ion.map());
            } else {
                ctx.qsa_scores_ion.download(host_scores.data(), static_cast<size_t>(n_kv_active) * sizeof(float), 0);
                sc_ptr = host_scores.data();
            }
            select_top_k_cells(sc_ptr, n_kv_active, idx_top_k, sel_indices);
            hmask.assign(kv_bucket, -1e9f);
            for (uint32_t c = 0; c < sel_indices.size(); ++c) {
                const uint32_t cell = sel_indices[c];
                if (cell < n_kv_active && imask[cell] > -1e4f) {
                    hmask[c] = imask[cell];
                }
            }
            sel_indices.resize(kv_bucket, max_seq);
            if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                uint8_t* rp = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
                std::memcpy(rp, hmask.data(), hmask.size() * sizeof(float));
                std::memcpy(rp + idx_sel_off, sel_indices.data(), sel_indices.size() * sizeof(uint32_t));
                ctx.rope_mask_ion.flush(0, static_cast<size_t>(idx_sel_off) + sel_indices.size() * sizeof(uint32_t));
            } else {
                ctx.rope_mask_ion.upload(hmask.data(), hmask.size() * sizeof(float), 0);
                ctx.rope_mask_ion.upload(sel_indices.data(), sel_indices.size() * sizeof(uint32_t),
                                         static_cast<size_t>(idx_sel_off));
            }
            if (do_prof) sp_host_ms += now_ms() - t_h0;
        }
    }
    if (do_prof) {
        static uint32_t sp_cnt = 0;
        if (sp_cnt++ < 3u) {
            std::fprintf(stderr,
                         "[cv84x6-lhc-prof] sparse_decode n_kv=%u kv_bkt=%u stages=%zu: npu=%.2fms host_topk=%.2fms total=%.2fms\n",
                         n_kv_active, kv_bucket, sparse_fa_layers.size() + 1u, sp_npu_ms, sp_host_ms, sp_npu_ms + sp_host_ms);
        }
    }

    return publish_logits(1u);
}

void LinearHcRequest::run_decode_waterfall(const LinearHcScratch& sc, uint64_t kv_stream_off,
                                           uint64_t idx_stream_off, uint64_t kv_w_shift,
                                           uint64_t idx_w_shift, uint32_t kv_bucket) {
    auto bench_op = [&](const char* name, bool with_logits,
                        const std::function<void(MultiCoreCmdBuffer&, uint16_t&)>& fn,
                        int reps = 5) -> double {
        MultiCoreCmdBuffer cmd(rt->topology());
        uint16_t msg = 0x18;
        fn(cmd, msg);
        cmd.finalize();
        auto prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto req = prog.request;
        req.inputs = make_bindings(kv_stream_off, idx_stream_off, kv_w_shift, idx_w_shift,
                                   false, with_logits, false, false);
        rt->launch_sync(req); // warmup
        const double t0 = now_ms();
        for (int r = 0; r < reps; ++r) rt->launch_sync(req);
        const double dt_us = (now_ms() - t0) * 1000.0 / reps;
        std::fprintf(stderr, "[cv84x6-lhc-wf] %-24s = %8.1f us\n", name, dt_us);
        return dt_us;
    };

    const double base_us = bench_op("empty_barrier_overhead", false, [](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
        cmd.emit_all_cores_barrier(msg++);
    }, 10);

    size_t idx_gdp = SIZE_MAX, idx_fa = SIZE_MAX, idx_dense = SIZE_MAX, idx_moe = SIZE_MAX;
    uint32_t n_gdp = 0, n_fa = 0, n_dense = 0, n_moe = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_gdp) { ++n_gdp; if (idx_gdp == SIZE_MAX) idx_gdp = i; }
        else { ++n_fa; if (idx_fa == SIZE_MAX) idx_fa = i; }
        if (g.layers[i].has_ffn) {
            if (g.layers[i].is_moe) { ++n_moe; if (idx_moe == SIZE_MAX) idx_moe = i; }
            else { ++n_dense; if (idx_dense == SIZE_MAX) idx_dense = i; }
        }
    }
    const std::vector<KvWriteRun> no_runs;
    double us_hc_r = 0, us_hc_w = 0, us_gdp_proj = 0, us_gdp_core = 0, us_gdp_wo = 0;
    double us_fa = 0, us_dense = 0, us_moe_rtk = 0, us_moe_ld = 0, us_moe_exps = 0, us_moe_post = 0, us_head = 0;

    if (idx_moe != SIZE_MAX) {
        const auto& l = g.layers[idx_moe];
        const auto& la = aux->layers[idx_moe];
        us_hc_r = std::max(0.0, bench_op("hc_dual_read_rmsnorm", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            LinearHcReadConfig ar;
            ar.M = 1u; ar.hidden_size = g.hidden_size; ar.n_stream = g.hc_mult;
            ar.w_read = la.attn_read; ar.rms_eps = l.lhc_attn_read.norm_eps;
            ar.tag_act = kTagActNeuron; ar.offset_streams = sc.streams; ar.offset_out = sc.x_in;
            ar.vectorize_m1 = true;
            wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
            ar.has_second_read = true; ar.w_read2 = la.moe_read; ar.rms_eps2 = l.lhc_moe_read.norm_eps;
            ar.offset_out2 = sc.shortcut;
            wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
            ar.emit_end_barrier = true; ar.barrier_msg_id = msg++;
            emit_linear_hc_read_rmsnorm_4core(cmd, ar);
        }) - base_us);
        us_hc_w = std::max(0.0, bench_op("hc_write", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            LinearHcWriteConfig aw;
            aw.M = 1u; aw.hidden_size = g.hidden_size; aw.n_stream = g.hc_mult;
            aw.mix = la.attn_mix; aw.w_write = la.attn_write; aw.tag_act = kTagActNeuron;
            aw.offset_streams_in = sc.streams; aw.offset_update = sc.update; aw.offset_streams_out = sc.streams;
            aw.vectorize_m1 = true;
            aw.emit_end_barrier = true; aw.barrier_msg_id = msg++;
            emit_linear_hc_write_4core(cmd, aw);
        }) - base_us);
    }
    if (idx_gdp != SIZE_MAX) {
        const auto& l = g.layers[idx_gdp];
        const auto& la = aux->layers[idx_gdp];
        us_gdp_proj = std::max(0.0, bench_op("gdp_qkvgab_proj", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            Dq2MultiMatMulConfig mcfg;
            mcfg.M = 1u; mcfg.K = g.hidden_size; mcfg.tag_input = kTagActNeuron; mcfg.offset_input = sc.x_in;
            mcfg.emit_barriers = true; mcfg.start_msg_id = msg++; mcfg.end_msg_id = msg++;
            auto add_q = [&](const ggml_tensor* wt, uint64_t out_off) {
                uint8_t wtag = 0; RepackedTensorInfo meta{};
                wtable.resolve_repacked(wt, wtag, meta);
                Dq2MultiProjSpec sp;
                sp.N = static_cast<uint32_t>(wt->ne[1]); sp.group_size = meta.group_size;
                sp.weight_bits = meta.weight_bits; sp.sym_zp_bf16 = meta.sym_zp_bf16;
                sp.tag_output = kTagActNeuron; sp.offset_output = out_off;
                sp.tag_weight = wtag; sp.tag_scale_zp = wtag;
                sp.offset_weight = meta.w_offset; sp.offset_scale_zp = meta.q_offset;
                mcfg.projs.push_back(sp);
            };
            add_q(l.gdp.wq, sc.gdp_q_in); add_q(l.gdp.wk, sc.gdp_k_in);
            add_q(l.gdp.wv, sc.gdp_v_in); add_q(l.gdp.wg, sc.gdp_g_out);
            if (la.gdp_alpha.is_quantized) add_q(l.gdp.walpha, sc.gdp_alpha);
            if (la.gdp_beta.is_quantized) add_q(l.gdp.wbeta, sc.gdp_beta);
            emit_dq2_multi_matmul_4core(cmd, mcfg);
            if (!la.gdp_alpha.is_quantized) emit_linear_proj(cmd, la.gdp_alpha, 1u, kTagActNeuron, sc.x_in, kTagActNeuron, sc.gdp_alpha, sc.gdp_alpha_pad, msg);
            if (!la.gdp_beta.is_quantized) emit_linear_proj(cmd, la.gdp_beta, 1u, kTagActNeuron, sc.x_in, kTagActNeuron, sc.gdp_beta, sc.gdp_beta_pad, msg);
        }) - base_us);
        us_gdp_core = std::max(0.0, bench_op("gdp_core_m1", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            GdpCoreConfig gc;
            gc.M = 1u; gc.n_seqs = 1u; gc.num_heads = l.gdp.num_heads;
            gc.head_k_dim = l.gdp.state_dim; gc.head_v_dim = l.gdp.val_dim;
            gc.r_steps = l.gdp.householder; gc.conv_kernel = l.gdp.conv_kernel;
            gc.rms_eps = l.gdp.norm_eps; gc.l2_eps = l.gdp.l2_eps;
            gc.has_decay_clamp = (l.gdp.decay_min < 0.0f); gc.decay_min = l.gdp.decay_min;
            gc.use_chunkwise_wy = false;
            gc.use_fused_decode_m1 = !env_flag("CV84X6_LHC_NO_FUSED_GDP");
            gc.tag_act = kTagActNeuron;
            gc.offset_q_in = sc.gdp_q_in; gc.offset_k_in = sc.gdp_k_in; gc.offset_v_in = sc.gdp_v_in;
            gc.offset_g_out = sc.gdp_g_out; gc.offset_alpha = sc.gdp_alpha; gc.offset_beta = sc.gdp_beta;
            gc.offset_conv_buf = sc.gdp_conv_buf; gc.offset_q_act = sc.gdp_q_act; gc.offset_k_act = sc.gdp_k_act;
            gc.offset_v_act = sc.gdp_v_act; gc.offset_g_buf = sc.gdp_g_buf; gc.offset_beta_buf = sc.gdp_beta_buf;
            gc.offset_o_buf = sc.gdp_o_buf; gc.offset_out = sc.gdp_out; gc.offset_wy_const = sc.gdp_wy_const;
            gc.tag_conv_w = 13u; gc.offset_conv_w = la.gdp_conv_w_off;
            wtable.resolve_raw(l.gdp.ssm_a, gc.tag_ssm_a, gc.offset_ssm_a);
            wtable.resolve_raw(l.gdp.dt_bias, gc.tag_dt_bias, gc.offset_dt_bias);
            wtable.resolve_raw(l.gdp.ssm_norm, gc.tag_ssm_norm, gc.offset_ssm_norm);
            gc.tag_conv_state = kTagGdnConvState; gc.offset_conv_state = gdp_conv4_layer_offs[idx_gdp];
            gc.conv_state_slot_stride = gdp_conv4_slot_bytes;
            gc.tag_rec_state = kTagGdnRecState; gc.offset_rec_state = rec_buf->offset_of(l.gdp.ssm_states_all);
            gc.rec_state_slot_stride = gdp_rec_slot_bytes;
            gc.rec_head_stride_bytes = static_cast<uint64_t>(l.gdp.state_dim) * l.gdp.state_dim * sizeof(float);
            gc.emit_end_barrier = true; gc.barrier_msg_id = msg++;
            emit_gdp_core_4core(cmd, gc);
        }) - base_us);
        us_gdp_wo = std::max(0.0, bench_op("gdp_wo_proj", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_dq2_proj(cmd, wtable, l.gdp.wo, 1u, kTagActNeuron, sc.gdp_out, kTagActNeuron, sc.update, msg);
        }) - base_us);
    }
    if (idx_fa != SIZE_MAX) {
        us_fa = std::max(0.0, bench_op("fa_full_layer", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_fa_prefix(cmd, idx_fa, 1u, sc, true, no_runs, msg);
            emit_fa_attention_and_o(cmd, idx_fa, 1u, sc, kv_bucket, false, true, no_runs, msg);
        }) - base_us);
    }
    if (idx_dense != SIZE_MAX) {
        us_dense = std::max(0.0, bench_op("dense_ffn_layer", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_dense_ffn(cmd, idx_dense, 1u, sc, msg);
        }) - base_us);
    }
    if (idx_moe != SIZE_MAX) {
        const auto& l = g.layers[idx_moe];
        const auto& la = aux->layers[idx_moe];
        us_moe_rtk = std::max(0.0, bench_op("moe_router_topk_512", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            MoeRouterTopKConfig rk;
            rk.M = 1u; rk.hidden_size = g.hidden_size; rk.n_experts = l.moe.n_experts; rk.top_k = l.moe.top_k;
            rk.weight_is_quantized = la.router_w.is_quantized;
            if (la.router_w.is_quantized) {
                rk.weight_bits = la.router_w.qmeta.weight_bits; rk.group_size = la.router_w.qmeta.group_size;
                rk.sym_zp_bf16 = la.router_w.qmeta.sym_zp_bf16; rk.tag_weight = la.router_w.tag;
                rk.tag_scale_zp = la.router_w.tag; rk.offset_weight = la.router_w.qmeta.w_offset;
                rk.offset_scale_zp = la.router_w.qmeta.q_offset;
            } else { rk.tag_weight = 13u; rk.offset_weight = la.router_w.bf16_off; }
            rk.gating_func = l.moe.gating_func; rk.normalize_weights = l.moe.normalize_weights;
            rk.norm_eps = l.moe.norm_eps; rk.clamp_min = l.moe.clamp_min; rk.weights_scale = l.moe.weights_scale;
            rk.has_exp_probs_bias = la.has_exp_probs_b; rk.tag_input = kTagActNeuron; rk.offset_input = sc.shortcut;
            rk.tag_aux = 13u; rk.offset_iota_u32 = aux->iota_u32_off; rk.offset_exp_probs_bias = la.exp_probs_b_off;
            rk.tag_scratch = kTagActNeuron; rk.offset_router_scores = sc.router_scores;
            rk.offset_top_idx_eu = sc.top_idx_eu; rk.offset_top_w_eu = sc.top_w_eu;
            rk.emit_end_barrier = true;
            emit_moe_router_topk_4core(cmd, rk, msg);
        }) - base_us);
        us_moe_ld = std::max(0.0, bench_op("moe_latent_down", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_dq2_proj(cmd, wtable, l.moe.latent_down_w, 1u, kTagActNeuron, sc.shortcut, kTagActNeuron, sc.latent_in, msg);
        }) - base_us);
        us_moe_exps = std::max(0.0, bench_op("moe_onchip_10exps", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            uint8_t up_tag = 0, down_tag = 0; RepackedTensorInfo um{}, dm{};
            wtable.resolve_repacked(l.moe.up_exps_w, up_tag, um);
            wtable.resolve_repacked(l.moe.down_exps_w, down_tag, dm);
            LatentMoeOnChipDecodeConfig mc;
            mc.latent_dim = l.moe.latent_dim; mc.ffn_exp_size = l.moe.ffn_exp_size;
            mc.n_experts = l.moe.n_experts; mc.top_k = l.moe.top_k;
            mc.group_size = um.group_size; mc.up_bits = um.weight_bits; mc.down_bits = dm.weight_bits;
            mc.up_sym_zp = um.sym_zp_bf16; mc.down_sym_zp = dm.sym_zp_bf16;
            mc.relu_cap_limit = l.moe.relu_cap_limit;
            mc.up_sliced = um.moe_sliced; mc.down_sliced = dm.moe_sliced;
            mc.tag_act = kTagActNeuron; mc.tag_up_weights = up_tag; mc.tag_down_weights = down_tag;
            mc.offset_latent_in = sc.latent_in; mc.offset_top_idx_eu = sc.top_idx_eu;
            mc.offset_top_w_eu = sc.top_w_eu; mc.offset_exp_act = sc.exp_act;
            mc.offset_latent_out = sc.latent_out; mc.emit_start_barrier = false; mc.emit_end_barrier = true;
            mc.flatten_phase2 = !env_flag("CV84X6_LHC_NO_FLAT_MOE");
            mc.max_phase1_tn = env_flag("CV84X6_LHC_NO_TN512") ? 256u : 512u;
            emit_latent_moe_decode_onchip_4core(cmd, mc, msg);
        }) - base_us);
        us_moe_post = std::max(0.0, bench_op("moe_shexp_latup_hcw", false, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_shexp_and_ffn_write(cmd, idx_moe, 1u, sc, msg);
        }) - base_us);
    }
    if (g.has_lm_head) {
        us_head = std::max(0.0, bench_op("head_and_262k_lm", true, [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            emit_head_and_lm(cmd, 1u, sc, msg);
        }) - base_us);
    }
    const double sum_ms =
        (n_gdp * (us_gdp_proj + us_gdp_core + us_gdp_wo) +
         n_fa * us_fa +
         n_dense * us_dense +
         n_moe * (us_moe_rtk + us_moe_ld + us_moe_exps + us_moe_post) +
         (n_gdp + n_fa + n_dense + n_moe) * us_hc_r +
         (n_gdp + n_fa + n_dense) * us_hc_w +
         us_head + base_us) / 1000.0;
    std::fprintf(stderr,
                 "[cv84x6-lhc-wf] SUMMARY: GDP(%uL)=%.2fms (proj=%.2f core=%.2f wo=%.2f) "
                 "FA(%uL)=%.2fms Dense(%uL)=%.2fms MoE(%uL)=%.2fms (rtk=%.2f ld=%.2f exps=%.2f post=%.2f) "
                 "HC=%.2fms Head=%.2fms => EstTotal=%.2fms (%.2f t/s)\n",
                 n_gdp, n_gdp * (us_gdp_proj + us_gdp_core + us_gdp_wo) / 1000.0,
                 n_gdp * us_gdp_proj / 1000.0, n_gdp * us_gdp_core / 1000.0, n_gdp * us_gdp_wo / 1000.0,
                 n_fa, n_fa * us_fa / 1000.0,
                 n_dense, n_dense * us_dense / 1000.0,
                 n_moe, n_moe * (us_moe_rtk + us_moe_ld + us_moe_exps + us_moe_post) / 1000.0,
                 n_moe * us_moe_rtk / 1000.0, n_moe * us_moe_ld / 1000.0,
                 n_moe * us_moe_exps / 1000.0, n_moe * us_moe_post / 1000.0,
                 ((n_gdp + n_fa + n_dense + n_moe) * us_hc_r + (n_gdp + n_fa + n_dense) * us_hc_w) / 1000.0,
                 us_head / 1000.0, sum_ms, sum_ms > 0.0 ? 1000.0 / sum_ms : 0.0);
}

// ----------------------------------------------------------------------------
// Prefill (M >= 1, chunked <= 512, Chunkwise WY GDP, 4-core Q-sharded MQA,
//          wave-bucketed Latent MoE, optional sparse Direct Indexer)
// ----------------------------------------------------------------------------

ggml_status LinearHcRequest::run_prefill() {
    const uint32_t total_M = g.M;
    const uint32_t max_chunk_cfg = static_cast<uint32_t>(
        std::max(64, env_int("CV84X6_LHC_MAX_CHUNK", static_cast<int>(kPrefillDefaultMaxChunk))));
    const uint32_t chunk_cap = (gdp_n_seqs > 1u) ? total_M : std::min(total_M, max_chunk_cfg);

    const bool use_cb_zb = !env_flag("CV84X6_LHC_NO_CB_ZB");
    const bool use_direct_gather = use_cb_zb && !env_flag("CV84X6_LHC_NO_DIRECT_GATHER");
    const bool use_vec_scatter = !env_flag("CV84X6_LHC_NO_VEC_SCATTER");
    const bool use_wave_split = !env_flag("CV84X6_LHC_NO_WAVE_SPLIT");
    const bool use_static_shexp = !env_flag("CV84X6_LHC_NO_STATIC_SHEXP");
    const bool use_shared_gdp = !env_flag("CV84X6_LHC_NO_SHARED_GDP");
    const bool use_shared_fa = !env_flag("CV84X6_LHC_NO_SHARED_FA");
    const uint32_t host_workers = detail::WorkerPool::host_workers();

    bool all_gdp_shareable = use_shared_gdp && n_gdp_layers > 0 && rec_buf != nullptr &&
                             ((aux_base & 255ULL) == 0) &&
                             ((gdp_conv4_run_base & 255ULL) == 0) &&
                             ((gdp_rec_run_base & 255ULL) == 0);
    if (all_gdp_shareable) {
        for (size_t il = 0; il < g.layers.size(); ++il) {
            if (!g.layers[il].is_gdp) continue;
            if (((aux->layers[il].gdp_conv_w_off & 255ULL) != 0) ||
                ((gdp_conv4_layer_offs[il] & 255ULL) != 0) ||
                ((rec_buf->offset_of(g.layers[il].gdp.ssm_states_all) & 255ULL) != 0)) {
                all_gdp_shareable = false;
                break;
            }
        }
    }

    const bool do_prof = env_flag("CV84X6_LINEAR_HC_PROFILE");
    // Model-scoped key independent of sparse_active & aux_ion base address (Tag 13 is dynamically
    // bound per launch; non_fa_aux_layout_hash guarantees identical Tag-13 internal offsets!), so
    // all GDP/Dense/MoE plans hit 100% across d=0 <-> d=2048 transitions!
    const uint64_t model_key = wbuf0->base_addr ^ (static_cast<uint64_t>(g.layers.size()) << 48) ^
                               (static_cast<uint64_t>(g.hidden_size) << 32) ^ aux->non_fa_aux_layout_hash;
    double tp_cache = 0.0;
    size_t cache_hits = 0, cache_misses = 0;
    auto get_cached = [&](auto& /*unused_cache*/, const BackendContext::SparseKey& key,
                          const std::function<void(MultiCoreCmdBuffer&)>& emit) -> ProgramPtr {
        auto prog = aux->shared_plans->plans.find(key);
        if (prog) {
            ++cache_hits;
            return prog;
        }
        ++cache_misses;
        const double t0 = do_prof ? now_ms() : 0.0;
        MultiCoreCmdBuffer cmd(rt->topology());
        emit(cmd);
        cmd.finalize();
        auto uploaded = std::make_shared<detail::StaticProgram>(
            detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        const size_t bytes = uploaded->storage.size();
        prog = aux->shared_plans->plans.insert(key, std::move(uploaded), bytes);
        if (do_prof) tp_cache += now_ms() - t0;
        return prog;
    };

    bool has_non_sparse_fa = false;
    for (const auto& l : g.layers) {
        if (!l.is_gdp && !l.direct_idx.sparse_active) {
            has_non_sparse_fa = true;
            break;
        }
    }

    // Read full raw F16 attention mask once (for FA layers)
    uint32_t raw_mask_cols = 0;
    if (first_fa) {
        const ggml_tensor* raw_m = (first_fa->direct_idx.active && first_fa->direct_idx.raw_mask)
                                       ? first_fa->direct_idx.raw_mask
                                       : first_fa->kq_mask;
        if (raw_m) {
            raw_mask_cols = static_cast<uint32_t>(raw_m->ne[0]);
            ctx.host_mask_f16.resize(static_cast<size_t>(raw_mask_cols) * total_M);
            if (!read_tensor_to_host(raw_m, ctx.host_mask_f16.data(),
                                     ctx.host_mask_f16.size() * sizeof(uint16_t))) {
                raw_mask_cols = 0;
            }
        }
    }

    // Collect final cropped stream rows for output head (n_outputs rows)
    const uint32_t n_out = g.n_outputs;
    std::vector<uint16_t> final_streams_out(
        static_cast<size_t>(n_out) * g.hc_mult * g.hidden_size, 0u);
    std::vector<uint32_t> out_row_map(n_out, 0u);
    for (uint32_t o = 0; o < n_out; ++o) {
        out_row_map[o] = (!ctx.host_outids_buf.empty() && o < ctx.host_outids_buf.size())
                             ? static_cast<uint32_t>(ctx.host_outids_buf[o])
                             : o;
    }

    MultiCoreCmdBuffer moe_cmd(rt->topology());

    for (uint32_t tok_off = 0; tok_off < total_M; tok_off += chunk_cap) {
        const double tc0 = do_prof ? now_ms() : 0.0;
        tp_cache = 0.0;
        cache_hits = 0;
        cache_misses = 0;
        double tp_stage = 0.0, tp_gdp = 0.0, tp_fa = 0.0, tp_fa_topk = 0.0, tp_dense = 0.0;
        double tp_rt_npu = 0.0, tp_sh_async = 0.0, tp_rt_host = 0.0;
        double tp_moe_jit = 0.0, tp_w_async = 0.0, tp_moe_npu = 0.0, tp_moe_post = 0.0;
        size_t tot_buckets = 0, tot_waves = 0, tot_bdc = 0, tot_gdma = 0;
        const uint32_t cur_M = std::min(chunk_cap, total_M - tok_off);
        const uint32_t cur_n_seqs = (gdp_n_seqs > 1u) ? gdp_n_seqs : 1u;
        const uint32_t gdp_sub_cap =
            (all_gdp_shareable && cur_n_seqs == 1u && cur_M > kGdpSubChunkMax &&
             ((static_cast<uint64_t>(kGdpSubChunkMax) * gdp_h * 2ULL) & 255ULL) == 0)
                ? kGdpSubChunkMax
                : cur_M;

        // Build contiguous KV write runs for this chunk
        uint32_t strm0 = 0;
        uint32_t max_vis_col = 0;
        std::vector<KvWriteRun> kv_runs;
        if (first_fa) {
            strm0 = static_cast<uint32_t>(static_cast<uint64_t>(ctx.host_kidxs_buf[tok_off]) / max_seq);
            for (uint32_t m = 0; m < cur_M;) {
                const uint64_t c0 = static_cast<uint64_t>(ctx.host_kidxs_buf[tok_off + m]);
                const uint64_t local0 = c0 % max_seq;
                uint32_t len = 1u;
                while (m + len < cur_M &&
                       static_cast<uint64_t>(ctx.host_kidxs_buf[tok_off + m + len]) == c0 + len) {
                    ++len;
                }
                kv_runs.push_back({m, len, local0});
                max_vis_col = std::max(max_vis_col, static_cast<uint32_t>(local0 + len - 1u));
                m += len;
            }
            if (raw_mask_cols > 0) {
                for (uint32_t m = 0; m < cur_M; ++m) {
                    const uint16_t* row = ctx.host_mask_f16.data() + static_cast<size_t>(tok_off + m) * raw_mask_cols;
                    for (uint32_t c = max_vis_col + 1u; c < raw_mask_cols; ++c) {
                        if (f16_to_f32(row[c]) > -1e4f) max_vis_col = std::max(max_vis_col, c);
                    }
                }
            }
        }
        const uint64_t kv_stream_off = static_cast<uint64_t>(strm0) * kv_stream_bytes;
        const uint64_t idx_stream_off = static_cast<uint64_t>(strm0) * idx_stream_bytes;
        const bool single_contig_kv =
            first_fa && kv_runs.size() == 1u && kv_runs[0].tok_start == 0u && kv_runs[0].tok_len == cur_M;
        const uint64_t chunk_kv_w_shift = single_contig_kv ? (kv_runs[0].cell_offset * fa_hd * 2ULL) : 0ULL;
        const uint64_t chunk_idx_w_shift = single_contig_kv ? (kv_runs[0].cell_offset * idx_hd * 2ULL) : 0ULL;
        const uint32_t kv_bucket = first_fa ? choose_kv_bucket(max_vis_col + 1u, max_seq, /*is_prefill=*/true) : 64u;
        const uint32_t idx_score_n_kv =
            (any_sparse_active && first_fa)
                ? std::min(max_seq, std::max(kv_bucket, align_up(n_kv_active, 256u)))
                : n_kv_active;

        const LinearHcScratch sc = plan_linear_hc_scratch(
            cur_M, g.hidden_size, g.hc_mult, gdp_h, gdp_d, gdp_v, gdp_r,
            fa_nh, fa_nkv, fa_hd, idx_nh, idx_hd,
            max_ffn_dense, lat_dim, max_ffn_exp, max_ffn_shexp, max_experts, max_top_k,
            /*is_onchip_decode=*/false, /*direct_gather=*/use_direct_gather,
            /*gdp_core_M_in=*/gdp_sub_cap);

        // Compute routing metadata offsets in rope_mask_ion (Tag 10)
        const size_t mask_bytes = align_up_sz(static_cast<size_t>(cur_M) * kv_bucket * sizeof(float), 256u);
        const uint32_t P = cur_M * std::max(1u, max_top_k);
        const uint64_t gather_tok_off = mask_bytes;
        const uint64_t scatter_pos_off = gather_tok_off + align_up_sz(static_cast<size_t>(P) * sizeof(uint32_t), 256u);
        const uint64_t scatter_w_off = scatter_pos_off + align_up_sz(static_cast<size_t>(P) * sizeof(uint32_t), 256u);
        const uint64_t scatter_t_off = scatter_w_off + align_up_sz(static_cast<size_t>(P) * sizeof(float), 256u);
        const uint64_t routing_w_t_off = scatter_t_off + align_up_sz(static_cast<size_t>(P) * sizeof(uint32_t), 256u);
        const size_t rope_need = static_cast<size_t>(routing_w_t_off + align_up_sz(static_cast<size_t>(P) * sizeof(float), 256u));

        ctx.ensure_ion(ctx.neuron_ion, sc.total_bytes);
        ctx.ensure_ion(ctx.rope_mask_ion, std::max<size_t>(rope_need, 4096u));
        if (max_experts > 0) {
            ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(cur_M) * max_experts * sizeof(float));
        }
        if (any_sparse_active) {
            ctx.ensure_ion(ctx.qsa_scores_ion,
                           align_up_sz(static_cast<size_t>(cur_M) * idx_score_n_kv * sizeof(float), 4096u));
            ctx.ensure_ion(ctx.qsa_mask_ion,
                           align_up_sz(static_cast<size_t>(cur_M) * idx_score_n_kv * sizeof(float), 4096u));
        }

        // Upload WY constants if GDP uses Chunkwise WY
        if (n_gdp_layers > 0 && (cur_M / cur_n_seqs) > 8u) {
            detail::stage_gdn_wy_constants(
                ctx.cached_gdn_wy_bytes, sc.gdp_wy_const,
                [&](const void* src, size_t bytes, uint64_t off) {
                    if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                        std::memcpy(static_cast<uint8_t*>(ctx.neuron_ion.map()) + off, src, bytes);
                        ctx.neuron_ion.flush(static_cast<size_t>(off), bytes);
                    } else {
                        ctx.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
                    }
                });
        }

        // Upload chunk embeddings [cur_M, H] BF16 -> sc.x_in
        {
            const size_t in_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
            const uint16_t* src_p = ctx.host_bf16_in.data() + static_cast<size_t>(tok_off) * g.hidden_size;
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                std::memcpy(static_cast<uint8_t*>(ctx.neuron_ion.map()) + sc.x_in, src_p, in_bytes);
                ctx.neuron_ion.flush(static_cast<size_t>(sc.x_in), in_bytes);
            } else {
                ctx.neuron_ion.upload(src_p, in_bytes, static_cast<size_t>(sc.x_in));
            }
        }

        // Parallel build of base causal mask [cur_M, kv_bucket] F32 + sparse qsa_mask_ion [cur_M, idx_score_n_kv]
        // Also records per-row valid counts so Host Top-K can take O(n_drop) or zero-work shortcuts!
        std::vector<float> base_mask;
        std::vector<uint32_t> row_valid_cnt;
        std::vector<uint32_t> row_max_valid;
        if (first_fa) {
            base_mask.resize(static_cast<size_t>(cur_M) * kv_bucket);
            row_valid_cnt.assign(cur_M, 0u);
            row_max_valid.assign(cur_M, 0u);
            const bool mapped_im = any_sparse_active && ctx.opt_mmap_ion && ctx.qsa_mask_ion.is_mapped();
            std::vector<float> imask_tmp;
            float* im_dst_base = nullptr;
            if (any_sparse_active) {
                if (mapped_im) {
                    im_dst_base = static_cast<float*>(ctx.qsa_mask_ion.map());
                } else {
                    imask_tmp.resize(static_cast<size_t>(cur_M) * idx_score_n_kv);
                    im_dst_base = imask_tmp.data();
                }
            }

            auto build_mask_range = [&](size_t m_beg, size_t m_end) {
                for (size_t m = m_beg; m < m_end; ++m) {
                    float* dst_row = base_mask.data() + m * kv_bucket;
                    uint32_t vcnt = 0u, vmax = 0u;
                    if (raw_mask_cols > 0) {
                        const uint16_t* src_row = ctx.host_mask_f16.data() + (static_cast<size_t>(tok_off) + m) * raw_mask_cols;
                        const uint32_t lim = std::min(raw_mask_cols, kv_bucket);
                        for (uint32_t c = 0; c < lim; ++c) {
                            const float mv = f16_to_f32(src_row[c]);
                            if (mv > -1e4f) {
                                dst_row[c] = mv;
                                if (c < n_kv_active) {
                                    ++vcnt;
                                    vmax = c;
                                }
                            } else {
                                dst_row[c] = -1e9f;
                            }
                        }
                        if (lim < kv_bucket) std::fill(dst_row + lim, dst_row + kv_bucket, -1e9f);
                    } else {
                        const uint32_t pos = static_cast<uint32_t>(ctx.host_kidxs_buf[tok_off + m] % max_seq);
                        const uint32_t vis_end = std::min(pos + 1u, kv_bucket);
                        std::fill(dst_row, dst_row + vis_end, 0.0f);
                        if (vis_end < kv_bucket) std::fill(dst_row + vis_end, dst_row + kv_bucket, -1e9f);
                        vcnt = std::min(vis_end, n_kv_active);
                        vmax = (vcnt > 0u) ? (vcnt - 1u) : 0u;
                    }
                    row_valid_cnt[m] = vcnt;
                    row_max_valid[m] = vmax;

                    if (im_dst_base) {
                        float* im_row = im_dst_base + m * idx_score_n_kv;
                        const uint32_t lim = std::min(kv_bucket, n_kv_active);
                        std::memcpy(im_row, dst_row, static_cast<size_t>(lim) * sizeof(float));
                        if (lim < idx_score_n_kv) {
                            std::fill(im_row + lim, im_row + idx_score_n_kv, -1e9f);
                        }
                    }
                }
            };
            g_thread_pool().parallel_for(cur_M, 16u, build_mask_range, host_workers);

            // Only upload base_mask to rope_mask_ion if at least one FA layer uses it directly!
            if (!any_sparse_active || has_non_sparse_fa) {
                const size_t bm_bytes = base_mask.size() * sizeof(float);
                if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                    std::memcpy(ctx.rope_mask_ion.map(), base_mask.data(), bm_bytes);
                    ctx.rope_mask_ion.flush(0, bm_bytes);
                } else {
                    ctx.rope_mask_ion.upload(base_mask.data(), bm_bytes, 0);
                }
            }
            if (any_sparse_active) {
                const size_t im_bytes = static_cast<size_t>(cur_M) * idx_score_n_kv * sizeof(float);
                if (mapped_im) {
                    ctx.qsa_mask_ion.flush(0, im_bytes);
                } else {
                    ctx.qsa_mask_ion.upload(imask_tmp.data(), im_bytes, 0);
                }
            }
        }

        // Step 0: Broadcast input embeddings -> streams [cur_M, S * H]
        bool npu_busy = false;
        {
            const BackendContext::SparseKey ikey{model_key, 0x4C484310ULL, cur_M, sc.x_in, sc.streams, 0, 0, 0, 0, 0, 0, 0};
            auto prog = get_cached(ctx.sparse_stage_plans, ikey, [&](MultiCoreCmdBuffer& cmd) {
                HcInitConfig hic;
                hic.M = cur_M;
                hic.hidden_size = g.hidden_size;
                hic.hc_mult = g.hc_mult;
                hic.tag_input = kTagActNeuron;
                hic.tag_output = kTagActNeuron;
                hic.offset_input = sc.x_in;
                hic.offset_output = sc.streams;
                hic.emit_end_barrier = true;
                hic.barrier_msg_id = 0x18;
                emit_hc_init_4core(cmd, hic);
            });
            auto req = prog->request;
            req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
            rt->launch_async(req);
            npu_busy = true;
            ctx.stats.multi_fullnet_launches++;
        }
        if (do_prof) tp_stage = now_ms() - tc0;

        std::vector<float> host_router_scores;
        std::vector<float> host_idx_scores;
        std::vector<float> sparse_mask;
        std::vector<uint32_t> host_scatter_t;
        std::vector<float> host_routing_w_t;

        // Run each layer on 4-core NPU with chained async FIFO submission
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& l = g.layers[il];
            const auto& la = aux->layers[il];

            // --- Attention sub-block ---
            if (l.is_gdp) {
                if (all_gdp_shareable) {
                    // 3-part split with ONE layer-agnostic sub-chunked gdp_core StaticProgram
                    // shared across all 32 GDP layers AND across -ub 512 / -ub 2048!
                    // Collapses 32 x 31.5 MiB (1,008 MiB!) -> 1 x 8.1 MiB (125x reduction!).
                    const BackendContext::SparseKey pre_key{
                        model_key, 0x4C484318ULL, il, cur_M, sc.phase_base, sc.gdp_core_M,
                        0, 0, 0, 0, 0, 0};
                    auto pre_prog = get_cached(ctx.sparse_gdn_plans, pre_key, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        emit_gdp_pre_proj(cmd, il, cur_M, sc, msg);
                    });
                    {
                        auto req = pre_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                        const double t0 = do_prof ? now_ms() : 0.0;
                        rt->launch_async(req);
                        npu_busy = true;
                        if (do_prof) tp_gdp += now_ms() - t0;
                        ctx.stats.multi_fullnet_launches++;
                    }

                    uint32_t decay_bits = 0, rms_bits = 0, l2_bits = 0;
                    std::memcpy(&decay_bits, &l.gdp.decay_min, sizeof(decay_bits));
                    std::memcpy(&rms_bits, &l.gdp.norm_eps, sizeof(rms_bits));
                    std::memcpy(&l2_bits, &l.gdp.l2_eps, sizeof(l2_bits));

                    for (uint32_t sub_off = 0; sub_off < cur_M; sub_off += gdp_sub_cap) {
                        const uint32_t sub_M = std::min(gdp_sub_cap, cur_M - sub_off);
                        const BackendContext::SparseKey gcore_key{
                            model_key, 0x4C484317ULL,
                            (static_cast<uint64_t>(sc.gdp_core_M) << 32) | sub_M,
                            cur_n_seqs,
                            (static_cast<uint64_t>(l.gdp.num_heads) << 32) |
                                (static_cast<uint64_t>(l.gdp.state_dim) << 16) | l.gdp.val_dim,
                            (static_cast<uint64_t>(l.gdp.householder) << 32) | decay_bits,
                            (static_cast<uint64_t>(rms_bits) << 32) | l2_bits,
                            gdp_conv4_slot_bytes, gdp_rec_slot_bytes,
                            la.gdp_ssm_a_rel, la.gdp_dt_bias_rel, la.gdp_ssm_norm_rel};
                        auto core_prog = get_cached(ctx.sparse_gdn_plans, gcore_key, [&](MultiCoreCmdBuffer& cmd) {
                            GdpCoreConfig gc;
                            gc.M = sub_M;
                            gc.n_seqs = cur_n_seqs;
                            gc.num_heads = l.gdp.num_heads;
                            gc.head_k_dim = l.gdp.state_dim;
                            gc.head_v_dim = l.gdp.val_dim;
                            gc.r_steps = l.gdp.householder;
                            gc.conv_kernel = l.gdp.conv_kernel;
                            gc.rms_eps = l.gdp.norm_eps;
                            gc.l2_eps = l.gdp.l2_eps;
                            gc.has_decay_clamp = (l.gdp.decay_min < 0.0f);
                            gc.decay_min = l.gdp.decay_min;
                            gc.use_chunkwise_wy = ((sub_M / std::max(1u, cur_n_seqs)) > 8u);
                            gc.use_fused_decode_m1 = false;

                            gc.tag_act = kTagActNeuron;
                            gc.tag_q_in = kTagGdpQIn;
                            gc.tag_k_in = kTagGdpKIn;
                            gc.tag_v_in = kTagGdpVIn;
                            gc.tag_g_out = kTagGdpGOut;
                            gc.tag_alpha = kTagGdpAlpha;
                            gc.tag_beta = kTagGdpBeta;
                            gc.tag_out = kTagGdpOut;
                            gc.tag_wy_const = kTagGdpWyConst;
                            gc.offset_q_in = 0;
                            gc.offset_k_in = 0;
                            gc.offset_v_in = 0;
                            gc.offset_g_out = 0;
                            gc.offset_alpha = 0;
                            gc.offset_beta = 0;
                            gc.offset_out = 0;
                            gc.offset_wy_const = 0;
                            gc.offset_conv_buf = sc.gdp_conv_buf - sc.gdp_scratch_base;
                            gc.offset_q_act = sc.gdp_q_act - sc.gdp_scratch_base;
                            gc.offset_k_act = sc.gdp_k_act - sc.gdp_scratch_base;
                            gc.offset_v_act = sc.gdp_v_act - sc.gdp_scratch_base;
                            gc.offset_g_buf = sc.gdp_g_buf - sc.gdp_scratch_base;
                            gc.offset_beta_buf = sc.gdp_beta_buf - sc.gdp_scratch_base;
                            gc.offset_o_buf = sc.gdp_o_buf - sc.gdp_scratch_base;

                            gc.tag_conv_w = 13u;
                            gc.offset_conv_w = 0;
                            gc.tag_ssm_a = 13u;
                            gc.offset_ssm_a = la.gdp_ssm_a_rel;
                            gc.tag_dt_bias = 13u;
                            gc.offset_dt_bias = la.gdp_dt_bias_rel;
                            gc.tag_ssm_norm = 13u;
                            gc.offset_ssm_norm = la.gdp_ssm_norm_rel;

                            gc.tag_conv_state = kTagGdnConvState;
                            gc.offset_conv_state = 0;
                            gc.conv_state_slot_stride = gdp_conv4_slot_bytes;
                            gc.tag_rec_state = kTagGdnRecState;
                            gc.offset_rec_state = 0;
                            gc.rec_state_slot_stride = gdp_rec_slot_bytes;
                            gc.rec_head_stride_bytes =
                                static_cast<uint64_t>(l.gdp.state_dim) * l.gdp.state_dim * sizeof(float);
                            gc.emit_end_barrier = true;
                            gc.barrier_msg_id = 0x18;
                            emit_gdp_core_4core(cmd, gc);
                        });
                        auto req = core_prog->request;
                        req.inputs = make_gdp_core_bindings(il, sub_off, sc);
                        const double t0 = do_prof ? now_ms() : 0.0;
                        rt->launch_async(req);
                        npu_busy = true;
                        if (do_prof) tp_gdp += now_ms() - t0;
                        ctx.stats.multi_fullnet_launches++;
                    }

                    const BackendContext::SparseKey post_key{
                        model_key, 0x4C484319ULL, il, cur_M, l.has_ffn && !l.is_moe ? 1u : 0u,
                        sc.phase_base, sc.gdp_core_M, 0, 0, 0, 0, 0};
                    auto post_prog = get_cached(ctx.sparse_gdn_plans, post_key, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        emit_gdp_post_proj(cmd, il, cur_M, sc, msg);
                    });
                    {
                        auto req = post_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                        const double t0 = do_prof ? now_ms() : 0.0;
                        rt->launch_async(req);
                        npu_busy = true;
                        if (do_prof) tp_gdp += now_ms() - t0;
                        ctx.stats.multi_fullnet_launches++;
                    }
                } else {
                    const BackendContext::SparseKey gkey{
                        model_key, 0x4C484311ULL, il, cur_M, cur_n_seqs,
                        l.has_ffn && !l.is_moe ? 1u : 0u, sc.phase_base, gdp_conv4_slot_bytes, gdp_rec_slot_bytes,
                        gdp_conv4_layer_offs[il], 0, 0};
                    auto prog = get_cached(ctx.sparse_gdn_plans, gkey, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        LinearHcReadConfig ar;
                        ar.M = cur_M;
                        ar.hidden_size = g.hidden_size;
                        ar.n_stream = g.hc_mult;
                        ar.w_read = la.attn_read;
                        ar.rms_eps = l.lhc_attn_read.norm_eps;
                        ar.tag_act = kTagActNeuron;
                        ar.offset_streams = sc.streams;
                        ar.offset_out = sc.x_in;
                        wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                        if (l.lhc_moe_read.active) {
                            ar.has_second_read = true;
                            ar.w_read2 = la.moe_read;
                            ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                            ar.offset_out2 = sc.shortcut;
                            wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                        }
                        ar.emit_end_barrier = true;
                        ar.barrier_msg_id = msg++;
                        emit_linear_hc_read_rmsnorm_4core(cmd, ar);

                        emit_gdp_layer(cmd, il, cur_M, cur_n_seqs, sc, msg);

                        LinearHcWriteConfig aw;
                        aw.M = cur_M;
                        aw.hidden_size = g.hidden_size;
                        aw.n_stream = g.hc_mult;
                        aw.mix = la.attn_mix;
                        aw.w_write = la.attn_write;
                        aw.tag_act = kTagActNeuron;
                        aw.offset_streams_in = sc.streams;
                        aw.offset_update = sc.update;
                        aw.offset_streams_out = sc.streams;
                        aw.emit_end_barrier = true;
                        aw.barrier_msg_id = msg++;
                        emit_linear_hc_write_4core(cmd, aw);

                        // Fuse Dense FFN directly into the same launch when !l.is_moe!
                        if (l.has_ffn && !l.is_moe) {
                            LinearHcReadConfig fr;
                            fr.M = cur_M;
                            fr.hidden_size = g.hidden_size;
                            fr.n_stream = g.hc_mult;
                            fr.w_read = la.ffn_read;
                            fr.rms_eps = l.lhc_ffn_read.norm_eps;
                            fr.tag_act = kTagActNeuron;
                            fr.offset_streams = sc.streams;
                            fr.offset_out = sc.x_in;
                            wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                            fr.emit_end_barrier = true;
                            fr.barrier_msg_id = msg++;
                            emit_linear_hc_read_rmsnorm_4core(cmd, fr);

                            emit_dense_ffn(cmd, il, cur_M, sc, msg);

                            LinearHcWriteConfig fw;
                            fw.M = cur_M;
                            fw.hidden_size = g.hidden_size;
                            fw.n_stream = g.hc_mult;
                            fw.mix = la.ffn_mix;
                            fw.w_write = la.ffn_write;
                            fw.tag_act = kTagActNeuron;
                            fw.offset_streams_in = sc.streams;
                            fw.offset_update = sc.update;
                            fw.offset_streams_out = sc.streams;
                            fw.emit_end_barrier = true;
                            fw.barrier_msg_id = msg++;
                            emit_linear_hc_write_4core(cmd, fw);
                        }
                    });
                    auto req = prog->request;
                    req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                    const double t0 = do_prof ? now_ms() : 0.0;
                    rt->launch_async(req);
                    npu_busy = true;
                    if (do_prof) tp_gdp += now_ms() - t0;
                    ctx.stats.multi_fullnet_launches++;
                }
            } else {
                const double tfa0 = do_prof ? now_ms() : 0.0;
                const uint64_t k_base_off = kv_buf->offset_of(l.k_cache);
                const uint64_t v_base_off = kv_buf->offset_of(l.v_cache);
                const uint64_t idx_base_off =
                    (l.direct_idx.active && idx_buf) ? idx_buf->offset_of(l.direct_idx.idx_cache) : 0ULL;
                const bool can_share_this_fa =
                    use_shared_fa && single_contig_kv &&
                    (((kv_buf->base_addr + kv_stream_off + k_base_off) & 255ULL) == 0) &&
                    (((kv_buf->base_addr + kv_stream_off + v_base_off) & 255ULL) == 0) &&
                    ((chunk_kv_w_shift & 255ULL) == 0) &&
                    (!l.direct_idx.active ||
                     ((((idx_buf->base_addr + idx_stream_off + idx_base_off) & 255ULL) == 0) &&
                      ((chunk_idx_w_shift & 255ULL) == 0)));

                auto run_host_sparse_topk = [&]() {
                    const double ttk0 = do_prof ? now_ms() : 0.0;
                    const size_t sc_elems = static_cast<size_t>(cur_M) * idx_score_n_kv;
                    const float* sc_ptr = nullptr;
                    if (ctx.opt_mmap_ion && ctx.qsa_scores_ion.is_mapped()) {
                        ctx.qsa_scores_ion.invalidate(0, sc_elems * sizeof(float));
                        sc_ptr = static_cast<const float*>(ctx.qsa_scores_ion.map());
                    } else {
                        host_idx_scores.resize(sc_elems);
                        ctx.qsa_scores_ion.download(host_idx_scores.data(), sc_elems * sizeof(float), 0);
                        sc_ptr = host_idx_scores.data();
                    }

                    const size_t sm_elems = static_cast<size_t>(cur_M) * kv_bucket;
                    float* sm_dst = nullptr;
                    const bool mapped_rm = ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped();
                    if (mapped_rm) {
                        sm_dst = static_cast<float*>(ctx.rope_mask_ion.map());
                    } else {
                        sparse_mask.resize(sm_elems);
                        sm_dst = sparse_mask.data();
                    }

                    const uint32_t top_k_tok = l.direct_idx.top_k_tokens;
                    auto fill_rows = [&](size_t m_beg, size_t m_end) {
                        std::vector<uint32_t> order_scratch;
                        order_scratch.reserve(n_kv_active);
                        for (size_t m = m_beg; m < m_end; ++m) {
                            build_sparse_mask_row(
                                sc_ptr + m * idx_score_n_kv,
                                base_mask.data() + m * kv_bucket,
                                sm_dst + m * kv_bucket,
                                n_kv_active, kv_bucket, top_k_tok,
                                row_valid_cnt[m], row_max_valid[m],
                                order_scratch);
                        }
                    };
                    g_thread_pool().parallel_for(cur_M, 8u, fill_rows, host_workers);
                    if (mapped_rm) {
                        ctx.rope_mask_ion.flush(0, sm_elems * sizeof(float));
                    } else {
                        ctx.rope_mask_ion.upload(sparse_mask.data(), sm_elems * sizeof(float), 0);
                    }
                    if (do_prof) tp_fa_topk += now_ms() - ttk0;
                };

                if (can_share_this_fa) {
                    // Layer-agnostic shared FA architecture:
                    //   1. Per-layer FA prefix (HC read + QKV/idx_k/idx_q/idx_w + direct 4-core idx_k write):
                    //      INDEPENDENT of kv_bucket & n_kv_active (100% cache hit across all chunks!)
                    //   2. [Sparse only] SINGLE shared weighted_indexer_score across all 8 FA layers (8x smaller!)
                    //   3. SINGLE shared gqa_attention across all 8 FA layers (8x smaller & 8x faster cold compile!)
                    //   4. Per-layer FA suffix (wo + HC write + optional Dense FFN): INDEPENDENT of kv_bucket!
                    const BackendContext::SparseKey fpre_key{
                        model_key, 0x4C484333ULL, il, cur_M,
                        l.direct_idx.sparse_active ? 1u : 0u, sc.phase_base,
                        0, 0, 0, 0, 0, 0};
                    auto fpre_prog = get_cached(ctx.sparse_fa_plans, fpre_key, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        LinearHcReadConfig ar;
                        ar.M = cur_M;
                        ar.hidden_size = g.hidden_size;
                        ar.n_stream = g.hc_mult;
                        ar.w_read = la.attn_read;
                        ar.rms_eps = l.lhc_attn_read.norm_eps;
                        ar.tag_act = kTagActNeuron;
                        ar.offset_streams = sc.streams;
                        ar.offset_out = sc.x_in;
                        wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                        if (l.lhc_moe_read.active) {
                            ar.has_second_read = true;
                            ar.w_read2 = la.moe_read;
                            ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                            ar.offset_out2 = sc.shortcut;
                            wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                        }
                        ar.emit_end_barrier = true;
                        ar.barrier_msg_id = msg++;
                        emit_linear_hc_read_rmsnorm_4core(cmd, ar);
                        emit_fa_prefix(cmd, il, cur_M, sc, /*is_decode_m1=*/false, kv_runs, msg,
                                       idx_score_n_kv, /*use_shifted_kv_write=*/true,
                                       /*emit_indexer_score=*/false, /*idx_kv_base_shifted=*/true);
                    });
                    {
                        auto req = fpre_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                   chunk_kv_w_shift, chunk_idx_w_shift,
                                                   false, false, false, false,
                                                   k_base_off, v_base_off, idx_base_off);
                        rt->launch_async(req);
                        npu_busy = true;
                        ctx.stats.multi_fullnet_launches++;
                    }

                    if (l.direct_idx.sparse_active) {
                        const bool onchip_topk =
                            !env_flag("CV84X6_LHC_HOST_SP_TOPK") &&
                            (idx_score_n_kv == kv_bucket) &&
                            (l.direct_idx.top_k_tokens > 0u) &&
                            (l.direct_idx.top_k_tokens < kv_bucket) &&
                            (kv_bucket <= aux->iota_1based_cap) &&
                            (5ULL * align_up_sz(static_cast<size_t>(kv_bucket) * sizeof(float), 64u) + 1024u <= kLaneSize);

                        uint32_t ws_bits = 0;
                        std::memcpy(&ws_bits, &l.direct_idx.w_scale, sizeof(ws_bits));
                        const BackendContext::SparseKey fidx_key{
                            model_key, 0x4C484334ULL, cur_M, idx_score_n_kv,
                            (static_cast<uint64_t>(l.direct_idx.idx_n_heads) << 32) | l.direct_idx.idx_head_dim,
                            ws_bits, sc.idx_q, sc.idx_w,
                            onchip_topk ? l.direct_idx.top_k_tokens : 0u,
                            onchip_topk ? aux->iota_1based_u32_off : 0u, 0, 0};
                        auto fidx_prog = get_cached(ctx.sparse_fa_plans, fidx_key, [&](MultiCoreCmdBuffer& cmd) {
                            uint16_t msg = 0x18;
                            WeightedIndexerScoreConfig scfg;
                            scfg.M = cur_M;
                            scfg.n_kv = idx_score_n_kv;
                            scfg.idx_n_heads = l.direct_idx.idx_n_heads;
                            scfg.idx_head_dim = l.direct_idx.idx_head_dim;
                            scfg.w_scale = l.direct_idx.w_scale;
                            scfg.tag_q_idx = kTagActNeuron;
                            scfg.offset_q_idx = sc.idx_q;
                            scfg.tag_w_idx = kTagActNeuron;
                            scfg.offset_w_idx = sc.idx_w;
                            scfg.tag_k_cache = kTagIdxKvRead;
                            scfg.offset_k_cache = 0;
                            scfg.tag_mask = kTagIdxMask;
                            scfg.offset_mask = 0;
                            scfg.tag_scores = kTagIdxScores;
                            scfg.offset_scores = 0;
                            scfg.emit_end_barrier = true;
                            scfg.barrier_msg_id = msg++;
                            emit_weighted_indexer_score_4core(cmd, scfg);

                            if (onchip_topk) {
                                IndexerTopKMaskPrefillConfig tkc;
                                tkc.M = cur_M;
                                tkc.kv_bucket = kv_bucket;
                                tkc.top_k = l.direct_idx.top_k_tokens;
                                tkc.tag_scores = kTagIdxScores;
                                tkc.offset_scores = 0;
                                tkc.tag_base_mask = kTagIdxMask;
                                tkc.offset_base_mask = 0;
                                tkc.tag_out_mask = kTagRopeMask;
                                tkc.offset_out_mask = 0;
                                tkc.tag_aux = 13u;
                                tkc.offset_iota_1based = aux->iota_1based_u32_off;
                                tkc.emit_end_barrier = true;
                                tkc.barrier_msg_id = msg++;
                                emit_indexer_topk_mask_prefill_4core(cmd, tkc);
                            }
                        });
                        auto req = fidx_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                   chunk_kv_w_shift, chunk_idx_w_shift,
                                                   false, false, false, /*with_idx_scores=*/true,
                                                   k_base_off, v_base_off, idx_base_off);
                        if (onchip_topk) {
                            // 100% on-chip Top-K: zero Host D2S/S2D, zero launch_sync stall!
                            rt->launch_async(req);
                            npu_busy = true;
                            ctx.stats.multi_fullnet_launches++;
                        } else {
                            rt->launch_sync(req);
                            npu_busy = false;
                            ctx.stats.multi_fullnet_launches++;
                            run_host_sparse_topk();
                        }
                    }

                    uint32_t as_bits = 0;
                    std::memcpy(&as_bits, &l.attn_scale, sizeof(as_bits));
                    const BackendContext::SparseKey fgqa_key{
                        model_key, 0x4C484335ULL, cur_M, kv_bucket, max_seq,
                        (static_cast<uint64_t>(l.n_heads) << 32) | (static_cast<uint64_t>(l.n_kv_heads) << 16) | l.head_dim,
                        as_bits, sc.fa_q, sc.fa_k, sc.fa_v, sc.fa_out, 0};
                    auto fgqa_prog = get_cached(ctx.sparse_fa_plans, fgqa_key, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        GqaAttentionConfig gqa;
                        gqa.M = cur_M;
                        gqa.kv_bucket = kv_bucket;
                        gqa.max_seq = max_seq;
                        gqa.n_heads = l.n_heads;
                        gqa.n_kv_heads = l.n_kv_heads;
                        gqa.head_dim = l.head_dim;
                        gqa.has_rope = false;
                        gqa.has_qk_norm = false;
                        gqa.attn_scale = l.attn_scale;
                        gqa.tag_q = kTagActNeuron;
                        gqa.tag_k = kTagActNeuron;
                        gqa.tag_v = kTagActNeuron;
                        gqa.tag_out = kTagActNeuron;
                        gqa.offset_q = sc.fa_q;
                        gqa.offset_k = sc.fa_k;
                        gqa.offset_v = sc.fa_v;
                        gqa.offset_out = sc.fa_out;
                        gqa.tag_rope_mask = kTagRopeMask;
                        gqa.offset_attn_mask = 0;
                        gqa.tag_kv_k_read = kTagKvKRead;
                        gqa.tag_kv_v_read = kTagKvVRead;
                        gqa.tag_kv_k_write = kTagKvKWrite;
                        gqa.tag_kv_v_write = kTagKvVWrite;
                        gqa.offset_kv_k_read = 0;
                        gqa.offset_kv_v_read = 0;
                        gqa.offset_kv_k_write = 0;
                        gqa.offset_kv_v_write = 0;
                        gqa.kv_write_runs = {{0u, cur_M, 0ULL}};
                        if (gqa.can_shard_queries(rt->num_cores())) {
                            gqa.kv_ready_msg_id = msg++;
                        }
                        gqa.emit_end_barrier = true;
                        gqa.barrier_msg_id = msg++;
                        emit_gqa_attention_4core(cmd, gqa);
                    });
                    {
                        auto req = fgqa_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                   chunk_kv_w_shift, chunk_idx_w_shift,
                                                   false, false, false, false,
                                                   k_base_off, v_base_off, idx_base_off);
                        if (l.direct_idx.sparse_active && has_non_sparse_fa) {
                            rt->launch_sync(req);
                            npu_busy = false;
                        } else {
                            rt->launch_async(req);
                            npu_busy = true;
                        }
                        ctx.stats.multi_fullnet_launches++;
                    }

                    if (l.direct_idx.sparse_active && has_non_sparse_fa) {
                        const size_t bm_bytes = base_mask.size() * sizeof(float);
                        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                            std::memcpy(ctx.rope_mask_ion.map(), base_mask.data(), bm_bytes);
                            ctx.rope_mask_ion.flush(0, bm_bytes);
                        } else {
                            ctx.rope_mask_ion.upload(base_mask.data(), bm_bytes, 0);
                        }
                    }

                    const BackendContext::SparseKey fpost_key{
                        model_key, 0x4C484336ULL, il, cur_M,
                        l.has_ffn && !l.is_moe ? 1u : 0u, sc.phase_base,
                        0, 0, 0, 0, 0, 0};
                    auto fpost_prog = get_cached(ctx.sparse_fa_plans, fpost_key, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        emit_dq2_proj(cmd, wtable, l.wo, cur_M, kTagActNeuron, sc.fa_out, kTagActNeuron, sc.update, msg);
                        LinearHcWriteConfig aw;
                        aw.M = cur_M;
                        aw.hidden_size = g.hidden_size;
                        aw.n_stream = g.hc_mult;
                        aw.mix = la.attn_mix;
                        aw.w_write = la.attn_write;
                        aw.tag_act = kTagActNeuron;
                        aw.offset_streams_in = sc.streams;
                        aw.offset_update = sc.update;
                        aw.offset_streams_out = sc.streams;
                        aw.emit_end_barrier = true;
                        aw.barrier_msg_id = msg++;
                        emit_linear_hc_write_4core(cmd, aw);
                        if (l.has_ffn && !l.is_moe) {
                            LinearHcReadConfig fr;
                            fr.M = cur_M;
                            fr.hidden_size = g.hidden_size;
                            fr.n_stream = g.hc_mult;
                            fr.w_read = la.ffn_read;
                            fr.rms_eps = l.lhc_ffn_read.norm_eps;
                            fr.tag_act = kTagActNeuron;
                            fr.offset_streams = sc.streams;
                            fr.offset_out = sc.x_in;
                            wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                            fr.emit_end_barrier = true;
                            fr.barrier_msg_id = msg++;
                            emit_linear_hc_read_rmsnorm_4core(cmd, fr);
                            emit_dense_ffn(cmd, il, cur_M, sc, msg);
                            LinearHcWriteConfig fw;
                            fw.M = cur_M;
                            fw.hidden_size = g.hidden_size;
                            fw.n_stream = g.hc_mult;
                            fw.mix = la.ffn_mix;
                            fw.w_write = la.ffn_write;
                            fw.tag_act = kTagActNeuron;
                            fw.offset_streams_in = sc.streams;
                            fw.offset_update = sc.update;
                            fw.offset_streams_out = sc.streams;
                            fw.emit_end_barrier = true;
                            fw.barrier_msg_id = msg++;
                            emit_linear_hc_write_4core(cmd, fw);
                        }
                    });
                    {
                        auto req = fpost_prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                        rt->launch_async(req);
                        npu_busy = true;
                        ctx.stats.multi_fullnet_launches++;
                    }
                    if (do_prof) tp_fa += now_ms() - tfa0;
                } else {
                    // Non-shared fallback (multi-run scattered KV writes or unaligned offsets)
                    if (!l.direct_idx.sparse_active) {
                        auto emit_fa_full = [&](MultiCoreCmdBuffer& cmd, bool shifted) {
                            uint16_t msg = 0x18;
                            LinearHcReadConfig ar;
                            ar.M = cur_M;
                            ar.hidden_size = g.hidden_size;
                            ar.n_stream = g.hc_mult;
                            ar.w_read = la.attn_read;
                            ar.rms_eps = l.lhc_attn_read.norm_eps;
                            ar.tag_act = kTagActNeuron;
                            ar.offset_streams = sc.streams;
                            ar.offset_out = sc.x_in;
                            wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                            if (l.lhc_moe_read.active) {
                                ar.has_second_read = true;
                                ar.w_read2 = la.moe_read;
                                ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                                ar.offset_out2 = sc.shortcut;
                                wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                            }
                            ar.emit_end_barrier = true;
                            ar.barrier_msg_id = msg++;
                            emit_linear_hc_read_rmsnorm_4core(cmd, ar);

                            emit_fa_prefix(cmd, il, cur_M, sc, /*is_decode_m1=*/false, kv_runs, msg, idx_score_n_kv, shifted);
                            emit_fa_attention_and_o(cmd, il, cur_M, sc, kv_bucket, /*sparse_gathered=*/false,
                                                    /*is_decode_m1=*/false, kv_runs, msg, shifted);

                            LinearHcWriteConfig aw;
                            aw.M = cur_M;
                            aw.hidden_size = g.hidden_size;
                            aw.n_stream = g.hc_mult;
                            aw.mix = la.attn_mix;
                            aw.w_write = la.attn_write;
                            aw.tag_act = kTagActNeuron;
                            aw.offset_streams_in = sc.streams;
                            aw.offset_update = sc.update;
                            aw.offset_streams_out = sc.streams;
                            aw.emit_end_barrier = true;
                            aw.barrier_msg_id = msg++;
                            emit_linear_hc_write_4core(cmd, aw);
                        };

                        if (single_contig_kv) {
                            const BackendContext::SparseKey fkey{
                                g.structural_hash, 0x4C484330ULL, il, cur_M, kv_bucket, max_seq,
                                use_direct_gather ? 1u : 0u, 0, 0, 0, 0, 0};
                            auto prog = get_cached(ctx.sparse_fa_plans, fkey, [&](MultiCoreCmdBuffer& cmd) {
                                emit_fa_full(cmd, /*shifted=*/true);
                            });
                            auto req = prog->request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                       chunk_kv_w_shift, chunk_idx_w_shift,
                                                       false, false, false, false);
                            rt->launch_async(req);
                            npu_busy = true;
                        } else {
                            MultiCoreCmdBuffer cmd(rt->topology());
                            emit_fa_full(cmd, /*shifted=*/false);
                            cmd.finalize();
                            auto prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
                            auto req = prog.request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                            rt->launch_sync(req);
                            npu_busy = false;
                        }
                        ctx.stats.multi_fullnet_launches++;
                    } else {
                        auto emit_sp_s1 = [&](MultiCoreCmdBuffer& cmd, bool shifted) {
                            uint16_t msg = 0x18;
                            LinearHcReadConfig ar;
                            ar.M = cur_M;
                            ar.hidden_size = g.hidden_size;
                            ar.n_stream = g.hc_mult;
                            ar.w_read = la.attn_read;
                            ar.rms_eps = l.lhc_attn_read.norm_eps;
                            ar.tag_act = kTagActNeuron;
                            ar.offset_streams = sc.streams;
                            ar.offset_out = sc.x_in;
                            wtable.resolve_raw(l.lhc_attn_read.norm_w, ar.tag_norm_w, ar.offset_norm_w);
                            if (l.lhc_moe_read.active) {
                                ar.has_second_read = true;
                                ar.w_read2 = la.moe_read;
                                ar.rms_eps2 = l.lhc_moe_read.norm_eps;
                                ar.offset_out2 = sc.shortcut;
                                wtable.resolve_raw(l.lhc_moe_read.norm_w, ar.tag_norm_w2, ar.offset_norm_w2);
                            }
                            ar.emit_end_barrier = true;
                            ar.barrier_msg_id = msg++;
                            emit_linear_hc_read_rmsnorm_4core(cmd, ar);
                            emit_fa_prefix(cmd, il, cur_M, sc, /*is_decode_m1=*/false, kv_runs, msg, idx_score_n_kv, shifted);
                        };

                        if (single_contig_kv) {
                            const BackendContext::SparseKey f1key{
                                g.structural_hash, 0x4C484331ULL, il, cur_M, kv_bucket, idx_score_n_kv,
                                max_seq, use_direct_gather ? 1u : 0u, 0, 0, 0, 0};
                            auto prog = get_cached(ctx.sparse_fa_plans, f1key, [&](MultiCoreCmdBuffer& cmd) {
                                emit_sp_s1(cmd, /*shifted=*/true);
                            });
                            auto req = prog->request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                       chunk_kv_w_shift, chunk_idx_w_shift,
                                                       false, false, false, true);
                            rt->launch_sync(req);
                            npu_busy = false;
                        } else {
                            MultiCoreCmdBuffer cmd(rt->topology());
                            emit_sp_s1(cmd, /*shifted=*/false);
                            cmd.finalize();
                            auto prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
                            auto req = prog.request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, true);
                            rt->launch_sync(req);
                            npu_busy = false;
                        }
                        ctx.stats.multi_fullnet_launches++;

                        run_host_sparse_topk();

                        auto emit_sp_s2 = [&](MultiCoreCmdBuffer& cmd, bool shifted) {
                            uint16_t msg = 0x18;
                            emit_fa_attention_and_o(cmd, il, cur_M, sc, kv_bucket, /*sparse_gathered=*/false,
                                                    /*is_decode_m1=*/false, kv_runs, msg, shifted);
                            LinearHcWriteConfig aw;
                            aw.M = cur_M;
                            aw.hidden_size = g.hidden_size;
                            aw.n_stream = g.hc_mult;
                            aw.mix = la.attn_mix;
                            aw.w_write = la.attn_write;
                            aw.tag_act = kTagActNeuron;
                            aw.offset_streams_in = sc.streams;
                            aw.offset_update = sc.update;
                            aw.offset_streams_out = sc.streams;
                            aw.emit_end_barrier = true;
                            aw.barrier_msg_id = msg++;
                            emit_linear_hc_write_4core(cmd, aw);
                        };

                        if (single_contig_kv) {
                            const BackendContext::SparseKey f2key{
                                g.structural_hash, 0x4C484332ULL, il, cur_M, kv_bucket, max_seq,
                                use_direct_gather ? 1u : 0u, 0, 0, 0, 0, 0};
                            auto prog = get_cached(ctx.sparse_fa_plans, f2key, [&](MultiCoreCmdBuffer& cmd) {
                                emit_sp_s2(cmd, /*shifted=*/true);
                            });
                            auto req = prog->request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off,
                                                       chunk_kv_w_shift, chunk_idx_w_shift,
                                                       false, false, false, false);
                            if (has_non_sparse_fa) {
                                rt->launch_sync(req);
                                npu_busy = false;
                            } else {
                                rt->launch_async(req);
                                npu_busy = true;
                            }
                        } else {
                            MultiCoreCmdBuffer cmd(rt->topology());
                            emit_sp_s2(cmd, /*shifted=*/false);
                            cmd.finalize();
                            auto prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
                            auto req = prog.request;
                            req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                            rt->launch_sync(req);
                            npu_busy = false;
                        }
                        ctx.stats.multi_fullnet_launches++;

                        if (has_non_sparse_fa) {
                            const size_t bm_bytes = base_mask.size() * sizeof(float);
                            if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                                std::memcpy(ctx.rope_mask_ion.map(), base_mask.data(), bm_bytes);
                                ctx.rope_mask_ion.flush(0, bm_bytes);
                            } else {
                                ctx.rope_mask_ion.upload(base_mask.data(), bm_bytes, 0);
                            }
                        }
                    }
                    if (do_prof) tp_fa += now_ms() - tfa0;

                    // Dense FFN after Full Attention (if any)
                    if (l.has_ffn && !l.is_moe) {
                        const BackendContext::SparseKey dkey{
                            model_key, 0x4C484312ULL, il, cur_M, sc.phase_base, 0, 0, 0, 0, 0, 0, 0};
                        auto prog = get_cached(ctx.sparse_stage_plans, dkey, [&](MultiCoreCmdBuffer& cmd) {
                            uint16_t msg = 0x18;
                            LinearHcReadConfig fr;
                            fr.M = cur_M;
                            fr.hidden_size = g.hidden_size;
                            fr.n_stream = g.hc_mult;
                            fr.w_read = la.ffn_read;
                            fr.rms_eps = l.lhc_ffn_read.norm_eps;
                            fr.tag_act = kTagActNeuron;
                            fr.offset_streams = sc.streams;
                            fr.offset_out = sc.x_in;
                            wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                            fr.emit_end_barrier = true;
                            fr.barrier_msg_id = msg++;
                            emit_linear_hc_read_rmsnorm_4core(cmd, fr);
                            emit_dense_ffn(cmd, il, cur_M, sc, msg);
                            LinearHcWriteConfig fw;
                            fw.M = cur_M;
                            fw.hidden_size = g.hidden_size;
                            fw.n_stream = g.hc_mult;
                            fw.mix = la.ffn_mix;
                            fw.w_write = la.ffn_write;
                            fw.tag_act = kTagActNeuron;
                            fw.offset_streams_in = sc.streams;
                            fw.offset_update = sc.update;
                            fw.offset_streams_out = sc.streams;
                            fw.emit_end_barrier = true;
                            fw.barrier_msg_id = msg++;
                            emit_linear_hc_write_4core(cmd, fw);
                        });
                        auto req = prog->request;
                        req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                        const double td0 = do_prof ? now_ms() : 0.0;
                        rt->launch_async(req);
                        npu_busy = true;
                        if (do_prof) tp_dense += now_ms() - td0;
                        ctx.stats.multi_fullnet_launches++;
                    }
                }
            }

            // --- Latent Shortcut MoE sub-block (when l.has_ffn && l.is_moe) ---
            if (l.has_ffn && l.is_moe) {
                const bool apply_gate_npu =
                    !l.moe.router_bias_on_logits &&
                    (l.moe.gating_func == MoeGatingFunc::Softmax || l.moe.gating_func == MoeGatingFunc::Sigmoid);

                // 1. FFN HC read + Router MatMul + latent_down projection (cached!)
                const BackendContext::SparseKey rkey{
                    model_key, 0x4C484313ULL, il, cur_M, apply_gate_npu ? 1u : 0u,
                    sc.phase_base, 0, 0, 0, 0, 0, 0};
                auto rprog = get_cached(ctx.sparse_stage_plans, rkey, [&](MultiCoreCmdBuffer& cmd) {
                    uint16_t msg = 0x18;
                    LinearHcReadConfig fr;
                    fr.M = cur_M;
                    fr.hidden_size = g.hidden_size;
                    fr.n_stream = g.hc_mult;
                    fr.w_read = la.ffn_read;
                    fr.rms_eps = l.lhc_ffn_read.norm_eps;
                    fr.tag_act = kTagActNeuron;
                    fr.offset_streams = sc.streams;
                    fr.offset_out = sc.x_in;
                    wtable.resolve_raw(l.lhc_ffn_read.norm_w, fr.tag_norm_w, fr.offset_norm_w);
                    fr.emit_end_barrier = true;
                    fr.barrier_msg_id = msg++;
                    emit_linear_hc_read_rmsnorm_4core(cmd, fr);

                    MoeRouterConfig rc;
                    rc.M = cur_M;
                    rc.hidden_size = g.hidden_size;
                    rc.n_experts = l.moe.n_experts;
                    rc.weight_is_quantized = la.router_w.is_quantized;
                    if (la.router_w.is_quantized) {
                        rc.weight_bits = la.router_w.qmeta.weight_bits;
                        rc.group_size = la.router_w.qmeta.group_size;
                        rc.sym_zp_bf16 = la.router_w.qmeta.sym_zp_bf16;
                        rc.tag_weight = la.router_w.tag;
                        rc.tag_scale_zp = la.router_w.tag;
                        rc.offset_weight = la.router_w.qmeta.w_offset;
                        rc.offset_scale_zp = la.router_w.qmeta.q_offset;
                    } else {
                        rc.tag_weight = 13u;
                        rc.offset_weight = la.router_w.bf16_off;
                    }
                    rc.apply_gating_on_npu = apply_gate_npu;
                    rc.gating_func = l.moe.gating_func;
                    rc.tag_input = kTagActNeuron;
                    rc.offset_input = sc.shortcut;
                    rc.tag_output = 11u;
                    rc.offset_output = 0;
                    rc.emit_end_barrier = true;
                    rc.barrier_msg_id = msg++;
                    emit_moe_router_4core(cmd, rc);

                    emit_dq2_proj(cmd, wtable, l.moe.latent_down_w, cur_M,
                                  kTagActNeuron, sc.shortcut, kTagActNeuron, sc.latent_in, msg);
                });
                {
                    auto req = rprog->request;
                    req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0,
                                               /*with_router=*/true, false, false, false);
                    const double trn0 = do_prof ? now_ms() : 0.0;
                    rt->launch_sync(req);
                    npu_busy = false;
                    if (do_prof) tp_rt_npu += now_ms() - trn0;
                    ctx.stats.multi_fullnet_launches++;
                }

                // 2. Immediately launch Static Shared Expert asynchronously on NPU!
                //    Overlaps 100% with Host Top-K routing + routing table staging + Wave 0 assembly!
                if (use_static_shexp) {
                    const BackendContext::SparseKey shkey{
                        model_key, 0x4C484315ULL, il, cur_M, sc.phase_base,
                        0, 0, 0, 0, 0, 0, 0};
                    auto shprog = get_cached(ctx.sparse_shexp_plans, shkey, [&](MultiCoreCmdBuffer& cmd) {
                        uint16_t msg = 0x18;
                        emit_static_shexp(cmd, il, cur_M, sc, msg);
                    });
                    auto sreq = shprog->request;
                    sreq.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                    const double tsh0 = do_prof ? now_ms() : 0.0;
                    rt->launch_async(sreq);
                    if (do_prof) tp_sh_async += now_ms() - tsh0;
                    npu_busy = true;
                    ctx.stats.multi_fullnet_launches++;
                }

                // 3. Host Top-K routing & token-to-expert bucketing (mmap + invalidate!)
                const double trh0 = do_prof ? now_ms() : 0.0;
                const size_t r_elems = static_cast<size_t>(cur_M) * l.moe.n_experts;
                const float* router_ptr = nullptr;
                if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
                    ctx.router_ion.invalidate(0, r_elems * sizeof(float));
                    router_ptr = static_cast<const float*>(ctx.router_ion.map());
                } else {
                    host_router_scores.resize(r_elems);
                    ctx.router_ion.download(host_router_scores.data(), r_elems * sizeof(float), 0);
                    router_ptr = host_router_scores.data();
                }

                MoeRoutingParams rp;
                rp.n_experts = l.moe.n_experts;
                rp.top_k = l.moe.top_k;
                rp.gating_func = l.moe.gating_func;
                rp.normalize_weights = l.moe.normalize_weights;
                rp.norm_eps = l.moe.norm_eps;
                rp.clamp_min = l.moe.clamp_min;
                rp.weights_scale = l.moe.weights_scale;

                MoeRouteResult route;
                if (l.moe.router_bias_on_logits && la.has_exp_probs_b) {
                    route.M = cur_M;
                    route.top_k = l.moe.top_k;
                    route.expert_ids.resize(static_cast<size_t>(cur_M) * l.moe.top_k);
                    route.expert_weights.resize(static_cast<size_t>(cur_M) * l.moe.top_k);
                    std::vector<std::vector<uint32_t>> exp_toks(l.moe.n_experts);
                    std::vector<std::vector<uint32_t>> exp_slots(l.moe.n_experts);
                    std::vector<uint32_t> ord(l.moe.n_experts);
                    std::vector<float> probs(l.moe.n_experts);
                    std::vector<float> sel_scores(l.moe.n_experts);
                    for (uint32_t m = 0; m < cur_M; ++m) {
                        const float* lrow = router_ptr + static_cast<size_t>(m) * l.moe.n_experts;
                        for (uint32_t e = 0; e < l.moe.n_experts; ++e) {
                            probs[e] = 1.0f / (1.0f + std::exp(-lrow[e]));
                            sel_scores[e] = lrow[e] + la.exp_probs_b_host[e];
                        }
                        std::iota(ord.begin(), ord.end(), 0u);
                        std::nth_element(ord.begin(), ord.begin() + l.moe.top_k, ord.end(),
                                         [&](uint32_t a, uint32_t b) {
                                             return (sel_scores[a] != sel_scores[b]) ? (sel_scores[a] > sel_scores[b]) : (a < b);
                                         });
                        std::sort(ord.begin(), ord.begin() + l.moe.top_k,
                                  [&](uint32_t a, uint32_t b) {
                                      return (sel_scores[a] != sel_scores[b]) ? (sel_scores[a] > sel_scores[b]) : (a < b);
                                  });
                        double sum_w = 0.0;
                        for (uint32_t k = 0; k < l.moe.top_k; ++k) {
                            const uint32_t e = ord[k];
                            route.expert_ids[m * l.moe.top_k + k] = e;
                            route.expert_weights[m * l.moe.top_k + k] = probs[e];
                            sum_w += probs[e];
                            exp_toks[e].push_back(m);
                            exp_slots[e].push_back(m * l.moe.top_k + k);
                        }
                        if (rp.normalize_weights) {
                            const double denom = (rp.norm_eps > 0.0f) ? (sum_w + rp.norm_eps)
                                                                      : std::max(sum_w, static_cast<double>(rp.clamp_min));
                            for (uint32_t k = 0; k < l.moe.top_k; ++k) {
                                route.expert_weights[m * l.moe.top_k + k] =
                                    static_cast<float>((route.expert_weights[m * l.moe.top_k + k] / denom) * rp.weights_scale);
                            }
                        }
                    }
                    route.gather_tok.resize(static_cast<size_t>(cur_M) * l.moe.top_k);
                    route.scatter_pos.resize(static_cast<size_t>(cur_M) * l.moe.top_k);
                    uint32_t pos = 0;
                    for (uint32_t e = 0; e < l.moe.n_experts; ++e) {
                        const auto& toks = exp_toks[e];
                        const auto& sls = exp_slots[e];
                        for (size_t b = 0; b < toks.size(); b += 64u) {
                            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(64u, toks.size() - b));
                            route.buckets.push_back({e, pos, cnt});
                            for (uint32_t j = 0; j < cnt; ++j) {
                                route.gather_tok[pos + j] = toks[b + j];
                                route.scatter_pos[sls[b + j]] = pos + j;
                            }
                            pos += cnt;
                        }
                    }
                } else {
                    const float* bias_p = la.has_exp_probs_b ? la.exp_probs_b_host.data() : nullptr;
                    route = moe_route_tokens(router_ptr, cur_M, rp,
                                             apply_gate_npu, bias_p, /*max_bucket_tm=*/64u);
                }

                // Stage routing metadata directly into mapped rope_mask_ion (1 flush, 0 s2d syscalls!)
                const bool do_batch_scatter = use_vec_scatter && cur_M >= 8u;
                const uint32_t top_k = route.top_k;
                if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                    uint8_t* rp_base = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
                    std::memcpy(rp_base + gather_tok_off, route.gather_tok.data(),
                                route.gather_tok.size() * sizeof(uint32_t));
                    if (do_batch_scatter) {
                        auto* st_dst = reinterpret_cast<uint32_t*>(rp_base + scatter_t_off);
                        auto* wt_dst = reinterpret_cast<float*>(rp_base + routing_w_t_off);
                        auto transpose_k = [&](size_t k_beg, size_t k_end) {
                            for (size_t k = k_beg; k < k_end; ++k) {
                                uint32_t* srow = st_dst + k * cur_M;
                                float* wrow = wt_dst + k * cur_M;
                                for (uint32_t m = 0; m < cur_M; ++m) {
                                    const size_t src_i = static_cast<size_t>(m) * top_k + k;
                                    srow[m] = route.scatter_pos[src_i];
                                    wrow[m] = route.expert_weights[src_i];
                                }
                            }
                        };
                        if (cur_M >= 256u && top_k >= 2u) {
                            g_thread_pool().parallel_for(top_k, 1u, transpose_k, host_workers);
                        } else {
                            transpose_k(0u, top_k);
                        }
                        ctx.rope_mask_ion.flush(static_cast<size_t>(gather_tok_off),
                                                rope_need - static_cast<size_t>(gather_tok_off));
                    } else {
                        std::memcpy(rp_base + scatter_pos_off, route.scatter_pos.data(),
                                    route.scatter_pos.size() * sizeof(uint32_t));
                        std::memcpy(rp_base + scatter_w_off, route.expert_weights.data(),
                                    route.expert_weights.size() * sizeof(float));
                        ctx.rope_mask_ion.flush(static_cast<size_t>(gather_tok_off),
                                                static_cast<size_t>(scatter_t_off - gather_tok_off));
                    }
                } else {
                    ctx.rope_mask_ion.upload(route.gather_tok.data(),
                                             route.gather_tok.size() * sizeof(uint32_t),
                                             static_cast<size_t>(gather_tok_off));
                    if (do_batch_scatter) {
                        host_scatter_t.resize(route.scatter_pos.size());
                        host_routing_w_t.resize(route.expert_weights.size());
                        for (uint32_t m = 0; m < cur_M; ++m) {
                            for (uint32_t k = 0; k < top_k; ++k) {
                                host_scatter_t[static_cast<size_t>(k) * cur_M + m] = route.scatter_pos[static_cast<size_t>(m) * top_k + k];
                                host_routing_w_t[static_cast<size_t>(k) * cur_M + m] = route.expert_weights[static_cast<size_t>(m) * top_k + k];
                            }
                        }
                        ctx.rope_mask_ion.upload(host_scatter_t.data(), host_scatter_t.size() * sizeof(uint32_t),
                                                 static_cast<size_t>(scatter_t_off));
                        ctx.rope_mask_ion.upload(host_routing_w_t.data(), host_routing_w_t.size() * sizeof(float),
                                                 static_cast<size_t>(routing_w_t_off));
                    } else {
                        ctx.rope_mask_ion.upload(route.scatter_pos.data(),
                                                 route.scatter_pos.size() * sizeof(uint32_t),
                                                 static_cast<size_t>(scatter_pos_off));
                        ctx.rope_mask_ion.upload(route.expert_weights.data(),
                                                 route.expert_weights.size() * sizeof(float),
                                                 static_cast<size_t>(scatter_w_off));
                    }
                }
                if (do_prof) {
                    tp_rt_host += now_ms() - trh0;
                    tot_buckets += route.buckets.size();
                }

                // 4. Wave-pipelined Cross-Bucket Zero-Bubble 4-core Latent MoE execution!
                uint8_t up_tag = 0, down_tag = 0;
                RepackedTensorInfo um{}, dm{};
                wtable.resolve_repacked(l.moe.up_exps_w, up_tag, um);
                wtable.resolve_repacked(l.moe.down_exps_w, down_tag, dm);

                struct WaveRange { size_t beg; size_t end; uint32_t row_base; };
                std::vector<WaveRange> waves;
                const size_t nb = route.buckets.size();
                uint32_t total_act_rows = 0;
                for (const auto& bk : route.buckets) total_act_rows += bk.count;

                if (nb > 0) {
                    if (total_act_rows <= sc.wave_cap_rows) {
                        if (use_wave_split && nb >= 16u) {
                            const size_t split_b = std::max<size_t>(2u, nb / 4u);
                            waves.push_back({0u, split_b, route.buckets[0].row_offset});
                            waves.push_back({split_b, nb, route.buckets[split_b].row_offset});
                        } else {
                            waves.push_back({0u, nb, route.buckets[0].row_offset});
                        }
                    } else {
                        // Multi-wave (> wave_cap_rows): size Wave 0 to ~max(total - cap, total / 4) for 25%/75% overlap!
                        const uint32_t target_w0 = std::min(
                            sc.wave_cap_rows,
                            std::max(total_act_rows - sc.wave_cap_rows, total_act_rows / 4u));
                        size_t b_idx = 0;
                        while (b_idx < nb) {
                            const size_t b_start = b_idx;
                            const uint32_t cap_this = (waves.empty() && use_wave_split) ? target_w0 : sc.wave_cap_rows;
                            uint32_t wrows = 0;
                            while (b_idx < nb) {
                                const uint32_t nc_rows = route.buckets[b_idx].count;
                                if (wrows > 0 && wrows + nc_rows > cap_this) break;
                                wrows += nc_rows;
                                ++b_idx;
                            }
                            waves.push_back({b_start, b_idx, route.buckets[b_start].row_offset});
                        }
                    }
                }

                LatentMoePrefillConfig base_pc;
                base_pc.M = cur_M;
                base_pc.latent_dim = l.moe.latent_dim;
                base_pc.ffn_exp_size = l.moe.ffn_exp_size;
                base_pc.n_experts = l.moe.n_experts;
                base_pc.group_size = um.group_size;
                base_pc.up_bits = um.weight_bits;
                base_pc.down_bits = dm.weight_bits;
                base_pc.up_sym_zp = um.sym_zp_bf16;
                base_pc.down_sym_zp = dm.sym_zp_bf16;
                base_pc.relu_cap_limit = l.moe.relu_cap_limit;
                base_pc.up_sliced = um.moe_sliced;
                base_pc.down_sliced = dm.moe_sliced;
                base_pc.tag_act = kTagActNeuron;
                base_pc.tag_up_weights = up_tag;
                base_pc.tag_down_weights = down_tag;
                base_pc.tag_routing = kTagRopeMask;
                base_pc.offset_latent_in = sc.latent_in;
                base_pc.offset_packed_in = sc.packed_in;
                base_pc.offset_packed_act = sc.packed_act;
                base_pc.offset_packed_out = sc.packed_out;
                base_pc.offset_latent_out = sc.latent_out;
                base_pc.offset_gather_tok = gather_tok_off;
                base_pc.offset_scatter_pos = scatter_pos_off;
                base_pc.offset_scatter_w = scatter_w_off;
                base_pc.offset_scatter_t = do_batch_scatter ? scatter_t_off : UINT64_MAX;
                base_pc.offset_routing_w_t = do_batch_scatter ? routing_w_t_off : UINT64_MAX;
                base_pc.cross_bucket_zero_bubble = use_cb_zb;
                base_pc.direct_gather = use_direct_gather;
                base_pc.vectorize_scatter_64lane = do_batch_scatter;
                base_pc.emit_end_barrier = true;

                bool slot_in_flight[2] = {false, false};
                for (size_t wi = 0; wi < waves.size(); ++wi) {
                    const int slot = static_cast<int>(wi & 1u);
                    if (slot_in_flight[slot]) {
                        const double tn0 = do_prof ? now_ms() : 0.0;
                        rt->sync();
                        if (do_prof) tp_moe_npu += now_ms() - tn0;
                        slot_in_flight[0] = slot_in_flight[1] = false;
                    }
                    LatentMoePrefillConfig wpc = base_pc;
                    wpc.bucket_begin = waves[wi].beg;
                    wpc.bucket_end = waves[wi].end;
                    wpc.act_row_base = waves[wi].row_base;
                    wpc.emit_stage1_gather = (!use_direct_gather && wi == 0u);
                    wpc.emit_stage3_scatter = (wi + 1u == waves.size());

                    MultiFullnetRequest wreq;
                    assemble_moe_wave(slot, wpc, route, kv_stream_off, idx_stream_off,
                                      moe_cmd, wreq, tp_moe_jit, tot_bdc, tot_gdma, do_prof);
                    ++tot_waves;
                    const double twa0 = do_prof ? now_ms() : 0.0;
                    rt->launch_async(wreq);
                    if (do_prof) tp_w_async += now_ms() - twa0;
                    slot_in_flight[slot] = true;
                    npu_busy = true;
                    ctx.stats.multi_fullnet_launches++;
                }

                // 5. Post-MoE (routed_norm + latent_up + fused dual-update HC write) queued async behind Wave N-1!
                const BackendContext::SparseKey pkey{
                    model_key, use_static_shexp ? 0x4C484316ULL : 0x4C484314ULL,
                    il, cur_M, sc.phase_base, 0, 0, 0, 0, 0, 0, 0};
                auto pprog = get_cached(ctx.sparse_shexp_plans, pkey, [&](MultiCoreCmdBuffer& cmd) {
                    uint16_t msg = 0x18;
                    if (use_static_shexp) {
                        emit_post_moe_ffn_write(cmd, il, cur_M, sc, msg);
                    } else {
                        emit_shexp_and_ffn_write(cmd, il, cur_M, sc, msg);
                    }
                });
                {
                    auto req = pprog->request;
                    req.inputs = make_bindings(kv_stream_off, idx_stream_off, 0, 0, false, false, false, false);
                    const double tp0 = do_prof ? now_ms() : 0.0;
                    rt->launch_async(req);
                    npu_busy = true;
                    if (do_prof) tp_moe_post += now_ms() - tp0;
                    ctx.stats.multi_fullnet_launches++;
                }
            }
        }
        if (npu_busy) {
            const double tn0 = do_prof ? now_ms() : 0.0;
            rt->sync();
            if (do_prof) tp_moe_npu += now_ms() - tn0;
            npu_busy = false;
        }
        if (do_prof) {
            const double tot_ms = now_ms() - tc0;
            std::fprintf(stderr,
                         "[cv84x6-lhc-prof] prefill chunk M=%u kv_bkt=%u sparse=%d (cbzb=%d dg=%d vs=%d ws=%d sh=%d sgdp=%d sfa=%d): "
                         "total=%.1fms (%.2f t/s) | stage=%.1f cache=%.1f(%zu/%zu) gdp=%.1f fa=%.1f(topk=%.1f) dense=%.1f "
                         "rt_sync=%.1f sh_a=%.1f rt_host=%.1f moe_jit=%.1f w_a=%.1f tail_sync=%.1f post=%.1f | "
                         "bkts=%zu waves=%zu bdc=%.1fMB gdma=%.1fMB\n",
                         cur_M, kv_bucket, any_sparse_active ? 1 : 0,
                         use_cb_zb ? 1 : 0, use_direct_gather ? 1 : 0, use_vec_scatter ? 1 : 0,
                         use_wave_split ? 1 : 0, use_static_shexp ? 1 : 0,
                         all_gdp_shareable ? 1 : 0, use_shared_fa ? 1 : 0,
                         tot_ms, tot_ms > 0.0 ? (cur_M * 1000.0 / tot_ms) : 0.0,
                         tp_stage, tp_cache, cache_hits, cache_misses, tp_gdp, tp_fa, tp_fa_topk, tp_dense,
                         tp_rt_npu, tp_sh_async, tp_rt_host, tp_moe_jit, tp_w_async, tp_moe_npu, tp_moe_post,
                         tot_buckets, tot_waves, tot_bdc / 1e6, tot_gdma / 1e6);
        }

        // Capture any requested output rows belonging to this chunk
        if (n_out > 0) {
            const size_t row_elems = static_cast<size_t>(g.hc_mult) * g.hidden_size;
            const size_t row_bytes = row_elems * sizeof(uint16_t);
            const bool mapped_n = ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped();
            for (uint32_t o = 0; o < n_out; ++o) {
                const uint32_t r = out_row_map[o];
                if (r >= tok_off && r < tok_off + cur_M) {
                    const uint32_t local_r = r - tok_off;
                    const size_t off = static_cast<size_t>(sc.streams) + static_cast<size_t>(local_r) * row_bytes;
                    if (mapped_n) {
                        ctx.neuron_ion.invalidate(off, row_bytes);
                        std::memcpy(final_streams_out.data() + static_cast<size_t>(o) * row_elems,
                                    static_cast<const uint8_t*>(ctx.neuron_ion.map()) + off,
                                    row_bytes);
                    } else {
                        ctx.neuron_ion.download(
                            final_streams_out.data() + static_cast<size_t>(o) * row_elems,
                            row_bytes, off);
                    }
                }
            }
        }
    }

    if (n_out == 0) {
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Final Head: upload cropped streams [n_out, S * H] -> lhc_head_read + lm_head -> publish logits!
    const LinearHcScratch hsc = plan_linear_hc_scratch(
        n_out, g.hidden_size, g.hc_mult, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        /*is_onchip_decode=*/false);
    ctx.ensure_ion(ctx.neuron_ion, hsc.total_bytes);
    if (g.has_lm_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(n_out) * g.vocab_size * sizeof(uint16_t));
    }
    ctx.neuron_ion.upload(final_streams_out.data(), final_streams_out.size() * sizeof(uint16_t),
                          static_cast<size_t>(hsc.streams));

    const BackendContext::SparseKey hkey{
        g.structural_hash, 0x4C484320ULL, n_out, g.has_lm_head ? 1u : 0u, g.vocab_size, 0, 0, 0, 0, 0, 0, 0};
    auto hprog = get_or_build_program(hkey, [&](MultiCoreCmdBuffer& cmd) {
        uint16_t msg = 0x18;
        emit_head_and_lm(cmd, n_out, hsc, msg);
    });
    auto req = hprog->request;
    req.inputs = make_bindings(0, 0, 0, 0, false, g.has_lm_head, false, false);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    return publish_logits(n_out);
}

ggml_status LinearHcRequest::publish_logits(uint32_t n_out) {
    if (!g.has_lm_head || n_out == 0) {
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }
    const size_t total_elems = static_cast<size_t>(n_out) * g.vocab_size;
    const size_t total_bytes = total_elems * sizeof(uint16_t);
    if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_out - 1u);
        const size_t roff = static_cast<size_t>(r) * g.vocab_size;
        const size_t rbytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped) {
            ctx.logits_ion.invalidate(roff * sizeof(uint16_t), rbytes);
            execute_bf16_sampling_chain(ctx, g, mapped + roff, g.vocab_size);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), rbytes, roff * sizeof(uint16_t));
            execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
        }
    } else if (!g.sampled_rows.empty()) {
        const uint16_t* mapped = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        const uint16_t* base_p = mapped;
        if (mapped) {
            ctx.logits_ion.invalidate(0, total_bytes);
        } else {
            ctx.host_bf16_out.resize(total_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
            base_p = ctx.host_bf16_out.data();
        }
        for (const auto& sr : g.sampled_rows) {
            const uint32_t r = std::min(sr.row_idx, n_out - 1u);
            const uint16_t* row_p = base_p + static_cast<size_t>(r) * g.vocab_size;
            const uint32_t best = argmax_bf16_neon(row_p, g.vocab_size);
            int32_t tok = static_cast<int32_t>(best);
            float max_l = bf16_to_f32(row_p[best]);
            if (sr.is_temp0_greedy) {
                if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
            }
            if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            ctx.stats.backend_argmax_hits++;
        }
    } else {
        ctx.host_f32_out.resize(total_elems);
        if (ctx.opt_mmap_ion && ctx.logits_ion.is_mapped()) {
            ctx.logits_ion.invalidate(0, total_bytes);
            bf16_to_f32_vec(static_cast<const uint16_t*>(ctx.logits_ion.map()), ctx.host_f32_out.data(), total_elems);
        } else {
            ctx.host_bf16_out.resize(total_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bytes, 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
        }
        write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), true);
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

ggml_status execute_matched_linear_hc_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    if (!g.has_linear_hc || g.layers.empty() || g.hc_mult < 2u || g.hc_mult > kLinearHcMaxStreams) {
        return GGML_STATUS_FAILED;
    }
    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    LinearHcRequest req{ctx, g, rt, wbuf0};
    if (!req.resolve_and_stage()) return GGML_STATUS_FAILED;

    const bool can_fast_m1 =
        (g.M == 1u && g.n_outputs == 1u && g.lhc_head_read.active &&
         !req.any_logit_bias && req.all_moe_sliced &&
         (ctx.host_outids_buf.empty() || ctx.host_outids_buf[0] == 0));

    return can_fast_m1 ? req.run_decode_m1() : req.run_prefill();
}

} // namespace cv84x6::backend
