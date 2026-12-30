#include "test_framework.hpp"
#include "../src/qsa_pool.hpp"
#include "../src/recurrent_move.hpp"
#include "../src/static_program.hpp"

#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace cv84x6;

namespace {

std::vector<CoreTopology> all_topologies() {
    return {
        CoreTopology{0, 1, true},
        CoreTopology{2, 2, true},
        CoreTopology{0, 4, false},
    };
}

void verify_cmd_valid(MultiCoreCmdBuffer& cmd, uint32_t peak_lmem) {
    ASSERT_TRUE(peak_lmem > 0u && peak_lmem <= kLaneSize);
    cmd.finalize();
    for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
    }
}

uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

} // namespace

// ============================================================================
// 1. IQ4_NL & IQ4_XS Dequantization + Lossless DQ2 W8-g32 Repack
// ============================================================================

TEST_CASE(iq4_nl_and_iq4_xs_dequant_and_lossless_repack) {
    // 1. IQ4_NL block (18 bytes per 32 elements: f16 d + 16 nibbles)
    constexpr uint32_t K_nl = 128;
    constexpr uint32_t n_blocks_nl = K_nl / 32u;
    std::vector<uint8_t> raw_nl(n_blocks_nl * 18u, 0);
    for (uint32_t b = 0; b < n_blocks_nl; ++b) {
        uint8_t* bp = raw_nl.data() + b * 18u;
        uint16_t d = f32_to_f16_bits(0.0125f * static_cast<float>(b + 1u));
        std::memcpy(bp, &d, sizeof(d));
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t lo = static_cast<uint8_t>((j + b) & 0xFu);
            uint8_t hi = static_cast<uint8_t>((15u - j + b) & 0xFu);
            bp[2u + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::vector<float> f32_nl = dequantize_raw_to_f32(raw_nl.data(), K_nl, GgmlType::IQ4_NL);
    std::vector<uint16_t> bf16_nl(K_nl, 0u);
    dequantize_raw_to_bf16(raw_nl.data(), K_nl, GgmlType::IQ4_NL, bf16_nl.data(), 1.0f);
    for (uint32_t i = 0; i < K_nl; ++i) {
        ASSERT_NEAR(bf16_to_f32(bf16_nl[i]), f32_nl[i], std::fabs(f32_nl[i]) * 0.01f + 1e-4f);
    }

    // 2. IQ4_XS 2D tensor [N=32, K=256] (136 bytes per 256 elements)
    constexpr uint32_t N = 32;
    constexpr uint32_t K = 256;
    std::mt19937 rng(42);
    std::vector<uint8_t> raw_xs(static_cast<size_t>(N) * 136u, 0);
    for (uint32_t r = 0; r < N; ++r) {
        uint8_t* bp = raw_xs.data() + static_cast<size_t>(r) * 136u;
        uint16_t d = f32_to_f16_bits(0.005f * static_cast<float>((r % 7u) + 1u));
        std::memcpy(bp, &d, sizeof(d));
        uint16_t sh = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::memcpy(bp + 2u, &sh, sizeof(sh));
        for (uint32_t i = 0; i < 4u; ++i) bp[4u + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (uint32_t i = 0; i < 128u; ++i) bp[8u + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }

    GgufTensorInfo tinfo;
    tinfo.name = "blk.0.ffn_gate_exps.weight";
    tinfo.ndim = 2;
    tinfo.gguf_dims = {K, N};
    tinfo.shape = {N, K};
    tinfo.type = GgmlType::IQ4_XS;
    tinfo.nbytes = raw_xs.size();
    tinfo.data = raw_xs.data();

    std::vector<float> ref_f32 =
        dequantize_raw_to_f32(raw_xs.data(), static_cast<size_t>(N) * K, GgmlType::IQ4_XS);

    // 2a. Lossless W8-g32 LUT repack
    Dq2PackedWeight packed_w8 = repack_iq4xs_to_dq2_w8_g32(raw_xs.data(), N, K);
    ASSERT_EQ(packed_w8.N, N);
    ASSERT_EQ(packed_w8.K, K);
    ASSERT_EQ(packed_w8.weight_bits, 8u);
    ASSERT_EQ(packed_w8.group_size, 32u);
    std::vector<float> sim_w8 = simulate_dq2_to_f32(packed_w8);
    ASSERT_EQ(sim_w8.size(), ref_f32.size());

    float max_rel = 0.0f;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        float err = std::fabs(sim_w8[i] - ref_f32[i]);
        float denom = std::max(std::fabs(ref_f32[i]), 1e-4f);
        max_rel = std::max(max_rel, err / denom);
    }
    // BF16 scale precision is ~0.4% (2^-8 = 0.00390625), zp=127.0f is exact!
    ASSERT_TRUE(max_rel < 0.01f);

    // 2b. Default compact W5-g32 split-plane dispatch (PR #25)
    Dq2PackedWeight packed = repack_tensor_to_dq2(tinfo);
    ASSERT_EQ(packed.N, N);
    ASSERT_EQ(packed.K, K);
    ASSERT_EQ(packed.weight_bits, 5u);
    ASSERT_EQ(packed.group_size, 32u);
    std::vector<float> sim_w5 = simulate_dq2_to_f32(packed);
    ASSERT_EQ(sim_w5.size(), ref_f32.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        dot += static_cast<double>(ref_f32[i]) * sim_w5[i];
        na += static_cast<double>(ref_f32[i]) * ref_f32[i];
        nb += static_cast<double>(sim_w5[i]) * sim_w5[i];
    }
    ASSERT_TRUE(dot / (std::sqrt(na) * std::sqrt(nb)) > 0.998);
}

// ============================================================================
// 2. Hyper-Connections (HC) Emitters (1/2/4 cores) & CPU FP32 Reference
// ============================================================================

TEST_CASE(hc_primitives_emit_1_2_4_cores_and_ref_math) {
    for (const auto& topo : all_topologies()) {
        // HcInit (M=1 and M=32)
        for (uint32_t M : {1u, 32u}) {
            MultiCoreCmdBuffer cmd(topo);
            HcInitConfig ic;
            ic.M = M;
            ic.hidden_size = 2048;
            ic.hc_mult = 4;
            uint32_t peak = emit_hc_init_4core(cmd, ic);
            verify_cmd_valid(cmd, peak);
        }

        // HcMix (with inject and without inject, skip_grouped_rmsnorm false/true)
        for (bool has_inj : {true, false}) {
            for (bool skip_norm : {false, true}) {
                MultiCoreCmdBuffer cmd(topo);
                HcMixConfig mc;
                mc.M = 8;
                mc.hidden_size = 2048;
                mc.hc_mult = 4;
                mc.hc_low_rank = 256;
                mc.has_inject = has_inj;
                mc.skip_grouped_rmsnorm = skip_norm;
                mc.down_bits = 8;
                mc.up_bits = 8;
                mc.inject_bits = 8;
                if (skip_norm) mc.up_sym_zp = mc.down_sym_zp = mc.inject_sym_zp = kSymZpQ8_0;
                uint32_t peak = emit_hc_mix_4core(cmd, mc);
                verify_cmd_valid(cmd, peak);
            }
        }

        // HcCombine (standalone & fused next Grouped RMSNorm)
        for (bool fuse_next : {false, true}) {
            MultiCoreCmdBuffer cmd(topo);
            HcCombineConfig cc;
            cc.M = 8;
            cc.hidden_size = 2048;
            cc.hc_mult = 4;
            cc.fuse_next_rmsnorm = fuse_next;
            uint32_t peak = emit_hc_combine_4core(cmd, cc);
            verify_cmd_valid(cmd, peak);
        }
    }

    // Reference math check: zero inject -> 2*sigmoid(0) == 1.0 -> exact plain residual add
    const uint32_t M = 2, H = 16, hc = 4, lr = 8;
    std::vector<float> res_hc(M * hc * H, 1.5f);
    std::vector<float> blk_out(M * H, 0.25f);
    std::vector<float> inj_zero(M * hc, 0.0f);
    std::vector<float> res_out(M * hc * H, 0.0f);
    hc_combine_ref_f32(res_hc.data(), blk_out.data(), inj_zero.data(), M, H, hc, res_out.data());
    for (float v : res_out) {
        ASSERT_NEAR(v, 1.75f, 1e-6f);
    }

    // Reference math check: hc_mix with zero weights -> gate=0 -> sigmoid(0)=0.5 -> mixed = 0.5 * mean(xn)
    std::vector<float> w_norm(hc * H, 1.0f);
    std::vector<float> w_down(lr * hc * H, 0.0f);
    std::vector<float> w_up(hc * H * lr, 0.0f);
    std::vector<float> w_inj(hc * hc * H, 0.0f);
    std::vector<float> mixed_out(M * H, 0.0f);
    std::vector<float> inj_out(M * hc, 1.0f);
    hc_mix_ref_f32(res_hc.data(), w_norm.data(), w_down.data(), w_up.data(), w_inj.data(),
                   M, H, hc, lr, 1e-6f, mixed_out.data(), inj_out.data());
    for (float v : mixed_out) {
        ASSERT_NEAR(v, 0.5f, 1e-4f);
    }
    for (float v : inj_out) {
        ASSERT_NEAR(v, 0.0f, 1e-6f);
    }
}

// ============================================================================
// 3. QSA Compressed Indexer (1/2/4 cores), Top-K Selection & Run Coalescing
// ============================================================================

TEST_CASE(qsa_indexed_kv_gather_is_shape_only) {
    for (const auto& topo : all_topologies()) {
        MultiCoreCmdBuffer cmd(topo);
        QsaSparseGatherKvConfig gc;
        gc.n_kv_heads = 2;
        gc.head_dim = 256;
        gc.src_max_seq = 8192;
        gc.dst_max_seq = 513;
        gc.emit_end_barrier = false;
        emit_qsa_indexed_gather_kv(cmd, gc, 12u, 4096u);
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 2u * gc.n_kv_heads);
        }
        bool rejected = false;
        try {
            emit_qsa_indexed_gather_kv(cmd, gc, 12u, 3u);
        } catch (const std::invalid_argument&) { rejected = true; }
        ASSERT_TRUE(rejected);
        cmd.finalize();
    }
}

TEST_CASE(qsa_batch_preserves_rows_tails_and_effective_width) {
    std::vector<QsaGroupSelection> groups;
    for (uint32_t w : {2112u, 3072u, 2112u, 3200u, 2112u, 2048u, 2048u, 2048u, 2048u, 2048u}) {
        QsaGroupSelection g{};
        g.tok_begin = groups.size() * 8u;
        g.tok_count = g.tok_begin == 72 ? 3u : 8u;
        g.n_sel_aligned = w;
        g.cells = {g.tok_begin + 9u};
        groups.push_back(g);
    }
    auto simple = detail::batch_qsa_groups(groups, 4096, false);
    ASSERT_EQ(simple.size(), groups.size());
    for (auto b : simple) ASSERT_EQ(groups[b.first].tok_begin, b.first * 8u);
    const auto batches = detail::batch_qsa_groups(groups, 4096, true);
    ASSERT_EQ(batches.size(), 5u);
    uint32_t seen = 0;
    for (auto b : batches) {
        ASSERT_TRUE(b.count == 1 || b.count == 2 || b.count == 4);
        for (uint32_t j = 0; j < b.count; ++j) {
            const auto& g = groups.at(b.first + j);
            ASSERT_EQ(g.tok_count, groups[b.first].tok_count);
            ASSERT_EQ(b.indexed, g.n_sel_aligned < 3072);
            ASSERT_EQ(b.width, b.indexed ? g.n_sel_aligned : 4096u);
            ASSERT_EQ(g.cells.at(0), g.tok_begin + 9u);
            seen |= 1u << (g.tok_begin / 8);
        }
    }
    ASSERT_EQ(seen, 1023u);
}

TEST_CASE(folded_hc_and_index_scores_need_fewer_descriptors) {
    for (const auto& topo : all_topologies()) {
        HcMixConfig hc;
        hc.skip_grouped_rmsnorm = true;
        hc.up_sym_zp = hc.down_sym_zp = hc.inject_sym_zp = kSymZpQ8_0;
        MultiCoreCmdBuffer base(topo), fast(topo);
        hc.group_streams = false;
        verify_cmd_valid(base, emit_hc_mix_4core(base, hc));
        hc.group_streams = true;
        verify_cmd_valid(fast, emit_hc_mix_4core(fast, hc));
        for (uint32_t c = 0; c < fast.num_cores(); ++c) {
            ASSERT_TRUE(fast.core(c).bdc_cmd_count() < base.core(c).bdc_cmd_count());
            ASSERT_TRUE(fast.core(c).gdma_cmd_count() < base.core(c).gdma_cmd_count());
        }
        for (uint32_t rows : {1u, 16u, 64u, 137u}) {
            QsaIndexerScoreConfig score;
            score.M = rows;
            score.n_pool = 2048;
            MultiCoreCmdBuffer single(topo), folded(topo);
            score.group_heads = false;
            verify_cmd_valid(single, emit_qsa_indexer_score_4core(single, score));
            score.group_heads = true;
            verify_cmd_valid(folded, emit_qsa_indexer_score_4core(folded, score));
            for (uint32_t c = 0; c < folded.num_cores(); ++c) {
                ASSERT_TRUE(folded.core(c).gdma_cmd_count() < single.core(c).gdma_cmd_count());
                ASSERT_TRUE(folded.core(c).bdc_cmd_count() < single.core(c).bdc_cmd_count());
            }
        }
    }
}

TEST_CASE(score_can_join_an_independent_projection_only) {
    std::vector<int32_t> ids{4, 8, 12, 10, 10};
    ASSERT_TRUE(detail::qsa_pool_settled(ids, {}));
    ASSERT_TRUE(detail::qsa_pool_settled(ids, {0, 6, 17}));
    ASSERT_TRUE(!detail::qsa_pool_settled(ids, {11, 12}));
    ASSERT_TRUE(!detail::qsa_pool_settled(ids, {10}));
    ASSERT_TRUE(!detail::qsa_pool_settled(ids, std::vector<int64_t>(9, 0)));
}

TEST_CASE(dense_qsa_columns_match_compaction_and_clipped_runs) {
    detail::WorkerPool workers;
    constexpr uint32_t rows = 75, pools = 127, k = 4, cap = 405;
    std::mt19937 gen(337);
    std::vector<float> scores(rows * pools);
    std::vector<int32_t> ids(pools * k), tail(rows * (k - 1));
    for (auto& v : scores) v = gen() % 7 ? float(int(gen() % 5) - 2) : -INFINITY;
    for (auto& v : ids) v = int(gen() % (cap + 24)) - 4;
    for (auto& v : tail) v = int(gen() % (cap + 24)) - 4;
    for (const uint32_t k_tokens : {0u, 69u, 512u}) {
        const auto groups = qsa_select_top_k_groups(scores.data(), ids.data(), tail.data(),
                                                     rows, pools, k, k_tokens, cap, 8);
        for (const uint32_t w : {1u, 128u, cap, 512u}) {
            std::vector<float> want(rows * w, -1e9f);
            std::vector<float> scatter(want.size()), direct(want.size());
            for (const auto& g : groups) {
                detail::expand_qsa_mask(g, w, scatter.data() + g.tok_begin * w);
                for (size_t t = 0; t < g.tok_count; ++t) {
                    for (size_t j = 0; j < g.cells.size(); ++j)
                        if (g.cells[j] < w)
                            want[(g.tok_begin + t) * w + g.cells[j]] = g.local_mask[t * g.n_sel_aligned + j];
                }
            }
            detail::qsa_dense_mask(workers, scores.data(), ids.data(), tail.data(),
                                   rows, pools, k, k_tokens, cap, w, direct.data());
            ASSERT_TRUE(scatter == want);
            ASSERT_TRUE(direct == want);
        }
    }
}

TEST_CASE(qsa_compact_membership_matches_sort) {
    std::mt19937 rand(3645);
    constexpr uint32_t m = 17, pools = 39, k = 4, cap = 173;
    std::vector<float> scores(m * pools);
    std::vector<int32_t> ids(pools * k), tail(m * (k - 1));
    for (auto& v : scores) v = (rand() % 5) ? float(rand() % 7) : -INFINITY;
    for (auto& v : ids) v = int(rand() % cap) - 1;
    for (auto& v : tail) v = int(rand() % cap) - 1;
    for (uint32_t count : {1u, 2u, 8u}) {
        const auto compact = qsa_select_top_k_groups(scores.data(), ids.data(), tail.data(),
                                                     m, pools, k, 68, cap, count);
        // No valid input reaches cap. A larger sentinel selects the sort fallback.
        const auto sorted = qsa_select_top_k_groups(scores.data(), ids.data(), tail.data(),
                                                    m, pools, k, 68, 1u << 24, count);
        ASSERT_EQ(compact.size(), sorted.size());
        for (size_t i = 0; i < compact.size(); ++i) {
            ASSERT_TRUE(compact[i].cells == sorted[i].cells);
            ASSERT_TRUE(compact[i].local_mask == sorted[i].local_mask);
            ASSERT_EQ(compact[i].n_sel_aligned, sorted[i].n_sel_aligned);
        }
    }
}

TEST_CASE(qsa_orders_finite_scores_and_signed_zeros_by_original_index) {
    constexpr uint32_t k = 2, pools = 11;
    const float scores[pools] = {-1e9f, -1e6f, -0.0f, 0.f, -1.f, 1.f, -INFINITY,
                                -0.f, 1.f, std::nextafter(1.f, 2.f), -2.f};
    const int32_t cells[pools * k] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1, 0,
                                      14, 15, 16, 17, 18, 19, 20, 21};
    for (uint32_t capacity : {22u, 65536u, 1u << 20, 1u << 21}) {
        auto selected = [&](uint32_t count) {
            return qsa_select_top_k_groups(scores, cells, nullptr, 1, pools, k, k * count, capacity, 1)
                    .at(0).cells;
        };
        ASSERT_TRUE(selected(1) == std::vector<uint32_t>({18, 19}));
        ASSERT_TRUE(selected(2) == std::vector<uint32_t>({10, 11, 18, 19}));
        ASSERT_TRUE(selected(4) == std::vector<uint32_t>({4, 5, 10, 11, 16, 17, 18, 19}));
        ASSERT_TRUE(selected(5) == std::vector<uint32_t>({4, 5, 6, 7, 10, 11, 16, 17, 18, 19}));
        ASSERT_TRUE(selected(8) == std::vector<uint32_t>({4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21}));
        ASSERT_EQ(selected(pools).size(), 18u);
    }
}

TEST_CASE(qsa_indexer_emit_and_topk_selection) {
    for (const auto& topo : all_topologies()) {
        // Prep (M=1 and M=16, IMRoPE rotary_dim=64)
        for (uint32_t M : {1u, 16u}) {
            MultiCoreCmdBuffer cmd(topo);
            QsaIndexerPrepConfig pc;
            pc.M = M;
            pc.hidden_size = 2048;
            pc.idx_n_heads = 4;
            pc.idx_head_dim = 128;
            pc.rotary_dim = 64;
            pc.rope_interleaved = false;
            if (M == 1) {
                pc.weights_are_bf16 = false;
                pc.q_sym_zp = pc.k_sym_zp = kSymZpQ8_0;
            }
            uint32_t peak = emit_qsa_indexer_prep_4core(cmd, pc);
            verify_cmd_valid(cmd, peak);
        }

        // Score (M=1 decode and M=32 prefill, n_pool=2048)
        for (uint32_t M : {1u, 32u}) {
            MultiCoreCmdBuffer cmd(topo);
            QsaIndexerScoreConfig sc;
            sc.M = M;
            sc.n_pool = 2048;
            sc.idx_n_heads = 4;
            sc.idx_head_dim = 128;
            uint32_t peak = emit_qsa_indexer_score_4core(cmd, sc);
            verify_cmd_valid(cmd, peak);
        }

        // Sparse KV Gather with coalesced runs
        {
            MultiCoreCmdBuffer cmd(topo);
            QsaSparseGatherKvConfig gc;
            gc.n_kv_heads = 2;
            gc.head_dim = 256;
            gc.src_max_seq = 8192;
            gc.dst_max_seq = 256;
            gc.runs = {
                QsaCellRun{0, 64, 0},
                QsaCellRun{1024, 128, 64},
                QsaCellRun{4096, 16, 192},
            };
            uint32_t peak = emit_qsa_sparse_gather_kv_4core(cmd, gc);
            verify_cmd_valid(cmd, peak);
        }
    }

    // Exact Top-K selection, invisible pool filtering, tail cell merging & run coalescing
    const uint32_t M = 2, n_pool = 6, kpool = 4, top_k_tokens = 8, n_kv = 24;
    // Pool 0=[0,1,2,3], Pool 1=[4,5,6,7], Pool 2=[8,9,10,11], Pool 3=[12,13,14,15], Pool 4=[16,17,18,19], Pool 5=[20,21,22,23]
    std::vector<int32_t> pool_idxs(n_pool * kpool);
    for (uint32_t p = 0; p < n_pool; ++p) {
        for (uint32_t j = 0; j < kpool; ++j) {
            pool_idxs[p * kpool + j] = static_cast<int32_t>(p * kpool + j);
        }
    }
    // Token 0 picks pools {1, 2} (scores 9.0, 8.0), pool 5 is -inf; Token 1 picks pools {2, 3} (scores 10.0, 7.0)
    std::vector<float> scores = {
        1.0f, 9.0f, 8.0f, 2.0f, 0.5f, -1e9f,
        0.1f, 2.0f, 10.0f, 7.0f, 3.0f, -1e9f,
    };
    // Tail cells: token 0 has {20, 24(sentinel), 24}; token 1 has {20, 21, 24}
    std::vector<int32_t> tail_idxs = {
        20, 24, 24,
        20, 21, 24,
    };
    for (float bad : {NAN, INFINITY}) {
        scores.back() = bad;
        bool rejected = false;
        try {
            qsa_select_top_k_groups(scores.data(), pool_idxs.data(), tail_idxs.data(),
                                    M, n_pool, kpool, top_k_tokens, n_kv, 2);
        } catch (const std::domain_error&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
    }
    scores.back() = -INFINITY;
    auto groups = qsa_select_top_k_groups(scores.data(), pool_idxs.data(), tail_idxs.data(),
                                          M, n_pool, kpool, top_k_tokens, n_kv, /*n_group=*/2);
    ASSERT_EQ(groups.size(), static_cast<size_t>(1));
    const auto& g0 = groups[0];
    ASSERT_EQ(g0.tok_begin, 0u);
    ASSERT_EQ(g0.tok_count, 2u);
    // Union of pools {1,2,3} = cells 4..15 (12 cells) + tail {20, 21} (2 cells) = 14 unique cells!
    ASSERT_EQ(g0.cells.size(), static_cast<size_t>(14));
    // Must coalesce into exactly 2 contiguous runs: [4..15] (len 12) and [20..21] (len 2)!
    ASSERT_EQ(g0.runs.size(), static_cast<size_t>(2));
    ASSERT_EQ(g0.runs[0].cell_start, 4u);
    ASSERT_EQ(g0.runs[0].cell_len, 12u);
    ASSERT_EQ(g0.runs[1].cell_start, 20u);
    ASSERT_EQ(g0.runs[1].cell_len, 2u);
    ASSERT_TRUE((g0.n_sel_aligned % 64u) == 0u && g0.n_sel_aligned >= 14u);

    // Reference ReLU-sum indexer scoring check
    const uint32_t idx_H = 2, idx_D = 4;
    std::vector<float> q_idx = {1, 0, 0, 0,  -1, 0, 0, 0}; // head 0=+1, head 1=-1
    std::vector<float> k_pool = {2, 0, 0, 0,  -3, 0, 0, 0}; // pool 0=+2, pool 1=-3
    std::vector<float> pmask = {0.0f, -1e9f};
    std::vector<float> out_sc(2, 0.0f);
    qsa_indexer_score_ref_f32(q_idx.data(), k_pool.data(), pmask.data(), 1, 2, idx_H, idx_D, out_sc.data());
    // Pool 0: (relu(1*2) + relu(-1*2)) / sqrt(4) = 2 / 2 = 1.0; Pool 1: masked (-inf)
    ASSERT_NEAR(out_sc[0], 1.0f, 1e-6f);
    ASSERT_TRUE(out_sc[1] < -1e8f);
}

// ============================================================================
// 4. PLE Engram Lookup (IQ4_NL Host Lazy) & Dilated Conv1d Layer (1/2/4 cores)
// ============================================================================

TEST_CASE(ple_lookup_and_layer_emit_and_state_continuity) {
    // 1. Host lazy IQ4_NL sparse PLE table lookup
    constexpr uint32_t head_dim = 128;
    constexpr uint32_t n_heads = 16;
    constexpr uint32_t n_rows = 8;
    const size_t row_bytes = (head_dim / 32u) * 18u;
    std::vector<uint8_t> table(n_rows * row_bytes, 0);
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint8_t* rp = table.data() + r * row_bytes;
        for (uint32_t b = 0; b < head_dim / 32u; ++b) {
            uint16_t d = f32_to_f16_bits(0.01f * static_cast<float>(r + 1u));
            std::memcpy(rp + b * 18u, &d, sizeof(d));
            for (uint32_t j = 0; j < 16u; ++j) rp[b * 18u + 2u + j] = 0x98u; // non-zero nibbles
        }
    }
    std::vector<int32_t> ple_rows(2u * n_heads);
    for (uint32_t i = 0; i < ple_rows.size(); ++i) {
        ple_rows[i] = (i == 0) ? -1 : static_cast<int32_t>(i % n_rows); // includes out-of-range sentinel!
    }
    std::vector<uint16_t> out_bf16(2u * n_heads * head_dim, 0x1234u);
    ple_lookup_rows_to_bf16(table.data(), GgmlType::IQ4_NL, n_rows, head_dim, n_heads,
                            ple_rows.data(), 2u, 1.0f, out_bf16.data());
    // Row 0 head 0 had sentinel -1 -> must be zeroed!
    for (uint32_t d = 0; d < head_dim; ++d) {
        ASSERT_EQ(out_bf16[d], 0u);
    }
    // Row 0 head 1 had valid index 1 -> must be non-zero!
    float sum_abs = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        sum_abs += std::fabs(bf16_to_f32(out_bf16[head_dim + d]));
    }
    ASSERT_TRUE(sum_abs > 0.1f);

    // 2. PLE Layer NPU Emitter (M=1 decode single-pass & M=16 prefill 2-pass) across 1/2/4 cores
    for (const auto& topo : all_topologies()) {
        for (uint32_t M : {1u, 16u}) {
            MultiCoreCmdBuffer cmd(topo);
            PleLayerConfig pc;
            pc.M = M;
            pc.hidden_size = 2048;
            pc.hc_mult = 4;
            pc.ple_emb_dim = 2048;
            pc.conv_kernel = 4;
            pc.conv_dilation = 3;
            pc.n_seqs = 1;
            pc.kv_weights_are_bf16 = M != 1;
            if (!pc.kv_weights_are_bf16) pc.key_sym_zp = pc.val_sym_zp = kSymZpQ8_0;
            uint32_t peak = emit_ple_layer_4core(cmd, pc);
            verify_cmd_valid(cmd, peak);
        }
    }

    // 3. PLE CPU FP32 reference: verify causal dilated conv1d prefill(M=5) == 5 sequential decode(M=1) steps!
    const uint32_t H = 8, hc = 2, hc_dim = hc * H, pe = 8, K = 4, dil = 3, hist = (K - 1u) * dil;
    const uint32_t T = 5;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    auto ple_emb = rand_vec(T * pe);
    auto res_init = rand_vec(T * hc_dim);
    auto w_key = rand_vec(hc_dim * pe);
    auto w_val = rand_vec(H * pe);
    std::vector<float> nk(hc_dim, 1.0f), nq(hc_dim, 1.0f), nc(hc_dim, 1.0f);
    auto conv_w = rand_vec(K * hc_dim);

    std::vector<float> state_prefill(hist * hc_dim, 0.0f);
    std::vector<float> out_prefill(T * hc_dim, 0.0f);
    ple_layer_ref_f32(ple_emb.data(), res_init.data(), w_key.data(), w_val.data(),
                      nk.data(), nq.data(), nc.data(), conv_w.data(), state_prefill.data(),
                      T, 1u, H, hc, pe, K, dil, 1e-6f, out_prefill.data());

    std::vector<float> state_dec(hist * hc_dim, 0.0f);
    std::vector<float> out_dec(T * hc_dim, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        ple_layer_ref_f32(ple_emb.data() + t * pe, res_init.data() + t * hc_dim,
                          w_key.data(), w_val.data(), nk.data(), nq.data(), nc.data(),
                          conv_w.data(), state_dec.data(),
                          1u, 1u, H, hc, pe, K, dil, 1e-6f, out_dec.data() + t * hc_dim);
    }
    for (size_t i = 0; i < out_prefill.size(); ++i) {
        ASSERT_NEAR(out_dec[i], out_prefill[i], 1e-5f);
    }
    for (size_t i = 0; i < state_prefill.size(); ++i) {
        ASSERT_NEAR(state_dec[i], state_prefill[i], 1e-5f);
    }
}

// ============================================================================
// 5. Qwen4 GDN sigmoid(z) Gate & Split GQA kv_write_only / skip_kv_write
// ============================================================================

TEST_CASE(qwen4_gdn_sigmoid_and_split_gqa_emit) {
    for (const auto& topo : all_topologies()) {
        // GDN with output_gate_sigmoid = true (Qwen4 GDN vs Qwen3.5/3.6 silu(z))
        for (uint32_t M : {1u, 16u}) {
            MultiCoreCmdBuffer cmd(topo);
            GdnCoreConfig gc;
            gc.M = M;
            gc.num_k_heads = 16;
            gc.num_v_heads = 32;
            gc.head_dim = 128;
            gc.output_gate_sigmoid = true;
            uint32_t peak = emit_gdn_core_4core(cmd, gc);
            verify_cmd_valid(cmd, peak);
        }

        // GQA split: Phase A kv_write_only, Phase B skip_kv_write (for QSA sparse gather!)
        {
            MultiCoreCmdBuffer cmd_w(topo);
            GqaAttentionConfig ac;
            ac.M = 8;
            ac.kv_bucket = 256;
            ac.max_seq = 4096;
            ac.n_heads = 16;
            ac.n_kv_heads = 2;
            ac.head_dim = 256;
            ac.rotary_dim = 64;
            ac.has_qk_norm = true;
            ac.attn_output_gate = true;
            ac.kv_write_only = true;
            uint32_t p1 = emit_gqa_attention_4core(cmd_w, ac);
            verify_cmd_valid(cmd_w, p1);

            MultiCoreCmdBuffer cmd_r(topo);
            ac.kv_write_only = false;
            ac.skip_kv_write = true;
            uint32_t p2 = emit_gqa_attention_4core(cmd_r, ac);
            verify_cmd_valid(cmd_r, p2);
        }
    }
}

TEST_CASE(qsa_packed_pool_updates_preserve_aliases_padding_and_rewrites) {
    // A different dummy id on every step used to force a full repack.
    std::vector<int32_t> cells(2112, 7);
    std::iota(cells.begin(), cells.begin() + 2048, 0);
    auto next = cells;
    std::fill(next.begin() + 2048, next.end(), 17);
    auto span = detail::qsa_pool_update(cells, next, {}, 2112);
    ASSERT_EQ(span.begin, 2048u);
    ASSERT_EQ(span.end, 2112u);
    span = detail::qsa_pool_update(next, next, {17}, 2112);
    ASSERT_EQ(span.begin, 17u);
    ASSERT_EQ(span.end, 2112u);
    span = detail::qsa_pool_update(next, next, {}, 2112);
    ASSERT_EQ(span.begin, span.end);

    // Compare a sequence of incremental writes to rebuilding every row.
    std::mt19937 rng(231);
    std::vector<int32_t> prev;
    std::vector<int> keys(200), packed(256, -1);
    std::iota(keys.begin(), keys.end(), 1);
    for (int it = 0; it < 500; ++it) {
        auto cur = prev;
        if (it % 5 == 0) cur.resize(1 + rng() % 200, 13);
        cur[rng() % cur.size()] = static_cast<int>(rng() % 201) - 1;
        std::vector<int64_t> changed;
        for (int i = 0; i < it % 12; ++i) {
            changed.push_back(rng() % keys.size());
            ++keys[changed.back()];
        }
        if (it % 41 == 0) prev.clear(); // intervening prefill
        const size_t padded = (cur.size() + 63u) / 64u * 64u;
        const auto dirty = detail::qsa_pool_update(prev, cur, changed, padded);
        ASSERT_TRUE(dirty.begin <= dirty.end && dirty.end <= padded);
        auto ref = [&](size_t p) { return p < cur.size() && cur[p] >= 0 ? keys[cur[p]] : 0; };
        for (size_t p = dirty.begin; p < dirty.end; ++p) packed[p] = ref(p);
        for (size_t p = 0; p < padded; ++p) ASSERT_EQ(packed[p], ref(p));
        prev = cur;
    }
}

TEST_CASE(qsa_parallel_groups_match_serial_including_partial_last_group) {
    constexpr uint32_t m = 139, pools = 81, k = 4, cap = 303;
    std::vector<float> scores(m * pools);
    std::vector<int32_t> ids(pools * k), tail(m * (k - 1));
    std::mt19937 rng(192);
    for (auto& v : scores) v = (rng() % 5) ? static_cast<float>(rng() % 7) : -1e9f;
    for (auto& v : ids) v = rng() % (cap + 3);
    for (auto& v : tail) v = rng() % (cap + 3);
    detail::WorkerPool workers;
    for (uint32_t count : {1u, 8u, 32u}) {
        auto ref = qsa_select_top_k_groups(scores.data(), ids.data(), tail.data(), m, pools, k, 80, cap, count);
        auto got = detail::select_qsa_groups(workers, scores.data(), ids.data(), tail.data(),
                                              m, pools, k, 80, cap, count);
        ASSERT_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_EQ(got[i].tok_begin, ref[i].tok_begin);
            ASSERT_EQ(got[i].tok_count, ref[i].tok_count);
            ASSERT_EQ(got[i].n_selected, ref[i].n_selected);
            ASSERT_EQ(got[i].n_sel_aligned, ref[i].n_sel_aligned);
            ASSERT_TRUE(got[i].cells == ref[i].cells);
            ASSERT_TRUE(got[i].local_mask == ref[i].local_mask);
            ASSERT_EQ(got[i].runs.size(), ref[i].runs.size());
            for (size_t j = 0; j < got[i].runs.size(); ++j) {
                ASSERT_EQ(got[i].runs[j].cell_start, ref[i].runs[j].cell_start);
                ASSERT_EQ(got[i].runs[j].cell_len, ref[i].runs[j].cell_len);
                ASSERT_EQ(got[i].runs[j].dst_offset, ref[i].runs[j].dst_offset);
            }
        }
    }
}

TEST_CASE(qsa_sparse_mask_span_bounds_long_context_scratch) {
    // Dense QSA prefill (kv_bucket <= 16384 for M>=64, <= 4096 for M<64) keeps full width.
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 4096u, 2048u, 4u), 4096u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 16384u, 2048u, 4u), 16384u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(32u, 4096u, 2048u, 4u), 4096u);
    // Transitional bucket where worst-case union (16448) >= 3/4 * 20480 (15360) stays full.
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 20480u, 2048u, 4u), 20480u);
    // Long-context sparse QSA prefill (24K..128K) caps at worst-case 8-token union (16448),
    // preventing O(M * 128K) rope_mask_ion bloat on 32GB DDR devices.
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 24576u, 2048u, 4u), 16448u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 65536u, 2048u, 4u), 16448u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 131072u, 2048u, 4u), 16448u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(2048u, 131072u, 2048u, 4u), 16448u);
    // Small-batch (M<=8 -> n_group=1) caps at single-row aligned selection (2112).
    ASSERT_EQ(detail::qsa_sparse_mask_span(4u, 131072u, 2048u, 4u), 2112u);
    // Degenerate inputs preserve full width safely.
    ASSERT_EQ(detail::qsa_sparse_mask_span(0u, 131072u, 2048u, 4u), 131072u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 131072u, 0u, 4u), 131072u);
    ASSERT_EQ(detail::qsa_sparse_mask_span(512u, 131072u, 2048u, 1u), 131072u);

    // Cross-check against actual qsa_select_top_k_groups + batch_qsa_groups on sparse width.
    constexpr uint32_t M = 32u, kpool = 4u, top_k = 128u, n_kv = 8192u, n_pool = n_kv / kpool;
    const uint32_t span = detail::qsa_sparse_mask_span(M, n_kv, top_k, kpool);
    ASSERT_EQ(span, 1088u); // align_up(8 * (128 + 3), 64)
    std::vector<float> scores(static_cast<size_t>(M) * n_pool);
    std::vector<int32_t> pool_idxs(static_cast<size_t>(n_pool) * kpool);
    std::vector<int32_t> tail_idxs(static_cast<size_t>(M) * (kpool - 1u));
    std::mt19937 rng(3934);
    for (auto& v : scores) v = static_cast<float>(rng() % 1000) * 0.01f;
    for (uint32_t p = 0; p < n_pool; ++p)
        for (uint32_t j = 0; j < kpool; ++j)
            pool_idxs[p * kpool + j] = static_cast<int32_t>(p * kpool + j);
    for (auto& v : tail_idxs) v = static_cast<int32_t>(rng() % n_kv);
    auto groups = qsa_select_top_k_groups(scores.data(), pool_idxs.data(), tail_idxs.data(),
                                          M, n_pool, kpool, top_k, n_kv, 8u);
    const auto batches = detail::batch_qsa_groups(groups, n_kv, /*combine=*/true);
    size_t mask_count = 0;
    for (const auto& b : batches) {
        ASSERT_TRUE(b.indexed);
        ASSERT_TRUE(b.width <= span);
        mask_count += static_cast<size_t>(b.count) * b.width * groups[b.first].tok_count;
    }
    ASSERT_TRUE(mask_count <= static_cast<size_t>(M) * span);
}

TEST_CASE(immutable_program_preserves_independent_command_streams) {
    for (const auto& topo : all_topologies()) {
        MultiCoreCmdBuffer cmd(topo);
        GqaAttentionConfig ac;
        ac.M = 8;
        ac.kv_bucket = 2112;
        ac.max_seq = 4096;
        ac.n_heads = 16;
        ac.n_kv_heads = 2;
        ac.head_dim = 256;
        ac.rotary_dim = 64;
        ac.has_qk_norm = true;
        ac.skip_kv_write = true;
        verify_cmd_valid(cmd, emit_gqa_attention_4core(cmd, ac));

        const detail::StaticProgramLayout layout(cmd);
        std::vector<uint8_t> image(layout.bytes, 0xa5);
        layout.copy_to(cmd, image.data());
        const auto& req = layout.request;
        ASSERT_EQ(req.num_cores, cmd.num_cores());
        size_t end = 0;
        for (uint32_t i = 0; i < req.num_cores; ++i) {
            ASSERT_EQ(req.cmd_groups[i].size(), 1u);
            const auto& desc = req.cmd_groups[i][0];
            const auto& core = cmd.core(i);
            ASSERT_EQ(desc.bdc_cmd_bytes, core.bdc_size());
            ASSERT_EQ(desc.gdma_cmd_bytes, core.gdma_size());
            ASSERT_EQ(desc.bdc_cmd_num, static_cast<int32_t>(core.bdc_cmd_count()));
            ASSERT_EQ(desc.gdma_cmd_num, static_cast<int32_t>(core.gdma_cmd_count()));
            auto check = [&](size_t off, const uint8_t* data, size_t len) {
                ASSERT_TRUE(off >= end && off % 4096 == 0 && off + len <= image.size());
                ASSERT_TRUE(!len || std::memcmp(image.data() + off, data, len) == 0);
                end = off + len;
            };
            check(req.bdc_cmd_addrs[i], core.bdc_data(), core.bdc_size());
            check(req.gdma_cmd_addrs[i], core.gdma_data(), core.gdma_size());
        }
    }
}

TEST_CASE(immutable_program_groups_are_contiguous_and_independently_sized) {
    using Groups = std::vector<const MultiCoreCmdBuffer*>;
    auto rejected = [](const Groups& groups) {
        try {
            detail::StaticProgramLayout layout(groups);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    ASSERT_TRUE(rejected({}));
    ASSERT_TRUE(rejected({nullptr}));
    for (const auto& topo : all_topologies()) {
        MultiCoreCmdBuffer a(topo), b(topo);
        GqaAttentionConfig ac;
        ac.M = 8;
        ac.kv_bucket = 320;
        ac.max_seq = 4096;
        ac.n_heads = 16;
        ac.n_kv_heads = 2;
        ac.head_dim = 256;
        ac.rotary_dim = 64;
        ac.has_qk_norm = true;
        ac.skip_kv_write = true;
        verify_cmd_valid(a, emit_gqa_attention_4core(a, ac));
        ac.kv_bucket = 2112;
        verify_cmd_valid(b, emit_gqa_attention_4core(b, ac));
        ASSERT_TRUE(rejected({&a, nullptr}));
        MultiCoreCmdBuffer other(topo.num_cores == 4 ? 2 : 4);
        ASSERT_TRUE(rejected({&a, &other}));
        const Groups groups{&a, &b, &a};
        const detail::StaticProgramLayout layout(groups);
        std::vector<uint8_t> image(layout.bytes, 0xa5);
        layout.copy_to(groups, image.data());
        const auto& r = layout.request;
        size_t end = 0;
        for (uint32_t c = 0; c < r.num_cores; ++c) {
            ASSERT_EQ(r.cmd_groups[c].size(), groups.size());
            for (bool bdc : {true, false}) {
                size_t offset = bdc ? r.bdc_cmd_addrs[c] : r.gdma_cmd_addrs[c];
                ASSERT_TRUE(offset >= end && offset % 4096 == 0);
                for (size_t i = 0; i < groups.size(); ++i) {
                    const auto& core = groups[i]->core(c);
                    const auto& desc = r.cmd_groups[c][i];
                    const auto& data = bdc ? core.bdc_bytes() : core.gdma_bytes();
                    ASSERT_EQ(bdc ? desc.bdc_cmd_bytes : desc.gdma_cmd_bytes, data.size());
                    ASSERT_EQ(bdc ? desc.bdc_cmd_num : desc.gdma_cmd_num,
                              static_cast<int32_t>(bdc ? core.bdc_cmd_count() : core.gdma_cmd_count()));
                    ASSERT_TRUE(offset + data.size() <= image.size());
                    ASSERT_TRUE(std::equal(data.begin(), data.end(), image.begin() + offset));
                    offset += data.size();
                }
                end = offset;
            }
        }
    }
}

TEST_CASE(qsa_sentinel_n_kv_strict_exclusion_and_256b_aligned_sparse_fa) {
    // Regression for Qwen4 cross-request KV residue: llama_memory_hybrid_idx marks absent
    // tail slots and padded pools with sentinel == n_kv (< max_seq). Both sparse group
    // selection and dense QSA mask builders must strictly exclude sentinel == n_kv.
    constexpr uint32_t M = 6;
    constexpr uint32_t kpool = 4;
    constexpr uint32_t n_pool = 4;
    constexpr uint32_t top_k = 8; // 2 pools
    constexpr uint32_t n_kv = 16; // live window [0, 16); sentinel == 16 (< max_seq=64)
    constexpr uint32_t width = 64;

    // 3 live pools covering [0..11] + 1 padded pool filled with sentinel n_kv
    std::vector<int32_t> pool_idxs = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 11,
        int32_t(n_kv), int32_t(n_kv), int32_t(n_kv), int32_t(n_kv),
    };
    // Scores: pools 0..2 visible, pool 3 masked (-1e9)
    std::vector<float> scores(M * n_pool, -1e9f);
    for (uint32_t m = 0; m < M; ++m) {
        scores[m * n_pool + 0] = 3.0f;
        scores[m * n_pool + 1] = 1.0f;
        scores[m * n_pool + 2] = 2.0f;
    }
    // Tail slots: valid cells [12..14] mixed with sentinel == n_kv (16)
    std::vector<int32_t> tail_idxs(M * (kpool - 1u), int32_t(n_kv));
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < (m % kpool); ++j) {
            tail_idxs[m * (kpool - 1u) + j] = int32_t(12u + j);
        }
    }

    auto groups = qsa_select_top_k_groups(
        scores.data(), pool_idxs.data(), tail_idxs.data(),
        M, n_pool, kpool, top_k, /*n_kv_sentinel=*/n_kv, /*n_group=*/2u);
    ASSERT_EQ(groups.size(), size_t(3));
    for (const auto& gs : groups) {
        for (uint32_t cell : gs.cells) {
            ASSERT_TRUE(cell < n_kv);
        }
    }

    // Dense QSA mask must also exclude sentinel == n_kv (< width)
    detail::WorkerPool workers;
    std::vector<float> dmask(M * width, 0.0f);
    detail::qsa_dense_mask(workers, scores.data(), pool_idxs.data(), tail_idxs.data(),
                           M, n_pool, kpool, top_k, /*capacity=*/n_kv, width, dmask.data());
    for (uint32_t m = 0; m < M; ++m) {
        ASSERT_TRUE(dmask[m * width + n_kv] < -1e8f);
        // Pools 0 and 2 ([0..3] and [8..11]) are top-2 -> visible (0.0f)
        for (uint32_t c : {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u}) {
            ASSERT_EQ(dmask[m * width + c], 0.0f);
        }
        // Pool 1 ([4..7]) was not top-2 -> masked
        for (uint32_t c : {4u, 5u, 6u, 7u}) {
            ASSERT_TRUE(dmask[m * width + c] < -1e8f);
        }
    }

    // Regression for TPU coprocessor 256-byte tag-base alignment: sparse QSA FA with rotary_dim=64
    // folds sub-256B remainder (+128B for odd token pos) into offset_rope_cos/sin & q_norm_w.
    for (const auto& topo : all_topologies()) {
        MultiCoreCmdBuffer cmd(topo);
        GqaAttentionConfig ac;
        ac.M = 1;
        ac.kv_bucket = 2112;
        ac.max_seq = 10240;
        ac.n_heads = 16;
        ac.n_kv_heads = 2;
        ac.head_dim = 256;
        ac.rotary_dim = 64;
        ac.has_qk_norm = true;
        ac.attn_output_gate = true;
        ac.skip_kv_write = true;
        ac.offset_q_norm_w = 128u;
        ac.offset_k_norm_w = 128u;
        ac.offset_rope_cos = 128u;
        ac.offset_rope_sin = 4096u + 128u;
        ac.tag_rope_mask = 2u;
        ac.tag_attn_mask = 2u;
        ac.offset_attn_mask = 0u;
        ac.tag_kv_rows = 12u;
        ac.offset_kv_rows = 0u;
        verify_cmd_valid(cmd, emit_gqa_attention_4core(cmd, ac));
    }
}

TEST_CASE(hc_mix_and_combine_fused_124_cores_all_quants) {
    for (const auto& topo : all_topologies()) {
        for (uint32_t M : {1u, 4u, 32u, 512u}) {
            for (uint32_t bits : {4u, 5u, 6u, 8u}) {
                for (bool has_inj : {true, false}) {
                    MultiCoreCmdBuffer cmd(topo);
                    HcMixConfig mc;
                    mc.M = M;
                    mc.hidden_size = 2048;
                    mc.hc_mult = 4;
                    mc.hc_low_rank = 256;
                    mc.group_size = 32;
                    mc.down_bits = bits;
                    mc.up_bits = bits;
                    mc.inject_bits = bits;
                    mc.down_sym_zp = (bits == 8u) ? kSymZpQ8_0 : 0u;
                    mc.up_sym_zp = (bits == 8u) ? kSymZpQ8_0 : 0u;
                    mc.inject_sym_zp = (bits == 8u) ? kSymZpQ8_0 : 0u;
                    mc.has_inject = has_inj;
                    mc.skip_grouped_rmsnorm = has_inj;
                    mc.emit_end_barrier = true;
                    verify_cmd_valid(cmd, emit_hc_mix_4core(cmd, mc));
                }
            }
            for (bool fuse_norm : {true, false}) {
                MultiCoreCmdBuffer cmd(topo);
                HcCombineConfig cc;
                cc.M = M;
                cc.hidden_size = 2048;
                cc.hc_mult = 4;
                cc.fuse_next_rmsnorm = fuse_norm;
                cc.emit_end_barrier = true;
                verify_cmd_valid(cmd, emit_hc_combine_4core(cmd, cc));
            }
        }
    }
}

TEST_CASE(qsa_single_row_selector_matches_group_selector) {
    std::mt19937 rng(2026);
    const uint32_t n_pool = 1024u, kpool = 4u, top_k = 2048u, capacity = 4096u;
    std::vector<float> scores(n_pool);
    std::vector<int32_t> pool_idxs(n_pool * kpool);
    std::vector<int32_t> tail_idxs(kpool - 1u);
    for (uint32_t p = 0; p < n_pool; ++p) {
        scores[p] = (p % 17u == 0u) ? -1e9f : ((p % 11u == 0u) ? -0.0f : static_cast<float>(int32_t(rng() % 50) - 25) * 0.1f);
        for (uint32_t k = 0; k < kpool; ++k) {
            pool_idxs[p * kpool + k] = (k == 3u && p % 19u == 0u) ? int32_t(capacity) : int32_t((p * kpool + k) % capacity);
        }
    }
    tail_idxs = {4093, 4094, int32_t(capacity)};
    const auto ref = qsa_select_top_k_groups(scores.data(), pool_idxs.data(), tail_idxs.data(),
                                             1u, n_pool, kpool, top_k, capacity, 1u);
    std::vector<uint64_t> order;
    std::vector<uint32_t> cells;
    detail::select_qsa_single_row(scores.data(), pool_idxs.data(), tail_idxs.data(),
                                  n_pool, kpool, top_k, capacity, order, cells);
    ASSERT_TRUE(cells == ref[0].cells);
}

TEST_CASE(ple_conv_shadow_checkpoint_roundtrip_and_bounds) {
    // Upstream p_l stores [hist, conv_dim] with hist contiguous per channel;
    // NPU ple_conv_shadow stores [hist, conv_dim] row-major (conv_dim contiguous per tap).
    for (auto [conv_dim, hist] : std::vector<std::pair<uint32_t, uint32_t>>{{64u, 3u}, {128u, 9u}, {8192u, 9u}}) {
        const size_t n = static_cast<size_t>(conv_dim) * hist;
        std::vector<float> upstream(n), shadow(n, -1.0f), restored(n, -2.0f);
        for (uint32_t ch = 0; ch < conv_dim; ++ch) {
            for (uint32_t r = 0; r < hist; ++r) {
                upstream[static_cast<size_t>(ch) * hist + r] =
                    static_cast<float>(r * 10000u + (ch % 997u)) * 0.25f - 17.5f;
            }
        }
        detail::pack_ple_conv_shadow(upstream.data(), conv_dim, hist, shadow.data());
        for (uint32_t r = 0; r < hist; ++r) {
            for (uint32_t ch = 0; ch < conv_dim; ++ch) {
                const float expected = upstream[static_cast<size_t>(ch) * hist + r];
                ASSERT_EQ(shadow[static_cast<size_t>(r) * conv_dim + ch], expected);
            }
        }
        detail::unpack_ple_conv_shadow(shadow.data(), conv_dim, hist, restored.data());
        ASSERT_TRUE(restored == upstream);
    }

    // Invalid zero dims or null pointers must reject cleanly.
    float dummy = 0.0f;
    bool threw = false;
    try { detail::pack_ple_conv_shadow(nullptr, 64u, 9u, &dummy); } catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw);
    threw = false;
    try { detail::pack_ple_conv_shadow(&dummy, 0u, 9u, &dummy); } catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw);
    threw = false;
    try { detail::unpack_ple_conv_shadow(&dummy, 64u, 0u, &dummy); } catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw);
}

TEST_CASE(gdn_wy_scratch_overlap_and_unconditional_refresh) {
    // Verify that in hybrid HC+MoE+GDN layouts, a smaller prefill chunk (M=4 or M=6)
    // extends its combined scratch past a larger chunk's (M=11 or M=13) gdn_wy_const offset,
    // and that stage_gdn_wy_constants always refreshes the WY region after clobber.
    auto total_hc_scratch = [](uint32_t M) {
        const auto neu = plan_neuron_layout(M, 2048u, 512u, 16u, 2u, 256u, true, 16u, 32u, 128u, false);
        const auto moe = plan_moe_scratch_layout(M, 2048u, 512u, 8u, 512u, M >= 8u);
        const uint64_t hc_dim = 4u * 2048u;
        uint64_t cur = 0;
        auto add = [&](size_t b) { cur += align_up_sz(std::max<size_t>(b, 256u), 4096u); };
        add(M * hc_dim * 2u); // hc_res
        add(M * hc_dim * 2u); // hc_xn
        add(M * hc_dim * 2u); // hc_gate
        add(M * 256u * 2u);   // hc_lo
        add(M * 4u * 2u);     // hc_inj
        add(M * 1024u * 2u);  // ple_emb
        if (M > 1u) add((9u + M) * hc_dim * 2u); // ple_cbuf (hist=9)
        add(M * 8u * 256u * 2u); // qsa_qidx
        add(M * 256u * 2u);      // qsa_kraw
        return std::pair<uint64_t, uint64_t>{neu.gdn_wy_const, neu.total_bytes + moe.total_bytes + cur};
    };

    const auto [wy11, end11] = total_hc_scratch(11u);
    const auto [wy4, end4] = total_hc_scratch(4u);
    const auto [wy13, end13] = total_hc_scratch(13u);
    const auto [wy6, end6] = total_hc_scratch(6u);
    (void)wy4;
    ASSERT_TRUE(end4 > wy11);
    ASSERT_TRUE(end6 > wy13);

    std::vector<uint8_t> expected_wy;
    fill_gdn_wy_constants(expected_wy, kGdnWyChunkSize);
    ASSERT_TRUE(!expected_wy.empty());

    std::vector<uint8_t> shared_scratch(static_cast<size_t>(std::max(end11, end13)), 0u);
    std::vector<uint8_t> wy_cache;
    uint32_t upload_calls = 0u;
    auto upload = [&](const void* src, size_t bytes, uint64_t dst_off) {
        ASSERT_TRUE(dst_off <= shared_scratch.size() && bytes <= shared_scratch.size() - dst_off);
        std::memcpy(shared_scratch.data() + dst_off, src, bytes);
        ++upload_calls;
    };

    // 1. First M=11 prefill stages WY constants at wy11.
    detail::stage_gdn_wy_constants(wy_cache, wy11, upload);
    ASSERT_EQ(upload_calls, 1u);
    ASSERT_EQ(std::memcmp(shared_scratch.data() + wy11, expected_wy.data(), expected_wy.size()), 0);

    // 2. Intervening M=4 prefill clobbers [0, end4), overwriting [wy11, wy11 + expected_wy.size()).
    std::fill(shared_scratch.begin(), shared_scratch.begin() + static_cast<ptrdiff_t>(end4), uint8_t{0xA5});
    ASSERT_TRUE(std::memcmp(shared_scratch.data() + wy11, expected_wy.data(), expected_wy.size()) != 0);

    // 3. Second M=11 prefill at the exact same offset MUST refresh WY constants unconditionally.
    detail::stage_gdn_wy_constants(wy_cache, wy11, upload);
    ASSERT_EQ(upload_calls, 2u);
    ASSERT_EQ(std::memcmp(shared_scratch.data() + wy11, expected_wy.data(), expected_wy.size()), 0);
}

TEST_CASE(ddr_bf16_zero_fill_and_qsa_mask_bf16_to_f32_expand_isa_valid) {
    // Verify 4-core DDR BF16 zero-fill (DmaGeneralDesc fill_constant_en=1) and
    // 4-core tiled BF16->FP32 mask expansion (sDMA_tensor + ArEuType::Cast)
    // emit valid hardware descriptors across 1/2/4-core topologies, and verify
    // BF16 QSA mask packing preserves exact visible (0.0f) and masked (<-1e8f) semantics.
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };

    const uint16_t vis_bf16 = f32_to_bf16(0.0f);
    const uint16_t mask_bf16 = f32_to_bf16(-1e9f);
    ASSERT_EQ(vis_bf16, uint16_t(0x0000u));
    ASSERT_EQ(bf16_to_f32(vis_bf16), 0.0f);
    ASSERT_TRUE(bf16_to_f32(mask_bf16) < -9e8f);
    ASSERT_EQ(std::exp(bf16_to_f32(mask_bf16)), 0.0f);

    for (const auto& topo : all_topologies()) {
        MultiCoreCmdBuffer cmd(topo);
        const uint32_t nc = cmd.num_cores();
        const uint32_t n_elems = 2048u * 64u; // 131072 elems

        // 1. Multi-core DDR BF16 zero-fill via DmaGeneralDesc
        const uint32_t q = n_elems / nc;
        const uint32_t rem = n_elems % nc;
        for (uint32_t c = 0; c < nc; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            DmaGeneralDesc dg;
            dg.fill_constant_en = 1;
            dg.constant_value = 0;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.dst_addr = make_tagged_addr(kTagRopeMask, static_cast<uint64_t>(local_elem) * 2ULL);
            cmd.core(c).emit_dma_general(dg);
        }
        cmd.emit_all_cores_barrier(0x18);

        // 2. Multi-core tiled BF16->FP32 cast (rows=64 lanes, cols=tile_blocks)
        const uint32_t total_blocks = n_elems / kNpuNum;
        constexpr uint32_t kMaxTileBlocks = 512u;
        uint32_t peak_lmem = 0u;
        for (uint32_t c = 0; c < nc; ++c) {
            const uint32_t b0 = (total_blocks * c) / nc;
            const uint32_t b1 = (total_blocks * (c + 1u)) / nc;
            auto& st = cmd.core(c);
            for (uint32_t b = b0; b < b1; b += kMaxTileBlocks) {
                const uint32_t cols = std::min(kMaxTileBlocks, b1 - b);
                const uint32_t w_eu_bf16 = align_up(cols, kEuBytes / 2u);
                const uint32_t w_eu_f32 = align_up(cols, kEuBytes / 4u);
                const uint32_t l_bf16 = 0u;
                const uint32_t l_f32 = align_up(w_eu_bf16 * 2u, kEuBytes);
                peak_lmem = std::max(peak_lmem, l_f32 + w_eu_f32 * 4u);
                const uint64_t elem_base = static_cast<uint64_t>(b) * kNpuNum;

                DmaTensorDesc ld;
                ld.stride_enable = 1;
                ld.src_data_format = DmaFormat::Bf16;
                ld.src_nsize = 1; ld.src_csize = kNpuNum; ld.src_hsize = 1; ld.src_wsize = static_cast<uint16_t>(cols);
                ld.src_nstride = kNpuNum * cols; ld.src_cstride = cols; ld.src_hstride = cols; ld.src_wstride = 1;
                ld.dst_nsize = 1; ld.dst_csize = kNpuNum; ld.dst_hsize = 1; ld.dst_wsize = static_cast<uint16_t>(cols);
                ld.dst_nstride = w_eu_bf16; ld.dst_cstride = w_eu_bf16; ld.dst_hstride = w_eu_bf16; ld.dst_wstride = 1;
                ld.src_addr = make_tagged_addr(kTagRopeMask, 65536ULL + elem_base * 2ULL);
                ld.dst_addr = make_lmem_dma_addr(l_bf16);
                st.emit_dma_tensor(ld);

                ArDesc cast;
                cast.tsk_eu_typ = ArEuType::Cast;
                cast.tsk_opd_num = 1;
                cast.opt_res0_prec = TiuPrec::Fp32;
                cast.opt_opd0_prec = TiuPrec::Bf16;
                cast.res0_n = 1; cast.res0_c = kNpuNum; cast.res0_w = static_cast<uint16_t>(cols);
                cast.res0_addr = l_f32;
                cast.opd0_addr = l_bf16;
                st.emit_ar(cast);

                DmaTensorDesc sv;
                sv.stride_enable = 1;
                sv.src_data_format = DmaFormat::Fp32;
                sv.src_nsize = 1; sv.src_csize = kNpuNum; sv.src_hsize = 1; sv.src_wsize = static_cast<uint16_t>(cols);
                sv.src_nstride = w_eu_f32; sv.src_cstride = w_eu_f32; sv.src_hstride = w_eu_f32; sv.src_wstride = 1;
                sv.dst_nsize = 1; sv.dst_csize = kNpuNum; sv.dst_hsize = 1; sv.dst_wsize = static_cast<uint16_t>(cols);
                sv.dst_nstride = kNpuNum * cols; sv.dst_cstride = cols; sv.dst_hstride = cols; sv.dst_wstride = 1;
                sv.src_addr = make_lmem_dma_addr(l_f32);
                sv.dst_addr = make_tagged_addr(kTagRopeMask, elem_base * 4ULL);
                st.emit_dma_tensor(sv);
            }
        }
        cmd.emit_all_cores_barrier(0x19);
        verify_cmd_valid(cmd, peak_lmem);
    }
}

// ============================================================================
// 11. TP=4 HC+PLE+QSA Native C2C Broadcast & 4-Rank Sharded Router Verification
// ============================================================================

TEST_CASE(tp_hc_4rank_native_bcast_and_sharded_router_emit) {
    for (C2cTopologyKind topo : {C2cTopologyKind::QuadSwitch, C2cTopologyKind::QuadCascade}) {
        const bool is_cascade = (topo == C2cTopologyKind::QuadCascade);
        for (uint32_t r = 0; r < 4u; ++r) {
            MultiCoreCmdBuffer cmd(4u, 0u);
            uint16_t msg = 0x18u;
            uint32_t c2c_seq = 0u;

            // 1. Native 4-rank C2C broadcast of hidden + PLE + RoPE/QSA mask+indices (zero DDR zero-fill)
            constexpr uint32_t H = 2048u;
            constexpr uint32_t ple_dim = 2048u;
            constexpr uint32_t rope_bytes = 16384u;
            constexpr uint32_t qsa_bytes = 8704u; // 1088 * (4B mask + 4B indices)
            emit_c2c_broadcast_nchip(cmd, 4u, r, topo, kTagActNeuron, 0ULL, H * 2u, msg, c2c_seq, true);
            emit_c2c_broadcast_nchip(cmd, 4u, r, topo, kTagActNeuron, 65536ULL, ple_dim * 2u, msg, c2c_seq, true);
            emit_c2c_broadcast_nchip(cmd, 4u, r, topo, kTagRopeMask, 0ULL, rope_bytes, msg, c2c_seq, true);
            emit_c2c_broadcast_nchip(cmd, 4u, r, topo, kTagRopeMask, 4096ULL, qsa_bytes, msg, c2c_seq, true);

            HcInitConfig ic;
            ic.M = 1u;
            ic.hidden_size = H;
            ic.hc_mult = 4u;
            ic.tag_input = kTagActNeuron;
            ic.offset_input = 0ULL;
            ic.tag_output = kTagActNeuron;
            ic.offset_output = 131072ULL;
            ic.emit_end_barrier = true;
            ic.barrier_msg_id = msg;
            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
            emit_hc_init_4core(cmd, ic);

            // 2. 4-rank Sharded Router Top-K (E=256 -> 64/rank + emit_c2c_allgather_f32_nchip)
            MoeRouterTopKConfig rt;
            rt.M = 1u;
            rt.hidden_size = H;
            rt.n_experts = 256u;
            rt.top_k = 8u;
            rt.gating_func = MoeGatingFunc::Softmax;
            rt.normalize_weights = true;
            rt.compensated_norm = true;
            rt.tag_input = kTagActNeuron;
            rt.offset_input = 0ULL;
            rt.tag_weight = kTagLayerWeights;
            rt.offset_weight = 0ULL;
            rt.tag_scratch = kTagActNeuron;
            rt.offset_router_scores = 262144ULL;
            rt.offset_top_idx_eu = 278528ULL;
            rt.offset_top_w_eu = 294912ULL;
            rt.router_shard_count = 4u;
            rt.router_shard_rank = r | (is_cascade ? kRouterShardCascadeFlag : 0u);
            rt.router_c2c_seq = &c2c_seq;
            rt.emit_end_barrier = true;
            const uint32_t peak = emit_moe_router_topk_4core(cmd, rt, msg);
            ASSERT_TRUE(peak > 0u && peak <= kLaneSize);

            // Exact CDMA command count:
            //   4 native broadcasts: Switch=2 steps each (80 cmds), Cascade=2 or 3 steps each (80 or 120 cmds)
            //   1 4-rank FP32 AllGather: Switch Ring=3 steps (30 cmds), Cascade=2 or 3 steps (20 or 30 cmds)
            const uint32_t expected_bcast_steps = is_cascade ? ((r == 1u || r == 2u) ? 12u : 8u) : 8u;
            const uint32_t expected_ag_steps = is_cascade ? ((r == 1u || r == 2u) ? 3u : 2u) : 3u;
            ASSERT_EQ(cmd.cdma().cmd_count(), (expected_bcast_steps + expected_ag_steps) * 10u);
            ASSERT_TRUE(msg >= 0x18u && msg < kC2cGdmaBarrierBase);

            verify_cmd_valid(cmd, peak);
        }
    }
}

int main() {
    return test_fw::run_all("test_qwen4_primitives");
}
