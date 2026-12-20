#include "test_framework.hpp"

#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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
            pc.kv_weights_are_bf16 = true;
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

int main() {
    return test_fw::run_all("test_qwen4_primitives");
}
