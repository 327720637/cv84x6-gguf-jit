#include "../src/half_pair.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/runtime.hpp"
#include "test_framework.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace cv84x6;

namespace {

// Walk raw BDC stream and verify every instruction header & total command count
uint32_t verify_bdc_stream(const std::vector<uint8_t>& buf) {
    ASSERT_EQ(buf.size() % kCmdAlignBytes, 0u);
    size_t off = 0;
    uint32_t count = 0;
    bool saw_end = false;
    while (off + 16 <= buf.size()) {
        uint64_t tsk_typ = read_bits(buf.data() + off, 16, 41, 4);
        uint64_t tsk_eu = read_bits(buf.data() + off, 16, 45, 5);
        uint64_t cmd_short = read_bits(buf.data() + off, 16, 0, 1);
        size_t sz = 0;
        if (tsk_typ == 15) {
            sz = 16; // SYS
            if (tsk_eu == static_cast<uint64_t>(SysEuType::End)) saw_end = true;
        } else if (tsk_typ == 4 && cmd_short == 1) {
            sz = 48; // sRQ_sDQ
        } else if (tsk_typ == 2 && cmd_short == 1) {
            sz = 32; // sMM2
        } else if (tsk_typ == 5 && cmd_short == 1) {
            sz = 32; // sCW_sBC
        } else if (tsk_typ == 3 && cmd_short == 1) {
            sz = 64; // sAR
        } else {
            ASSERT_TRUE(false && "Unexpected BDC opcode in generated stream");
        }
        ASSERT_TRUE(off + sz <= buf.size());
        off += sz;
        count++;
        if (saw_end) break;
    }
    ASSERT_TRUE(saw_end);
    // Remaining trailing bytes must be 0 padding
    for (size_t i = off; i < buf.size(); ++i) {
        ASSERT_EQ(buf[i], 0u);
    }
    return count;
}

// Walk raw GDMA stream and verify every instruction header & total command count
uint32_t verify_gdma_stream(const std::vector<uint8_t>& buf) {
    ASSERT_EQ(buf.size() % kCmdAlignBytes, 0u);
    size_t off = 0;
    uint32_t count = 0;
    bool saw_end = false;
    while (off + 16 <= buf.size()) {
        uint64_t cmd_type = read_bits(buf.data() + off, 16, 32, 5);
        uint64_t sp_func = read_bits(buf.data() + off, 16, 37, 3);
        size_t sz = 0;
        if (cmd_type == 6) {
            sz = 16; // sDMA_sys
            if (sp_func == static_cast<uint64_t>(DmaSysSpFunc::ChainEnd)) saw_end = true;
        } else if (cmd_type == 0 || cmd_type == 1) {
            sz = 96; // DMA_tensor / DMA_matrix
        } else {
            ASSERT_TRUE(false && "Unexpected GDMA cmd_type in generated stream");
        }
        ASSERT_TRUE(off + sz <= buf.size());
        off += sz;
        count++;
        if (saw_end) break;
    }
    ASSERT_TRUE(saw_end);
    for (size_t i = off; i < buf.size(); ++i) {
        ASSERT_EQ(buf[i], 0u);
    }
    return count;
}

void verify_config(const Dq2MatMulConfig& cfg) {
    Dq2MatMulTilingInfo tiling;
    auto t0 = std::chrono::steady_clock::now();
    MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, &tiling);
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0)
                    .count();

    ASSERT_TRUE(tiling.peak_lmem_bytes_per_lane <= kLaneSize);
#if defined(__SANITIZE_ADDRESS__)
    ASSERT_TRUE(us < (cfg.N > 32768u ? 500000.0 : 250000.0)); // Debug + ASan/UBSan (-O0) overhead
#else
    ASSERT_TRUE(us < (cfg.N > 32768u ? 50000.0 : 15000.0));  // Release JIT target
#endif

    uint32_t sum_n = 0;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        sum_n += tiling.core_n_len[c];
        uint32_t bdc_n = verify_bdc_stream(cmd.core(c).bdc_bytes());
        uint32_t gdma_n = verify_gdma_stream(cmd.core(c).gdma_bytes());
        ASSERT_EQ(bdc_n, cmd.core(c).bdc_cmd_count());
        ASSERT_EQ(gdma_n, cmd.core(c).gdma_cmd_count());
    }
    ASSERT_EQ(sum_n, cfg.N);

    // Ensure all 4 roles are tracked in PatchTable
    size_t n_in = 0, n_out = 0, n_w = 0, n_q = 0;
    for (const auto& s : cmd.patch_table()) {
        if (s.role == PatchRole::Input) n_in++;
        if (s.role == PatchRole::Output) n_out++;
        if (s.role == PatchRole::Weight) n_w++;
        if (s.role == PatchRole::ScaleZp) n_q++;
    }
    ASSERT_TRUE(n_in >= kCoreNum);
    ASSERT_TRUE(n_out >= kCoreNum);
    ASSERT_TRUE(n_w >= kCoreNum);
    ASSERT_TRUE(n_q >= kCoreNum);

    // Verify MULTI_FULLNET payload builds cleanly within 8192B TPU coprocessor limit
    MultiFullnetRequest req;
    req.inputs = {
        {0x100000000ULL, make_tagged_addr(cfg.tag_input, 0), cfg.M * cfg.K * 2},
        {0x101000000ULL, make_tagged_addr(cfg.tag_scale_zp, 0), cfg.N * (cfg.K / cfg.group_size) * 4},
        {0x102000000ULL, make_tagged_addr(cfg.tag_weight, 0), cfg.N * (cfg.weight_bits == 4 ? cfg.K / 2 : cfg.K)},
    };
    req.outputs = {
        {0x104000000ULL, make_tagged_addr(cfg.tag_output, 0), cfg.M * cfg.N * 2},
    };
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        req.bdc_cmd_addrs[c] = 0x105000000ULL + c * 0x10000ULL;
        req.gdma_cmd_addrs[c] = 0x105100000ULL + c * 0x10000ULL;
        req.cmd_groups[c] = {{
            static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(cmd.core(c).bdc_bytes().size()),
            static_cast<uint32_t>(cmd.core(c).gdma_bytes().size()),
        }};
    }
    auto payload = build_multi_fullnet_payload(req);
    ASSERT_TRUE(payload.size() > 0 && payload.size() <= kMaxMultiFullnetPayloadBytes);
}

} // namespace


TEST_CASE(vision_binary16_rounding_matches_two_step_conversion) {
    std::vector<uint16_t> src(65539), dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint16_t>(i);
    detail::round_half_weights(src.data(), dst.data(), src.size());
    for (size_t i = 0; i < src.size(); ++i)
        ASSERT_EQ(dst[i], f32_to_bf16(f16_to_f32(src[i])));
}

TEST_CASE(binary16_embedding_weights_reconstruct_exactly_including_subnormals) {
    uint16_t dst[2];
    for (uint32_t i = 0; i <= UINT16_MAX; ++i) {
        const uint16_t src = static_cast<uint16_t>(i);
        if ((i & 0x7c00u) == 0x7c00u) {
            bool rejected = false;
            try { detail::split_half_row(&src, dst, 1); }
            catch (const std::domain_error&) { rejected = true; }
            ASSERT_TRUE(rejected);
        } else {
            detail::split_half_row(&src, dst, 1);
            ASSERT_EQ(bf16_to_f32(dst[0]) + bf16_to_f32(dst[1]), f16_to_f32(src));
        }
    }
    for (auto m : {1u, 9u, 19u, 227u, 512u}) {
        for (auto k : {1024u, 2048u, 3072u, 4096u}) {
            Bf16MatMulConfig cfg;
            cfg.M = m;
            cfg.N = 1024;
            cfg.K = 2 * k;
            cfg.repeat_input = true;
            MultiCoreCmdBuffer cmd(4);
            ASSERT_TRUE(emit_bf16_matmul_4core(cmd, cfg) <= kLaneSize);
        }
    }
}

TEST_CASE(test_qwen3_06b_and_large_shapes_w4_g32) {
    struct Shape { uint32_t K, N; };
    const Shape shapes[] = {
        {1024, 2048},   // attn_q
        {1024, 1024},   // attn_k / attn_v
        {2048, 1024},   // attn_output
        {1024, 3072},   // ffn_gate / ffn_up
        {3072, 1024},   // ffn_down
        {4096, 4096},   // large 4K
        {4096, 12288},  // large 4K x 12K
        {12288, 4096},  // large 12K x 4K
    };
    for (const auto& s : shapes) {
        for (uint32_t M : {1u, 16u, 32u, 64u}) {
            Dq2MatMulConfig cfg;
            cfg.M = M;
            cfg.K = s.K;
            cfg.N = s.N;
            cfg.group_size = 32;
            cfg.weight_bits = 4;
            verify_config(cfg);
        }
    }
}

TEST_CASE(test_w8_g32_q6k_shapes) {
    struct Shape { uint32_t K, N; };
    const Shape shapes[] = {
        {1024, 1024},
        {3072, 1024},
        {2048, 1024},
        {4096, 4096},
    };
    for (const auto& s : shapes) {
        for (uint32_t M : {1u, 16u, 64u}) {
            Dq2MatMulConfig cfg;
            cfg.M = M;
            cfg.K = s.K;
            cfg.N = s.N;
            cfg.group_size = 32;
            cfg.weight_bits = 8;
            verify_config(cfg);
        }
    }
}

TEST_CASE(test_multi_k_tiling_and_unaligned_shapes) {
    // Forced multi-K-tiling for both M=1 and M=64
    for (uint32_t M : {1u, 64u}) {
        Dq2MatMulConfig cfg;
        cfg.M = M;
        cfg.K = 2048;
        cfg.N = 1024;
        cfg.force_tk = 512;
        verify_config(cfg);
    }

    // Odd M and unaligned N
    Dq2MatMulConfig odd;
    odd.M = 7;
    odd.K = 256;
    odd.N = 100;
    verify_config(odd);
}

TEST_CASE(test_patch_table_layer_weight_swap) {
    Dq2MatMulConfig cfg;
    cfg.M = 1;
    cfg.K = 1024;
    cfg.N = 2048;
    cfg.tag_weight = 7;
    cfg.tag_scale_zp = 6;

    MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg);

    // Snapshot original GDMA buffers
    std::array<std::vector<uint8_t>, kCoreNum> orig;
    for (uint32_t c = 0; c < kCoreNum; ++c) orig[c] = cmd.core(c).gdma_bytes();

    // Swap weights to layer 1 offsets inside slab (delta = +0x100000 for Weight, +0x20000 for ScaleZp)
    auto t0 = std::chrono::steady_clock::now();
    size_t pw = cmd.patch_addresses(PatchRole::Weight, 7, 0x100000ULL);
    size_t pq = cmd.patch_addresses(PatchRole::ScaleZp, 6, 0x20000ULL);
    double patch_us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    ASSERT_TRUE(pw > 0 && pq > 0);
    ASSERT_TRUE(patch_us < 1000.0);

    for (const auto& s : cmd.patch_table()) {
        uint64_t addr = cmd.read_patched_addr(s);
        if (s.role == PatchRole::Weight) {
            ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + 0x100000ULL);
        } else if (s.role == PatchRole::ScaleZp) {
            ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + 0x20000ULL);
        } else {
            ASSERT_EQ(addr, s.base_addr45);
        }
    }

    // Patch back to delta 0 -> must restore original GDMA bytes BIT-FOR-BIT!
    cmd.patch_addresses(PatchRole::Weight, 7, 0);
    cmd.patch_addresses(PatchRole::ScaleZp, 6, 0);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(cmd.core(c).gdma_bytes() == orig[c]);
    }
}

TEST_CASE(test_high_planes_are_masked_in_one_pass) {
    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t k : {256u, 2048u, 9216u}) {
            CoreCmdStream st;
            emit_dequant_weight_tile_lmem(st, 16, k, 32, bits, false,
                                          0, 8192, 16384, 32768, 65536);
            // Low split, high slices, one common mask and OR, then DQ2
            // (Q5_K) or signed offset, BF16 cast and scale (Q6_K).
            ASSERT_EQ(st.bdc_cmd_count(), bits == 5 ? 13u : 11u);
            ASSERT_EQ(st.gdma_cmd_count(), 0u);
        }
    }
}

TEST_CASE(test_w5_and_w6_compact_split_plane_jit_and_patching) {
    struct Shape { uint32_t K, N, bits; };
    const Shape shapes[] = {
        {2560, 8192, 5},    // Qwen3.5 GDN attn_qkv (Q5_K)
        {4096, 2560, 5},    // Qwen3.5 GDN ssm_out (Q5_K)
        {9216, 2560, 6},    // Qwen3.5 ffn_down (Q6_K)
        {2560, 1024, 6},    // Qwen3.5 FA attn_v (Q6_K)
        {2560, 248320, 6},  // Qwen3.5 lm_head (Q6_K)
    };
    for (const auto& s : shapes) {
        std::vector<uint32_t> ms = (s.N > 100000u) ? std::vector<uint32_t>{1u}
                                                   : std::vector<uint32_t>{1u, 64u, 256u, 512u};
        for (uint32_t M : ms) {
            Dq2MatMulConfig cfg;
            cfg.M = M;
            cfg.K = s.K;
            cfg.N = s.N;
            cfg.group_size = 32;
            cfg.weight_bits = s.bits;
            verify_config(cfg);
        }
    }

    // Multi-K forced tiling + PatchTable Plane 0 & Plane 1 offset verification + rollback
    for (uint32_t bits : {5u, 6u}) {
        Dq2MatMulConfig cfg;
        cfg.M = 64;
        cfg.K = 2048;
        cfg.N = 1024;
        cfg.group_size = 32;
        cfg.weight_bits = bits;
        cfg.force_tk = 512;
        cfg.tag_weight = 7;
        cfg.tag_scale_zp = 6;
        MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg);

        std::array<std::vector<uint8_t>, kCoreNum> orig;
        for (uint32_t c = 0; c < kCoreNum; ++c) orig[c] = cmd.core(c).gdma_bytes();

        // Both Plane 0 (< N*K/2) and Plane 1 (>= N*K/2) must appear as PatchRole::Weight slots!
        const uint64_t plane1_off = static_cast<uint64_t>(cfg.N) * (cfg.K / 2u);
        size_t p0_cnt = 0, p1_cnt = 0;
        for (const auto& sl : cmd.patch_table()) {
            if (sl.role == PatchRole::Weight) {
                uint64_t rel = extract_offset(sl.base_addr45);
                if (rel < plane1_off) p0_cnt++;
                else p1_cnt++;
            }
        }
        ASSERT_TRUE(p0_cnt >= kCoreNum);
        ASSERT_EQ(p0_cnt, p1_cnt);

        size_t pw = cmd.patch_addresses(PatchRole::Weight, 7, 0x200000ULL);
        ASSERT_EQ(pw, p0_cnt + p1_cnt);
        for (const auto& sl : cmd.patch_table()) {
            if (sl.role == PatchRole::Weight) {
                ASSERT_EQ(extract_offset(cmd.read_patched_addr(sl)),
                          extract_offset(sl.base_addr45) + 0x200000ULL);
            }
        }
        cmd.patch_addresses(PatchRole::Weight, 7, 0);
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).gdma_bytes() == orig[c]);
        }
    }

    // Sub-superblock K % 128 == 0 (TP=4 ffn_exp=512 -> K/4=128) must succeed for both W5 and W6!
    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t K : {128u, 256u, 384u, 512u}) {
            for (uint32_t M : {1u, 16u, 64u}) {
                Dq2MatMulConfig cfg;
                cfg.M = M;
                cfg.K = K;
                cfg.N = 2048u;
                cfg.group_size = 32u;
                cfg.weight_bits = bits;
                verify_config(cfg);
            }
        }
    }

    // W5 Block32 supports any K % 32 == 0 (e.g. K=64, K=704 with optional 2B sym scale)
    for (uint32_t K : {64u, 352u, 704u}) {
        for (uint16_t zp : {uint16_t(0u), kSymZpQ5_0}) {
            for (uint32_t M : {1u, 8u, 32u}) {
                Dq2MatMulConfig cfg;
                cfg.M = M;
                cfg.K = K;
                cfg.N = 256u;
                cfg.group_size = 32u;
                cfg.weight_bits = 5u;
                cfg.sym_zp_bf16 = zp;
                verify_config(cfg);
            }
        }
    }

    // Reject K not divisible by 128 for W6, or K not divisible by 32 for W5
    {
        bool threw_w6 = false;
        try {
            Dq2MatMulConfig bad;
            bad.M = 1; bad.K = 64; bad.N = 256; bad.weight_bits = 6u;
            (void)plan_dq2_matmul_tiling(bad);
        } catch (const std::invalid_argument&) {
            threw_w6 = true;
        }
        ASSERT_TRUE(threw_w6);

        bool threw_w5 = false;
        try {
            Dq2MatMulConfig bad;
            bad.M = 1; bad.K = 48; bad.N = 256; bad.weight_bits = 5u;
            (void)plan_dq2_matmul_tiling(bad);
        } catch (const std::invalid_argument&) {
            threw_w5 = true;
        }
        ASSERT_TRUE(threw_w5);
    }
}

TEST_CASE(test_small_batch_transposed_smm2_sweep) {
    // 1. Single matmul sweep: M in {1,2,3,4,5,7,8,12,16}, W4/W5/W6/W8, odd/even N, multi-K-tile
    const uint32_t ms[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 12u, 16u};
    const uint32_t bits_list[] = {4u, 5u, 6u, 8u};
    const uint32_t ns[] = {256u, 320u, 2560u, 9216u};

    for (uint32_t bits : bits_list) {
        for (uint32_t M : ms) {
            for (uint32_t N : ns) {
                Dq2MatMulConfig cfg;
                cfg.M = M;
                cfg.K = 2560;
                cfg.N = N;
                cfg.group_size = 32;
                cfg.weight_bits = bits;
                auto plan = plan_dq2_matmul_tiling(cfg);
                ASSERT_TRUE(plan.use_decode_transpose_path);
                ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
                verify_config(cfg);
            }
        }
        // Forced multi-K-tile with transposed small-batch path (e.g. K=9216 ffn_down, force_tk=512)
        for (uint32_t M : {1u, 3u, 8u, 16u}) {
            Dq2MatMulConfig cfg;
            cfg.M = M;
            cfg.K = 2048;
            cfg.N = 1024;
            cfg.group_size = 32;
            cfg.weight_bits = bits;
            cfg.force_tk = 512;
            auto plan = plan_dq2_matmul_tiling(cfg);
            ASSERT_TRUE(plan.use_decode_transpose_path);
            ASSERT_TRUE(plan.tk < cfg.K);
            ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
            verify_config(cfg);
        }
    }

    // M=17 must switch cleanly off decode_transpose_path to standard prefill tiling
    {
        Dq2MatMulConfig cfg17;
        cfg17.M = 17;
        cfg17.K = 2560;
        cfg17.N = 2560;
        cfg17.group_size = 32;
        cfg17.weight_bits = 4;
        auto plan17 = plan_dq2_matmul_tiling(cfg17);
        ASSERT_TRUE(!plan17.use_decode_transpose_path);
        ASSERT_TRUE(plan17.peak_lmem_bytes_per_lane <= kLaneSize);
        verify_config(cfg17);
    }

    // 2. Multi-matmul (shared X) & Fused SwiGLU & BF16 matmul across M in {1,2,4,7,8,16}
    for (uint32_t M : {1u, 2u, 4u, 7u, 8u, 16u}) {
        {
            MultiCoreCmdBuffer cmd;
            Dq2MultiMatMulConfig mc;
            mc.M = M;
            mc.K = 2560;
            Dq2MultiProjSpec t0; t0.N = 8192; t0.group_size = 32; t0.weight_bits = 5; t0.offset_output = 0x0;
            Dq2MultiProjSpec t1; t1.N = 4096; t1.group_size = 32; t1.weight_bits = 4; t1.offset_output = 0x100000;
            mc.projs = {t0, t1};
            uint32_t peak = emit_dq2_multi_matmul_4core(cmd, mc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
            }
        }
        {
            MultiCoreCmdBuffer cmd;
            Dq2FusedSwiGluConfig sc;
            sc.M = M;
            sc.K = 2560;
            sc.N = 9216;
            sc.group_size = 32;
            sc.gate_bits = 4;
            sc.up_bits = 4;
            uint32_t peak = emit_dq2_fused_swiglu_4core(cmd, sc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
            }
        }
        {
            MultiCoreCmdBuffer cmd;
            Bf16MatMulConfig bc;
            bc.M = M;
            bc.K = 1024;
            bc.N = 3072;
            uint32_t peak = emit_bf16_matmul_4core(cmd, bc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
            }
        }
    }
}

TEST_CASE(test_short_k_prefill_widens_only_the_output_stripe) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t bits : {4u, 5u, 6u, 8u}) {
            for (uint32_t k : {512u, 1024u}) {
                Dq2MatMulConfig cfg;
                cfg.M = 64;
                cfg.K = k;
                cfg.N = nc * 512;
                cfg.weight_bits = bits;
                auto plan = plan_dq2_matmul_tiling(cfg, nc);
                ASSERT_EQ(plan.tn, k == 512u ? 256u : 160u);
                ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
                cfg.force_tn = 128;
                auto forced = plan_dq2_matmul_tiling(cfg, nc);
                ASSERT_EQ(forced.tn, 128u);
                ASSERT_EQ(plan.tm, forced.tm);
                ASSERT_EQ(plan.tk, forced.tk);
            }
        }
    }
}

TEST_CASE(test_parallel_requests_keep_their_reduction_order) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t k : {4096u, 9216u, 12288u}) {
            for (uint32_t rows : {8u, 64u, 128u, 256u}) {
                Dq2MatMulConfig cfg;
                cfg.M = rows;
                cfg.N = 2048;
                cfg.K = k;
                const auto ref = plan_dq2_matmul_tiling(cfg, nc);
                cfg.rows_per_sequence = rows;
                for (uint32_t count : {2u, 5u, 7u, 8u}) {
                    cfg.M = count * rows;
                    auto plan = plan_dq2_matmul_tiling(cfg, nc);
                    ASSERT_EQ(plan.tk, ref.tk);
                    ASSERT_EQ(plan.use_k_outer_resident_y, ref.use_k_outer_resident_y);
                    ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
                }
            }
        }
    }
}

TEST_CASE(resident_y_joins_independent_rows_without_changing_the_k_reduction) {
    for (auto bits : {4u, 5u, 6u, 8u}) {
        for (auto rows : {37u, 64u, 96u, 128u}) {
            Dq2MatMulConfig cfg;
            cfg.K = 17408;
            cfg.N = 5120;
            cfg.weight_bits = bits;
            cfg.M = rows;
            const auto serial = plan_dq2_matmul_tiling(cfg, 4);
            cfg.rows_per_sequence = rows;
            cfg.M *= rows == 37 ? 7 : 8;
            const auto batch = plan_dq2_matmul_tiling(cfg, 4);
            ASSERT_EQ(batch.tk, serial.tk);
            ASSERT_EQ(batch.use_k_outer_resident_y, serial.use_k_outer_resident_y);
            ASSERT_TRUE(batch.peak_lmem_bytes_per_lane <= kLaneSize);
            if (rows == 64 && bits != 4) {
                ASSERT_EQ(serial.tm, 64u);
                ASSERT_EQ(batch.tm, 128u);
                ASSERT_EQ(batch.tk, 8704u);
                ASSERT_EQ(batch.tn, 32u);
            }
        }
    }
}

TEST_CASE(split_low_reuse_keeps_partial_sums_and_forced_tiles) {
    Dq2MatMulConfig cfg;
    cfg.K = 17408;
    cfg.N = 5120;
    cfg.weight_bits = 6;
    // Reclaiming the low plane during K selection would fit a single
    // unrounded MM here and change the result for a seven-stream tail.
    for (const auto rows : {37u, 259u}) {
        cfg.M = rows;
        cfg.rows_per_sequence = rows == 37 ? 0 : 37;
        const auto t = plan_dq2_matmul_tiling(cfg, 4);
        ASSERT_EQ(t.tk, 8704u);
        ASSERT_TRUE(t.use_k_outer_resident_y);
    }
    cfg.rows_per_sequence = 0;
    for (auto bits : {5u, 6u}) {
        cfg.weight_bits = bits;
        for (auto m : {1u, 8u, 512u}) {
            cfg.M = m;
            cfg.force_tn = 0;
            const auto t = plan_dq2_matmul_tiling(cfg, 4);
            ASSERT_TRUE(t.reuse_split_low);
            ASSERT_EQ(t.tn, 48u);
            ASSERT_EQ(t.tk, m == 512 ? 2304u : cfg.K);
            ASSERT_TRUE(t.peak_lmem_bytes_per_lane <= kLaneSize);
            for (auto nc : {1u, 2u}) ASSERT_TRUE(!plan_dq2_matmul_tiling(cfg, nc).reuse_split_low);
            cfg.force_tn = 32;
            const auto forced = plan_dq2_matmul_tiling(cfg, 4);
            ASSERT_EQ(forced.tn, 32u);
            ASSERT_EQ(forced.tk, t.tk);
            ASSERT_TRUE(!forced.reuse_split_low);
        }
    }
}

TEST_CASE(test_wide_prefill_stripes_preserve_k_partition) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t bits : {4u, 5u, 6u, 8u}) {
            for (uint32_t k : {512u, 1024u, 2048u, 2560u, 4096u}) {
                Dq2MatMulConfig cfg;
                cfg.M = 64;
                cfg.K = k;
                cfg.N = nc * 2048u;
                cfg.weight_bits = bits;
                auto plan = plan_dq2_matmul_tiling(cfg, nc);
                ASSERT_EQ(plan.tm, cfg.M);
                ASSERT_EQ(plan.tk, cfg.K);
                ASSERT_TRUE(plan.tn >= 128u && plan.tn <= 768u);
                if (k <= 1024u) {
                    ASSERT_EQ(plan.tn, nc == 4 ? 768u : (k == 512 ? 256u : 160u));
                }
                ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
                cfg.force_tn = 128;
                auto forced = plan_dq2_matmul_tiling(cfg, nc);
                ASSERT_EQ(forced.tn, 128u);
                ASSERT_EQ(plan.tm, forced.tm);
                ASSERT_EQ(plan.tk, forced.tk);
            }
        }
    }
}

TEST_CASE(test_bf16_epilogue_odd_rows_and_batched_images) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t m : {1u, 97u, 577u, 784u}) {
            for (auto act : {MatMulPostAct::None, MatMulPostAct::GeluErf, MatMulPostAct::GeluTanh}) {
                Bf16MatMulConfig cfg;
                cfg.M = m;
                cfg.rows_per_item = m == 784u ? 196u : 0u;
                cfg.K = 1024;
                cfg.N = 1152;
                cfg.has_bias = true;
                cfg.fuse_residual = true;
                cfg.post_act = act;
                cfg.offset_bias = uint64_t(cfg.N) * cfg.K * 2;
                cfg.offset_residual = uint64_t(m) * cfg.K * 2;
                cfg.offset_output = cfg.offset_residual + uint64_t(m) * cfg.N * 2;
                MultiCoreCmdBuffer cmd(nc);
                const uint32_t peak = emit_bf16_matmul_4core(cmd, cfg);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                }
            }
        }
    }
}

TEST_CASE(test_ncore_matmul_1_2_4_cores) {
    struct Shape { uint32_t K, N, bits; };
    const Shape shapes[] = {
        {2560, 2560, 4},
        {2560, 9216, 4},
        {9216, 2560, 6},
        {2560, 8192, 5},
        {2560, 100, 8},
        {2560, 248320, 6},
    };
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (const auto& s : shapes) {
            std::vector<uint32_t> ms = (s.N > 100000u)
                                           ? std::vector<uint32_t>{1u}
                                           : std::vector<uint32_t>{1u, 4u, 64u, 512u};
            for (uint32_t M : ms) {
                Dq2MatMulConfig cfg;
                cfg.M = M;
                cfg.K = s.K;
                cfg.N = s.N;
                cfg.group_size = 32;
                cfg.weight_bits = s.bits;
                Dq2MatMulTilingInfo plan;
                MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, &plan, nc);
                ASSERT_EQ(cmd.num_cores(), nc);
                ASSERT_TRUE(plan.peak_lmem_bytes_per_lane > 0 &&
                            plan.peak_lmem_bytes_per_lane <= kLaneSize);
                uint32_t sum_n = 0;
                for (uint32_t c = 0; c < nc; ++c) {
                    sum_n += plan.core_n_len[c];
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
                    ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
                    ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
                }
                ASSERT_EQ(sum_n, s.N);
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(plan.core_n_len[c], 0u);
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
        }

        // Multi-matmul, Fused SwiGLU, and BF16 MatMul on 1/2/4 cores
        for (uint32_t M : {1u, 8u, 64u}) {
            {
                MultiCoreCmdBuffer cmd(nc);
                Dq2MultiMatMulConfig mc;
                mc.M = M; mc.K = 2560;
                Dq2MultiProjSpec t0; t0.N = 8192; t0.group_size = 32; t0.weight_bits = 5; t0.offset_output = 0x0;
                Dq2MultiProjSpec t1; t1.N = 4096; t1.group_size = 32; t1.weight_bits = 4; t1.offset_output = 0x100000;
                mc.projs = {t0, t1};
                uint32_t peak = emit_dq2_multi_matmul_4core(cmd, mc);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
                }
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
            {
                MultiCoreCmdBuffer cmd(nc);
                Dq2FusedSwiGluConfig sc;
                sc.M = M; sc.K = 2560; sc.N = 9216;
                sc.group_size = 32; sc.gate_bits = 4; sc.up_bits = 4;
                uint32_t peak = emit_dq2_fused_swiglu_4core(cmd, sc);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
                }
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
            {
                MultiCoreCmdBuffer cmd(nc);
                Bf16MatMulConfig bc;
                bc.M = M; bc.K = 1024; bc.N = 3072;
                uint32_t peak = emit_bf16_matmul_4core(cmd, bc);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
                }
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
        }
    }
}

TEST_CASE(test_sym_scale_2b_and_per_core_sliced_jit) {
    // Test 2B symmetric scale LMEM expansion across AlignEu (ng%16==0: K=512, 2048)
    // and UserStride (ng%16!=0: K=256 -> ng=8) for W4 (Q4_0) and W8 (Q8_0), 1/2/4 cores.
    struct Case { uint32_t M, K, N, bits; uint16_t zp; };
    const Case cases[] = {
        {1,  256,  512, 4, kSymZpQ4_0},
        {1,  512,  512, 4, kSymZpQ4_0},
        {1, 2048, 2048, 4, kSymZpQ4_0},
        {8, 2048, 2048, 8, kSymZpQ8_0},
        {64, 512, 2048, 4, kSymZpQ4_0},
        {64, 256, 1024, 8, kSymZpQ8_0},
    };
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (const auto& c : cases) {
            MultiCoreCmdBuffer cmd(nc);
            Dq2MatMulConfig cfg;
            cfg.M = c.M; cfg.K = c.K; cfg.N = c.N;
            cfg.group_size = 32;
            cfg.weight_bits = c.bits;
            cfg.sym_zp_bf16 = c.zp;
            auto plan = plan_dq2_matmul_tiling(cfg, nc);
            if (c.K <= 512) ASSERT_TRUE(plan.preload_all_scale_zp);
            if (plan.preload_all_scale_zp) {
                ASSERT_EQ(plan.tk, cfg.K);
                ASSERT_EQ(plan.tm, cfg.M);
            }
            ASSERT_TRUE(plan.peak_lmem_bytes_per_lane <= kLaneSize);
            emit_dq2_matmul_4core(cmd, cfg);
            cmd.finalize();
            for (uint32_t core = 0; core < nc; ++core) {
                ASSERT_TRUE(cmd.core(core).bdc_cmd_count() > 0);
                ASSERT_TRUE(cmd.core(core).gdma_cmd_count() > 0);
            }
            for (uint32_t core = nc; core < kCoreNum; ++core) {
                ASSERT_EQ(cmd.core(core).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(core).gdma_cmd_count(), 0u);
            }
        }
        // Per-core sliced weight addressing + Fused SwiGLU with 2B sym scale
        {
            MultiCoreCmdBuffer cmd(nc);
            Dq2FusedSwiGluConfig sc;
            sc.M = 16; sc.K = 2048; sc.N = 512;
            sc.group_size = 32; sc.gate_bits = 4; sc.up_bits = 4;
            sc.gate_sym_zp_bf16 = kSymZpQ4_0;
            sc.up_sym_zp_bf16 = kSymZpQ4_0;
            sc.weight_per_core_sliced = true;
            sc.out_n_stride = 512;
            sc.out_n_offset = 0;
            uint32_t peak = emit_dq2_fused_swiglu_4core(cmd, sc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t core = 0; core < nc; ++core) {
                ASSERT_TRUE(cmd.core(core).bdc_cmd_count() > 0);
            }
        }
    }
}

TEST_CASE(swiglu_prefill_scratch_and_tail_rows) {
    for (uint32_t cores : {1u, 2u, 4u}) {
        for (uint32_t rows : {17u, 127u, 319u, 512u, 601u}) {
            Dq2FusedSwiGluConfig cfg;
            cfg.M = rows;
            cfg.K = 2560;
            cfg.N = 1152;
            cfg.gate_bits = 4;
            cfg.up_bits = 6;
            MultiCoreCmdBuffer cmd(cores);
            const auto peak = emit_dq2_fused_swiglu_4core(cmd, cfg);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < cores; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
            }
        }
    }
}

TEST_CASE(unaligned_n_tail_dq2_bf16_and_bias_1_2_4_cores) {
    for (uint32_t N : {190u, 270u}) {
        for (uint32_t nc : {1u, 2u, 4u}) {
            for (uint32_t M : {1u, 4u, 32u}) {
                for (uint32_t bits : {4u, 5u, 6u, 8u}) {
                    Dq2MatMulConfig cfg;
                    cfg.M = M;
                    cfg.K = 256;
                    cfg.N = N;
                    cfg.group_size = 32;
                    cfg.weight_bits = bits;
                    cfg.sym_zp_bf16 = (bits == 4u) ? 0x4100u : ((bits == 8u) ? 0x4300u : 0u);
                    MultiCoreCmdBuffer cmd(nc);
                    auto info = emit_dq2_matmul_4core(cmd, cfg);
                    uint32_t sum_n = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_EQ(info.core_n_start[c], sum_n);
                        if (c + 1u < nc) {
                            ASSERT_EQ(info.core_n_len[c] % kNpuNum, 0u);
                        }
                        sum_n += info.core_n_len[c];
                    }
                    ASSERT_EQ(sum_n, N);
                    cmd.finalize();
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                        ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
                        ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
                    }
                    for (uint32_t c = nc; c < kCoreNum; ++c) {
                        ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                        ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                    }
                }
                // BF16 dense matmul with unaligned N
                {
                    Bf16MatMulConfig bcfg;
                    bcfg.M = M;
                    bcfg.K = 256;
                    bcfg.N = N;
                    bcfg.has_bias = true;
                    MultiCoreCmdBuffer cmd(nc);
                    uint32_t peak = emit_bf16_matmul_4core(cmd, bcfg);
                    ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                    cmd.finalize();
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                    }
                }
                // BiasAdd with unaligned N
                {
                    BiasAddConfig acfg;
                    acfg.M = M;
                    acfg.N = N;
                    MultiCoreCmdBuffer cmd(nc);
                    uint32_t peak = emit_bias_add_4core(cmd, acfg);
                    ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                    cmd.finalize();
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                    }
                }
            }
        }
    }
}

TEST_CASE(fused_geglu_and_bf16_out_clamp) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (GluAct act : {GluAct::GeluTanh, GluAct::GeluErf}) {
            for (uint32_t M : {1u, 4u, 16u}) {
                Dq2FusedSwiGluConfig cfg;
                cfg.M = M;
                cfg.K = 256;
                cfg.N = 512;
                cfg.group_size = 32;
                cfg.gate_bits = 4;
                cfg.up_bits = 4;
                cfg.act = act;
                MultiCoreCmdBuffer cmd(nc);
                uint32_t peak = emit_dq2_fused_swiglu_4core(cmd, cfg);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                    ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
                    ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
                }
            }
        }
        for (uint32_t M : {1u, 16u}) {
            Bf16MatMulConfig bcfg;
            bcfg.M = M;
            bcfg.K = 256;
            bcfg.N = 256;
            bcfg.has_out_clamp = true;
            bcfg.out_clamp_min = -6.0f;
            bcfg.out_clamp_max = 6.0f;
            MultiCoreCmdBuffer cmd(nc);
            uint32_t peak = emit_bf16_matmul_4core(cmd, bcfg);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
            }
        }
    }
}

int main() {
    return test_fw::run_all("test_jit_matmul");
}
