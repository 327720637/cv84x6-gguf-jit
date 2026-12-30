#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"
#include "cv84x6/vision.hpp"
#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/jit_mtp.hpp"
#endif

#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

// Deterministic SplitMix64 PRNG for reproducible fuzzing across platforms/compilers
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t uniform_u32(uint32_t lo, uint32_t hi) {
        return lo + static_cast<uint32_t>(next_u64() % (hi - lo + 1u));
    }
    float uniform_f32(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<uint16_t> f32_vec_to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

std::vector<float> make_rand_f32(DetRng& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f32(lo, hi);
    return v;
}

// Build a synthetic Dq2PackedWeight of any bit width (4, 5, 6, 8) and optional 2B symmetric scale
Dq2PackedWeight make_rand_dq2_weight(DetRng& rng, uint32_t N, uint32_t K,
                                     uint32_t bits, uint32_t gsize, uint16_t sym_zp = 0) {
    Dq2PackedWeight p;
    p.N = N;
    p.K = K;
    p.group_size = gsize;
    p.weight_bits = bits;
    p.weight_signed = false;
    p.sym_zp_bf16 = sym_zp;

    const uint32_t ng = K / gsize;
    if (bits == 4u) {
        p.weights.resize(static_cast<size_t>(N) * (K / 2u));
        for (auto& b : p.weights) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    } else if (bits == 8u) {
        p.weights.resize(static_cast<size_t>(N) * K);
        for (auto& b : p.weights) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    } else if (bits == 5u) {
        p.weights.resize(static_cast<size_t>(N) * (K / 2u + K / 8u));
        for (auto& b : p.weights) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    } else if (bits == 6u) {
        p.weights.resize(static_cast<size_t>(N) * (K / 2u + K / 4u));
        for (auto& b : p.weights) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }

    if (sym_zp != 0) {
        p.scale_bf16.resize(static_cast<size_t>(N) * ng);
        for (auto& s : p.scale_bf16) s = f32_to_bf16(rng.uniform_f32(0.005f, 0.05f));
    } else if (bits == 6u) {
        // W6 uses packed pairs of g=16 BF16 scales inside each u32 (ng = K / 32)
        p.scale_zp.resize(static_cast<size_t>(N) * ng);
        for (auto& s : p.scale_zp) {
            uint16_t s0 = f32_to_bf16(rng.uniform_f32(0.005f, 0.04f));
            uint16_t s1 = f32_to_bf16(rng.uniform_f32(0.005f, 0.04f));
            s = (static_cast<uint32_t>(s1) << 16) | static_cast<uint32_t>(s0);
        }
    } else {
        p.scale_zp.resize(static_cast<size_t>(N) * ng);
        const float zp_hi = (bits == 4u) ? 10.0f : ((bits == 5u) ? 20.0f : 140.0f);
        const float zp_lo = (bits == 4u) ? 5.0f : ((bits == 5u) ? 10.0f : 115.0f);
        for (auto& sz : p.scale_zp) {
            uint16_t sc = f32_to_bf16(rng.uniform_f32(0.005f, 0.04f));
            uint16_t zp = f32_to_bf16(rng.uniform_f32(zp_lo, zp_hi));
            sz = pack_dq2_scale_zp(sc, zp);
        }
    }
    return p;
}

std::vector<float> matmul_nt_f32(const std::vector<float>& x, const std::vector<float>& w,
                                 uint32_t M, uint32_t K, uint32_t N,
                                 const float* bias = nullptr) {
    std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = bias ? static_cast<double>(bias[n]) : 0.0;
            const float* xm = x.data() + static_cast<size_t>(m) * K;
            const float* wn = w.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * wn[k];
            y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    return y;
}

void assert_accuracy_ok(const std::vector<float>& ref, const std::vector<float>& got,
                        double min_cos = 0.999, const char* label = "") {
    ASSERT_EQ(ref.size(), got.size());
    AccuracyStats st = compute_accuracy(ref, got);
    if (st.nan_count != 0 || st.inf_count != 0 || st.cosine < min_cos) {
        std::printf("  [ACC-FAIL] %s: cos=%.6f max_abs=%.6f mean_abs=%.6f nan=%u inf=%u\n",
                    label, st.cosine, st.max_abs_err, st.mean_abs_err, st.nan_count, st.inf_count);
    }
    ASSERT_EQ(st.nan_count, 0u);
    ASSERT_EQ(st.inf_count, 0u);
    ASSERT_TRUE(st.cosine >= min_cos);
}

void upload_dq2_weight(IsaEmulator& emu, uint8_t tag_w, uint64_t off_w,
                       uint8_t tag_q, uint64_t off_q, const Dq2PackedWeight& pw) {
    emu.write_region(tag_w, off_w, pw.weights.data(), pw.weights.size());
    if (pw.has_sym_scale_2b()) {
        emu.write_region(tag_q, off_q, pw.scale_bf16.data(), pw.scale_bf16.size() * sizeof(uint16_t));
    } else {
        emu.write_region(tag_q, off_q, pw.scale_zp.data(), pw.scale_zp.size() * sizeof(uint32_t));
    }
}

void pack_moe_sliced_weight(const std::vector<Dq2PackedWeight>& exps,
                            const MoeSlicedWeightLayout& sl,
                            std::vector<uint8_t>& buf) {
    buf.assign(sl.total_bytes, 0);
    for (uint32_t s = 0; s < sl.n_slices; ++s) {
        const uint32_t n0 = s * sl.slice_n;
        for (uint32_t e = 0; e < sl.n_experts; ++e) {
            const auto& pw = exps[e];
            // Plane 0
            const uint64_t w0_dst = sl.w0_base + s * sl.w0_slice_stride + e * sl.w0_exp_stride;
            std::memcpy(buf.data() + w0_dst,
                        pw.weights.data() + static_cast<size_t>(n0) * sl.p0_kb,
                        static_cast<size_t>(sl.slice_n) * sl.p0_kb);
            // Plane 1
            if (sl.p1_kb > 0) {
                const uint64_t w1_dst = sl.w1_base + s * sl.w1_slice_stride + e * sl.w1_exp_stride;
                std::memcpy(buf.data() + w1_dst,
                            pw.weights.data() + pw.plane1_byte_offset() + static_cast<size_t>(n0) * sl.p1_kb,
                            static_cast<size_t>(sl.slice_n) * sl.p1_kb);
            }
            // Scale / scale_zp
            const uint64_t q_dst = sl.q_base + s * sl.q_slice_stride + e * sl.q_exp_stride;
            if (pw.has_sym_scale_2b()) {
                std::memcpy(buf.data() + q_dst,
                            pw.scale_bf16.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint16_t));
            } else {
                std::memcpy(buf.data() + q_dst,
                            pw.scale_zp.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint32_t));
            }
        }
    }
}

} // namespace

// ============================================================================
// G2: Static descriptor and allocation checks
// ============================================================================

TEST_CASE(g2_split_tiles_leave_the_next_low_plane_intact) {
    for (auto m : {1u, 512u}) {
        for (auto bits : {5u, 6u}) {
            Dq2MatMulConfig cfg;
            cfg.M = m;
            cfg.K = 17408;
            cfg.N = 5120;
            cfg.weight_bits = bits;
            Dq2MatMulTilingInfo t;
            auto cmd = jit_dq2_matmul_4core(cfg, &t, 4, 0);
            ASSERT_TRUE(t.reuse_split_low);
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
            const auto& core = cmd.core(0);
            std::vector<DecodedBdc> bdc;
            std::vector<DecodedGdma> gdma;
            ASSERT_TRUE(decode_bdc_stream(core.bdc_data(), core.bdc_size(), bdc));
            ASSERT_TRUE(decode_gdma_stream(core.gdma_data(), core.gdma_size(), gdma));
            std::vector<uint64_t> low, dq;
            for (const auto& d : gdma) {
                if (d.kind == GdmaKind::Tensor && extract_tag(d.tensor.src_addr) == cfg.tag_weight &&
                    d.tensor.src_wsize == t.tk / 2)
                    low.push_back(extract_offset(d.tensor.dst_addr));
            }
            for (const auto& d : bdc) {
                if (d.kind == BdcKind::Mm2)
                    dq.push_back(m == 1 ? d.mm2.opd0_addr : d.mm2.opd1_addr);
            }
            ASSERT_TRUE(low.size() >= 3 && dq.size() >= 3);
            const auto stripe = t.tn / kNpuNum * t.tk;
            ASSERT_EQ(dq[0], low[0]);
            ASSERT_TRUE(dq[0] + 2 * stripe <= low[1]);
            ASSERT_TRUE(low[2] + stripe / 2 <= dq[1]);
            ASSERT_EQ(dq[2], dq[0]);
        }
    }
}

TEST_CASE(g2_mixed_projections_size_each_weight_slot_by_its_own_row_count) {
    for (const auto m : {1u, 512u}) {
        Dq2MultiMatMulConfig cfg;
        cfg.M = m;
        cfg.K = 5120;
        cfg.emit_barriers = true;
        for (const auto n : {10240u, 6144u, 48u, 48u}) {
            Dq2MultiProjSpec p;
            p.N = n;
            p.weight_bits = n < 64 ? 8 : 5;
            p.tag_output = 5;
            p.tag_scale_zp = 6;
            p.tag_weight = 7;
            cfg.projs.push_back(p);
        }
        MultiCoreCmdBuffer cmd;
        ASSERT_TRUE(emit_dq2_multi_matmul_4core(cmd, cfg) <= kLaneSize);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        const auto& core = cmd.core(0);
        std::vector<DecodedGdma> gdma;
        ASSERT_TRUE(decode_gdma_stream(core.gdma_data(), core.gdma_size(), gdma));
        unsigned main_rows = 0, aux_rows = 0;
        for (const auto& d : gdma) {
            if (d.kind != GdmaKind::Tensor || extract_tag(d.tensor.src_addr) != 7) continue;
            auto& rows = d.tensor.src_wsize == cfg.K ? aux_rows : main_rows;
            rows = std::max<unsigned>(rows, d.tensor.src_csize);
        }
        ASSERT_EQ(main_rows, m == 1 ? 160u : 64u);
        ASSERT_EQ(aux_rows, 12u);
    }
}

TEST_CASE(g2_joined_resident_y_covers_the_last_partial_panel) {
    Dq2MatMulConfig cfg;
    cfg.M = 259;
    cfg.rows_per_sequence = 37;
    cfg.K = 17408;
    cfg.N = 5120;
    cfg.weight_bits = 6;
    Dq2MatMulTilingInfo t;
    auto cmd = jit_dq2_matmul_4core(cfg, &t, 4, 0);
    ASSERT_EQ(t.tm, 128u);
    ASSERT_EQ(t.tk, 8704u);
    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
    for (unsigned c = 0; c < cmd.num_cores(); ++c) {
        const auto& core = cmd.core(c);
        std::vector<DecodedGdma> gdma;
        ASSERT_TRUE(decode_gdma_stream(core.gdma_data(), core.gdma_size(), gdma));
        uint32_t cols = 0;
        for (const auto& d : gdma) {
            if (d.kind != GdmaKind::Tensor || extract_tag(d.tensor.dst_addr) != cfg.tag_output ||
                d.tensor.dst_csize != 3) continue;
            const auto first = 256u * cfg.N + t.core_n_start[c] + cols;
            ASSERT_EQ(extract_offset(d.tensor.dst_addr), 2u * first);
            cols += d.tensor.dst_wsize;
        }
        ASSERT_EQ(cols, t.core_n_len[c]);
    }
}

TEST_CASE(g2_verifier_catches_misaligned_bindings_and_lmem_overflow) {
    Dq2MatMulConfig cfg;
    cfg.M = 1; cfg.K = 256; cfg.N = 128;
    auto cmd = jit_dq2_matmul_4core(cfg, nullptr, 4, 0);

    // Valid aligned bindings pass
    std::vector<TensorBinding> good_b = {
        {0x100000000ULL, make_tagged_addr(4, 0), 1024},
        {0x100001000ULL, make_tagged_addr(5, 0), 1024},
        {0x100002000ULL, make_tagged_addr(6, 0), 4096},
        {0x100004000ULL, make_tagged_addr(7, 0), 16384},
    };
    auto ok_rep = verify_cmd_buffer(cmd, good_b);
    ASSERT_TRUE(ok_rep.ok);

    // Gate 1: Unaligned user_addr (+128B) must be caught!
    auto bad_b = good_b;
    bad_b[0].user_addr += 128ULL;
    auto bad_align_rep = verify_cmd_buffer(cmd, bad_b);
    ASSERT_TRUE(!bad_align_rep.ok);
    ASSERT_TRUE(bad_align_rep.errors[0].find("Gate1[Align]") != std::string::npos);

    // Gate 2: LMEM > 256 KiB per lane must be caught!
    MultiCoreCmdBuffer ovf(1, 0);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Add;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = a.opt_opd0_prec = a.opt_opd1_prec = TiuPrec::Fp32;
    a.res0_n = 1; a.res0_c = 16; a.res0_h = 1; a.res0_w = 256;
    a.res0_addr = kLaneSize - 512u; // Needs 1024B per lane -> overflows 256 KiB!
    a.opd0_addr = 0;
    a.opd1_addr = 4096;
    ovf.core(0).emit_ar(a);
    ovf.finalize();
    auto ovf_rep = verify_cmd_buffer(ovf);
    ASSERT_TRUE(!ovf_rep.ok);
    ASSERT_TRUE(ovf_rep.errors[0].find("Gate2[LMEM]") != std::string::npos);
}

TEST_CASE(g2_verifier_catches_msgsync_slot_and_deadlock_and_patch_bugs) {
    // Gate 3a: 1-core emitting a MsgSync must be rejected!
    {
        MultiCoreCmdBuffer c1(1, 0);
        c1.core(0).emit_msg_sync(0x18, 2);
        c1.finalize();
        auto rep = verify_cmd_buffer(c1);
        ASSERT_TRUE(!rep.ok);
        ASSERT_TRUE(rep.errors[0].find("Gate3[MsgSync]") != std::string::npos);
    }
    // Gate 3b: 2-core [2,3] using firmware low-range msg_id=0 must be rejected!
    {
        MultiCoreCmdBuffer c2(2, 2);
        c2.core(0).emit_msg_sync(0, 4);
        c2.core(1).emit_msg_sync(0, 4);
        c2.finalize();
        auto rep = verify_cmd_buffer(c2);
        ASSERT_TRUE(!rep.ok);
        ASSERT_TRUE(rep.errors[0].find("Gate3[MsgSync]") != std::string::npos);
    }
    // Gate 3c: Cross-core unbalanced MsgSync (deadlock!) must be rejected!
    {
        MultiCoreCmdBuffer c2(2, 0);
        c2.core(0).emit_msg_sync(192, 4);
        // Core 1 omits barrier -> imbalance & deadlock
        c2.finalize();
        auto rep = verify_cmd_buffer(c2);
        ASSERT_TRUE(!rep.ok);
    }
    // Gate 3d: Intra-core circular dep deadlock must be rejected!
    {
        MultiCoreCmdBuffer c1(1, 0);
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Copy; a.tsk_opd_num = 1;
        a.res0_c = 16; a.res0_w = 16; a.res0_addr = 0; a.opd0_addr = 64;
        a.cmd_id_dep = make_op_dep(1); // BDC#1 waits on GDMA#1
        c1.core(0).emit_ar(a, /*keep_dep=*/true);
        DmaTensorDesc d;
        d.src_data_format = DmaFormat::Bf16;
        d.src_csize = d.dst_csize = 16; d.src_wsize = d.dst_wsize = 16;
        d.src_cstride = d.dst_cstride = 16; d.src_hstride = d.dst_hstride = 16;
        d.src_addr = make_tagged_addr(4, 0);
        d.dst_addr = make_lmem_dma_addr(64);
        d.cmd_id_dep = make_op_dep(1); // GDMA#1 waits on BDC#1 -> cycle!
        c1.core(0).emit_dma_tensor(d, PatchRole::None, PatchRole::None, 0, /*keep_dep=*/true);
        c1.finalize();
        auto rep = verify_cmd_buffer(c1);
        ASSERT_TRUE(!rep.ok);
        ASSERT_TRUE(rep.errors[0].find("Deadlock") != std::string::npos);
    }
    // Gate 4: Corrupting high reserved bits above 45-bit address in a patched slot must be caught!
    {
        Dq2MatMulConfig cfg;
        cfg.M = 1; cfg.K = 256; cfg.N = 128;
        auto cmd = jit_dq2_matmul_4core(cfg, nullptr, 1, 0);
        ASSERT_TRUE(!cmd.patch_table().empty());
        const auto& slot = cmd.patch_table()[0];
        auto& gbuf = cmd.core(slot.core_id).mutable_gdma_bytes();
        const size_t bit_off = slot.is_dst ? DmaTensorDesc::kDstAddrBitOffset
                                           : DmaTensorDesc::kSrcAddrBitOffset;
        write_bits(gbuf.data() + slot.gdma_byte_offset, DmaTensorDesc::kSize, bit_off + 45u, 4u, 0xAu);
        auto rep = verify_cmd_buffer(cmd);
        ASSERT_TRUE(!rep.ok);
        ASSERT_TRUE(rep.errors[0].find("Gate4[Patch]") != std::string::npos);
    }
}

// ============================================================================
// G2: Comprehensive Static Audit of ALL Core Emitters across 1/2/4 Cores
// ============================================================================

TEST_CASE(g2_static_audit_all_emitters_1_2_4_cores) {
    const std::vector<CoreTopology> topos = {
        {0, 1, true}, {3, 1, true},
        {0, 2, true}, {1, 2, true}, {2, 2, true},
        {0, 4, true},
    };

    for (const auto& topo : topos) {
        // 1. DQ2 MatMul (W4/W5/W6/W8 + 2B sym + non-16 N tail)
        for (uint32_t bits : {4u, 5u, 6u, 8u}) {
            Dq2MatMulConfig cfg;
            cfg.M = (bits == 4u) ? 5u : 1u;
            cfg.K = 256;
            cfg.N = (bits == 4u) ? 131u : 128u;
            cfg.weight_bits = bits;
            cfg.sym_zp_bf16 = (bits == 4u) ? kSymZpQ4_0 : 0u;
            auto cmd = jit_dq2_matmul_4core(cfg, nullptr, topo.num_cores, topo.core_start);
            auto rep = verify_cmd_buffer(cmd);
            if (!rep.ok) std::printf("  [FAIL] dq2 bits=%u %s: %s\n", bits, topo.to_string().c_str(), rep.summary().c_str());
            ASSERT_TRUE(rep.ok);
            if (topo.num_cores == 1u) ASSERT_EQ(rep.total_msg_sync_ops, 0u);
        }

        // 2. BF16 MatMul + Bias + GELU + Residual
        {
            MultiCoreCmdBuffer cmd(topo);
            Bf16MatMulConfig bc;
            bc.M = 4; bc.K = 128; bc.N = 128;
            bc.has_bias = true; bc.post_act = MatMulPostAct::GeluErf; bc.fuse_residual = true;
            bc.emit_barriers = true;
            emit_bf16_matmul_4core(cmd, bc);
            cmd.finalize();
            auto rep = verify_cmd_buffer(cmd);
            ASSERT_TRUE(rep.ok);
        }

        // 3. Multi-Domain Transformer Layer (4-Norm + GEGLU + KV-Share + Gated-PLE + V-Norm + OutputHead Softcap)
        {
            const uint32_t M = 2, H = 128, FFN = 256, n_h = 4, n_kv = 4, D = 32, ple_d = 64;
            TransformerLayerConfig lc;
            lc.M = M; lc.kv_bucket = 64; lc.max_seq = 128;
            lc.hidden_size = H; lc.ffn_size = FFN;
            lc.n_heads = n_h; lc.n_kv_heads = n_kv; lc.head_dim = D;
            lc.has_qk_norm = true; lc.has_v_norm = true;
            lc.has_attn_post_norm = true; lc.has_ffn_post_norm = true; lc.has_out_scale = true;
            lc.ffn_glu_act = GluAct::GeluTanh;
            lc.has_gated_ple = true; lc.ple_dim = ple_d; lc.ple_total_dim = ple_d * 2u;
            lc.neuron = plan_neuron_layout(M, H, FFN, n_h, n_kv, D, false, 0, 0, 0, true, false, ple_d, 2);
            lc.rope_mask = plan_rope_mask_layout(M, D, 64);
            lc.quant.q_bits = 4; lc.quant.k_bits = 4; lc.quant.v_bits = 4; lc.quant.o_bits = 4;
            lc.quant.gate_bits = 4; lc.quant.up_bits = 4; lc.quant.down_bits = 4;
            lc.quant.ple_gate_bits = 4; lc.quant.ple_proj_bits = 4;

            auto cmd = jit_transformer_layer_4core(lc, topo.num_cores, topo.core_start);
            auto rep = verify_cmd_buffer(cmd);
            if (!rep.ok) std::printf("  [FAIL] multidomain layer %s: %s\n", topo.to_string().c_str(), rep.summary().c_str());
            ASSERT_TRUE(rep.ok);

            // KV-share variant (skip_kv_write = true)
            lc.fa_skip_kv_write = true;
            auto cmd_kv = jit_transformer_layer_4core(lc, topo.num_cores, topo.core_start);
            ASSERT_TRUE(verify_cmd_buffer(cmd_kv).ok);

            // Output head with logit softcap + non-16 vocab tail
            OutputHeadConfig oh;
            oh.M = M; oh.hidden_size = H; oh.vocab_size = 131;
            oh.lm_head_bits = 8; oh.logit_softcap = 30.0f;
            oh.offset_input = lc.neuron.hidden; oh.offset_norm_tmp = lc.neuron.norm;
            auto cmd_oh = jit_output_head_4core(oh, topo.num_cores, topo.core_start);
            ASSERT_TRUE(verify_cmd_buffer(cmd_oh).ok);
        }

        // 4. GDN Layer (Decode M=1 & Chunkwise WY Prefill M=16)
        {
            const uint32_t H = 256, FFN = 256, nk = 4, nv = 8, gd = 128;
            for (uint32_t M : {1u, 16u}) {
                TransformerLayerConfig gc;
                gc.M = M; gc.is_gdn = true;
                gc.hidden_size = H; gc.ffn_size = FFN;
                gc.n_heads = 4; gc.n_kv_heads = 4; gc.head_dim = 64;
                gc.gdn_num_k_heads = nk; gc.gdn_num_v_heads = nv; gc.gdn_head_dim = gd;
                gc.gdn_chunkwise_wy = (M > 8u);
                gc.neuron = plan_neuron_layout(M, H, FFN, 4, 4, 64, false, nk, nv, gd);
                gc.quant.is_gdn = true;
                auto cmd = jit_transformer_layer_4core(gc, topo.num_cores, topo.core_start);
                auto rep = verify_cmd_buffer(cmd);
                if (!rep.ok) std::printf("  [FAIL] gdn M=%u %s: %s\n", M, topo.to_string().c_str(), rep.summary().c_str());
                ASSERT_TRUE(rep.ok);
            }
        }

        // 5. Sparse MoE (Router+TopK + OnChip GDMA_gather Decode + Prefill)
        {
            const uint32_t H = 256, FFN_E = 128, E = 8, K_TOP = 2;
            MoeSlicedWeightLayout sl_g, sl_u, sl_d;
            ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4, 32, 0, sl_g));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4, 32, 0, sl_u));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_E, E, 4, 32, 0, sl_d));

            MultiCoreCmdBuffer cmd(topo);
            uint16_t msg = 0x18;
            MoeRouterTopKConfig rc;
            rc.hidden_size = H; rc.n_experts = E; rc.top_k = K_TOP;
            rc.offset_router_scores = 0x10000; rc.offset_top_idx_eu = 0x12000; rc.offset_top_w_eu = 0x13000;
            emit_moe_router_topk_4core(cmd, rc, msg);

            MoeFfnOnChipDecodeConfig oc;
            oc.hidden_size = H; oc.ffn_exp_size = FFN_E; oc.n_experts = E; oc.top_k = K_TOP;
            oc.gate_bits = 4; oc.up_bits = 4; oc.down_bits = 4;
            oc.gate_sliced = sl_g; oc.up_sliced = sl_u; oc.down_sliced = sl_d;
            oc.offset_top_idx_eu = rc.offset_top_idx_eu; oc.offset_top_w_eu = rc.offset_top_w_eu;
            oc.offset_norm_x = 0x0; oc.offset_hidden = 0x1000; oc.offset_moe_swiglu = 0x2000;
            emit_moe_ffn_decode_onchip_4core(cmd, oc, msg);
            cmd.finalize();
            auto rep = verify_cmd_buffer(cmd);
            if (!rep.ok) std::printf("  [FAIL] moe onchip %s: %s\n", topo.to_string().c_str(), rep.summary().c_str());
            ASSERT_TRUE(rep.ok);
        }

        // 6. HC + QSA + PLE
        {
            MultiCoreCmdBuffer cmd(topo);
            HcInitConfig hi; hi.M = 2; hi.hidden_size = 128; hi.hc_mult = 2;
            emit_hc_init_4core(cmd, hi);
            HcMixConfig hm; hm.M = 2; hm.hidden_size = 128; hm.hc_mult = 2; hm.hc_low_rank = 32;
            emit_hc_mix_4core(cmd, hm);
            HcCombineConfig hc; hc.M = 2; hc.hidden_size = 128; hc.hc_mult = 2;
            emit_hc_combine_4core(cmd, hc);
            QsaIndexerScoreConfig qs; qs.M = 2; qs.n_pool = 32; qs.idx_n_heads = 4; qs.idx_head_dim = 64;
            emit_qsa_indexer_score_4core(cmd, qs);
            PleLayerConfig pl; pl.M = 2; pl.hidden_size = 128; pl.hc_mult = 2; pl.ple_emb_dim = 128;
            pl.conv_kernel = 4; pl.conv_dilation = 2;
            emit_ple_layer_4core(cmd, pl);
            cmd.finalize();
            auto rep = verify_cmd_buffer(cmd);
            if (!rep.ok) std::printf("  [FAIL] hc/qsa/ple %s: %s\n", topo.to_string().c_str(), rep.summary().c_str());
            ASSERT_TRUE(rep.ok);
        }

        // 7. ViT Stem + Block + Merger
        {
            VisionConfig vcfg;
            vcfg.has_vision_encoder = true;
            vcfg.n_layers = 1; vcfg.hidden_size = 128; vcfg.ffn_size = 256;
            vcfg.n_heads = 4; vcfg.head_dim = 32;
            vcfg.patch_size = 16; vcfg.temporal_patch_size = 2; vcfg.spatial_merge_size = 2;
            vcfg.projection_dim = 128; vcfg.num_position_embeddings = 64;
            auto act = plan_vit_act_layout(4, 4, vcfg);
            auto dyn = plan_vit_dynamic_layout(4, 4, vcfg);
            VitWeightOffsets vw;
            auto stem = jit_vit_stem_4core(4, 4, vcfg, act, dyn, vw, topo.num_cores, topo.core_start);
            auto blk = jit_vit_block_4core(16, vcfg, act, dyn, {}, topo.num_cores, topo.core_start);
            auto mrg = jit_vit_merger_4core(16, vcfg, act, vw, true, topo.num_cores, topo.core_start);
            ASSERT_TRUE(verify_cmd_buffer(stem).ok);
            ASSERT_TRUE(verify_cmd_buffer(blk).ok);
            ASSERT_TRUE(verify_cmd_buffer(mrg).ok);
        }

#ifdef CV84X6_HAS_GGML_PLAN
        // 8. MTP Draft Graph
        {
            MtpGraphConfig mc;
            const uint32_t H = 256, FFN = 256, n_h = 4, n_kv = 4, D = 64;
            auto mn = plan_mtp_neuron_layout(1, H, FFN, n_h, n_kv, D, false);
            mc.prologue.M = 1; mc.prologue.hidden_size = H;
            mc.prologue.offset_e_in = mn.e_in; mc.prologue.offset_h_in = mn.h_in;
            mc.prologue.offset_eh_concat = mn.eh_concat;
            mc.prologue.offset_hidden_out = mn.layer_neuron.hidden;
            mc.layer.M = 1; mc.layer.kv_bucket = 64; mc.layer.max_seq = 128;
            mc.layer.hidden_size = H; mc.layer.ffn_size = FFN;
            mc.layer.n_heads = n_h; mc.layer.n_kv_heads = n_kv; mc.layer.head_dim = D;
            mc.layer.neuron = mn.layer_neuron;
            mc.layer.rope_mask = plan_rope_mask_layout(1, D, 64);
            mc.fuse_lm_head = true; mc.lm_head_vocab = 131;
            auto mcmd = jit_mtp_graph_4core(mc, topo.num_cores, topo.core_start);
            ASSERT_TRUE(verify_cmd_buffer(mcmd).ok);
        }
#endif
    }
}

// ============================================================================
// G3: Emulator Safety Tests (NaN Poison & OOB DMA Detection)
// ============================================================================

TEST_CASE(g3_emulator_catches_oob_dma_and_nan_poison) {
    // 1. Virtual DDR OOB read must fail immediately
    {
        MultiCoreCmdBuffer cmd(1, 0);
        DmaTensorDesc d;
        d.src_data_format = DmaFormat::Bf16;
        d.src_csize = d.dst_csize = 1;
        d.src_wsize = d.dst_wsize = 64;
        d.src_cstride = 64; d.dst_cstride = 64;
        d.src_addr = make_tagged_addr(4, 512); // Region is only 256B -> OOB!
        d.dst_addr = make_lmem_dma_addr(0);
        cmd.core(0).emit_dma_tensor(d);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(4, 256);
        auto res = emu.execute(cmd);
        ASSERT_TRUE(!res.ok);
        ASSERT_TRUE(res.error.find("OOB") != std::string::npos);
    }

    // 2. Uninitialized LMEM read propagates quiet NaN poison into output
    {
        MultiCoreCmdBuffer cmd(1, 0);
        DmaTensorDesc d;
        d.src_data_format = DmaFormat::Bf16;
        d.src_csize = d.dst_csize = 1;
        d.src_wsize = d.dst_wsize = 16;
        d.src_cstride = 16; d.dst_cstride = 16;
        d.src_addr = make_lmem_dma_addr(0); // Never written -> NaN poisoned!
        d.dst_addr = make_tagged_addr(5, 0);
        cmd.core(0).emit_dma_tensor(d);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(5, 256, true, /*poison_nan=*/false);
        auto res = emu.execute(cmd, /*poison_lmem=*/true);
        ASSERT_TRUE(res.ok);
        std::vector<uint16_t> out(16, 0);
        emu.read_region(5, 0, out.data(), out.size() * 2u);
        for (uint16_t v : out) {
            ASSERT_TRUE(std::isnan(bf16_to_f32(v)));
        }
    }
}

// ============================================================================
// G3: Deterministic-Seed Randomized Operator Combinations vs FP32 CPU Ref
// ============================================================================

TEST_CASE(g3_emu_randomized_dq2_and_bf16_matmul_fuzz) {
    DetRng rng(0x51A7C0DE2026ULL);
    const std::vector<CoreTopology> topos = {
        {0, 1, true}, {2, 1, true}, {0, 2, true}, {2, 2, true}, {0, 4, true},
    };
    const uint32_t bits_pool[] = {4u, 5u, 6u, 8u};
    const uint32_t n_pool[] = {37u, 64u, 73u, 128u, 131u, 192u}; // Includes N % 16 != 0 tails!
    const uint32_t m_pool[] = {1u, 2u, 4u, 7u, 8u};

    for (int iter = 0; iter < 16; ++iter) {
        const auto& topo = topos[rng.uniform_u32(0, static_cast<uint32_t>(topos.size() - 1))];
        const uint32_t bits = bits_pool[iter % 4];
        const uint32_t M = m_pool[rng.uniform_u32(0, 4)];
        const uint32_t K = 256u;
        const uint32_t N = n_pool[rng.uniform_u32(0, 5)];
        const uint16_t sym_zp = (bits == 4u && (iter & 1)) ? kSymZpQ4_0
                              : (bits == 8u && (iter & 1)) ? kSymZpQ8_0
                              : 0u;

        auto pw = make_rand_dq2_weight(rng, N, K, bits, 32u, sym_zp);
        auto x_f32 = make_rand_f32(rng, static_cast<size_t>(M) * K, -0.8f, 0.8f);
        auto x_bf16 = f32_vec_to_bf16(x_f32);
        auto x_q_f32 = bf16_vec_to_f32(x_bf16);
        auto w_ref = simulate_dq2_to_f32(pw);
        auto y_ref = matmul_nt_f32(x_q_f32, w_ref, M, K, N);

        Dq2MatMulConfig cfg;
        cfg.M = M; cfg.K = K; cfg.N = N;
        cfg.group_size = 32u;
        cfg.weight_bits = bits;
        cfg.sym_zp_bf16 = sym_zp;
        auto cmd = jit_dq2_matmul_4core(cfg, nullptr, topo.num_cores, topo.core_start);
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(cfg.tag_input, x_bf16.size() * 2u + 256u);
        emu.alloc_region(cfg.tag_output, static_cast<size_t>(M) * N * 2u + 256u);
        emu.alloc_region(cfg.tag_scale_zp, std::max(pw.scale_zp.size() * 4u, pw.scale_bf16.size() * 2u) + 256u);
        emu.alloc_region(cfg.tag_weight, pw.weights.size() + 256u);
        emu.write_region(cfg.tag_input, 0, x_bf16.data(), x_bf16.size() * 2u);
        upload_dq2_weight(emu, cfg.tag_weight, 0, cfg.tag_scale_zp, 0, pw);

        auto er = emu.execute(cmd, /*poison_lmem=*/true);
        if (!er.ok) std::printf("  [EMU-FAIL] dq2 iter=%d: %s\n", iter, er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> y_bf16(static_cast<size_t>(M) * N);
        emu.read_region(cfg.tag_output, 0, y_bf16.data(), y_bf16.size() * 2u);
        assert_accuracy_ok(y_ref, bf16_vec_to_f32(y_bf16), 0.999, "dq2_matmul_fuzz");
    }

    // BF16 Dense MatMul with Bias + PostAct (None / GeluTanh / GeluErf) + ResidualAdd
    for (int iter = 0; iter < 6; ++iter) {
        const auto& topo = topos[iter % topos.size()];
        const uint32_t M = (iter % 3 == 0) ? 1u : 5u;
        const uint32_t K = 128u;
        const uint32_t N = 128u;
        const MatMulPostAct acts[] = {MatMulPostAct::None, MatMulPostAct::GeluTanh, MatMulPostAct::GeluErf};
        const MatMulPostAct act = acts[iter % 3];

        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * K, -0.7f, 0.7f));
        auto w_bf16 = f32_vec_to_bf16(make_rand_f32(rng, N * K, -0.5f, 0.5f));
        auto b_f32 = make_rand_f32(rng, N, -0.2f, 0.2f);
        auto res_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * N, -0.5f, 0.5f));

        auto y_ref = matmul_nt_f32(bf16_vec_to_f32(x_bf16), bf16_vec_to_f32(w_bf16), M, K, N, b_f32.data());
        auto res_f32 = bf16_vec_to_f32(res_bf16);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            float v = y_ref[i];
            if (act == MatMulPostAct::GeluTanh) {
                v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            } else if (act == MatMulPostAct::GeluErf) {
                v = 0.5f * v * (1.0f + std::erf(v * 0.7071067812f));
            }
            y_ref[i] = v + res_f32[i];
        }

        Bf16MatMulConfig bc;
        bc.M = M; bc.K = K; bc.N = N;
        bc.has_bias = true; bc.post_act = act; bc.fuse_residual = true;
        bc.offset_input = 0; bc.offset_output = 0x10000; bc.offset_residual = 0x20000;
        bc.offset_weight = 0; bc.offset_bias = 0x20000;
        bc.emit_barriers = true;

        MultiCoreCmdBuffer cmd(topo);
        emit_bf16_matmul_4core(cmd, bc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(bc.tag_input, 0x40000);
        emu.alloc_region(bc.tag_weight, 0x40000);
        emu.write_region(bc.tag_input, bc.offset_input, x_bf16.data(), x_bf16.size() * 2u);
        emu.write_region(bc.tag_input, bc.offset_residual, res_bf16.data(), res_bf16.size() * 2u);
        emu.write_region(bc.tag_weight, bc.offset_weight, w_bf16.data(), w_bf16.size() * 2u);
        emu.write_region(bc.tag_bias, bc.offset_bias, b_f32.data(), b_f32.size() * 4u);

        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);
        std::vector<uint16_t> got(M * N);
        emu.read_region(bc.tag_output, bc.offset_output, got.data(), got.size() * 2u);
        assert_accuracy_ok(y_ref, bf16_vec_to_f32(got), 0.999, "bf16_matmul_postact");
    }
}

TEST_CASE(g3_emu_elementwise_norms_glu_softcap_and_fused_swiglu) {
    DetRng rng(0x13579BDF2468ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};

    for (const auto& topo : topos) {
        const uint32_t M = 3, H = 128, FFN = 256;

        // 1. ResidualRmsNorm + LogitSoftcap chain
        {
            auto a_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -1.0f, 1.0f));
            auto b_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -1.0f, 1.0f));
            auto g_f32 = make_rand_f32(rng, H, 0.5f, 1.5f);
            auto a_f = bf16_vec_to_f32(a_bf16);
            auto b_f = bf16_vec_to_f32(b_bf16);

            std::vector<float> ref_h(M * H), ref_n(M * H), ref_cap(M * H);
            for (uint32_t m = 0; m < M; ++m) {
                double ss = 0.0;
                for (uint32_t i = 0; i < H; ++i) {
                    float h = bf16_to_f32(f32_to_bf16(a_f[m * H + i] + b_f[m * H + i]));
                    ref_h[m * H + i] = h;
                    ss += static_cast<double>(h) * h;
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
                for (uint32_t i = 0; i < H; ++i) {
                    ref_n[m * H + i] = ref_h[m * H + i] * inv * g_f32[i];
                    ref_cap[m * H + i] = 2.0f * std::tanh(ref_n[m * H + i] / 2.0f);
                }
            }

            MultiCoreCmdBuffer cmd(topo);
            ResidualRmsNormConfig rn;
            rn.M = M; rn.hidden = H; rn.eps = 1e-6f;
            rn.offset_a = 0; rn.offset_b = 0x2000;
            rn.offset_hidden_out = 0x4000; rn.offset_norm_out = 0x6000;
            rn.tag_weight = 9; rn.offset_weight = 0;
            emit_residual_rmsnorm_4core(cmd, rn);

            LogitSoftcapConfig sc;
            sc.M = M; sc.N = H; sc.cap = 2.0f;
            sc.tag_input = 4; sc.tag_output = 4;
            sc.offset_input = 0x6000; sc.offset_output = 0x8000;
            emit_logit_softcap_4core(cmd, sc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x10000);
            emu.alloc_region(9, 0x2000);
            emu.write_region(4, rn.offset_a, a_bf16.data(), a_bf16.size() * 2u);
            emu.write_region(4, rn.offset_b, b_bf16.data(), b_bf16.size() * 2u);
            emu.write_region(9, 0, g_f32.data(), g_f32.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got_cap(M * H);
            emu.read_region(4, sc.offset_output, got_cap.data(), got_cap.size() * 2u);
            assert_accuracy_ok(ref_cap, bf16_vec_to_f32(got_cap), 0.999, "res_rmsnorm_softcap");
        }

        // 2. Fused DQ2 Dual-Proj + SwiGLU / GEGLU(tanh) / GEGLU(erf)
        for (GluAct act : {GluAct::Silu, GluAct::GeluTanh, GluAct::GeluErf}) {
            auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * 256u, -0.6f, 0.6f));
            auto pw_g = make_rand_dq2_weight(rng, FFN, 256u, 4u, 32u, 0u);
            auto pw_u = make_rand_dq2_weight(rng, FFN, 256u, 5u, 32u, 0u);
            auto x_f = bf16_vec_to_f32(x_bf16);
            auto g_ref = matmul_nt_f32(x_f, simulate_dq2_to_f32(pw_g), M, 256u, FFN);
            auto u_ref = matmul_nt_f32(x_f, simulate_dq2_to_f32(pw_u), M, 256u, FFN);
            std::vector<float> out_ref(M * FFN);
            for (size_t i = 0; i < out_ref.size(); ++i) {
                float gv = g_ref[i];
                float av = 0.0f;
                if (act == GluAct::Silu) av = gv / (1.0f + std::exp(-gv));
                else if (act == GluAct::GeluTanh) av = 0.5f * gv * (1.0f + std::tanh(0.7978845608f * (gv + 0.044715f * gv * gv * gv)));
                else av = 0.5f * gv * (1.0f + std::erf(gv * 0.7071067812f));
                out_ref[i] = av * u_ref[i];
            }

            Dq2FusedSwiGluConfig fc;
            fc.M = M; fc.K = 256u; fc.N = FFN; fc.group_size = 32u;
            fc.gate_bits = 4u; fc.up_bits = 5u; fc.act = act;
            fc.offset_input = 0; fc.offset_output = 0x10000;
            fc.offset_gate_w = 0; fc.offset_gate_q = 0x40000;
            fc.offset_up_w = 0x80000; fc.offset_up_q = 0xC0000;
            fc.emit_barriers = true;

            MultiCoreCmdBuffer cmd(topo);
            emit_dq2_fused_swiglu_4core(cmd, fc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x20000);
            emu.alloc_region(9, 0x100000);
            emu.write_region(4, fc.offset_input, x_bf16.data(), x_bf16.size() * 2u);
            upload_dq2_weight(emu, 9, fc.offset_gate_w, 9, fc.offset_gate_q, pw_g);
            upload_dq2_weight(emu, 9, fc.offset_up_w, 9, fc.offset_up_q, pw_u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(M * FFN);
            emu.read_region(4, fc.offset_output, got.data(), got.size() * 2u);
            assert_accuracy_ok(out_ref, bf16_vec_to_f32(got), 0.999, "fused_glu");
        }
    }
}

TEST_CASE(g3_emu_gqa_attention_cb_vnorm_gate_and_kv_share) {
    DetRng rng(0x2468ACE01357ULL);
    const uint32_t M = 2, n_h = 8, n_kv = 4, D = 64, max_seq = 64, kv_b = 64;
    const uint32_t pos_start = 4;

    // Pre-populate KV cache at positions [0..pos_start-1] and run M=2 prefill/decode with QK-Norm + V-Norm + Separate Gate
    auto q_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_h * D, -0.5f, 0.5f));
    auto gate_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_h * D, -1.0f, 1.0f));
    auto k_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_kv * D, -0.5f, 0.5f));
    auto v_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_kv * D, -0.5f, 0.5f));
    auto qnw = make_rand_f32(rng, D, 0.7f, 1.3f);
    auto knw = make_rand_f32(rng, D, 0.7f, 1.3f);

    std::vector<uint16_t> k_cache_bf16(n_kv * max_seq * D, 0);
    std::vector<uint16_t> v_cache_bf16(n_kv * max_seq * D, 0);
    for (uint32_t h = 0; h < n_kv; ++h) {
        for (uint32_t p = 0; p < pos_start; ++p) {
            for (uint32_t d = 0; d < D; ++d) {
                k_cache_bf16[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
                v_cache_bf16[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
            }
        }
    }

    auto rope_layout = plan_rope_mask_layout(M, D, kv_b);
    std::vector<uint8_t> rope_buf;
    fill_rope_and_mask_buffer(rope_buf, rope_layout, pos_start, M, D, kv_b, 10000.0f);

    // Build exact FP32 CPU reference
    auto q_f = bf16_vec_to_f32(q_bf16);
    auto gate_f = bf16_vec_to_f32(gate_bf16);
    auto k_f = bf16_vec_to_f32(k_bf16);
    auto v_f = bf16_vec_to_f32(v_bf16);
    auto kc_f = bf16_vec_to_f32(k_cache_bf16);
    auto vc_f = bf16_vec_to_f32(v_cache_bf16);
    const float* cos_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.cos_off);
    const float* sin_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.sin_off);
    const float* mask_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.mask_off);

    auto rms_rope_head = [&](float* vec, const float* w, const float* cp, const float* sp) {
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(vec[d]) * vec[d];
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
        for (uint32_t d = 0; d < D; ++d) vec[d] *= inv * (w ? w[d] : 1.0f);
        if (cp && sp) {
            for (uint32_t d = 0; d < D / 2u; ++d) {
                float x0 = vec[d], x1 = vec[d + D / 2u];
                vec[d] = x0 * cp[d] - x1 * sp[d];
                vec[d + D / 2u] = x1 * cp[d] + x0 * sp[d];
            }
        }
    };
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < n_h; ++h) {
            rms_rope_head(&q_f[(m * n_h + h) * D], qnw.data(), cos_p + m * (D / 2u), sin_p + m * (D / 2u));
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            float* kp = &k_f[(m * n_kv + h) * D];
            float* vp = &v_f[(m * n_kv + h) * D];
            rms_rope_head(kp, knw.data(), cos_p + m * (D / 2u), sin_p + m * (D / 2u));
            rms_rope_head(vp, nullptr, nullptr, nullptr); // V-Norm!
            for (uint32_t d = 0; d < D; ++d) {
                kc_f[(h * max_seq + pos_start + m) * D + d] = kp[d];
                vc_f[(h * max_seq + pos_start + m) * D + d] = vp[d];
            }
        }
    }
    std::vector<float> ref_out(M * n_h * D, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < n_h; ++h) {
            const uint32_t hkv = h / (n_h / n_kv);
            std::vector<float> scores(kv_b);
            float mx = -1e30f;
            for (uint32_t p = 0; p < kv_b; ++p) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(q_f[(m * n_h + h) * D + d]) * kc_f[(hkv * max_seq + p) * D + d];
                }
                scores[p] = static_cast<float>(dot) * scale + mask_p[m * kv_b + p];
                if (scores[p] > mx) mx = scores[p];
            }
            double sum = 0.0;
            for (uint32_t p = 0; p < kv_b; ++p) { scores[p] = std::exp(scores[p] - mx); sum += scores[p]; }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t p = 0; p < kv_b; ++p) {
                    acc += (scores[p] / sum) * vc_f[(hkv * max_seq + p) * D + d];
                }
                float g = gate_f[(m * n_h + h) * D + d];
                float sig = 1.0f / (1.0f + std::exp(-g));
                ref_out[(m * n_h + h) * D + d] = static_cast<float>(acc) * sig;
            }
        }
    }

    for (const CoreTopology& topo : std::vector<CoreTopology>{{0, 1, true}, {2, 2, true}, {0, 4, true}}) {
        GqaAttentionConfig ac;
        ac.M = M; ac.kv_bucket = kv_b; ac.max_seq = max_seq;
        ac.n_heads = n_h; ac.n_kv_heads = n_kv; ac.head_dim = D;
        ac.has_qk_norm = true; ac.has_v_norm = true;
        ac.attn_output_gate = true; ac.attn_output_gate_separate = true;
        ac.offset_q = 0x0; ac.offset_attn_gate = 0x4000;
        ac.offset_k = 0x8000; ac.offset_v = 0xC000; ac.offset_out = 0x10000;
        ac.offset_q_norm_w = 0; ac.offset_k_norm_w = 0x1000;
        ac.offset_rope_cos = rope_layout.cos_off;
        ac.offset_rope_sin = rope_layout.sin_off;
        ac.offset_attn_mask = rope_layout.mask_off;

        MultiCoreCmdBuffer cmd(topo);
        emit_gqa_attention_4core(cmd, ac);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, 0x20000);
        emu.alloc_region(5, k_cache_bf16.size() * 2u + 256u);
        emu.alloc_region(6, v_cache_bf16.size() * 2u + 256u);
        emu.bind_alias_region(7, 5, pos_start * D * 2u, k_cache_bf16.size() * 2u - pos_start * D * 2u);
        emu.bind_alias_region(8, 6, pos_start * D * 2u, v_cache_bf16.size() * 2u - pos_start * D * 2u);
        emu.alloc_region(9, 0x4000);
        emu.alloc_region(10, rope_buf.size() + 256u);

        emu.write_region(4, ac.offset_q, q_bf16.data(), q_bf16.size() * 2u);
        emu.write_region(4, ac.offset_attn_gate, gate_bf16.data(), gate_bf16.size() * 2u);
        emu.write_region(4, ac.offset_k, k_bf16.data(), k_bf16.size() * 2u);
        emu.write_region(4, ac.offset_v, v_bf16.data(), v_bf16.size() * 2u);
        emu.write_region(5, 0, k_cache_bf16.data(), k_cache_bf16.size() * 2u);
        emu.write_region(6, 0, v_cache_bf16.data(), v_cache_bf16.size() * 2u);
        emu.write_region(9, ac.offset_q_norm_w, qnw.data(), qnw.size() * 4u);
        emu.write_region(9, ac.offset_k_norm_w, knw.data(), knw.size() * 4u);
        emu.write_region(10, 0, rope_buf.data(), rope_buf.size());

        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] gqa %s: %s\n", topo.to_string().c_str(), er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got(M * n_h * D);
        emu.read_region(4, ac.offset_out, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "gqa_vnorm_gate");
    }
}

static void check_multislot_gdn(DetRng& rng, uint32_t cores, uint32_t nk, uint32_t nv,
                                uint32_t n_seqs, bool bf16) {
    const uint32_t D = 128, ck = 4;
    const uint32_t key_dim = nk * D, val_dim = nv * D, conv_dim = 2u * key_dim + val_dim;
    const uint32_t M = n_seqs;

    auto qkv_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * conv_dim, -0.4f, 0.4f));
    auto z_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * val_dim, -0.8f, 0.8f));
    auto alpha_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * nv, -0.5f, 0.5f));
    auto beta_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * nv, -0.5f, 0.5f));
    auto conv_w = make_rand_f32(rng, ck * conv_dim, -0.3f, 0.3f);
    auto neg_a = make_rand_f32(rng, nv, -0.4f, -0.05f);
    auto dt_bias = make_rand_f32(rng, nv, -0.2f, 0.2f);
    auto ssm_norm = make_rand_f32(rng, D, 0.7f, 1.3f);
    auto conv_state = make_rand_f32(rng, n_seqs * ck * conv_dim, -0.2f, 0.2f);
    auto rec_state = make_rand_f32(rng, n_seqs * nv * D * D, -0.1f, 0.1f);

    const auto rec_bf = f32_vec_to_bf16(rec_state);
    if (bf16) rec_state = bf16_vec_to_f32(rec_bf);
    std::vector<float> ref_rec(rec_state.size());

    // Pure FP32 reference for Gated DeltaNet
    auto qkv_f = bf16_vec_to_f32(qkv_bf16);
    auto z_f = bf16_vec_to_f32(z_bf16);
    auto alpha_f = bf16_vec_to_f32(alpha_bf16);
    auto beta_f = bf16_vec_to_f32(beta_bf16);
    std::vector<float> ref_out(M * val_dim, 0.0f);
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const float* cs = conv_state.data() + s * ck * conv_dim;
        const float* qm = qkv_f.data() + s * conv_dim;
        std::vector<float> qkv_act(conv_dim, 0.0f);
        for (uint32_t c = 0; c < conv_dim; ++c) {
            double acc = 0.0;
            for (uint32_t k = 0; k < ck - 1u; ++k) acc += static_cast<double>(cs[(k + 1u) * conv_dim + c]) * conv_w[k * conv_dim + c];
            acc += static_cast<double>(qm[c]) * conv_w[(ck - 1u) * conv_dim + c];
            float v = static_cast<float>(acc);
            qkv_act[c] = v / (1.0f + std::exp(-v));
        }
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t kh = 0; kh < nk; ++kh) {
            double qn = 0.0, kn = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float qv = qkv_act[kh * D + d];
                float kv = qkv_act[key_dim + kh * D + d];
                qn += qv * qv; kn += kv * kv;
            }
            float qinv = q_scale / std::sqrt(static_cast<float>(qn) + 1e-6f);
            float kinv = 1.0f / std::sqrt(static_cast<float>(kn) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                qkv_act[kh * D + d] *= qinv;
                qkv_act[key_dim + kh * D + d] *= kinv;
            }
        }
        for (uint32_t vh = 0; vh < nv; ++vh) {
            const uint32_t kh = vh % nk;
            float a_in = alpha_f[s * nv + vh] + dt_bias[vh];
            float sp = (a_in > 0.0f ? a_in : 0.0f) + std::log1p(std::exp(-std::fabs(a_in)));
            float exp_g = std::exp(neg_a[vh] * sp);
            float beta = 1.0f / (1.0f + std::exp(-beta_f[s * nv + vh]));
            std::vector<float> S(rec_state.begin() + (s * nv + vh) * D * D,
                                 rec_state.begin() + (s * nv + vh + 1u) * D * D);
            const float* qh = qkv_act.data() + kh * D;
            const float* kh_p = qkv_act.data() + key_dim + kh * D;
            const float* vh_p = qkv_act.data() + 2u * key_dim + vh * D;
            std::vector<float> o(D, 0.0f);
            for (uint32_t vi = 0; vi < D; ++vi) {
                double kv_mem = 0.0;
                for (uint32_t ki = 0; ki < D; ++ki) {
                    S[vi * D + ki] *= exp_g;
                    kv_mem += static_cast<double>(S[vi * D + ki]) * kh_p[ki];
                }
                float delta = (vh_p[vi] - static_cast<float>(kv_mem)) * beta;
                double ov = 0.0;
                for (uint32_t ki = 0; ki < D; ++ki) {
                    S[vi * D + ki] += delta * kh_p[ki];
                    ov += static_cast<double>(S[vi * D + ki]) * qh[ki];
                }
                o[vi] = static_cast<float>(ov);
            }
            std::copy(S.begin(), S.end(), ref_rec.begin() + (s * nv + vh) * D * D);
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(o[d]) * o[d];
            float rinv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                float zv = z_f[(s * nv + vh) * D + d];
                float gz = zv / (1.0f + std::exp(-zv));
                ref_out[(s * nv + vh) * D + d] = o[d] * rinv * ssm_norm[d] * gz;
            }
        }
    }

    auto nl = plan_neuron_layout(M, 256, 256, 4, 4, 64, false, nk, nv, D);
    GdnCoreConfig gc;
    gc.M = M; gc.n_seqs = n_seqs;
    gc.num_k_heads = nk; gc.num_v_heads = nv; gc.head_dim = D; gc.conv_kernel = ck;
    gc.offset_qkv = nl.gdn_qkv; gc.offset_z = nl.gdn_z;
    gc.offset_alpha = nl.gdn_alpha; gc.offset_beta = nl.gdn_beta;
    gc.offset_conv_buf = nl.gdn_conv_buf; gc.offset_qkv_act = nl.gdn_qkv_act;
    gc.offset_gb_buf = nl.gdn_gb_buf; gc.offset_o_buf = nl.gdn_o_buf;
    gc.offset_out = nl.attn_out;
    gc.offset_conv_w = 0;
    gc.offset_neg_a = align_up_sz(conv_w.size() * 4u, 256u);
    gc.offset_dt_bias = gc.offset_neg_a + 256u;
    gc.offset_ssm_norm = gc.offset_dt_bias + 256u;
    gc.conv_state_slot_stride = ck * conv_dim * 4u;
    gc.rec_state_bf16 = bf16;
    gc.rec_state_slot_stride = nv * D * D * (bf16 ? 2u : 4u);

    MultiCoreCmdBuffer cmd(CoreTopology{0, cores, true});
    emit_gdn_core_4core(cmd, gc);
    cmd.finalize();
    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

    IsaEmulator emu;
    emu.alloc_region(gc.tag_act, nl.total_bytes + 4096u);
    emu.alloc_region(gc.tag_weights, gc.offset_ssm_norm + D * 4u + 256u);
    emu.alloc_region(gc.tag_conv_state, conv_state.size() * 4u + 256u);
    emu.alloc_region(gc.tag_rec_state, rec_state.size() * 4u + 256u);

    emu.write_region(gc.tag_act, gc.offset_qkv, qkv_bf16.data(), qkv_bf16.size() * 2u);
    emu.write_region(gc.tag_act, gc.offset_z, z_bf16.data(), z_bf16.size() * 2u);
    emu.write_region(gc.tag_act, gc.offset_alpha, alpha_bf16.data(), alpha_bf16.size() * 2u);
    emu.write_region(gc.tag_act, gc.offset_beta, beta_bf16.data(), beta_bf16.size() * 2u);
    emu.write_region(gc.tag_weights, gc.offset_conv_w, conv_w.data(), conv_w.size() * 4u);
    emu.write_region(gc.tag_weights, gc.offset_neg_a, neg_a.data(), neg_a.size() * 4u);
    emu.write_region(gc.tag_weights, gc.offset_dt_bias, dt_bias.data(), dt_bias.size() * 4u);
    emu.write_region(gc.tag_weights, gc.offset_ssm_norm, ssm_norm.data(), ssm_norm.size() * 4u);
    emu.write_region(gc.tag_conv_state, 0, conv_state.data(), conv_state.size() * 4u);
    if (bf16) emu.write_region(gc.tag_rec_state, 0, rec_bf.data(), rec_bf.size() * 2u);
    else emu.write_region(gc.tag_rec_state, 0, rec_state.data(), rec_state.size() * 4u);

    auto er = emu.execute(cmd, true);
    if (!er.ok) std::printf("  [EMU-FAIL] gdn_cb: %s\n", er.error.c_str());
    ASSERT_TRUE(er.ok);

    std::vector<uint16_t> got(M * val_dim);
    emu.read_region(gc.tag_act, gc.offset_out, got.data(), got.size() * 2u);
    assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "gdn_multislot_cb");

    std::vector<float> history(conv_state.size());
    emu.read_region(gc.tag_conv_state, 0, history.data(), history.size() * 4u);
    for (size_t s = 0; s < n_seqs; ++s) {
        const size_t off = s * ck * conv_dim;
        for (size_t i = conv_dim; i < (ck - 1u) * conv_dim; ++i)
            ASSERT_EQ(history[off + i], conv_state[off + i + conv_dim]);
        for (size_t i = 0; i < conv_dim; ++i)
            ASSERT_EQ(history[off + (ck - 1u) * conv_dim + i], qkv_f[s * conv_dim + i]);
    }
    if (bf16) {
        std::vector<uint16_t> state(rec_bf.size());
        emu.read_region(gc.tag_rec_state, 0, state.data(), state.size() * 2u);
        rec_state = bf16_vec_to_f32(state);
    } else {
        emu.read_region(gc.tag_rec_state, 0, rec_state.data(), rec_state.size() * 4u);
    }
    assert_accuracy_ok(ref_rec, rec_state, 0.9995, "gdn_multislot_states");
}

TEST_CASE(g3_emu_gdn_core_decode_and_multislot_cb) {
    DetRng rng(0x369CF2581470ULL);
    const uint32_t D = 128, ck = 4;
    check_multislot_gdn(rng, 4, 4, 8, 2, false);
    check_multislot_gdn(rng, 2, 4, 12, 5, true);
    check_multislot_gdn(rng, 1, 2, 2, 3, false);

    // Also verify M=1, n_seqs=1 LMEM-fused vectorized path across both 1-chip (nk=16,nv=32)
    // and TP=2 (nk=8,nv=16) topologies, checking output + updated conv_state[1..3] + rec_state!
    for (uint32_t nk1 : {8u, 16u}) {
        const uint32_t nv1 = nk1 * 2u;
        const uint32_t kd1 = nk1 * D, vd1 = nv1 * D, cd1 = 2u * kd1 + vd1;
        auto qkv1 = f32_vec_to_bf16(make_rand_f32(rng, cd1, -0.4f, 0.4f));
        auto z1 = f32_vec_to_bf16(make_rand_f32(rng, vd1, -0.8f, 0.8f));
        auto a1 = f32_vec_to_bf16(make_rand_f32(rng, nv1, -0.5f, 0.5f));
        auto b1 = f32_vec_to_bf16(make_rand_f32(rng, nv1, -0.5f, 0.5f));
        auto cw1 = make_rand_f32(rng, ck * cd1, -0.3f, 0.3f);
        auto na1 = make_rand_f32(rng, nv1, -0.4f, -0.05f);
        auto dt1 = make_rand_f32(rng, nv1, -0.2f, 0.2f);
        auto sn1 = make_rand_f32(rng, D, 0.7f, 1.3f);
        auto cs1 = make_rand_f32(rng, ck * cd1, -0.2f, 0.2f);
        auto rs1_f = make_rand_f32(rng, nv1 * D * D, -0.1f, 0.1f);
        auto rs1_bf = f32_vec_to_bf16(rs1_f);
        auto rs1_in = bf16_vec_to_f32(rs1_bf);

        auto qkv1_f = bf16_vec_to_f32(qkv1);
        auto z1_f = bf16_vec_to_f32(z1);
        auto a1_f = bf16_vec_to_f32(a1);
        auto b1_f = bf16_vec_to_f32(b1);
        std::vector<float> ref_cs1 = cs1;
        std::vector<float> qkv1_act(cd1, 0.0f);
        for (uint32_t c = 0; c < cd1; ++c) {
            double acc = 0.0;
            for (uint32_t k = 0; k < ck - 1u; ++k) acc += static_cast<double>(cs1[(k + 1u) * cd1 + c]) * cw1[k * cd1 + c];
            acc += static_cast<double>(qkv1_f[c]) * cw1[(ck - 1u) * cd1 + c];
            float v = static_cast<float>(acc);
            qkv1_act[c] = v / (1.0f + std::exp(-v));
            ref_cs1[1u * cd1 + c] = cs1[2u * cd1 + c];
            ref_cs1[2u * cd1 + c] = cs1[3u * cd1 + c];
            ref_cs1[3u * cd1 + c] = qkv1_f[c];
        }
        const float qs = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t kh = 0; kh < nk1; ++kh) {
            double qn = 0.0, kn = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float qv = qkv1_act[kh * D + d], kv = qkv1_act[kd1 + kh * D + d];
                qn += qv * qv; kn += kv * kv;
            }
            float qinv = qs / std::sqrt(static_cast<float>(qn) + 1e-6f);
            float kinv = 1.0f / std::sqrt(static_cast<float>(kn) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                qkv1_act[kh * D + d] *= qinv;
                qkv1_act[kd1 + kh * D + d] *= kinv;
            }
        }
        std::vector<float> ref_out1(vd1, 0.0f), ref_rs1 = rs1_in;
        for (uint32_t vh = 0; vh < nv1; ++vh) {
            const uint32_t kh = vh % nk1;
            float a_in = a1_f[vh] + dt1[vh];
            float sp = (a_in > 0.0f ? a_in : 0.0f) + std::log1p(std::exp(-std::fabs(a_in)));
            float exp_g = std::exp(na1[vh] * sp);
            float beta = 1.0f / (1.0f + std::exp(-b1_f[vh]));
            float* S = ref_rs1.data() + vh * D * D;
            const float* qh = qkv1_act.data() + kh * D;
            const float* kh_p = qkv1_act.data() + kd1 + kh * D;
            const float* vh_p = qkv1_act.data() + 2u * kd1 + vh * D;
            std::vector<float> o(D, 0.0f);
            for (uint32_t vi = 0; vi < D; ++vi) {
                double kv_mem = 0.0;
                for (uint32_t ki = 0; ki < D; ++ki) {
                    S[vi * D + ki] *= exp_g;
                    kv_mem += static_cast<double>(S[vi * D + ki]) * kh_p[ki];
                }
                float delta = (vh_p[vi] - static_cast<float>(kv_mem)) * beta;
                double ov = 0.0;
                for (uint32_t ki = 0; ki < D; ++ki) {
                    S[vi * D + ki] += delta * kh_p[ki];
                    ov += static_cast<double>(S[vi * D + ki]) * qh[ki];
                }
                o[vi] = static_cast<float>(ov);
            }
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(o[d]) * o[d];
            float rinv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                float zv = z1_f[vh * D + d];
                float gz = zv / (1.0f + std::exp(-zv));
                ref_out1[vh * D + d] = o[d] * rinv * sn1[d] * gz;
            }
        }

        auto nl1 = plan_neuron_layout(1u, 256, 256, 4, 4, 64, false, nk1, nv1, D);
        GdnCoreConfig gc1;
        gc1.M = 1u; gc1.n_seqs = 1u; gc1.rec_state_bf16 = true;
        gc1.num_k_heads = nk1; gc1.num_v_heads = nv1; gc1.head_dim = D; gc1.conv_kernel = ck;
        gc1.offset_qkv = nl1.gdn_qkv; gc1.offset_z = nl1.gdn_z;
        gc1.offset_alpha = nl1.gdn_alpha; gc1.offset_beta = nl1.gdn_beta;
        gc1.offset_conv_buf = nl1.gdn_conv_buf; gc1.offset_qkv_act = nl1.gdn_qkv_act;
        gc1.offset_gb_buf = nl1.gdn_gb_buf; gc1.offset_o_buf = nl1.gdn_o_buf;
        gc1.offset_out = nl1.attn_out;
        gc1.offset_conv_w = 0;
        gc1.offset_neg_a = align_up_sz(cw1.size() * 4u, 256u);
        gc1.offset_dt_bias = gc1.offset_neg_a + 256u;
        gc1.offset_ssm_norm = gc1.offset_dt_bias + 256u;
        gc1.conv_state_slot_stride = ck * cd1 * 4u;
        gc1.rec_state_slot_stride = nv1 * D * D * 2u;

        MultiCoreCmdBuffer cmd1(CoreTopology{0, 4, true});
        emit_gdn_core_4core(cmd1, gc1);
        cmd1.finalize();
        auto vr1 = verify_cmd_buffer(cmd1);
        if (!vr1.ok) std::printf("  [VERIFY-FAIL] gdn_m1 nk=%u: %s\n", nk1, vr1.summary().c_str());
        ASSERT_TRUE(vr1.ok);

        IsaEmulator emu1;
        emu1.alloc_region(gc1.tag_act, nl1.total_bytes + 4096u);
        emu1.alloc_region(gc1.tag_weights, gc1.offset_ssm_norm + D * 4u + 256u);
        emu1.alloc_region(gc1.tag_conv_state, cs1.size() * 4u + 256u);
        emu1.alloc_region(gc1.tag_rec_state, rs1_bf.size() * 2u + 256u);
        emu1.write_region(gc1.tag_act, gc1.offset_qkv, qkv1.data(), qkv1.size() * 2u);
        emu1.write_region(gc1.tag_act, gc1.offset_z, z1.data(), z1.size() * 2u);
        emu1.write_region(gc1.tag_act, gc1.offset_alpha, a1.data(), a1.size() * 2u);
        emu1.write_region(gc1.tag_act, gc1.offset_beta, b1.data(), b1.size() * 2u);
        emu1.write_region(gc1.tag_weights, gc1.offset_conv_w, cw1.data(), cw1.size() * 4u);
        emu1.write_region(gc1.tag_weights, gc1.offset_neg_a, na1.data(), na1.size() * 4u);
        emu1.write_region(gc1.tag_weights, gc1.offset_dt_bias, dt1.data(), dt1.size() * 4u);
        emu1.write_region(gc1.tag_weights, gc1.offset_ssm_norm, sn1.data(), sn1.size() * 4u);
        emu1.write_region(gc1.tag_conv_state, 0, cs1.data(), cs1.size() * 4u);
        emu1.write_region(gc1.tag_rec_state, 0, rs1_bf.data(), rs1_bf.size() * 2u);

        auto er1 = emu1.execute(cmd1, true);
        if (!er1.ok) std::printf("  [EMU-FAIL] gdn_m1 nk=%u: %s\n", nk1, er1.error.c_str());
        ASSERT_TRUE(er1.ok);

        std::vector<uint16_t> got_out1(vd1);
        emu1.read_region(gc1.tag_act, gc1.offset_out, got_out1.data(), got_out1.size() * 2u);
        assert_accuracy_ok(ref_out1, bf16_vec_to_f32(got_out1), 0.999, "gdn_m1_fused_out");

        std::vector<float> got_cs1(ck * cd1);
        emu1.read_region(gc1.tag_conv_state, 0, got_cs1.data(), got_cs1.size() * 4u);
        for (size_t i = cd1; i < ck * cd1; ++i) {
            ASSERT_NEAR(got_cs1[i], ref_cs1[i], 1e-5f);
        }
        std::vector<uint16_t> got_rs1(nv1 * D * D);
        emu1.read_region(gc1.tag_rec_state, 0, got_rs1.data(), got_rs1.size() * 2u);
        assert_accuracy_ok(ref_rs1, bf16_vec_to_f32(got_rs1), 0.999, "gdn_m1_fused_rec_state");
    }
}

TEST_CASE(g3_emu_sparse_moe_onchip_gather_and_prefill) {
    DetRng rng(0xCAFEBABE1234ULL);
    const uint32_t H = 256, FFN_E = 128, E = 8, K_TOP = 2;

    std::vector<Dq2PackedWeight> g_exps, u_exps, d_exps;
    for (uint32_t e = 0; e < E; ++e) {
        g_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
        u_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
        d_exps.push_back(make_rand_dq2_weight(rng, H, FFN_E, 4u, 32u));
    }
    MoeSlicedWeightLayout sl_g, sl_u, sl_d;
    ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_g));
    ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_u));
    ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_E, E, 4u, 32u, 0, sl_d));

    std::vector<uint8_t> buf_g, buf_u, buf_d;
    pack_moe_sliced_weight(g_exps, sl_g, buf_g);
    pack_moe_sliced_weight(u_exps, sl_u, buf_u);
    pack_moe_sliced_weight(d_exps, sl_d, buf_d);

    const uint64_t off_g = 0;
    const uint64_t off_u = align_up_sz(off_g + buf_g.size(), 4096u);
    const uint64_t off_d = align_up_sz(off_u + buf_u.size(), 4096u);
    const uint64_t off_router = align_up_sz(off_d + buf_d.size(), 4096u);

    auto shift_layout = [](MoeSlicedWeightLayout l, uint64_t base) {
        l.w0_base += base;
        if (l.p1_kb > 0) l.w1_base += base;
        l.q_base += base;
        return l;
    };
    MoeSlicedWeightLayout sl_g_s = shift_layout(sl_g, off_g);
    MoeSlicedWeightLayout sl_u_s = shift_layout(sl_u, off_u);
    MoeSlicedWeightLayout sl_d_s = shift_layout(sl_d, off_d);

    auto w_router_bf16 = f32_vec_to_bf16(make_rand_f32(rng, E * H, -0.5f, 0.5f));
    auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, H, -0.5f, 0.5f));
    auto hid_bf16 = f32_vec_to_bf16(make_rand_f32(rng, H, -0.5f, 0.5f));
    std::vector<uint32_t> iota(E);
    for (uint32_t e = 0; e < E; ++e) iota[e] = e;

    // Exact CPU reference for On-Chip Router + TopK + Sparse MoE Decode
    auto x_f = bf16_vec_to_f32(x_bf16);
    auto hid_f = bf16_vec_to_f32(hid_bf16);
    auto router_logits = matmul_nt_f32(x_f, bf16_vec_to_f32(w_router_bf16), 1u, H, E);
    MoeRoutingParams rp;
    rp.n_experts = E; rp.top_k = K_TOP; rp.gating_func = MoeGatingFunc::Softmax; rp.normalize_weights = true;
    auto route = moe_route_tokens(router_logits.data(), 1u, rp, false);

    std::vector<float> ref_out = hid_f;
    for (uint32_t k = 0; k < K_TOP; ++k) {
        const uint32_t eid = route.expert_ids[k];
        const float ew = route.expert_weights[k];
        auto gv = matmul_nt_f32(x_f, simulate_dq2_to_f32(g_exps[eid]), 1u, H, FFN_E);
        auto uv = matmul_nt_f32(x_f, simulate_dq2_to_f32(u_exps[eid]), 1u, H, FFN_E);
        std::vector<float> sw(FFN_E);
        for (uint32_t i = 0; i < FFN_E; ++i) sw[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
        auto dv = matmul_nt_f32(sw, simulate_dq2_to_f32(d_exps[eid]), 1u, FFN_E, H);
        for (uint32_t i = 0; i < H; ++i) ref_out[i] += ew * dv[i];
    }

    for (const CoreTopology& topo : std::vector<CoreTopology>{{0, 1, true}, {2, 2, true}, {0, 4, true}}) {
        MultiCoreCmdBuffer cmd(topo);
        uint16_t msg = 0x18;
        MoeRouterTopKConfig rc;
        rc.hidden_size = H; rc.n_experts = E; rc.top_k = K_TOP;
        rc.tag_input = 4; rc.offset_input = 0;
        rc.tag_weight = 9; rc.offset_weight = off_router;
        rc.tag_aux = 13; rc.offset_iota_u32 = 0;
        rc.tag_scratch = 4;
        rc.offset_router_scores = 0x8000;
        rc.offset_top_idx_eu = 0x9000;
        rc.offset_top_w_eu = 0xA000;
        emit_moe_router_topk_4core(cmd, rc, msg);

        MoeFfnOnChipDecodeConfig oc;
        oc.hidden_size = H; oc.ffn_exp_size = FFN_E; oc.n_experts = E; oc.top_k = K_TOP;
        oc.gate_bits = 4; oc.up_bits = 4; oc.down_bits = 4;
        oc.tag_weights = 9;
        oc.gate_sliced = sl_g_s; oc.up_sliced = sl_u_s; oc.down_sliced = sl_d_s;
        oc.tag_routing = 4;
        oc.offset_top_idx_eu = rc.offset_top_idx_eu;
        oc.offset_top_w_eu = rc.offset_top_w_eu;
        oc.tag_act = 4;
        oc.offset_norm_x = 0;
        oc.offset_hidden = 0x1000;
        oc.offset_moe_swiglu = 0x2000;
        oc.fuse_residual_add = true;
        emit_moe_ffn_decode_onchip_4core(cmd, oc, msg);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, 0x20000);
        emu.alloc_region(9, off_router + w_router_bf16.size() * 2u + 4096u);
        emu.alloc_region(13, 4096u);
        emu.write_region(4, oc.offset_norm_x, x_bf16.data(), x_bf16.size() * 2u);
        emu.write_region(4, oc.offset_hidden, hid_bf16.data(), hid_bf16.size() * 2u);
        emu.write_region(9, off_g, buf_g.data(), buf_g.size());
        emu.write_region(9, off_u, buf_u.data(), buf_u.size());
        emu.write_region(9, off_d, buf_d.data(), buf_d.size());
        emu.write_region(9, off_router, w_router_bf16.data(), w_router_bf16.size() * 2u);
        emu.write_region(13, 0, iota.data(), iota.size() * 4u);

        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] moe_onchip %s: %s\n", topo.to_string().c_str(), er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got(H);
        emu.read_region(4, oc.offset_hidden, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "moe_onchip_gather");
    }
}

TEST_CASE(g3_emu_hc_qsa_ple_and_vit_primitives) {
    DetRng rng(0xFEEDFACE8765ULL);

    // 1. HC Init + Mix + Combine vs exact CPU reference
    {
        const uint32_t M = 2, H = 128, HC = 2, LR = 32;
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.6f, 0.6f));
        auto w_norm = make_rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto pw_dn = make_rand_dq2_weight(rng, LR, HC * H, 8u, 32u);
        auto pw_inj = make_rand_dq2_weight(rng, HC, HC * H, 8u, 32u);
        auto pw_up = make_rand_dq2_weight(rng, HC * H, LR, 8u, 32u);
        auto blk_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.5f, 0.5f));

        auto x_f = bf16_vec_to_f32(x_bf16);
        std::vector<float> res_hc(M * HC * H);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t s = 0; s < HC; ++s)
                std::memcpy(&res_hc[(m * HC + s) * H], &x_f[m * H], H * 4u);

        std::vector<float> ref_mixed(M * H), ref_inj(M * HC), ref_comb(M * HC * H);
        hc_mix_ref_f32(res_hc.data(), w_norm.data(),
                       simulate_dq2_to_f32(pw_dn).data(),
                       simulate_dq2_to_f32(pw_up).data(),
                       simulate_dq2_to_f32(pw_inj).data(),
                       M, H, HC, LR, 1e-6f, ref_mixed.data(), ref_inj.data());
        hc_combine_ref_f32(res_hc.data(), bf16_vec_to_f32(blk_bf16).data(), ref_inj.data(),
                           M, H, HC, ref_comb.data());

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        HcInitConfig hi;
        hi.M = M; hi.hidden_size = H; hi.hc_mult = HC;
        hi.offset_input = 0x0; hi.offset_output = 0x2000;
        emit_hc_init_4core(cmd, hi);

        HcMixConfig hm;
        hm.M = M; hm.hidden_size = H; hm.hc_mult = HC; hm.hc_low_rank = LR;
        hm.down_bits = 8; hm.up_bits = 8; hm.inject_bits = 8;
        hm.offset_res_hc = 0x2000; hm.offset_xn = 0x4000; hm.offset_lo = 0x6000;
        hm.offset_gate = 0x8000; hm.offset_mixed = 0xA000; hm.offset_inject = 0xC000;
        hm.offset_w_norm = 0x0;
        hm.offset_w_down = 0x2000; hm.offset_q_down = 0x10000;
        hm.offset_w_inject = 0x12000; hm.offset_q_inject = 0x14000;
        hm.offset_w_up = 0x16000; hm.offset_q_up = 0x24000;
        emit_hc_mix_4core(cmd, hm);

        HcCombineConfig hc;
        hc.M = M; hc.hidden_size = H; hc.hc_mult = HC;
        hc.offset_res_hc = 0x2000; hc.offset_block_out = 0xE000;
        hc.offset_inject = 0xC000; hc.offset_res_out = 0x10000;
        emit_hc_combine_4core(cmd, hc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, 0x20000);
        emu.alloc_region(9, 0x30000);
        emu.write_region(4, hi.offset_input, x_bf16.data(), x_bf16.size() * 2u);
        emu.write_region(4, hc.offset_block_out, blk_bf16.data(), blk_bf16.size() * 2u);
        emu.write_region(9, hm.offset_w_norm, w_norm.data(), w_norm.size() * 4u);
        upload_dq2_weight(emu, 9, hm.offset_w_down, 9, hm.offset_q_down, pw_dn);
        upload_dq2_weight(emu, 9, hm.offset_w_inject, 9, hm.offset_q_inject, pw_inj);
        upload_dq2_weight(emu, 9, hm.offset_w_up, 9, hm.offset_q_up, pw_up);
        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] hc: %s\n", er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got_mix(M * H), got_comb(M * HC * H);
        emu.read_region(4, hm.offset_mixed, got_mix.data(), got_mix.size() * 2u);
        emu.read_region(4, hc.offset_res_out, got_comb.data(), got_comb.size() * 2u);
        assert_accuracy_ok(ref_mixed, bf16_vec_to_f32(got_mix), 0.999, "hc_mix");
        assert_accuracy_ok(ref_comb, bf16_vec_to_f32(got_comb), 0.999, "hc_combine");
    }

    // 2. QSA Lightning Indexer Scoring vs qsa_indexer_score_ref_f32
    {
        const uint32_t M = 3, n_pool = 32, nh = 4, D = 64;
        auto q_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * nh * D, -0.5f, 0.5f));
        auto k_bf16 = f32_vec_to_bf16(make_rand_f32(rng, n_pool * D, -0.5f, 0.5f));
        std::vector<float> mask(M * n_pool, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t p = 20 + m; p < n_pool; ++p) mask[m * n_pool + p] = -1e9f;

        std::vector<float> ref_sc(M * n_pool, 0.0f);
        qsa_indexer_score_ref_f32(bf16_vec_to_f32(q_bf16).data(),
                                  bf16_vec_to_f32(k_bf16).data(),
                                  mask.data(), M, n_pool, nh, D, ref_sc.data());

        QsaIndexerScoreConfig qs;
        qs.M = M; qs.n_pool = n_pool; qs.idx_n_heads = nh; qs.idx_head_dim = D;
        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_qsa_indexer_score_4core(cmd, qs);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(qs.tag_q_idx, q_bf16.size() * 2u + 256u);
        emu.alloc_region(qs.tag_k_pool, k_bf16.size() * 2u + 256u);
        emu.alloc_region(qs.tag_mask, mask.size() * 4u + 256u);
        emu.alloc_region(qs.tag_scores, ref_sc.size() * 4u + 256u);
        emu.write_region(qs.tag_q_idx, 0, q_bf16.data(), q_bf16.size() * 2u);
        emu.write_region(qs.tag_k_pool, 0, k_bf16.data(), k_bf16.size() * 2u);
        emu.write_region(qs.tag_mask, 0, mask.data(), mask.size() * 4u);

        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);
        std::vector<float> got_sc(M * n_pool);
        emu.read_region(qs.tag_scores, 0, got_sc.data(), got_sc.size() * 4u);
        // Compare visible entries (non-masked)
        std::vector<float> ref_vis, got_vis;
        for (size_t i = 0; i < ref_sc.size(); ++i) {
            if (mask[i] > -1e8f) { ref_vis.push_back(ref_sc[i]); got_vis.push_back(got_sc[i]); }
        }
        assert_accuracy_ok(ref_vis, got_vis, 0.999, "qsa_indexer_score");
    }

    // 3. PLE Layer (BF16 K/V + Grouped RMSNorm + Signed-Sqrt Gate + Dilated Conv1d + SiLU + Residual)
    {
        const uint32_t M = 2, H = 64, HC = 2, PE = 64, CK = 4, DIL = 2;
        const uint32_t hist = (CK - 1u) * DIL;
        auto ple_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * PE, -0.5f, 0.5f));
        auto res_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * HC * H, -0.5f, 0.5f));
        auto wk_bf16 = f32_vec_to_bf16(make_rand_f32(rng, HC * H * PE, -0.4f, 0.4f));
        auto wv_bf16 = f32_vec_to_bf16(make_rand_f32(rng, H * PE, -0.4f, 0.4f));
        auto nk = make_rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto nq = make_rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto nc = make_rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto cw = make_rand_f32(rng, CK * HC * H, -0.3f, 0.3f);
        auto cs = make_rand_f32(rng, hist * HC * H, -0.2f, 0.2f);
        auto cs_ref = cs;
        std::vector<float> ref_out(M * HC * H);
        ple_layer_ref_f32(bf16_vec_to_f32(ple_bf16).data(), bf16_vec_to_f32(res_bf16).data(),
                          bf16_vec_to_f32(wk_bf16).data(), bf16_vec_to_f32(wv_bf16).data(),
                          nk.data(), nq.data(), nc.data(), cw.data(), cs_ref.data(),
                          M, 1u, H, HC, PE, CK, DIL, 1e-6f, ref_out.data());

        PleLayerConfig pl;
        pl.M = M; pl.hidden_size = H; pl.hc_mult = HC; pl.ple_emb_dim = PE;
        pl.conv_kernel = CK; pl.conv_dilation = DIL; pl.kv_weights_are_bf16 = true;
        pl.offset_ple_emb = 0x0; pl.offset_res_hc = 0x2000;
        pl.offset_key = 0x4000; pl.offset_value = 0x6000; pl.offset_conv_buf = 0x8000;
        pl.offset_w_key = 0x0; pl.offset_w_value = 0x8000;
        pl.offset_norm_key = 0xC000; pl.offset_norm_query = 0xD000; pl.offset_norm_conv = 0xE000;
        pl.offset_conv_w = 0x0; pl.offset_conv_state = 0x0;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 2, true});
        emit_ple_layer_4core(cmd, pl);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(pl.tag_act, 0x20000);
        emu.alloc_region(pl.tag_weights, 0x10000);
        emu.alloc_region(pl.tag_conv_w, cw.size() * 4u + 256u);
        emu.alloc_region(pl.tag_conv_state, cs.size() * 4u + 256u);
        emu.write_region(pl.tag_act, pl.offset_ple_emb, ple_bf16.data(), ple_bf16.size() * 2u);
        emu.write_region(pl.tag_act, pl.offset_res_hc, res_bf16.data(), res_bf16.size() * 2u);
        emu.write_region(pl.tag_weights, pl.offset_w_key, wk_bf16.data(), wk_bf16.size() * 2u);
        emu.write_region(pl.tag_weights, pl.offset_w_value, wv_bf16.data(), wv_bf16.size() * 2u);
        emu.write_region(pl.tag_weights, pl.offset_norm_key, nk.data(), nk.size() * 4u);
        emu.write_region(pl.tag_weights, pl.offset_norm_query, nq.data(), nq.size() * 4u);
        emu.write_region(pl.tag_weights, pl.offset_norm_conv, nc.data(), nc.size() * 4u);
        emu.write_region(pl.tag_conv_w, 0, cw.data(), cw.size() * 4u);
        emu.write_region(pl.tag_conv_state, 0, cs.data(), cs.size() * 4u);

        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] ple: %s\n", er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got(M * HC * H);
        emu.read_region(pl.tag_act, pl.offset_res_hc, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "ple_layer");
    }

    // 4. Multi-Group Chained Execution (OutputHead with Softcap + Non-16 Vocab + LMEM re-poison between groups)
    {
        const uint32_t M = 2, H = 256, V = 131;
        auto h_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.8f, 0.8f));
        auto nw = make_rand_f32(rng, H, 0.7f, 1.3f);
        auto pw_lm = make_rand_dq2_weight(rng, V, H, 8u, 32u, kSymZpQ8_0);
        auto h_f = bf16_vec_to_f32(h_bf16);
        std::vector<float> normed(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t i = 0; i < H; ++i) ss += static_cast<double>(h_f[m * H + i]) * h_f[m * H + i];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
            for (uint32_t i = 0; i < H; ++i) normed[m * H + i] = bf16_to_f32(f32_to_bf16(h_f[m * H + i] * inv * nw[i]));
        }
        auto ref_logits = matmul_nt_f32(normed, simulate_dq2_to_f32(pw_lm), M, H, V);
        for (float& v : ref_logits) v = 30.0f * std::tanh(v / 30.0f);

        OutputHeadConfig oh;
        oh.M = M; oh.hidden_size = H; oh.vocab_size = V;
        oh.lm_head_bits = 8; oh.lm_head_sym_zp = kSymZpQ8_0;
        oh.logit_softcap = 30.0f;
        oh.offset_input = 0x0; oh.offset_norm_tmp = 0x4000;
        oh.offset_output_norm_w = 0x0;
        oh.offset_lm_head_w = 0x1000;
        oh.offset_lm_head_q = align_up_sz(0x1000 + pw_lm.weights.size(), 256u);

        auto cmd = jit_output_head_4core(oh, 4, 0);
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(oh.tag_input, 0x10000);
        emu.alloc_region(oh.tag_head_weights, oh.offset_lm_head_q + pw_lm.scale_bf16.size() * 2u + 256u);
        emu.alloc_region(oh.tag_logits, M * V * 2u + 256u);
        emu.write_region(oh.tag_input, oh.offset_input, h_bf16.data(), h_bf16.size() * 2u);
        emu.write_region(oh.tag_head_weights, oh.offset_output_norm_w, nw.data(), nw.size() * 4u);
        upload_dq2_weight(emu, oh.tag_head_weights, oh.offset_lm_head_w,
                          oh.tag_head_weights, oh.offset_lm_head_q, pw_lm);

        auto er = emu.execute_groups({&cmd}, /*poison_lmem=*/true);
        ASSERT_TRUE(er.ok);
        std::vector<uint16_t> got(M * V);
        emu.read_region(oh.tag_logits, 0, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_logits, bf16_vec_to_f32(got), 0.999, "output_head_softcap_tail");
    }

#ifdef CV84X6_HAS_GGML_PLAN
    // 5. MTP Prologue vs cpu_ref_mtp_prologue
    {
        const uint32_t M = 2, H = 256;
        auto e_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.6f, 0.6f));
        auto h_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.6f, 0.6f));
        auto enw = make_rand_f32(rng, H, 0.7f, 1.3f);
        auto hnw = make_rand_f32(rng, H, 0.7f, 1.3f);
        auto pw_eh = make_rand_dq2_weight(rng, H, 2u * H, 4u, 32u);

        std::vector<float> ref_hid(M * H);
        cpu_ref_mtp_prologue(bf16_vec_to_f32(e_bf16).data(), bf16_vec_to_f32(h_bf16).data(),
                             enw.data(), hnw.data(), simulate_dq2_to_f32(pw_eh).data(), nullptr,
                             M, H, 1e-6f, 1e-6f, ref_hid.data());

        MtpPrologueConfig pc;
        pc.M = M; pc.hidden_size = H; pc.eh_bits = 4u;
        pc.offset_e_in = 0x0; pc.offset_h_in = 0x2000;
        pc.offset_eh_concat = 0x4000; pc.offset_hidden_out = 0x8000;
        pc.offset_enorm_w = 0x0; pc.offset_hnorm_w = 0x1000;
        pc.offset_eh_w = 0x2000;
        pc.offset_eh_q = align_up_sz(0x2000 + pw_eh.weights.size(), 256u);

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        uint16_t msg = 0x18;
        emit_mtp_prologue_4core(cmd, pc, msg);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(pc.tag_act, 0x10000);
        emu.alloc_region(pc.tag_weights, pc.offset_eh_q + pw_eh.scale_zp.size() * 4u + 256u);
        emu.write_region(pc.tag_act, pc.offset_e_in, e_bf16.data(), e_bf16.size() * 2u);
        emu.write_region(pc.tag_act, pc.offset_h_in, h_bf16.data(), h_bf16.size() * 2u);
        emu.write_region(pc.tag_weights, pc.offset_enorm_w, enw.data(), enw.size() * 4u);
        emu.write_region(pc.tag_weights, pc.offset_hnorm_w, hnw.data(), hnw.size() * 4u);
        upload_dq2_weight(emu, pc.tag_weights, pc.offset_eh_w, pc.tag_weights, pc.offset_eh_q, pw_eh);

        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);
        std::vector<uint16_t> got(M * H);
        emu.read_region(pc.tag_act, pc.offset_hidden_out, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_hid, bf16_vec_to_f32(got), 0.999, "mtp_prologue");
    }
#endif
}

TEST_CASE(g3_emu_vit_attention_and_moe_prefill_and_multidomain_chain) {
    DetRng rng(0x9876543210ABULL);

    // 1. ViT Bidirectional Attention (both RoPE=true and RoPE=false learned-pos modes)
    for (bool use_rope : {false, true}) {
        const uint32_t S = 16, nh = 4, D = 32;
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, D, s_pad, b_kv);
        const uint32_t H = nh * D;

        auto qkv_bf16 = f32_vec_to_bf16(make_rand_f32(rng, S * 3u * H, -0.5f, 0.5f));
        std::vector<float> cos_t(S * (D / 2u), 1.0f), sin_t(S * (D / 2u), 0.0f);
        if (use_rope) {
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t d = 0; d < D / 2u; ++d) {
                    float ang = static_cast<float>(s + 1u) * (0.05f * static_cast<float>(d + 1u));
                    cos_t[s * (D / 2u) + d] = std::cos(ang);
                    sin_t[s * (D / 2u) + d] = std::sin(ang);
                }
            }
        }
        std::vector<float> tail_mask(b_kv, 0.0f);
        const uint32_t rem = S % b_kv;
        if (rem != 0) {
            for (uint32_t i = rem; i < b_kv; ++i) tail_mask[i] = -1e9f;
        }

        // Exact FP32 reference for bidirectional Vision Attention
        auto qkv_f = bf16_vec_to_f32(qkv_bf16);
        std::vector<float> Q(nh * S * D), K(nh * S * D), V(nh * S * D);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < nh; ++h) {
                for (uint32_t d = 0; d < D; ++d) {
                    Q[(h * S + s) * D + d] = qkv_f[s * 3u * H + h * D + d];
                    K[(h * S + s) * D + d] = qkv_f[s * 3u * H + H + h * D + d];
                    V[(h * S + s) * D + d] = qkv_f[s * 3u * H + 2u * H + h * D + d];
                }
                if (use_rope) {
                    for (uint32_t d = 0; d < D / 2u; ++d) {
                        float c = cos_t[s * (D / 2u) + d], sn = sin_t[s * (D / 2u) + d];
                        float q0 = Q[(h * S + s) * D + d], q1 = Q[(h * S + s) * D + d + D / 2u];
                        Q[(h * S + s) * D + d] = q0 * c - q1 * sn;
                        Q[(h * S + s) * D + d + D / 2u] = q1 * c + q0 * sn;
                        float k0 = K[(h * S + s) * D + d], k1 = K[(h * S + s) * D + d + D / 2u];
                        K[(h * S + s) * D + d] = k0 * c - k1 * sn;
                        K[(h * S + s) * D + d + D / 2u] = k1 * c + k0 * sn;
                    }
                }
            }
        }
        std::vector<float> ref_out(S * H, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t i = 0; i < S; ++i) {
                std::vector<float> sc(S);
                float mx = -1e30f;
                for (uint32_t j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += Q[(h * S + i) * D + d] * K[(h * S + j) * D + d];
                    sc[j] = static_cast<float>(dot) * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sm = 0.0;
                for (uint32_t j = 0; j < S; ++j) { sc[j] = std::exp(sc[j] - mx); sm += sc[j]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < S; ++j) acc += (sc[j] / sm) * V[(h * S + j) * D + d];
                    ref_out[i * H + h * D + d] = static_cast<float>(acc);
                }
            }
        }

        VisionAttentionConfig vc;
        vc.S = S; vc.n_heads = nh; vc.head_dim = D; vc.apply_rope = use_rope;
        vc.offset_qkv = 0x0;
        vc.offset_k_rot = 0x10000;
        vc.offset_v_pad = 0x20000;
        vc.offset_out = 0x30000;
        vc.offset_rope_cos = 0x0;
        vc.offset_rope_sin = 0x2000;
        vc.offset_tail_mask = 0x4000;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_vision_attention_4core(cmd, vc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(vc.tag_act, 0x40000);
        emu.alloc_region(vc.tag_rope_mask, 0x8000);
        emu.write_region(vc.tag_act, vc.offset_qkv, qkv_bf16.data(), qkv_bf16.size() * 2u);
        emu.write_region(vc.tag_rope_mask, vc.offset_rope_cos, cos_t.data(), cos_t.size() * 4u);
        emu.write_region(vc.tag_rope_mask, vc.offset_rope_sin, sin_t.data(), sin_t.size() * 4u);
        emu.write_region(vc.tag_rope_mask, vc.offset_tail_mask, tail_mask.data(), tail_mask.size() * 4u);
        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] vit_attn rope=%d: %s\n", use_rope ? 1 : 0, er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got(S * H);
        emu.read_region(vc.tag_act, vc.offset_out, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, use_rope ? "vit_rope" : "vit_learned_pos");
    }

    // 2. Bucketed Sparse MoE Prefill (M=8, E=8, top_k=2, shared expert + scalar gate)
    {
        const uint32_t M = 8, H = 256, FFN_E = 128, FFN_S = 128, E = 8, K_TOP = 2;
        std::vector<Dq2PackedWeight> g_exps, u_exps, d_exps;
        for (uint32_t e = 0; e < E; ++e) {
            g_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            u_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            d_exps.push_back(make_rand_dq2_weight(rng, H, FFN_E, 4u, 32u));
        }
        auto sh_g = make_rand_dq2_weight(rng, FFN_S, H, 8u, 32u);
        auto sh_u = make_rand_dq2_weight(rng, FFN_S, H, 8u, 32u);
        auto sh_d = make_rand_dq2_weight(rng, H, FFN_S, 8u, 32u);
        auto sh_gate_w = make_rand_f32(rng, H, -0.3f, 0.3f);

        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_g));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_u));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_E, E, 4u, 32u, 0, sl_d));
        std::vector<uint8_t> buf_g, buf_u, buf_d;
        pack_moe_sliced_weight(g_exps, sl_g, buf_g);
        pack_moe_sliced_weight(u_exps, sl_u, buf_u);
        pack_moe_sliced_weight(d_exps, sl_d, buf_d);

        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.5f, 0.5f));
        auto hid_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.5f, 0.5f));
        auto scores = make_rand_f32(rng, M * E, -1.0f, 1.0f);
        MoeRoutingParams rp;
        rp.n_experts = E; rp.top_k = K_TOP; rp.gating_func = MoeGatingFunc::Softmax; rp.normalize_weights = true;
        auto route = moe_route_tokens(scores.data(), M, rp, false);

        // Build exact FP32 reference
        auto x_f = bf16_vec_to_f32(x_bf16);
        auto ref_out = bf16_vec_to_f32(hid_bf16);
        auto sh_gv = matmul_nt_f32(x_f, simulate_dq2_to_f32(sh_g), M, H, FFN_S);
        auto sh_uv = matmul_nt_f32(x_f, simulate_dq2_to_f32(sh_u), M, H, FFN_S);
        std::vector<float> sh_sw(M * FFN_S);
        for (size_t i = 0; i < sh_sw.size(); ++i) sh_sw[i] = (sh_gv[i] / (1.0f + std::exp(-sh_gv[i]))) * sh_uv[i];
        auto sh_dv = matmul_nt_f32(sh_sw, simulate_dq2_to_f32(sh_d), M, FFN_S, H);
        for (uint32_t m = 0; m < M; ++m) {
            double gd = 0.0;
            for (uint32_t k = 0; k < H; ++k) gd += x_f[m * H + k] * sh_gate_w[k];
            float gs = 1.0f / (1.0f + std::exp(-static_cast<float>(gd)));
            for (uint32_t k = 0; k < H; ++k) ref_out[m * H + k] += gs * sh_dv[m * H + k];
            for (uint32_t s = 0; s < K_TOP; ++s) {
                uint32_t eid = route.expert_ids[m * K_TOP + s];
                float ew = route.expert_weights[m * K_TOP + s];
                std::vector<float> xm(x_f.begin() + m * H, x_f.begin() + (m + 1u) * H);
                auto gv = matmul_nt_f32(xm, simulate_dq2_to_f32(g_exps[eid]), 1u, H, FFN_E);
                auto uv = matmul_nt_f32(xm, simulate_dq2_to_f32(u_exps[eid]), 1u, H, FFN_E);
                std::vector<float> sw(FFN_E);
                for (uint32_t i = 0; i < FFN_E; ++i) sw[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
                auto dv = matmul_nt_f32(sw, simulate_dq2_to_f32(d_exps[eid]), 1u, FFN_E, H);
                for (uint32_t i = 0; i < H; ++i) ref_out[m * H + i] += ew * dv[i];
            }
        }

        // Layout weights in tag 9
        auto shift_l = [](MoeSlicedWeightLayout l, uint64_t b) {
            l.w0_base += b; if (l.p1_kb > 0) l.w1_base += b; l.q_base += b; return l;
        };
        uint64_t wcur = 0;
        auto walloc = [&](size_t sz) { uint64_t o = wcur; wcur = align_up_sz(wcur + sz, 4096u); return o; };
        uint64_t off_g = walloc(buf_g.size());
        uint64_t off_u = walloc(buf_u.size());
        uint64_t off_d = walloc(buf_d.size());
        uint64_t off_sg_w = walloc(sh_g.weights.size()), off_sg_q = walloc(sh_g.scale_zp.size() * 4u);
        uint64_t off_su_w = walloc(sh_u.weights.size()), off_su_q = walloc(sh_u.scale_zp.size() * 4u);
        uint64_t off_sd_w = walloc(sh_d.weights.size()), off_sd_q = walloc(sh_d.scale_zp.size() * 4u);
        uint64_t off_sgi = walloc(sh_gate_w.size() * 4u);

        auto sc = plan_moe_scratch_layout(M, H, FFN_E, K_TOP, FFN_S, false);
        const uint64_t base_sc = 0x10000;
        MoeFfnPrefillConfig pc;
        pc.M = M; pc.hidden_size = H; pc.ffn_exp_size = FFN_E;
        pc.gate_bits = 4; pc.up_bits = 4; pc.down_bits = 4;
        pc.tag_weights = 9;
        pc.gate_sliced = shift_l(sl_g, off_g);
        pc.up_sliced = shift_l(sl_u, off_u);
        pc.down_sliced = shift_l(sl_d, off_d);
        pc.has_shared_expert = true; pc.has_shared_gate = true; pc.ffn_shexp_size = FFN_S;
        pc.shexp_gate_bits = 8; pc.shexp_up_bits = 8; pc.shexp_down_bits = 8;
        pc.offset_shexp_gate_w = off_sg_w; pc.offset_shexp_gate_q = off_sg_q;
        pc.offset_shexp_up_w = off_su_w; pc.offset_shexp_up_q = off_su_q;
        pc.offset_shexp_down_w = off_sd_w; pc.offset_shexp_down_q = off_sd_q;
        pc.offset_shexp_gate_inp = off_sgi;
        pc.tag_act = 4;
        pc.offset_norm_x = 0x0;
        pc.offset_hidden = 0x4000;
        pc.offset_packed_in = base_sc + sc.packed_in;
        pc.offset_packed_swiglu = base_sc + sc.packed_swiglu;
        pc.offset_packed_out = base_sc + sc.packed_out;
        pc.offset_shexp_swiglu = base_sc + sc.shexp_swiglu;
        pc.offset_shexp_out = base_sc + sc.shexp_out;
        pc.offset_shexp_gate_f = base_sc + sc.shexp_gate_f;
        pc.offset_gather_tok = base_sc + sc.gather_tok;
        pc.offset_scatter_t = base_sc + sc.scatter_t;
        pc.offset_routing_w_t = base_sc + sc.routing_w_t;

        std::vector<uint32_t> scatter_t(K_TOP * M);
        std::vector<float> rw_t(K_TOP * M);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < K_TOP; ++s) {
                scatter_t[s * M + m] = route.scatter_pos[m * K_TOP + s];
                rw_t[s * M + m] = route.expert_weights[m * K_TOP + s];
            }
        }

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_moe_ffn_prefill_4core(cmd, pc, route);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, base_sc + sc.total_bytes + 4096u);
        emu.alloc_region(9, wcur + 4096u);
        emu.write_region(4, pc.offset_norm_x, x_bf16.data(), x_bf16.size() * 2u);
        emu.write_region(4, pc.offset_hidden, hid_bf16.data(), hid_bf16.size() * 2u);
        emu.write_region(4, pc.offset_gather_tok, route.gather_tok.data(), route.gather_tok.size() * 4u);
        emu.write_region(4, pc.offset_scatter_t, scatter_t.data(), scatter_t.size() * 4u);
        emu.write_region(4, pc.offset_routing_w_t, rw_t.data(), rw_t.size() * 4u);
        emu.write_region(9, off_g, buf_g.data(), buf_g.size());
        emu.write_region(9, off_u, buf_u.data(), buf_u.size());
        emu.write_region(9, off_d, buf_d.data(), buf_d.size());
        upload_dq2_weight(emu, 9, off_sg_w, 9, off_sg_q, sh_g);
        upload_dq2_weight(emu, 9, off_su_w, 9, off_su_q, sh_u);
        upload_dq2_weight(emu, 9, off_sd_w, 9, off_sd_q, sh_d);
        emu.write_region(9, off_sgi, sh_gate_w.data(), sh_gate_w.size() * 4u);

        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] moe_prefill: %s\n", er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got(M * H);
        emu.read_region(4, pc.offset_hidden, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "moe_bucketed_prefill");
    }
}

TEST_CASE(g3_emu_nope_gqa_separate_gate_scaled_softcap_and_4norm_eps) {
    DetRng rng(0xCAFEBABE5240ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};

    // 1. NoPE (has_rope=false) GQA with n_heads=32, n_kv_heads=2, head_dim=128, QK-Norm, separate output gate
    //    Test both decode (M=1) and prefill (M=3) across 1/2/4 cores with NaN-poisoned cos/sin buffer!
    for (uint32_t M : {1u, 3u}) {
        const uint32_t n_h = 32, n_kv = 2, D = 128, max_seq = 64, kv_b = 64, pos_start = 4;
        auto q_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_h * D, -0.4f, 0.4f));
        auto gate_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_h * D, -1.0f, 1.0f));
        auto k_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_kv * D, -0.4f, 0.4f));
        auto v_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * n_kv * D, -0.4f, 0.4f));
        auto qnw = make_rand_f32(rng, D, 0.7f, 1.3f);
        auto knw = make_rand_f32(rng, D, 0.7f, 1.3f);

        std::vector<uint16_t> k_cache_bf16(n_kv * max_seq * D, 0);
        std::vector<uint16_t> v_cache_bf16(n_kv * max_seq * D, 0);
        for (uint32_t h = 0; h < n_kv; ++h) {
            for (uint32_t p = 0; p < pos_start; ++p) {
                for (uint32_t d = 0; d < D; ++d) {
                    k_cache_bf16[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.4f, 0.4f));
                    v_cache_bf16[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.4f, 0.4f));
                }
            }
        }

        auto rope_layout = plan_rope_mask_layout(M, D, kv_b);
        std::vector<uint8_t> rope_buf(static_cast<size_t>(rope_layout.total_bytes), 0xFFu); // Poison cos/sin with NaN!
        auto* mask_p = reinterpret_cast<float*>(rope_buf.data() + rope_layout.mask_off);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t p = 0; p < kv_b; ++p) {
                mask_p[m * kv_b + p] = (p <= pos_start + m) ? 0.0f : -1e9f;
            }
        }

        // Exact FP32 CPU reference (QK-Norm, NO RoPE, GQA attention, separate sigmoid output gate)
        auto q_f = bf16_vec_to_f32(q_bf16);
        auto gate_f = bf16_vec_to_f32(gate_bf16);
        auto k_f = bf16_vec_to_f32(k_bf16);
        auto v_f = bf16_vec_to_f32(v_bf16);
        auto kc_f = bf16_vec_to_f32(k_cache_bf16);
        auto vc_f = bf16_vec_to_f32(v_cache_bf16);
        auto rms_head = [&](float* vec, const float* w) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(vec[d]) * vec[d];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-5f);
            for (uint32_t d = 0; d < D; ++d) vec[d] *= inv * w[d];
        };
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < n_h; ++h) rms_head(&q_f[(m * n_h + h) * D], qnw.data());
            for (uint32_t h = 0; h < n_kv; ++h) {
                float* kp = &k_f[(m * n_kv + h) * D];
                float* vp = &v_f[(m * n_kv + h) * D];
                rms_head(kp, knw.data());
                for (uint32_t d = 0; d < D; ++d) {
                    kc_f[(h * max_seq + pos_start + m) * D + d] = kp[d];
                    vc_f[(h * max_seq + pos_start + m) * D + d] = vp[d];
                }
            }
        }
        std::vector<float> ref_out(M * n_h * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < n_h; ++h) {
                const uint32_t hkv = h / (n_h / n_kv);
                std::vector<float> scores(kv_b);
                float mx = -1e30f;
                for (uint32_t p = 0; p < kv_b; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(q_f[(m * n_h + h) * D + d]) * kc_f[(hkv * max_seq + p) * D + d];
                    }
                    scores[p] = static_cast<float>(dot) * scale + mask_p[m * kv_b + p];
                    if (scores[p] > mx) mx = scores[p];
                }
                double sum = 0.0;
                for (uint32_t p = 0; p < kv_b; ++p) { scores[p] = std::exp(scores[p] - mx); sum += scores[p]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < kv_b; ++p) acc += (scores[p] / sum) * vc_f[(hkv * max_seq + p) * D + d];
                    float g = gate_f[(m * n_h + h) * D + d];
                    ref_out[(m * n_h + h) * D + d] = static_cast<float>(acc) / (1.0f + std::exp(-g));
                }
            }
        }

        for (const CoreTopology& topo : topos) {
            GqaAttentionConfig ac;
            ac.M = M; ac.kv_bucket = kv_b; ac.max_seq = max_seq;
            ac.n_heads = n_h; ac.n_kv_heads = n_kv; ac.head_dim = D;
            ac.has_rope = false;
            ac.has_qk_norm = true; ac.rms_eps = 1e-5f;
            ac.attn_output_gate = true; ac.attn_output_gate_separate = true;
            ac.offset_q = 0x0; ac.offset_attn_gate = 0x10000;
            ac.offset_k = 0x20000; ac.offset_v = 0x28000; ac.offset_out = 0x30000;
            ac.offset_q_norm_w = 0; ac.offset_k_norm_w = 0x1000;
            ac.offset_rope_cos = rope_layout.cos_off;
            ac.offset_rope_sin = rope_layout.sin_off;
            ac.offset_attn_mask = rope_layout.mask_off;
            if (ac.can_shard_queries(topo.num_cores)) ac.kv_ready_msg_id = 0x19;

            MultiCoreCmdBuffer cmd(topo);
            emit_gqa_attention_4core(cmd, ac);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x50000);
            emu.alloc_region(5, k_cache_bf16.size() * 2u + 256u);
            emu.alloc_region(6, v_cache_bf16.size() * 2u + 256u);
            emu.bind_alias_region(7, 5, pos_start * D * 2u, k_cache_bf16.size() * 2u - pos_start * D * 2u);
            emu.bind_alias_region(8, 6, pos_start * D * 2u, v_cache_bf16.size() * 2u - pos_start * D * 2u);
            emu.alloc_region(9, 0x4000);
            emu.alloc_region(10, rope_buf.size() + 256u);

            emu.write_region(4, ac.offset_q, q_bf16.data(), q_bf16.size() * 2u);
            emu.write_region(4, ac.offset_attn_gate, gate_bf16.data(), gate_bf16.size() * 2u);
            emu.write_region(4, ac.offset_k, k_bf16.data(), k_bf16.size() * 2u);
            emu.write_region(4, ac.offset_v, v_bf16.data(), v_bf16.size() * 2u);
            emu.write_region(5, 0, k_cache_bf16.data(), k_cache_bf16.size() * 2u);
            emu.write_region(6, 0, v_cache_bf16.data(), v_cache_bf16.size() * 2u);
            emu.write_region(9, ac.offset_q_norm_w, qnw.data(), qnw.size() * 4u);
            emu.write_region(9, ac.offset_k_norm_w, knw.data(), knw.size() * 4u);
            emu.write_region(10, 0, rope_buf.data(), rope_buf.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] nope_gqa M=%u %s: %s\n", M, topo.to_string().c_str(), er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(M * n_h * D);
            emu.read_region(4, ac.offset_out, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "nope_gqa_sep_gate");
        }
    }

    // 2. LogitSoftcap with pre_scale (logit_scale * x before cap * tanh(. / cap)) & non-256-aligned N
    for (const CoreTopology& topo : topos) {
        const uint32_t M = 2, N = 192; // multiple of 64, not multiple of 256
        const float pre_scale = 0.19611613f, cap = 20.0f;
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * N, -80.0f, 80.0f));
        auto x_f = bf16_vec_to_f32(x_bf16);
        std::vector<float> ref(M * N);
        for (size_t i = 0; i < ref.size(); ++i) {
            ref[i] = cap * std::tanh((pre_scale * x_f[i]) / cap);
        }

        LogitSoftcapConfig sc;
        sc.M = M; sc.N = N; sc.cap = cap; sc.pre_scale = pre_scale;
        sc.tag_input = 12; sc.tag_output = 12;
        sc.offset_input = 0; sc.offset_output = 0;

        MultiCoreCmdBuffer cmd(topo);
        emit_logit_softcap_4core(cmd, sc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(12, 0x4000);
        emu.write_region(12, 0, x_bf16.data(), x_bf16.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<uint16_t> got(M * N);
        emu.read_region(12, 0, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref, bf16_vec_to_f32(got), 0.999, "scaled_logit_softcap");
    }

    // 3. G2 static verification of 4-Norm (distinct post-norm eps=1e-8) + NoPE + separate gate + 202048-vocab head
    for (const CoreTopology& topo : topos) {
        TransformerLayerConfig tc;
        tc.M = 1; tc.kv_bucket = 64; tc.max_seq = 2048;
        tc.hidden_size = 6656; tc.ffn_size = 19968;
        tc.n_heads = 32; tc.n_kv_heads = 2; tc.head_dim = 128; tc.rotary_dim = 128;
        tc.has_rope = false;
        tc.rms_eps = 1e-5f;
        tc.has_qk_norm = true;
        tc.attn_output_gate = true; tc.attn_output_gate_separate = true;
        tc.has_attn_post_norm = true; tc.attn_post_norm_eps = 1e-8f;
        tc.has_ffn_post_norm = true; tc.ffn_post_norm_eps = 1e-8f;
        tc.neuron = plan_neuron_layout(tc.M, tc.hidden_size, tc.ffn_size, tc.n_heads, tc.n_kv_heads, tc.head_dim,
                                       true, 0, 0, 0, false, true);
        tc.rope_mask = plan_rope_mask_layout(tc.M, tc.head_dim, tc.kv_bucket);
        auto lcmd = jit_transformer_layer_4core(tc, topo.num_cores, topo.core_start);
        auto vr = verify_cmd_buffer(lcmd);
        ASSERT_TRUE(vr.ok);

        OutputHeadConfig hc;
        hc.M = 1; hc.hidden_size = 6656; hc.vocab_size = 202048;
        hc.lm_head_bits = 4; hc.group_size = 32;
        hc.rms_eps = 1e-5f;
        hc.logit_scale = 0.19611613f; hc.logit_softcap = 20.0f;
        hc.offset_input = 0; hc.offset_norm_tmp = 0x4000;
        auto hcmd = jit_output_head_4core(hc, topo.num_cores, topo.core_start);
        auto hvr = verify_cmd_buffer(hcmd);
        ASSERT_TRUE(hvr.ok);
    }
}

// ============================================================================
// Lane-Major MoeSlicedWeightLayout Bit-Exact Parity (Decode GDMA_gather + Prefill)
// ============================================================================
TEST_CASE(emu_moe_sliced_lane_major_bit_exact_parity) {
    const uint32_t H = 256, F = 256, E = 8, K = 2, gs = 32;
    DetRng rng(20261224u);
    std::vector<Dq2PackedWeight> g_exps, u_exps, d_exps;
    for (uint32_t e = 0; e < E; ++e) {
        g_exps.push_back(make_rand_dq2_weight(rng, F, H, 4u, gs));
        u_exps.push_back(make_rand_dq2_weight(rng, F, H, 4u, gs));
        d_exps.push_back(make_rand_dq2_weight(rng, H, F, 5u, gs)); // W5 split-plane DownProj!
    }
    auto pack_sliced = [&](const std::vector<Dq2PackedWeight>& exps, const MoeSlicedWeightLayout& sl) {
        std::vector<uint8_t> buf(sl.total_bytes, 0);
        auto write_plane = [&](uint64_t base, uint64_t s_str, uint64_t e_str, uint32_t row_b,
                               auto get_src) {
            const size_t n_per_lane = sl.slice_n / kNpuNum;
            for (uint32_t e = 0; e < E; ++e) {
                const uint8_t* src = get_src(exps[e]);
                for (uint32_t s = 0; s < sl.n_slices; ++s) {
                    uint8_t* dst = buf.data() + base + s * s_str + e * e_str;
                    const uint8_t* s_src = src + s * e_str;
                    if (sl.lane_major) {
                        for (uint32_t r = 0; r < sl.slice_n; ++r) {
                            const size_t lane = r % kNpuNum;
                            const size_t slot = r / kNpuNum;
                            std::memcpy(dst + (lane * n_per_lane + slot) * row_b,
                                        s_src + static_cast<size_t>(r) * row_b, row_b);
                        }
                    } else {
                        std::memcpy(dst, s_src, e_str);
                    }
                }
            }
        };
        write_plane(sl.w0_base, sl.w0_slice_stride, sl.w0_exp_stride, sl.p0_kb,
                    [](const Dq2PackedWeight& p) { return p.weights.data(); });
        if (sl.p1_kb > 0) {
            write_plane(sl.w1_base, sl.w1_slice_stride, sl.w1_exp_stride, sl.p1_kb,
                        [](const Dq2PackedWeight& p) { return p.weights.data() + p.plane1_byte_offset(); });
        }
        write_plane(sl.q_base, sl.q_slice_stride, sl.q_exp_stride, sl.ng * sl.q_elem_bytes,
                    [](const Dq2PackedWeight& p) {
                        return reinterpret_cast<const uint8_t*>(p.scale_zp.data());
                    });
        return buf;
    };

    std::vector<uint16_t> x_bf(H), hid_bf(H);
    for (uint32_t i = 0; i < H; ++i) {
        x_bf[i] = f32_to_bf16(0.25f * std::sin(0.13f * static_cast<float>(i)));
        hid_bf[i] = f32_to_bf16(0.1f * std::cos(0.07f * static_cast<float>(i)));
    }
    std::vector<uint32_t> top_idx_eu(K * 8u, 0u);
    std::vector<float> top_w_eu(K * 8u, 0.0f);
    top_idx_eu[0] = 2u; top_idx_eu[8] = 5u;
    for (uint32_t i = 0; i < 8u; ++i) { top_w_eu[i] = 0.6f; top_w_eu[8u + i] = 0.4f; }

    auto run_decode = [&](bool lane_major) {
        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(F, H, E, 4u, gs, 0, sl_g, lane_major));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(F, H, E, 4u, gs, 0, sl_u, lane_major));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(H, F, E, 5u, gs, 0, sl_d, lane_major));
        ASSERT_EQ(sl_g.lane_major, lane_major);
        ASSERT_EQ(sl_d.lane_major, lane_major);

        auto wg = pack_sliced(g_exps, sl_g);
        auto wu = pack_sliced(u_exps, sl_u);
        auto wd = pack_sliced(d_exps, sl_d);
        const uint64_t off_u = align_up_sz(wg.size(), 4096u);
        const uint64_t off_d = align_up_sz(off_u + wu.size(), 4096u);
        auto shift = [](MoeSlicedWeightLayout sl, uint64_t base) {
            sl.w0_base += base;
            if (sl.p1_kb) sl.w1_base += base;
            sl.q_base += base;
            return sl;
        };
        MoeFfnOnChipDecodeConfig cfg;
        cfg.hidden_size = H; cfg.ffn_exp_size = F; cfg.n_experts = E; cfg.top_k = K;
        cfg.group_size = gs; cfg.gate_bits = 4u; cfg.up_bits = 4u; cfg.down_bits = 5u;
        cfg.tag_act = 4; cfg.tag_routing = 4; cfg.tag_weights = 9;
        cfg.offset_norm_x = 0;
        cfg.offset_hidden = 4096;
        cfg.offset_out = 8192;
        cfg.offset_moe_swiglu = 12288;
        cfg.offset_top_idx_eu = 24576;
        cfg.offset_top_w_eu = 28672;
        cfg.fuse_residual_add = true;
        cfg.gate_sliced = shift(sl_g, 0);
        cfg.up_sliced = shift(sl_u, off_u);
        cfg.down_sliced = shift(sl_d, off_d);

        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        emit_moe_ffn_decode_onchip_4core(cmd, cfg, msg);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, 65536);
        emu.alloc_region(9, off_d + wd.size() + 4096u);
        emu.write_region(4, cfg.offset_norm_x, x_bf.data(), H * 2u);
        emu.write_region(4, cfg.offset_hidden, hid_bf.data(), H * 2u);
        emu.write_region(4, cfg.offset_top_idx_eu, top_idx_eu.data(), top_idx_eu.size() * 4u);
        emu.write_region(4, cfg.offset_top_w_eu, top_w_eu.data(), top_w_eu.size() * 4u);
        emu.write_region(9, 0, wg.data(), wg.size());
        emu.write_region(9, off_u, wu.data(), wu.size());
        emu.write_region(9, off_d, wd.data(), wd.size());
        ASSERT_TRUE(emu.execute(cmd).ok);

        std::vector<uint16_t> out(H);
        emu.read_region(4, cfg.offset_out, out.data(), H * 2u);
        return out;
    };

    const auto ref = run_decode(/*lane_major=*/false);
    const auto got = run_decode(/*lane_major=*/true);
    ASSERT_EQ(std::memcmp(ref.data(), got.data(), H * sizeof(uint16_t)), 0);
}

TEST_CASE(g3_emu_mxfp4_matmul_and_swiglu_exact) {
    DetRng rng(0x4D58465034ULL);
    auto make_mxfp4 = [&](uint32_t N, uint32_t K) {
        const size_t nb = (static_cast<size_t>(N) * K) / 32u;
        std::vector<uint8_t> raw(nb * 17u);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = raw.data() + b * 17u;
            // Exponents around 2^-6 .. 2^-1 (e8m0 in [122..127])
            p[0] = static_cast<uint8_t>(122u + (rng.next_u64() % 6u));
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = static_cast<uint8_t>((b == 0) ? (j & 0x0Fu) : (rng.next_u64() & 0x0Fu));
                uint8_t hi = static_cast<uint8_t>((b == 0) ? ((15 - j) & 0x0Fu) : (rng.next_u64() & 0x0Fu));
                p[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        auto packed = repack_mxfp4_to_dq2_w4_g32(raw.data(), N, K);
        auto ref_w = dequantize_raw_to_f32(raw.data(), static_cast<size_t>(N) * K, GgmlType::MXFP4);
        return std::make_pair(std::move(packed), std::move(ref_w));
    };

    struct ShapeCase { uint32_t M, K, N; };
    const ShapeCase cases[] = {
        {1u, 32u, 64u},    // Edge: K=32 (tk/2=16 < 32 EU stride)
        {1u, 96u, 64u},    // Edge: K=96 (tk/2=48 -> EU stride 64)
        {1u, 768u, 128u},  // Latent MoE K=768 with preload_all_q
        {17u, 128u, 128u}, // Prefill M=17
    };
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};

    for (const auto& sc : cases) {
        auto [packed, ref_w] = make_mxfp4(sc.N, sc.K);
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, sc.M * sc.K, -1.0f, 1.0f));
        auto ref_y = matmul_nt_f32(bf16_vec_to_f32(x_bf16), ref_w, sc.M, sc.K, sc.N);

        for (const CoreTopology& topo : topos) {
            Dq2MatMulConfig mc;
            mc.M = sc.M; mc.K = sc.K; mc.N = sc.N;
            mc.group_size = 32u; mc.weight_bits = 4u;
            mc.sym_zp_bf16 = kSymZpMxfp4;
            mc.tag_input = 4; mc.tag_output = 5; mc.tag_scale_zp = 6; mc.tag_weight = 7;

            auto cmd = jit_dq2_matmul_4core(mc, nullptr, topo.num_cores, topo.core_start);
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [G2-FAIL] mxfp4 %ux%ux%u: %s\n", sc.M, sc.K, sc.N, vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, x_bf16.size() * 2u + 256u);
            emu.alloc_region(5, sc.M * sc.N * 2u + 256u);
            emu.alloc_region(6, packed.scale_bf16.size() * 2u + 256u);
            emu.alloc_region(7, packed.weights.size() + 256u);
            emu.write_region(4, 0, x_bf16.data(), x_bf16.size() * 2u);
            emu.write_region(6, 0, packed.scale_bf16.data(), packed.scale_bf16.size() * 2u);
            emu.write_region(7, 0, packed.weights.data(), packed.weights.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] mxfp4 %ux%ux%u: %s\n", sc.M, sc.K, sc.N, er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(sc.M * sc.N);
            emu.read_region(5, 0, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_y, bf16_vec_to_f32(got), 0.9999, "mxfp4_matmul");
        }
    }

    // Fused SwiGLU with MXFP4 weights (both M=1 decode and M=8 prefill)
    for (uint32_t M : {1u, 8u}) {
        const uint32_t K = 128u, N = 128u;
        auto [pg, rg] = make_mxfp4(N, K);
        auto [pu, ru] = make_mxfp4(N, K);
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * K, -0.8f, 0.8f));
        auto xf = bf16_vec_to_f32(x_bf16);
        auto g_ref = matmul_nt_f32(xf, rg, M, K, N);
        auto u_ref = matmul_nt_f32(xf, ru, M, K, N);
        std::vector<float> ref_y(M * N);
        for (size_t i = 0; i < ref_y.size(); ++i) {
            ref_y[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        }

        const uint64_t off_uw = align_up_sz(pg.weights.size(), 256u);
        const uint64_t off_gq = align_up_sz(off_uw + pu.weights.size(), 256u);
        const uint64_t off_uq = align_up_sz(off_gq + pg.scale_bf16.size() * 2u, 256u);

        Dq2FusedSwiGluConfig fc;
        fc.M = M; fc.K = K; fc.N = N; fc.group_size = 32u;
        fc.gate_bits = 4u; fc.up_bits = 4u;
        fc.gate_sym_zp_bf16 = kSymZpMxfp4; fc.up_sym_zp_bf16 = kSymZpMxfp4;
        fc.tag_input = 4; fc.tag_output = 5; fc.tag_weight = 9; fc.tag_scale_zp = 9;
        fc.offset_gate_w = 0; fc.offset_up_w = off_uw;
        fc.offset_gate_q = off_gq; fc.offset_up_q = off_uq;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_dq2_fused_swiglu_4core(cmd, fc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, x_bf16.size() * 2u + 256u);
        emu.alloc_region(5, M * N * 2u + 256u);
        emu.alloc_region(9, off_uq + pu.scale_bf16.size() * 2u + 256u);
        emu.write_region(4, 0, x_bf16.data(), x_bf16.size() * 2u);
        emu.write_region(9, 0, pg.weights.data(), pg.weights.size());
        emu.write_region(9, off_uw, pu.weights.data(), pu.weights.size());
        emu.write_region(9, off_gq, pg.scale_bf16.data(), pg.scale_bf16.size() * 2u);
        emu.write_region(9, off_uq, pu.scale_bf16.data(), pu.scale_bf16.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> got(M * N);
        emu.read_region(5, 0, got.data(), got.size() * 2u);
        assert_accuracy_ok(ref_y, bf16_vec_to_f32(got), 0.9999, "mxfp4_fused_swiglu");
    }
}

TEST_CASE(g3_emu_gdn_batched_recurrence_matches_every_slot) {
    auto compare = [](uint32_t cores, uint32_t d, uint32_t ratio, uint32_t tokens,
                      uint32_t slots, bool bf16, bool expect_grouped,
                      int accepted = -1, bool keep = false) {
        const uint32_t nk = 2u * cores, nv = nk * ratio;
        const uint32_t m = slots * tokens, conv = (2u * nk + nv) * d, val = nv * d;
        const auto nl = plan_neuron_layout(m, 256, 256, 4, 4, 64, false, nk, nv, d);
        GdnCoreConfig gc;
        gc.M = m;
        gc.n_seqs = slots;
        gc.num_k_heads = nk;
        gc.num_v_heads = nv;
        gc.head_dim = d;
        gc.serial_short = true;
        gc.slot_conv_w = kSlotGdnConvW;
        gc.rec_state_bf16 = bf16;
        gc.offset_qkv = nl.gdn_qkv;
        gc.offset_z = nl.gdn_z;
        gc.offset_alpha = nl.gdn_alpha;
        gc.offset_beta = nl.gdn_beta;
        gc.offset_conv_buf = nl.gdn_conv_buf;
        gc.offset_qkv_act = nl.gdn_qkv_act;
        gc.offset_gb_buf = nl.gdn_gb_buf;
        gc.offset_o_buf = nl.gdn_o_buf;
        gc.offset_out = nl.attn_out;
        gc.offset_wy_const = nl.gdn_wy_const;
        gc.offset_neg_a = align_up_sz(gc.conv_kernel * conv * 4u, 256u);
        gc.offset_dt_bias = gc.offset_neg_a + 256u;
        gc.offset_ssm_norm = gc.offset_dt_bias + 256u;
        gc.gdn_is_replay = accepted >= 0;
        gc.gdn_replay_keep = keep;
        const uint32_t pending = gc.gdn_is_replay ? 8u : 0u;
        gc.gdn_replay_n_pend = pending;
        gc.spk_slot_stride = pending * nk * d * 4u;
        gc.spv_slot_stride = pending * val * 4u;
        gc.spgb_slot_stride = pending * nv * 8u;
        for (uint32_t s = 0; s < slots && gc.gdn_is_replay; ++s) {
            gc.gdn_replay_n_rep[s] = (static_cast<uint32_t>(accepted) + s) % (pending + 1u);
        }
        const uint32_t hist = gc.gdn_is_replay ? 3u + pending : gc.conv_kernel;
        gc.conv_state_slot_stride = hist * conv * 4u + 256u;
        gc.rec_state_slot_stride = nv * d * d * (bf16 ? 2u : 4u) + 256u;
        size_t tap_loads[2]{};
        auto run = [&](bool grouped, size_t& commands) {
            const char* opt = gc.gdn_is_replay ? "CV84X6_NO_GDN_REPLAY_BATCH" :
                              tokens <= 32 ? "CV84X6_NO_GDN_SERIAL_BATCH" : "CV84X6_NO_GDN_PREFILL_BATCH";
            if (!grouped) setenv(opt, "1", 1);
            MultiCoreCmdBuffer cmd(cores, 0);
            const auto peak = emit_gdn_core_4core(cmd, gc);
            unsetenv(opt);
            cmd.finalize();
            ASSERT_TRUE(peak <= kLaneSize);
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
            commands = cmd.core(0).bdc_cmd_count() + cmd.core(0).gdma_cmd_count();
            for (const auto& p : cmd.patch_table()) {
                if (p.role == PatchRole::Weight && p.slot_id == kSlotGdnConvW) ++tap_loads[grouped];
            }
            IsaEmulator emu;
            DetRng rng(0x351A6u);
            emu.alloc_region(gc.tag_act, nl.total_bytes);
            emu.alloc_region(gc.tag_weights, gc.offset_ssm_norm + d * 4u);
            emu.alloc_region(gc.tag_conv_state, slots * gc.conv_state_slot_stride);
            emu.alloc_region(gc.tag_rec_state, slots * gc.rec_state_slot_stride);
            std::vector<uint8_t> masks;
            fill_gdn_wy_constants(masks);
            emu.write_region(gc.tag_act, gc.offset_wy_const, masks.data(), masks.size());
            auto fill = [&](uint8_t tag, uint64_t off, size_t n, bool half, float lo, float hi) {
                auto data = make_rand_f32(rng, n, lo, hi);
                if (half) emu.write_region(tag, off, f32_vec_to_bf16(data).data(), n * 2u);
                else emu.write_region(tag, off, data.data(), n * 4u);
            };
            fill(gc.tag_act, gc.offset_qkv, m * conv, true, -0.3f, 0.3f);
            fill(gc.tag_act, gc.offset_z, m * val, true, -0.6f, 0.6f);
            fill(gc.tag_act, gc.offset_alpha, m * nv, true, -0.4f, 0.4f);
            fill(gc.tag_act, gc.offset_beta, m * nv, true, -0.4f, 0.4f);
            fill(gc.tag_weights, gc.offset_conv_w, gc.conv_kernel * conv, false, -0.25f, 0.25f);
            fill(gc.tag_weights, gc.offset_neg_a, nv, false, -0.35f, -0.05f);
            fill(gc.tag_weights, gc.offset_dt_bias, nv, false, -0.15f, 0.15f);
            fill(gc.tag_weights, gc.offset_ssm_norm, d, false, 0.7f, 1.3f);
            const std::pair<uint8_t, uint64_t> extra[] = {
                {gc.tag_replay_spk, slots * gc.spk_slot_stride},
                {gc.tag_replay_spv, slots * gc.spv_slot_stride},
                {gc.tag_replay_spgb, slots * gc.spgb_slot_stride},
            };
            for (const auto& [tag, size] : extra) {
                if (!size) continue;
                emu.alloc_region(tag, size);
                fill(tag, 0, size / 4, false, -0.2f, 0.2f);
            }
            for (uint32_t i = 0; i < slots; ++i) {
                fill(gc.tag_conv_state, i * gc.conv_state_slot_stride, hist * conv, false, -0.15f, 0.15f);
                fill(gc.tag_rec_state, i * gc.rec_state_slot_stride, nv * d * d, bf16, -0.05f, 0.05f);
            }
            ASSERT_TRUE(emu.execute(cmd, true).ok);
            // Include the poisoned padding between slots to catch an incorrect DDR pitch.
            const size_t out_bytes = m * val * 2u;
            const size_t conv_off = out_bytes + slots * gc.rec_state_slot_stride;
            std::vector<uint8_t> result(conv_off + slots * gc.conv_state_slot_stride);
            emu.read_region(gc.tag_conv_state, 0, result.data() + conv_off, slots * gc.conv_state_slot_stride);
            emu.read_region(gc.tag_act, gc.offset_out, result.data(), out_bytes);
            emu.read_region(gc.tag_rec_state, 0, result.data() + out_bytes, slots * gc.rec_state_slot_stride);
            for (const auto& [tag, size] : extra) {
                if (!size) continue;
                const size_t pos = result.size();
                result.resize(pos + size);
                emu.read_region(tag, 0, result.data() + pos, size);
            }
            return result;
        };
        size_t before = 0, after = 0;
        const auto ref = run(false, before);
        const auto got = run(true, after);
        ASSERT_TRUE(got == ref);
        ASSERT_TRUE(expect_grouped ? after < before : after == before);
        return tap_loads[1] > 0 && tap_loads[1] < tap_loads[0];
    };
    compare(1, 16, 1, 3, 2, false, true);
    compare(2, 64, 2, 7, 3, true, true);
    compare(4, 128, 3, 32, 1, true, true);
    compare(1, 128, 4, 11, 2, false, true);
    compare(1, 256, 4, 32, 1, true, false);
    // Complete lane groups share four convolution taps across streams.
    ASSERT_TRUE(compare(1, 16, 2, 16, 4, false, true));
    ASSERT_TRUE(compare(2, 64, 1, 32, 5, true, true));
    ASSERT_TRUE(!compare(1, 64, 1, 64, 3, false, true));
    ASSERT_TRUE(compare(2, 128, 3, 64, 4, true, true));
    compare(1, 128, 2, 128, 3, false, true);
    compare(1, 64, 1, 65, 2, true, false);
    // Verify, accept a prefix longer than the next packet, reject all and
    // commit without keeping another speculative packet.
    compare(1, 64, 2, 4, 3, false, true, 1, true);
    compare(2, 128, 3, 1, 1, true, true, 5, true);
    compare(1, 64, 1, 3, 1, true, true, 0, true);
    compare(1, 128, 3, 5, 1, true, true, 8, false);
    compare(2, 128, 2, 4, 2, true, true, 2, true);
}

TEST_CASE(g3_emu_gdn_prefill_fused_stage5_and_1pass_conv_parity) {
    DetRng rng(0x51A5E501ULL);
    // Cover the last lane, a partial lane group, and a partial WY block.
    for (uint32_t M : {64u, 79u}) {
        const uint32_t nk = 4u, nv = M == 64u ? 8u : 12u, D = 128u, ck = 4u;
        const uint32_t key_dim = nk * D, val_dim = nv * D, conv_dim = 2u * key_dim + val_dim;
        auto qkv_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * conv_dim, -0.3f, 0.3f));
        auto z_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * val_dim, -0.6f, 0.6f));
        auto alpha_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * nv, -0.4f, 0.4f));
        auto beta_bf16 = f32_vec_to_bf16(make_rand_f32(rng, M * nv, -0.4f, 0.4f));
        auto conv_w = make_rand_f32(rng, ck * conv_dim, -0.25f, 0.25f);
        auto neg_a = make_rand_f32(rng, nv, -0.35f, -0.05f);
        auto dt_bias = make_rand_f32(rng, nv, -0.15f, 0.15f);
        auto ssm_norm = make_rand_f32(rng, D, 0.7f, 1.3f);
        auto conv_state = make_rand_f32(rng, ck * conv_dim, -0.15f, 0.15f);
        auto rec_state = make_rand_f32(rng, nv * D * D, -0.05f, 0.05f);

        auto run_gdn = [&](bool do_fuse) {
            if (do_fuse) setenv("CV84X6_GDN_FUSE_OUT", "1", 1);
            else unsetenv("CV84X6_GDN_FUSE_OUT");
            auto nl = plan_neuron_layout(M, 256, 256, 4, 4, 64, false, nk, nv, D);
            GdnCoreConfig gc;
            gc.M = M; gc.n_seqs = 1u; gc.use_chunkwise_wy = true;
            gc.num_k_heads = nk; gc.num_v_heads = nv; gc.head_dim = D; gc.conv_kernel = ck;
            gc.offset_qkv = nl.gdn_qkv; gc.offset_z = nl.gdn_z;
            gc.offset_alpha = nl.gdn_alpha; gc.offset_beta = nl.gdn_beta;
            gc.offset_conv_buf = nl.gdn_conv_buf; gc.offset_qkv_act = nl.gdn_qkv_act;
            gc.offset_gb_buf = nl.gdn_gb_buf; gc.offset_o_buf = nl.gdn_o_buf;
            gc.offset_wy_const = nl.gdn_wy_const; gc.offset_out = nl.attn_out;
            gc.offset_conv_w = 0;
            gc.offset_neg_a = align_up_sz(conv_w.size() * 4u, 256u);
            gc.offset_dt_bias = gc.offset_neg_a + 256u;
            gc.offset_ssm_norm = gc.offset_dt_bias + 256u;
            gc.conv_state_slot_stride = ck * conv_dim * 4u;
            gc.rec_state_slot_stride = nv * D * D * 4u;

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
            emit_gdn_core_4core(cmd, gc);
            cmd.finalize();
            unsetenv("CV84X6_GDN_FUSE_OUT");
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(gc.tag_act, nl.total_bytes + 4096u);
            emu.alloc_region(gc.tag_weights, gc.offset_ssm_norm + D * 4u + 256u);
            emu.alloc_region(gc.tag_conv_state, conv_state.size() * 4u + 256u);
            emu.alloc_region(gc.tag_rec_state, rec_state.size() * 4u + 256u);
            std::vector<uint8_t> wy_const;
            fill_gdn_wy_constants(wy_const, kGdnWyChunkSize);
            emu.write_region(gc.tag_act, gc.offset_wy_const, wy_const.data(), wy_const.size());
            emu.write_region(gc.tag_act, gc.offset_qkv, qkv_bf16.data(), qkv_bf16.size() * 2u);
            emu.write_region(gc.tag_act, gc.offset_z, z_bf16.data(), z_bf16.size() * 2u);
            emu.write_region(gc.tag_act, gc.offset_alpha, alpha_bf16.data(), alpha_bf16.size() * 2u);
            emu.write_region(gc.tag_act, gc.offset_beta, beta_bf16.data(), beta_bf16.size() * 2u);
            emu.write_region(gc.tag_weights, gc.offset_conv_w, conv_w.data(), conv_w.size() * 4u);
            emu.write_region(gc.tag_weights, gc.offset_neg_a, neg_a.data(), neg_a.size() * 4u);
            emu.write_region(gc.tag_weights, gc.offset_dt_bias, dt_bias.data(), dt_bias.size() * 4u);
            emu.write_region(gc.tag_weights, gc.offset_ssm_norm, ssm_norm.data(), ssm_norm.size() * 4u);
            emu.write_region(gc.tag_conv_state, 0, conv_state.data(), conv_state.size() * 4u);
            emu.write_region(gc.tag_rec_state, 0, rec_state.data(), rec_state.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            // Check all four convolution taps against the unshifted input.
            // The first three history rows make the same BF16 round trip
            // as the staged projection. V is stored head-major without L2 norm.
            const auto input = bf16_vec_to_f32(qkv_bf16);
            const auto history = bf16_vec_to_f32(f32_vec_to_bf16(conv_state));
            std::vector<float> values(M * val_dim);
            emu.read_region(gc.tag_act, gc.offset_qkv_act + 2ull * key_dim * M * sizeof(float),
                            values.data(), values.size() * sizeof(float));
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t i = 0; i < val_dim; ++i) {
                    const uint32_t ch = 2u * key_dim + i;
                    float sum = 0;
                    for (uint32_t tap = 0; tap < ck; ++tap) {
                        const auto row = t + tap;
                        const float x = row < 3 ? history[(row + 1u) * conv_dim + ch]
                                                : input[(row - 3u) * conv_dim + ch];
                        sum += x * conv_w[tap * conv_dim + ch];
                    }
                    const auto at = (i / D * M + t) * D + i % D;
                    ASSERT_TRUE(std::fabs(values[at] - sum / (1.0f + std::exp(-sum))) < 1e-5f);
                }
            }

            std::vector<uint16_t> out(M * val_dim);
            emu.read_region(gc.tag_act, gc.offset_out, out.data(), out.size() * 2u);
            return out;
        };

        const auto out_fused = run_gdn(/*do_fuse=*/true);
        const auto out_split = run_gdn(/*do_fuse=*/false);
        ASSERT_EQ(std::memcmp(out_fused.data(), out_split.data(), out_fused.size() * sizeof(uint16_t)), 0);
    }

    // 2. 1-Pass GDN Conv (M=1024, D=128): static ISA verify + zero conv_buf DDR traffic vs legacy path
    {
        const uint32_t M = 1024u, nk = 4u, nv = 8u, D = 128u, ck = 4u;
        const uint32_t conv_dim = (2u * nk + nv) * D;
        auto nl = plan_neuron_layout(M, 256, 256, 4, 4, 64, false, nk, nv, D);
        GdnCoreConfig gc;
        gc.M = M; gc.n_seqs = 1u; gc.use_chunkwise_wy = true;
        gc.num_k_heads = nk; gc.num_v_heads = nv; gc.head_dim = D; gc.conv_kernel = ck;
        gc.offset_qkv = nl.gdn_qkv; gc.offset_z = nl.gdn_z;
        gc.offset_alpha = nl.gdn_alpha; gc.offset_beta = nl.gdn_beta;
        gc.offset_conv_buf = nl.gdn_conv_buf; gc.offset_qkv_act = nl.gdn_qkv_act;
        gc.offset_gb_buf = nl.gdn_gb_buf; gc.offset_o_buf = nl.gdn_o_buf;
        gc.offset_wy_const = nl.gdn_wy_const; gc.offset_out = nl.attn_out;
        gc.conv_state_slot_stride = ck * conv_dim * 4u;
        gc.rec_state_slot_stride = nv * D * D * 4u;

        unsetenv("CV84X6_NO_GDN_CONV_1PASS");
        MultiCoreCmdBuffer cmd_1p(CoreTopology{0, 4, true});
        emit_gdn_core_4core(cmd_1p, gc);
        cmd_1p.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd_1p).ok);

        setenv("CV84X6_NO_GDN_CONV_1PASS", "1", 1);
        MultiCoreCmdBuffer cmd_leg(CoreTopology{0, 4, true});
        emit_gdn_core_4core(cmd_leg, gc);
        cmd_leg.finalize();
        unsetenv("CV84X6_NO_GDN_CONV_1PASS");
        ASSERT_TRUE(verify_cmd_buffer(cmd_leg).ok);

        // 1-pass conv keeps 3-row history in LMEM and never touches the DDR conv_buf history prefix [gdn_conv_buf, gdn_qkv)!
        const uint64_t cb_begin = gc.offset_conv_buf;
        const uint64_t cb_end = gc.offset_qkv;
        ASSERT_TRUE(cb_end > cb_begin);
        auto count_conv_buf_dmas = [&](const MultiCoreCmdBuffer& cmd) -> size_t {
            std::vector<DecodedGdma> gdmas;
            ASSERT_TRUE(decode_gdma_stream(cmd.core(0).gdma_data(), cmd.core(0).gdma_size(), gdmas));
            size_t hits = 0;
            for (const auto& d : gdmas) {
                if (d.kind != GdmaKind::Tensor) continue;
                auto in_cb = [&](uint64_t addr) {
                    return extract_tag(addr) == gc.tag_act &&
                           extract_offset(addr) >= cb_begin && extract_offset(addr) < cb_end;
                };
                if (in_cb(d.tensor.src_addr) || in_cb(d.tensor.dst_addr)) ++hits;
            }
            return hits;
        };
        ASSERT_EQ(count_conv_buf_dmas(cmd_1p), 0u);
        ASSERT_TRUE(count_conv_buf_dmas(cmd_leg) > 0u);
    }
}

TEST_CASE(per_head_scalar_attn_gate_and_fused_qkv_g2_g3) {
    DetRng rng(20261226u);
    const std::vector<CoreTopology> topos = {
        {0, 1, false}, {0, 2, false}, {2, 2, false}, {0, 4, false}
    };

    // 1. G2 + G3 NaN-poisoned emulation of per-head scalar attn_gate + fused QKV layout:
    //    - Decode M=1 (normal & split-K when n_kv < num_cores and kv_bucket >= 512)
    //    - Multi-stream CB Decode (M=4, n_streams=4)
    //    - Prefill (M=5 with heads_per_tile>1, and M=17 with heads_per_tile==1)
    struct CaseSpec {
        uint32_t M;
        uint32_t n_streams;
        uint32_t n_h;
        uint32_t n_kv;
        uint32_t D;
        uint32_t R;
        uint32_t kv_b;
        uint32_t max_seq;
        bool use_splitk;
    };
    const std::vector<CaseSpec> cases = {
        {1,  1, 8, 2, 64, 64, 64,  128, false}, // decode M=1, full RoPE
        {1,  1, 8, 2, 64, 32, 512, 512, true},  // decode M=1, partial RoPE + Split-K on 4-core
        {4,  4, 8, 2, 64, 32, 64,  128, false}, // CB decode M=4, n_streams=4, partial RoPE
        {5,  1, 8, 2, 64, 64, 64,  128, false}, // short prefill (heads_per_tile > 1)
        {17, 1, 8, 2, 64, 32, 64,  128, false}, // multi-tile prefill
    };

    for (const auto& cs : cases) {
        const uint32_t q_dim = cs.n_h * cs.D;
        const uint32_t kv_dim = cs.n_kv * cs.D;
        const uint32_t qkv_dim = q_dim + 2u * kv_dim;
        const uint32_t gqa = cs.n_h / cs.n_kv;
        const uint32_t half_R = cs.R / 2u;
        const uint32_t n_tps = cs.M / cs.n_streams;
        const uint32_t pos_start = 4u; // even cell so pos_start*D*2 = 512B (256B aligned)

        auto qkv_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * qkv_dim, -0.7f, 0.7f));
        auto gate_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * cs.n_h, -2.5f, 2.5f));
        auto k_cache_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.n_kv * cs.max_seq * cs.D, -0.5f, 0.5f));
        auto v_cache_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.n_kv * cs.max_seq * cs.D, -0.5f, 0.5f));

        auto qkv_f = bf16_vec_to_f32(qkv_bf16);
        auto gate_f = bf16_vec_to_f32(gate_bf16);

        // Prepare RoPE cos/sin and causal/valid mask
        RopeMaskLayout rope_layout = plan_rope_mask_layout(cs.M, cs.R, cs.kv_b);
        std::vector<uint8_t> rope_buf(static_cast<size_t>(rope_layout.total_bytes), 0);
        std::vector<float> cos_f(cs.M * half_R), sin_f(cs.M * half_R);
        for (uint32_t m = 0; m < cs.M; ++m) {
            const float pos = static_cast<float>(pos_start + (m % n_tps));
            for (uint32_t i = 0; i < half_R; ++i) {
                float theta = pos / std::pow(10000.0f, 2.0f * i / static_cast<float>(cs.R));
                cos_f[m * half_R + i] = std::cos(theta);
                sin_f[m * half_R + i] = std::sin(theta);
            }
        }
        std::memcpy(rope_buf.data() + rope_layout.cos_off, cos_f.data(), cos_f.size() * sizeof(float));
        std::memcpy(rope_buf.data() + rope_layout.sin_off, sin_f.data(), sin_f.size() * sizeof(float));

        std::vector<float> mask_f(cs.M * cs.kv_b, -1e9f);
        for (uint32_t m = 0; m < cs.M; ++m) {
            const uint32_t valid_end = (cs.n_streams > 1u)
                                           ? (pos_start + m + 1u)
                                           : (pos_start + (m % n_tps) + 1u);
            for (uint32_t p = 0; p < std::min(valid_end, cs.kv_b); ++p) {
                mask_f[m * cs.kv_b + p] = 0.0f;
            }
        }
        std::memcpy(rope_buf.data() + rope_layout.mask_off, mask_f.data(), mask_f.size() * sizeof(float));

        // Exact FP32 CPU reference
        auto apply_rope_neox = [&](std::vector<float>& vec, uint32_t m) {
            for (uint32_t i = 0; i < half_R; ++i) {
                float x0 = vec[i], x1 = vec[i + half_R];
                float c = cos_f[m * half_R + i], s = sin_f[m * half_R + i];
                vec[i] = x0 * c - x1 * s;
                vec[i + half_R] = x1 * c + x0 * s;
            }
        };
        auto kc_f = bf16_vec_to_f32(k_cache_bf16);
        auto vc_f = bf16_vec_to_f32(v_cache_bf16);
        for (uint32_t m = 0; m < cs.M; ++m) {
            const uint32_t cell = pos_start + m;
            for (uint32_t hkv = 0; hkv < cs.n_kv; ++hkv) {
                std::vector<float> kv_k(cs.D), kv_v(cs.D);
                for (uint32_t d = 0; d < cs.D; ++d) {
                    kv_k[d] = qkv_f[m * qkv_dim + q_dim + hkv * cs.D + d];
                    kv_v[d] = qkv_f[m * qkv_dim + q_dim + kv_dim + hkv * cs.D + d];
                }
                apply_rope_neox(kv_k, m);
                for (uint32_t d = 0; d < cs.D; ++d) {
                    kc_f[(hkv * cs.max_seq + cell) * cs.D + d] = bf16_to_f32(f32_to_bf16(kv_k[d]));
                    vc_f[(hkv * cs.max_seq + cell) * cs.D + d] = kv_v[d];
                }
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(cs.D));
        std::vector<float> ref_out(cs.M * q_dim, 0.0f);
        for (uint32_t m = 0; m < cs.M; ++m) {
            for (uint32_t h = 0; h < cs.n_h; ++h) {
                const uint32_t hkv = h / gqa;
                std::vector<float> qv(cs.D);
                for (uint32_t d = 0; d < cs.D; ++d) qv[d] = qkv_f[m * qkv_dim + h * cs.D + d];
                apply_rope_neox(qv, m);
                for (uint32_t d = 0; d < cs.D; ++d) qv[d] = bf16_to_f32(f32_to_bf16(qv[d]));

                std::vector<double> scores(cs.kv_b);
                double mx = -1e30;
                for (uint32_t p = 0; p < cs.kv_b; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < cs.D; ++d) dot += qv[d] * kc_f[(hkv * cs.max_seq + p) * cs.D + d];
                    scores[p] = dot * scale + mask_f[m * cs.kv_b + p];
                    mx = std::max(mx, scores[p]);
                }
                double sum = 0.0;
                for (uint32_t p = 0; p < cs.kv_b; ++p) { scores[p] = std::exp(scores[p] - mx); sum += scores[p]; }
                const float sg = 1.0f / (1.0f + std::exp(-gate_f[m * cs.n_h + h]));
                for (uint32_t d = 0; d < cs.D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < cs.kv_b; ++p) acc += (scores[p] / sum) * vc_f[(hkv * cs.max_seq + p) * cs.D + d];
                    ref_out[(m * cs.n_h + h) * cs.D + d] = static_cast<float>(acc) * sg;
                }
            }
        }

        for (const CoreTopology& topo : topos) {
            GqaAttentionConfig ac;
            ac.M = cs.M; ac.n_streams = cs.n_streams;
            ac.kv_bucket = cs.kv_b; ac.max_seq = cs.max_seq;
            ac.n_heads = cs.n_h; ac.n_kv_heads = cs.n_kv; ac.head_dim = cs.D; ac.rotary_dim = cs.R;
            ac.has_rope = true; ac.has_qk_norm = false;
            ac.attn_output_gate = true;
            ac.attn_output_gate_separate = true;
            ac.attn_output_gate_per_head = true;
            ac.offset_q = 0x0;
            ac.offset_k = static_cast<uint64_t>(q_dim) * 2ULL;
            ac.offset_v = static_cast<uint64_t>(q_dim + kv_dim) * 2ULL;
            ac.q_row_stride_elems = qkv_dim;
            ac.kv_row_stride_elems = qkv_dim;
            ac.offset_attn_gate = 0x20000;
            ac.offset_out = 0x30000;
            ac.offset_rope_cos = rope_layout.cos_off;
            ac.offset_rope_sin = rope_layout.sin_off;
            ac.offset_attn_mask = rope_layout.mask_off;
            if (cs.n_streams > 1u) {
                ac.per_token_kv_write = true;
                for (uint32_t s = 0; s < cs.n_streams; ++s) ac.kv_write_tags[s] = static_cast<uint8_t>(20u + s);
            }
            if (cs.use_splitk) {
                ac.offset_splitk_scratch = 0x48000;
                if (ac.can_shard_splitk(topo.num_cores)) {
                    ac.kv_ready_msg_id = 0x19;
                    ac.splitk_ready_msg_id = 0x1A;
                }
            } else if (ac.can_shard_queries(topo.num_cores) || ac.can_shard_streams(topo.num_cores)) {
                ac.kv_ready_msg_id = 0x19;
            }

            MultiCoreCmdBuffer cmd(topo);
            emit_gqa_attention_4core(cmd, ac);
            cmd.finalize();
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [VERIFY-FAIL] per_head_gate M=%u %s: %s\n", cs.M, topo.to_string().c_str(), vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x60000);
            emu.alloc_region(5, k_cache_bf16.size() * 2u + 256u);
            emu.alloc_region(6, v_cache_bf16.size() * 2u + 256u);
            if (cs.n_streams > 1u) {
                for (uint32_t s = 0; s < cs.n_streams; ++s) {
                    const uint64_t shift = static_cast<uint64_t>(pos_start + s) * cs.D * 2ULL;
                    emu.bind_alias_region(static_cast<uint8_t>(20u + s), 5, shift, k_cache_bf16.size() * 2u - shift);
                }
                // V write shares same per-token tag in unified KV; keep V separate via distinct cache offset
                // For unit test with separate tag 5 (K) and tag 6 (V), set per_token_kv_write=false and use kv_write_runs
            } else {
                const uint64_t shift = static_cast<uint64_t>(pos_start) * cs.D * 2ULL;
                emu.bind_alias_region(7, 5, shift, k_cache_bf16.size() * 2u - shift);
                emu.bind_alias_region(8, 6, shift, v_cache_bf16.size() * 2u - shift);
            }
            emu.alloc_region(10, rope_buf.size() + 256u);

            if (cs.n_streams > 1u || cs.use_splitk) {
                // Re-emit with single unified K/V buffer (Tag 5 holds K at 0 and V at v_base) so per_token_kv_write tags work identically to runtime
                const uint64_t kv_sz = align_up_sz(k_cache_bf16.size() * 2u, 4096u);
                // Only tag 5 is bound, even for one active slot of a larger batch.
                ac.per_stream_kv_read = true;
                for (uint32_t s = 0; s < cs.n_streams; ++s) ac.kv_read_tags[s] = 5;
                ac.offset_kv_k_read = 0; ac.offset_kv_v_read = kv_sz;
                ac.offset_kv_k_write = 0; ac.offset_kv_v_write = kv_sz;
                MultiCoreCmdBuffer ucmd(topo);
                emit_gqa_attention_4core(ucmd, ac);
                ucmd.finalize();
                ASSERT_TRUE(verify_cmd_buffer(ucmd).ok);

                IsaEmulator uemu;
                uemu.alloc_region(4, 0x60000);
                uemu.alloc_region(5, kv_sz * 2u + 256u);
                for (uint32_t s = 0; s < cs.n_streams; ++s) {
                    const uint64_t shift = static_cast<uint64_t>(pos_start + s) * cs.D * 2ULL;
                    if (ac.per_token_kv_write) {
                        uemu.bind_alias_region(ac.kv_write_tags[s], 5, shift, kv_sz * 2u - shift);
                    } else {
                        uemu.bind_alias_region(ac.tag_kv_k_write, 5, shift, kv_sz * 2u - shift);
                        uemu.bind_alias_region(ac.tag_kv_v_write, 5, shift, kv_sz * 2u - shift);
                    }
                }
                uemu.alloc_region(10, rope_buf.size() + 256u);
                uemu.write_region(4, ac.offset_q, qkv_bf16.data(), qkv_bf16.size() * 2u);
                uemu.write_region(4, ac.offset_attn_gate, gate_bf16.data(), gate_bf16.size() * 2u);
                uemu.write_region(5, 0, k_cache_bf16.data(), k_cache_bf16.size() * 2u);
                uemu.write_region(5, kv_sz, v_cache_bf16.data(), v_cache_bf16.size() * 2u);
                uemu.write_region(10, 0, rope_buf.data(), rope_buf.size());

                auto er = uemu.execute(ucmd, true);
                if (!er.ok) std::printf("  [EMU-FAIL] per_head_gate CB M=%u %s: %s\n", cs.M, topo.to_string().c_str(), er.error.c_str());
                ASSERT_TRUE(er.ok);
                std::vector<uint16_t> got(cs.M * q_dim);
                uemu.read_region(4, ac.offset_out, got.data(), got.size() * 2u);
                assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "per_head_gate_fused_qkv_cb");
                if (cs.n_streams > 1u) continue;
            }

            emu.write_region(4, ac.offset_q, qkv_bf16.data(), qkv_bf16.size() * 2u);
            emu.write_region(4, ac.offset_attn_gate, gate_bf16.data(), gate_bf16.size() * 2u);
            emu.write_region(5, 0, k_cache_bf16.data(), k_cache_bf16.size() * 2u);
            emu.write_region(6, 0, v_cache_bf16.data(), v_cache_bf16.size() * 2u);
            emu.write_region(10, 0, rope_buf.data(), rope_buf.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] per_head_gate M=%u %s: %s\n", cs.M, topo.to_string().c_str(), er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(cs.M * q_dim);
            emu.read_region(4, ac.offset_out, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "per_head_gate_fused_qkv");
        }
    }

    // 2. Full TransformerLayer G2 static verification for fused QKV (W6) + BF16 per-head gate (N=16)
    //    + GELU_ERF GLU + heterogeneous rotary_dim (64 / 256) across 1/2/4 cores & M=1,4,32
    for (const CoreTopology& topo : topos) {
        for (uint32_t M : {1u, 4u, 32u}) {
            for (uint32_t rdim : {64u, 256u}) {
                TransformerLayerConfig tc;
                tc.M = M; tc.kv_bucket = 64; tc.max_seq = 512;
                tc.hidden_size = 2560; tc.ffn_size = 10240;
                tc.n_heads = 16; tc.n_kv_heads = 4; tc.head_dim = 256; tc.rotary_dim = rdim;
                tc.has_rope = true; tc.has_qk_norm = false;
                tc.fused_qkv = true;
                tc.attn_output_gate = true;
                tc.attn_output_gate_separate = true;
                tc.attn_output_gate_per_head = true;
                tc.ffn_glu_act = GluAct::GeluErf;
                tc.quant.q_bits = 6;
                tc.quant.attn_gate_bits = 16;
                tc.quant.o_bits = 8;
                tc.quant.gate_bits = 4;
                tc.quant.up_bits = 4;
                tc.quant.down_bits = 6;
                tc.neuron = plan_neuron_layout(tc.M, tc.hidden_size, tc.ffn_size, tc.n_heads, tc.n_kv_heads,
                                               tc.head_dim, true, 0, 0, 0, false, true, 0, 0, false, true);
                tc.rope_mask = plan_rope_mask_layout(tc.M, tc.rotary_dim, tc.kv_bucket);
                auto lcmd = jit_transformer_layer_4core(tc, topo.num_cores, topo.core_start);
                auto vr = verify_cmd_buffer(lcmd);
                ASSERT_TRUE(vr.ok);
            }
        }
    }
}

TEST_CASE(post_rope_qk_norm_gqa_124_core) {
    DetRng rng(0x5052514BULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};
    const uint32_t n_h = 8, n_kv = 2, D = 128, max_seq = 512;
    const float eps = 1e-5f;
    const float rope_theta = 100000.0f;

    // Strongly asymmetric weights across halves so RoPE(RMSNorm(x)) != RMSNorm(RoPE(x))
    std::vector<float> qnw(D), knw(D);
    for (uint32_t d = 0; d < D; ++d) {
        qnw[d] = (d < D / 2u) ? (2.5f + 0.02f * float(d)) : (0.25f + 0.005f * float(d - D / 2u));
        knw[d] = (d < D / 2u) ? (0.30f + 0.01f * float(d)) : (2.2f + 0.015f * float(d - D / 2u));
    }

    auto apply_neox_rope = [&](std::vector<float>& v, uint32_t pos) {
        const uint32_t half = D / 2u;
        for (uint32_t i = 0; i < half; ++i) {
            double inv_f = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * i) / static_cast<double>(D));
            double ang = static_cast<double>(pos) * inv_f;
            float c = static_cast<float>(std::cos(ang));
            float s = static_cast<float>(std::sin(ang));
            float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    };
    auto apply_rmsnorm = [&](std::vector<float>& v, const std::vector<float>& w) {
        double ss = 0.0;
        for (float x : v) ss += double(x) * double(x);
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(D)) + eps);
        for (uint32_t d = 0; d < D; ++d) v[d] = v[d] * inv * w[d];
    };

    struct Case { uint32_t M; uint32_t kv_b; uint32_t pos_start; };
    const Case cases[] = {
        {1u, 64u, 7u},
        {1u, 256u, 193u}, // exercises split-K on 4-core when n_kv=2
        {4u, 64u, 8u},    // prefill path
    };

    for (const auto& cs : cases) {
        auto q_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * n_h * D, -2.0f, 2.0f));
        auto k_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * n_kv * D, -2.0f, 2.0f));
        auto v_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * n_kv * D, -2.0f, 2.0f));
        auto kc_bf16 = f32_vec_to_bf16(make_rand_f32(rng, n_kv * max_seq * D, -1.0f, 1.0f));
        auto vc_bf16 = f32_vec_to_bf16(make_rand_f32(rng, n_kv * max_seq * D, -1.0f, 1.0f));

        auto q_f = bf16_vec_to_f32(q_bf16);
        auto k_f = bf16_vec_to_f32(k_bf16);
        auto v_f = bf16_vec_to_f32(v_bf16);
        auto kc_f = bf16_vec_to_f32(kc_bf16);
        auto vc_f = bf16_vec_to_f32(vc_bf16);

        // Reference: RoPE FIRST, then RMSNorm with qnw/knw
        std::vector<float> ref_k_post = kc_f;
        std::vector<float> ref_v_post = vc_f;
        for (uint32_t hkv = 0; hkv < n_kv; ++hkv) {
            for (uint32_t m = 0; m < cs.M; ++m) {
                std::vector<float> kv(k_f.begin() + (m * n_kv + hkv) * D, k_f.begin() + (m * n_kv + hkv + 1u) * D);
                apply_neox_rope(kv, cs.pos_start + m);
                apply_rmsnorm(kv, knw);
                for (uint32_t d = 0; d < D; ++d) {
                    ref_k_post[(hkv * max_seq + cs.pos_start + m) * D + d] = kv[d];
                    ref_v_post[(hkv * max_seq + cs.pos_start + m) * D + d] = v_f[(m * n_kv + hkv) * D + d];
                }
            }
        }
        const uint32_t gqa = n_h / n_kv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> ref_out(cs.M * n_h * D, 0.0f);
        for (uint32_t m = 0; m < cs.M; ++m) {
            const uint32_t valid_len = cs.pos_start + m + 1u;
            for (uint32_t h = 0; h < n_h; ++h) {
                const uint32_t hkv = h / gqa;
                std::vector<float> qv(q_f.begin() + (m * n_h + h) * D, q_f.begin() + (m * n_h + h + 1u) * D);
                apply_neox_rope(qv, cs.pos_start + m);
                apply_rmsnorm(qv, qnw);
                std::vector<double> scores(cs.kv_b, -1e9);
                double mx = -1e30;
                for (uint32_t p = 0; p < valid_len && p < cs.kv_b; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += qv[d] * ref_k_post[(hkv * max_seq + p) * D + d];
                    scores[p] = dot * scale;
                    if (scores[p] > mx) mx = scores[p];
                }
                double sum = 0.0;
                for (uint32_t p = 0; p < cs.kv_b; ++p) { scores[p] = std::exp(scores[p] - mx); sum += scores[p]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < cs.kv_b; ++p) acc += (scores[p] / sum) * ref_v_post[(hkv * max_seq + p) * D + d];
                    ref_out[(m * n_h + h) * D + d] = static_cast<float>(acc);
                }
            }
        }

        RopeMaskLayout rlayout = plan_rope_mask_layout(cs.M, D, cs.kv_b);
        std::vector<uint8_t> rope_buf;
        fill_rope_and_mask_buffer(rope_buf, rlayout, cs.pos_start, cs.M, D, cs.kv_b, rope_theta);

        for (const CoreTopology& topo : topos) {
            GqaAttentionConfig ac;
            ac.M = cs.M; ac.kv_bucket = cs.kv_b; ac.max_seq = max_seq;
            ac.n_heads = n_h; ac.n_kv_heads = n_kv; ac.head_dim = D; ac.rotary_dim = D;
            ac.has_rope = true; ac.rope_interleaved = false;
            ac.has_qk_norm = true; ac.qk_norm_post_rope = true; ac.rms_eps = eps;
            ac.offset_q = 0x0; ac.offset_k = 0x20000; ac.offset_v = 0x28000; ac.offset_out = 0x30000;
            ac.offset_q_norm_w = 0; ac.offset_k_norm_w = 0x1000;
            ac.offset_rope_cos = rlayout.cos_off; ac.offset_rope_sin = rlayout.sin_off;
            ac.offset_attn_mask = rlayout.mask_off;
            ac.offset_splitk_scratch = 0x40000;
            if (ac.can_shard_queries(topo.num_cores) || ac.can_shard_splitk(topo.num_cores)) {
                ac.kv_ready_msg_id = 0x19;
            }
            if (ac.can_shard_splitk(topo.num_cores)) ac.splitk_ready_msg_id = 0x1A;

            MultiCoreCmdBuffer cmd(topo);
            emit_gqa_attention_4core(cmd, ac);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x60000);
            emu.alloc_region(5, kc_bf16.size() * 2u + 256u);
            emu.alloc_region(6, vc_bf16.size() * 2u + 256u);
            emu.bind_alias_region(7, 5, cs.pos_start * D * 2u, kc_bf16.size() * 2u - cs.pos_start * D * 2u);
            emu.bind_alias_region(8, 6, cs.pos_start * D * 2u, vc_bf16.size() * 2u - cs.pos_start * D * 2u);
            emu.alloc_region(9, 0x4000);
            emu.alloc_region(10, rope_buf.size() + 256u);

            emu.write_region(4, ac.offset_q, q_bf16.data(), q_bf16.size() * 2u);
            emu.write_region(4, ac.offset_k, k_bf16.data(), k_bf16.size() * 2u);
            emu.write_region(4, ac.offset_v, v_bf16.data(), v_bf16.size() * 2u);
            emu.write_region(5, 0, kc_bf16.data(), kc_bf16.size() * 2u);
            emu.write_region(6, 0, vc_bf16.data(), vc_bf16.size() * 2u);
            emu.write_region(9, ac.offset_q_norm_w, qnw.data(), qnw.size() * 4u);
            emu.write_region(9, ac.offset_k_norm_w, knw.data(), knw.size() * 4u);
            emu.write_region(10, 0, rope_buf.data(), rope_buf.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] post_rope_qk_norm M=%u kv=%u %s: %s\n",
                                    cs.M, cs.kv_b, topo.to_string().c_str(), er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(cs.M * n_h * D);
            emu.read_region(4, ac.offset_out, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "post_rope_qk_norm_gqa");
        }
    }
}

TEST_CASE(bf16_shared_expert_moe_124_core) {
    DetRng rng(0xBF1654E0ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};
    const uint32_t H = 256, FFN_E = 128, FFN_SH = 128, E = 8, K_TOP = 2;

    // 1. Standalone emit_dq2_fused_swiglu_4core with BF16 weights (M=1 decode & M=4 prefill, 1/2/4-core)
    auto sh_g_bf = f32_vec_to_bf16(make_rand_f32(rng, FFN_SH * H, -0.5f, 0.5f));
    auto sh_u_bf = f32_vec_to_bf16(make_rand_f32(rng, FFN_SH * H, -0.5f, 0.5f));
    auto sh_d_bf = f32_vec_to_bf16(make_rand_f32(rng, H * FFN_SH, -0.5f, 0.5f));
    auto sh_g_f = bf16_vec_to_f32(sh_g_bf);
    auto sh_u_f = bf16_vec_to_f32(sh_u_bf);
    auto sh_d_f = bf16_vec_to_f32(sh_d_bf);

    for (uint32_t M : {1u, 4u}) {
        auto x_bf = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.6f, 0.6f));
        auto x_f = bf16_vec_to_f32(x_bf);
        auto gv = matmul_nt_f32(x_f, sh_g_f, M, H, FFN_SH);
        auto uv = matmul_nt_f32(x_f, sh_u_f, M, H, FFN_SH);
        std::vector<float> ref_sw(M * FFN_SH);
        for (size_t i = 0; i < ref_sw.size(); ++i) {
            ref_sw[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
        }
        auto ref_dn = matmul_nt_f32(ref_sw, sh_d_f, M, FFN_SH, H);

        const uint64_t off_g = 0;
        const uint64_t off_u = align_up_sz(off_g + sh_g_bf.size() * 2u, 4096u);
        const uint64_t off_d = align_up_sz(off_u + sh_u_bf.size() * 2u, 4096u);
        const uint64_t w_sz = align_up_sz(off_d + sh_d_bf.size() * 2u, 4096u);

        for (const CoreTopology& topo : topos) {
            // Standalone fused SwiGLU (BF16)
            {
                Dq2FusedSwiGluConfig fc;
                fc.M = M; fc.K = H; fc.N = FFN_SH; fc.group_size = 32u;
                fc.gate_bits = 16u; fc.up_bits = 16u;
                fc.tag_input = 4; fc.tag_output = 5; fc.tag_weight = 9; fc.tag_scale_zp = 9;
                fc.offset_gate_w = off_g; fc.offset_up_w = off_u;
                MultiCoreCmdBuffer cmd(topo);
                emit_dq2_fused_swiglu_4core(cmd, fc);
                cmd.finalize();
                ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
                IsaEmulator emu;
                emu.alloc_region(4, M * H * 2u + 256u);
                emu.alloc_region(5, M * FFN_SH * 2u + 256u);
                emu.alloc_region(9, w_sz);
                emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(9, off_g, sh_g_bf.data(), sh_g_bf.size() * 2u);
                emu.write_region(9, off_u, sh_u_bf.data(), sh_u_bf.size() * 2u);
                ASSERT_TRUE(emu.execute(cmd, true).ok);
                std::vector<uint16_t> got(M * FFN_SH);
                emu.read_region(5, 0, got.data(), got.size() * 2u);
                assert_accuracy_ok(ref_sw, bf16_vec_to_f32(got), 0.999, "bf16_fused_swiglu");
            }
            // Shared expert prefill helper (ungated BF16 gate/up/down)
            {
                MoeFfnPrefillConfig pc;
                pc.M = M; pc.hidden_size = H; pc.ffn_shexp_size = FFN_SH; pc.group_size = 32u;
                pc.has_shared_expert = true; pc.has_shared_gate = false;
                pc.shexp_gate_bits = 16u; pc.shexp_up_bits = 16u; pc.shexp_down_bits = 16u;
                pc.tag_act = 4; pc.tag_weights = 9;
                pc.offset_norm_x = 0; pc.offset_shexp_swiglu = 0x4000; pc.offset_shexp_out = 0x8000;
                pc.offset_shexp_gate_w = off_g; pc.offset_shexp_up_w = off_u; pc.offset_shexp_down_w = off_d;
                MultiCoreCmdBuffer cmd(topo);
                emit_moe_shared_expert_prefill_4core(cmd, pc);
                cmd.finalize();
                ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
                IsaEmulator emu;
                emu.alloc_region(4, 0x10000);
                emu.alloc_region(9, w_sz);
                emu.write_region(4, pc.offset_norm_x, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(9, off_g, sh_g_bf.data(), sh_g_bf.size() * 2u);
                emu.write_region(9, off_u, sh_u_bf.data(), sh_u_bf.size() * 2u);
                emu.write_region(9, off_d, sh_d_bf.data(), sh_d_bf.size() * 2u);
                ASSERT_TRUE(emu.execute(cmd, true).ok);
                std::vector<uint16_t> got(M * H);
                emu.read_region(4, pc.offset_shexp_out, got.data(), got.size() * 2u);
                assert_accuracy_ok(ref_dn, bf16_vec_to_f32(got), 0.999, "bf16_shexp_prefill");
            }
        }
    }

    // 2. Full Sparse MoE Decode (emit_moe_routed_rows: early overlap + onchip gather + ungated BF16 shexp)
    //    with SIGMOID + exp_probs_b + routed_weight_scale across 1/2/4-core
    {
        std::vector<Dq2PackedWeight> g_exps, u_exps, d_exps;
        for (uint32_t e = 0; e < E; ++e) {
            g_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            u_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            d_exps.push_back(make_rand_dq2_weight(rng, H, FFN_E, 4u, 32u));
        }
        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_g));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_u));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_E, E, 4u, 32u, 0, sl_d));
        std::vector<uint8_t> buf_g, buf_u, buf_d;
        pack_moe_sliced_weight(g_exps, sl_g, buf_g);
        pack_moe_sliced_weight(u_exps, sl_u, buf_u);
        pack_moe_sliced_weight(d_exps, sl_d, buf_d);

        const uint64_t off_g = 0;
        const uint64_t off_u = align_up_sz(off_g + buf_g.size(), 4096u);
        const uint64_t off_d = align_up_sz(off_u + buf_u.size(), 4096u);
        const uint64_t off_sh_g = align_up_sz(off_d + buf_d.size(), 4096u);
        const uint64_t off_sh_u = align_up_sz(off_sh_g + sh_g_bf.size() * 2u, 4096u);
        const uint64_t off_sh_d = align_up_sz(off_sh_u + sh_u_bf.size() * 2u, 4096u);
        const uint64_t off_router = align_up_sz(off_sh_d + sh_d_bf.size() * 2u, 4096u);
        auto shift_layout = [](MoeSlicedWeightLayout l, uint64_t base) {
            l.w0_base += base;
            if (l.p1_kb > 0) l.w1_base += base;
            l.q_base += base;
            return l;
        };
        auto sl_g_s = shift_layout(sl_g, off_g);
        auto sl_u_s = shift_layout(sl_u, off_u);
        auto sl_d_s = shift_layout(sl_d, off_d);

        auto w_router_bf16 = f32_vec_to_bf16(make_rand_f32(rng, E * H, -0.4f, 0.4f));
        auto exp_bias = make_rand_f32(rng, E, -0.3f, 0.3f);
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, H, -0.5f, 0.5f));
        auto hid_bf16 = f32_vec_to_bf16(make_rand_f32(rng, H, -0.5f, 0.5f));
        std::vector<uint32_t> iota(E);
        for (uint32_t e = 0; e < E; ++e) iota[e] = e;

        auto x_f = bf16_vec_to_f32(x_bf16);
        auto ref_out = bf16_vec_to_f32(hid_bf16);
        auto router_logits = matmul_nt_f32(x_f, bf16_vec_to_f32(w_router_bf16), 1u, H, E);
        MoeRoutingParams rp;
        rp.n_experts = E; rp.top_k = K_TOP;
        rp.gating_func = MoeGatingFunc::Sigmoid;
        rp.normalize_weights = true;
        rp.weights_scale = 2.826f;
        auto route = moe_route_tokens(router_logits.data(), 1u, rp, false, exp_bias.data());
        for (uint32_t k = 0; k < K_TOP; ++k) {
            const uint32_t eid = route.expert_ids[k];
            const float ew = route.expert_weights[k];
            auto gv = matmul_nt_f32(x_f, simulate_dq2_to_f32(g_exps[eid]), 1u, H, FFN_E);
            auto uv = matmul_nt_f32(x_f, simulate_dq2_to_f32(u_exps[eid]), 1u, H, FFN_E);
            std::vector<float> sw(FFN_E);
            for (uint32_t i = 0; i < FFN_E; ++i) sw[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
            auto dv = matmul_nt_f32(sw, simulate_dq2_to_f32(d_exps[eid]), 1u, FFN_E, H);
            for (uint32_t i = 0; i < H; ++i) ref_out[i] += ew * dv[i];
        }
        // Ungated BF16 shared expert contribution
        {
            auto gv = matmul_nt_f32(x_f, sh_g_f, 1u, H, FFN_SH);
            auto uv = matmul_nt_f32(x_f, sh_u_f, 1u, H, FFN_SH);
            std::vector<float> sw(FFN_SH);
            for (uint32_t i = 0; i < FFN_SH; ++i) sw[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
            auto dv = matmul_nt_f32(sw, sh_d_f, 1u, FFN_SH, H);
            for (uint32_t i = 0; i < H; ++i) ref_out[i] += dv[i];
        }

        for (const CoreTopology& topo : topos) {
            MultiCoreCmdBuffer cmd(topo);
            uint16_t msg = 0x18;
            MoeRouterTopKConfig rc;
            rc.hidden_size = H; rc.n_experts = E; rc.top_k = K_TOP;
            rc.gating_func = MoeGatingFunc::Sigmoid;
            rc.normalize_weights = true;
            rc.weights_scale = 2.826f;
            rc.has_exp_probs_bias = true;
            rc.offset_exp_probs_bias = 0x1000;
            rc.tag_input = 4; rc.offset_input = 0;
            rc.tag_weight = 9; rc.offset_weight = off_router;
            rc.tag_aux = 13; rc.offset_iota_u32 = 0;
            rc.tag_scratch = 4;
            rc.offset_router_scores = 0x8000;
            rc.offset_top_idx_eu = 0x9000;
            rc.offset_top_w_eu = 0xA000;

            MoeFfnOnChipDecodeConfig oc;
            oc.hidden_size = H; oc.ffn_exp_size = FFN_E; oc.n_experts = E; oc.top_k = K_TOP;
            oc.gate_bits = 4; oc.up_bits = 4; oc.down_bits = 4;
            oc.tag_weights = 9;
            oc.gate_sliced = sl_g_s; oc.up_sliced = sl_u_s; oc.down_sliced = sl_d_s;
            oc.has_shared_expert = true; oc.has_shared_gate = false;
            oc.ffn_shexp_size = FFN_SH;
            oc.shexp_gate_bits = 16u; oc.shexp_up_bits = 16u; oc.shexp_down_bits = 16u;
            oc.tag_shexp_weights = 9;
            oc.offset_shexp_gate_w = off_sh_g;
            oc.offset_shexp_up_w = off_sh_u;
            oc.offset_shexp_down_w = off_sh_d;
            oc.offset_shexp_swiglu = 0x5000;
            oc.tag_routing = 4;
            oc.offset_top_idx_eu = rc.offset_top_idx_eu;
            oc.offset_top_w_eu = rc.offset_top_w_eu;
            oc.tag_act = 4;
            oc.offset_norm_x = 0;
            oc.offset_hidden = 0x1000;
            oc.offset_moe_swiglu = 0x2000;
            oc.fuse_residual_add = true;
            emit_moe_routed_rows(cmd, rc, oc, msg);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x20000);
            emu.alloc_region(9, off_router + w_router_bf16.size() * 2u + 4096u);
            emu.alloc_region(13, 0x2000);
            emu.write_region(4, oc.offset_norm_x, x_bf16.data(), x_bf16.size() * 2u);
            emu.write_region(4, oc.offset_hidden, hid_bf16.data(), hid_bf16.size() * 2u);
            emu.write_region(9, off_g, buf_g.data(), buf_g.size());
            emu.write_region(9, off_u, buf_u.data(), buf_u.size());
            emu.write_region(9, off_d, buf_d.data(), buf_d.size());
            emu.write_region(9, off_sh_g, sh_g_bf.data(), sh_g_bf.size() * 2u);
            emu.write_region(9, off_sh_u, sh_u_bf.data(), sh_u_bf.size() * 2u);
            emu.write_region(9, off_sh_d, sh_d_bf.data(), sh_d_bf.size() * 2u);
            emu.write_region(9, off_router, w_router_bf16.data(), w_router_bf16.size() * 2u);
            emu.write_region(13, 0, iota.data(), iota.size() * 4u);
            emu.write_region(13, rc.offset_exp_probs_bias, exp_bias.data(), exp_bias.size() * 4u);

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] bf16_shexp_onchip %s: %s\n",
                                    topo.to_string().c_str(), er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(H);
            emu.read_region(4, oc.offset_hidden, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "bf16_shexp_moe_decode");
        }
    }
}

TEST_CASE(g3_emu_q5_0_q5_1_w5_block32_and_moe_k704) {
    DetRng rng(0x05050704ULL);
    auto to_f16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
        const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = (u >> 13) & 0x3FFu;
        if (exp <= 0) return sign;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | mant);
    };
    auto make_raw_q5_0 = [&](uint32_t N, uint32_t K) {
        const size_t nb = static_cast<size_t>(N) * (K / 32u);
        std::vector<uint8_t> raw(nb * 22u, 0);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + b * 22u;
            const uint16_t dh = to_f16(0.01f + 0.04f * rng.uniform_f32(0.0f, 1.0f));
            std::memcpy(blk, &dh, 2);
            const uint32_t qh = static_cast<uint32_t>(rng.next_u64());
            std::memcpy(blk + 2, &qh, 4);
            for (int j = 0; j < 16; ++j) blk[6 + j] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        return raw;
    };
    auto make_raw_q5_1 = [&](uint32_t N, uint32_t K) {
        const size_t nb = static_cast<size_t>(N) * (K / 32u);
        std::vector<uint8_t> raw(nb * 24u, 0);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + b * 24u;
            const uint16_t dh = to_f16(0.01f + 0.03f * rng.uniform_f32(0.0f, 1.0f));
            const uint16_t mh = to_f16(rng.uniform_f32(-0.2f, 0.2f));
            std::memcpy(blk, &dh, 2);
            std::memcpy(blk + 2, &mh, 2);
            const uint32_t qh = static_cast<uint32_t>(rng.next_u64());
            std::memcpy(blk + 4, &qh, 4);
            for (int j = 0; j < 16; ++j) blk[8 + j] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        return raw;
    };

    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};
    struct Case { uint32_t M, K, N; bool is_q5_1; bool sym2b; };
    const Case cases[] = {
        {1u, 704u, 128u, false, true},   // Block32 Q5_0 2B sym scale decode (K=704)
        {8u, 704u, 128u, false, true},   // Block32 Q5_0 2B sym scale CB B=8
        {17u, 704u, 128u, false, false}, // Block32 Q5_0 4B scale prefill
        {1u, 704u, 128u, true, false},   // Block32 Q5_1 4B scale decode
        {9u, 384u, 128u, false, true},   // Half128 Q5_0 2B sym scale
        {4u, 256u, 128u, true, false},   // Full256 Q5_1 4B scale
        {2u, 64u, 64u, false, true},     // Small Block32 K=64
    };
    for (const auto& cs : cases) {
        Dq2PackedWeight pk;
        std::vector<float> ref_w;
        if (cs.is_q5_1) {
            auto raw = make_raw_q5_1(cs.N, cs.K);
            ref_w = dequantize_raw_to_f32(raw.data(), static_cast<size_t>(cs.N) * cs.K, GgmlType::Q5_1);
            pk = repack_q5_1_to_dq2_w5_g32(raw.data(), cs.N, cs.K);
        } else {
            auto raw = make_raw_q5_0(cs.N, cs.K);
            ref_w = dequantize_raw_to_f32(raw.data(), static_cast<size_t>(cs.N) * cs.K, GgmlType::Q5_0);
            pk = repack_q5_0_to_dq2_w5_g32(raw.data(), cs.N, cs.K, cs.sym2b);
        }
        auto x_bf16 = f32_vec_to_bf16(make_rand_f32(rng, cs.M * cs.K, -0.8f, 0.8f));
        auto ref_y = matmul_nt_f32(bf16_vec_to_f32(x_bf16), ref_w, cs.M, cs.K, cs.N);

        for (const CoreTopology& topo : topos) {
            Dq2MatMulConfig mc;
            mc.M = cs.M; mc.K = cs.K; mc.N = cs.N;
            mc.group_size = 32u; mc.weight_bits = 5u;
            mc.sym_zp_bf16 = pk.sym_zp_bf16;
            mc.tag_input = 4; mc.tag_output = 5; mc.tag_scale_zp = 6; mc.tag_weight = 7;
            mc.offset_weight_hi = pk.plane1_byte_offset();
            auto cmd = jit_dq2_matmul_4core(mc, nullptr, topo.num_cores, topo.core_start);
            auto vr = verify_cmd_buffer(cmd);
            ASSERT_TRUE(vr.ok);

            const size_t q_bytes = pk.has_sym_scale_2b()
                                       ? pk.scale_bf16.size() * sizeof(uint16_t)
                                       : pk.scale_zp.size() * sizeof(uint32_t);
            IsaEmulator emu;
            emu.alloc_region(4, x_bf16.size() * 2u + 256u, false, true);
            emu.alloc_region(5, cs.M * cs.N * 2u + 256u, true, true);
            emu.alloc_region(6, q_bytes + 256u, false, true);
            emu.alloc_region(7, pk.weights.size() + 256u, false, true);
            emu.write_region(4, 0, x_bf16.data(), x_bf16.size() * 2u);
            if (pk.has_sym_scale_2b()) emu.write_region(6, 0, pk.scale_bf16.data(), q_bytes);
            else emu.write_region(6, 0, pk.scale_zp.data(), q_bytes);
            emu.write_region(7, 0, pk.weights.data(), pk.weights.size());
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(cs.M * cs.N);
            emu.read_region(5, 0, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_y, bf16_vec_to_f32(got), 0.999, "q5_0_q5_1_w5_matmul");
        }
    }

    // Verify sliced MoE layout planning for Q5_0 down_exps at K=704, N=2816, E=128 (2B sym scale!)
    MoeSlicedWeightLayout sl_dn;
    ASSERT_TRUE(plan_moe_sliced_weight_layout(2816u, 704u, 128u, 5u, 32u, kSymZpQ5_0, sl_dn, true));
    ASSERT_TRUE(sl_dn.enabled());
    ASSERT_EQ(sl_dn.p0_kb, 352u);
    ASSERT_EQ(sl_dn.p1_kb, 88u);
    ASSERT_EQ(sl_dn.q_elem_bytes, 2u);
    ASSERT_TRUE(sl_dn.lane_major); // p0_kb = 352 = 11*32 is EU-aligned!
}

TEST_CASE(g3_emu_vit_d72_split2d_rope_and_pool_norm_and_clamped_bf16_mm) {
    DetRng rng(20261228u);
    const std::vector<CoreTopology> topos = {
        {0, 1, false}, {0, 2, false}, {0, 4, false}
    };

    // 1. VisionAttention with D=72 (non-64 multiple!), split-2D NEOX RoPE, QK-Norm, V-Norm
    {
        const uint32_t S = 36u, n_heads = 8u, D = 72u, H = n_heads * D;
        const uint32_t half_D = D / 2u, quarter = D / 4u;
        const float eps = 1e-6f;
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, D, s_pad, b_kv);

        auto q_bf = f32_vec_to_bf16(make_rand_f32(rng, S * H, -0.8f, 0.8f));
        auto k_bf = f32_vec_to_bf16(make_rand_f32(rng, S * H, -0.8f, 0.8f));
        auto v_bf = f32_vec_to_bf16(make_rand_f32(rng, S * H, -0.8f, 0.8f));
        auto qnw = make_rand_f32(rng, D, 0.7f, 1.3f);
        auto knw = make_rand_f32(rng, D, 0.7f, 1.3f);
        std::vector<float> cos_f(S * half_D), sin_f(S * half_D);
        for (uint32_t s = 0; s < S; ++s) {
            const float px = static_cast<float>(s % 6u);
            const float py = static_cast<float>(s / 6u);
            for (uint32_t i = 0; i < quarter; ++i) {
                float inv = 1.0f / std::pow(10000.0f, 2.0f * i / static_cast<float>(half_D));
                cos_f[s * half_D + i] = std::cos(px * inv);
                sin_f[s * half_D + i] = std::sin(px * inv);
                cos_f[s * half_D + quarter + i] = std::cos(py * inv);
                sin_f[s * half_D + quarter + i] = std::sin(py * inv);
            }
        }
        std::vector<float> tmask(b_kv, 0.0f);
        const uint32_t valid_tail = S % b_kv;
        for (uint32_t k = 0; k < b_kv; ++k) {
            tmask[k] = (valid_tail == 0u || k < valid_tail) ? 0.0f : -1e9f;
        }

        // Exact FP32 CPU reference
        auto q_f = bf16_vec_to_f32(q_bf);
        auto k_f = bf16_vec_to_f32(k_bf);
        auto v_f = bf16_vec_to_f32(v_bf);
        auto apply_rmsnorm = [&](float* row, const float* w) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(row[d]) * row[d];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
            for (uint32_t d = 0; d < D; ++d) row[d] = row[d] * inv * (w ? w[d] : 1.0f);
        };
        auto apply_split2d = [&](float* row, const float* c, const float* s) {
            std::vector<float> tmp(D);
            for (uint32_t hi = 0; hi < 2u; ++hi) {
                const uint32_t b = hi * 2u * quarter;
                const uint32_t cb = hi * quarter;
                for (uint32_t i = 0; i < quarter; ++i) {
                    tmp[b + i] = row[b + i] * c[cb + i] - row[b + quarter + i] * s[cb + i];
                    tmp[b + quarter + i] = row[b + quarter + i] * c[cb + i] + row[b + i] * s[cb + i];
                }
            }
            std::memcpy(row, tmp.data(), D * sizeof(float));
        };
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < n_heads; ++h) {
                apply_rmsnorm(&q_f[s * H + h * D], qnw.data());
                apply_rmsnorm(&k_f[s * H + h * D], knw.data());
                apply_rmsnorm(&v_f[s * H + h * D], nullptr);
                apply_split2d(&q_f[s * H + h * D], &cos_f[s * half_D], &sin_f[s * half_D]);
                apply_split2d(&k_f[s * H + h * D], &cos_f[s * half_D], &sin_f[s * half_D]);
            }
        }
        std::vector<float> ref_out(S * H, 0.0f);
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t i = 0; i < S; ++i) {
                std::vector<float> sc(S);
                float mx = -1e30f;
                for (uint32_t j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += q_f[i * H + h * D + d] * k_f[j * H + h * D + d];
                    sc[j] = static_cast<float>(dot);
                    mx = std::max(mx, sc[j]);
                }
                double sum = 0.0;
                for (uint32_t j = 0; j < S; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < S; ++j) acc += (sc[j] / sum) * v_f[j * H + h * D + d];
                    ref_out[i * H + h * D + d] = static_cast<float>(acc);
                }
            }
        }

        const uint64_t plane_b = align_up_sz(static_cast<size_t>(S) * H * 2u, 4096u);
        const uint64_t off_qkv = 0ULL;
        const uint64_t off_k_rot = align_up_sz(static_cast<size_t>(S) * 3u * H * 2u, 4096u);
        const uint64_t off_v_pad = off_k_rot + align_up_sz(static_cast<size_t>(n_heads) * s_pad * D * 2u, 4096u);
        const uint64_t off_out = off_v_pad + align_up_sz(static_cast<size_t>(n_heads) * s_pad * D * 2u, 4096u);
        const uint64_t act_total = off_out + plane_b;
        const uint64_t off_cos = 0ULL;
        const uint64_t off_sin = align_up_sz(cos_f.size() * 4u, 256u);
        const uint64_t off_tmask = off_sin + align_up_sz(sin_f.size() * 4u, 256u);
        const uint64_t dyn_total = align_up_sz(off_tmask + tmask.size() * 4u, 4096u);
        const uint64_t off_knw = align_up_sz(D * 4u, 256u);

        std::vector<uint16_t> out_4c;
        for (const CoreTopology& topo : topos) {
            VisionAttentionConfig va;
            va.S = S; va.S_kv = S; va.n_heads = n_heads; va.head_dim = D;
            va.apply_rope = true; va.rope_split_2d = true; va.qkv_planar = true;
            va.attn_scale = 1.0f;
            va.has_qk_norm = true; va.has_v_norm = true; va.rms_eps = eps;
            va.tag_qk_norm_w = 9; va.offset_q_norm_w = 0; va.offset_k_norm_w = off_knw;
            va.tag_act = 4; va.offset_qkv = off_qkv; va.offset_k_rot = off_k_rot;
            va.offset_v_pad = off_v_pad; va.offset_out = off_out;
            va.tag_rope_mask = 10; va.offset_rope_cos = off_cos; va.offset_rope_sin = off_sin;
            va.offset_tail_mask = off_tmask;
            MultiCoreCmdBuffer cmd(topo);
            emit_vision_attention_4core(cmd, va);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, act_total, true, true);
            emu.alloc_region(9, off_knw + 4096u, false, true);
            emu.alloc_region(10, dyn_total, false, true);
            emu.write_region(4, off_qkv, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(4, off_qkv + static_cast<uint64_t>(S) * H * 2ULL, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(4, off_qkv + static_cast<uint64_t>(2u * S) * H * 2ULL, v_bf.data(), v_bf.size() * 2u);
            emu.write_region(9, 0, qnw.data(), qnw.size() * 4u);
            emu.write_region(9, off_knw, knw.data(), knw.size() * 4u);
            emu.write_region(10, off_cos, cos_f.data(), cos_f.size() * 4u);
            emu.write_region(10, off_sin, sin_f.data(), sin_f.size() * 4u);
            emu.write_region(10, off_tmask, tmask.data(), tmask.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(S * H);
            emu.read_region(4, off_out, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got), 0.999, "vit_d72_split2d_rope");
            if (out_4c.empty()) out_4c = got;
            else ASSERT_TRUE(got == out_4c);
        }
    }

    // 2. VitSpatialAvgPoolNorm (k=3, std_bias/scale, weightless RMSNorm, clamp) across 1/2/4 cores
    {
        const uint32_t gw = 12u, gh = 9u, k = 3u, H = 128u;
        const uint32_t S = gw * gh, out_w = gw / k, out_h = gh / k, out_S = out_w * out_h;
        const float pscale = std::sqrt(static_cast<float>(H));
        const float eps = 1e-6f;
        const float cmin = -1.5f, cmax = 1.5f;
        auto x_bf = f32_vec_to_bf16(make_rand_f32(rng, S * H, -1.0f, 1.0f));
        auto sb = make_rand_f32(rng, H, -0.3f, 0.3f);
        auto ss = make_rand_f32(rng, H, 0.5f, 1.5f);
        auto x_f = bf16_vec_to_f32(x_bf);

        std::vector<float> ref(out_S * H, 0.0f);
        for (uint32_t oy = 0; oy < out_h; ++oy) {
            for (uint32_t ox = 0; ox < out_w; ++ox) {
                float* dst = &ref[(oy * out_w + ox) * H];
                for (uint32_t dy = 0; dy < k; ++dy)
                    for (uint32_t dx = 0; dx < k; ++dx)
                        for (uint32_t h = 0; h < H; ++h)
                            dst[h] += x_f[((oy * k + dy) * gw + (ox * k + dx)) * H + h];
                double ssq = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    dst[h] = (dst[h] * (pscale / (k * k)) - sb[h]) * ss[h];
                    ssq += static_cast<double>(dst[h]) * dst[h];
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(ssq / H) + eps);
                for (uint32_t h = 0; h < H; ++h) {
                    dst[h] = std::max(cmin, std::min(cmax, dst[h] * inv));
                }
            }
        }

        const uint64_t off_ss = align_up_sz(H * 4u, 256u);
        for (const CoreTopology& topo : topos) {
            VitSpatialAvgPoolNormConfig pc;
            pc.grid_w = gw; pc.grid_h = gh; pc.kernel = k; pc.hidden = H;
            pc.post_scale = pscale;
            pc.has_std_affine = true; pc.has_rms_norm = true; pc.rms_eps = eps;
            pc.has_out_clamp = true; pc.out_clamp_min = cmin; pc.out_clamp_max = cmax;
            pc.tag_input = 4; pc.tag_output = 5; pc.tag_params = 9;
            pc.offset_std_bias = 0; pc.offset_std_scale = off_ss;

            MultiCoreCmdBuffer cmd(topo);
            emit_vit_spatial_avg_pool_norm_4core(cmd, pc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, align_up_sz(x_bf.size() * 2u, 4096u), false, true);
            emu.alloc_region(5, align_up_sz(out_S * H * 2u, 4096u), true, true);
            emu.alloc_region(9, off_ss + 4096u, false, true);
            emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9, 0, sb.data(), sb.size() * 4u);
            emu.write_region(9, off_ss, ss.data(), ss.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(out_S * H);
            emu.read_region(5, 0, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref, bf16_vec_to_f32(got), 0.9999, "vit_spatial_avg_pool_norm");
        }
    }

    // 3. Bf16MatMul with fused in_clamp + out_clamp + SiLU post_act across 1/2/4 cores
    {
        const uint32_t M = 25u, K = 128u, N = 128u;
        auto x_bf = f32_vec_to_bf16(make_rand_f32(rng, M * K, -3.0f, 3.0f));
        auto w_bf = f32_vec_to_bf16(make_rand_f32(rng, N * K, -0.4f, 0.4f));
        auto x_f = bf16_vec_to_f32(x_bf);
        auto w_f = bf16_vec_to_f32(w_bf);
        const float imin = -1.25f, imax = 1.25f, omin = -2.0f, omax = 2.0f;
        for (float& v : x_f) v = std::max(imin, std::min(imax, v));
        auto ref = matmul_nt_f32(x_f, w_f, M, K, N);
        for (float& v : ref) {
            float c = std::max(omin, std::min(omax, v));
            v = c / (1.0f + std::exp(-c));
        }

        for (const CoreTopology& topo : topos) {
            Bf16MatMulConfig mm;
            mm.M = M; mm.K = K; mm.N = N;
            mm.tag_input = 4; mm.tag_output = 5; mm.tag_weight = 9;
            mm.has_in_clamp = true; mm.in_clamp_min = imin; mm.in_clamp_max = imax;
            mm.has_out_clamp = true; mm.out_clamp_min = omin; mm.out_clamp_max = omax;
            mm.post_act = MatMulPostAct::Silu;
            mm.emit_barriers = true;

            MultiCoreCmdBuffer cmd(topo);
            emit_bf16_matmul_4core(cmd, mm);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, align_up_sz(x_bf.size() * 2u, 4096u), false, true);
            emu.alloc_region(5, align_up_sz(M * N * 2u, 4096u), true, true);
            emu.alloc_region(9, align_up_sz(w_bf.size() * 2u, 4096u), false, true);
            emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9, 0, w_bf.data(), w_bf.size() * 2u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(M * N);
            emu.read_region(5, 0, got.data(), got.size() * 2u);
            assert_accuracy_ok(ref, bf16_vec_to_f32(got), 0.9995, "bf16_mm_clamped_silu");
        }
    }
}

TEST_CASE(g3_emu_attn_sinks_and_swiglu_oai_moe_bias_124_cores) {
    DetRng rng(0x51A7F00D9988ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};

    // 1. GqaAttention with per-head attn_sinks across Normal Decode, Split-K Decode, and Prefill
    struct SinkCase {
        const char* name;
        uint32_t M;
        uint32_t kv_bucket;
        uint32_t pos_start;
    };
    const std::vector<SinkCase> sink_cases = {
        {"sinks_decode", 1u, 128u, 17u},
        {"sinks_splitk", 1u, 1024u, 700u},
        {"sinks_prefill", 20u, 128u, 12u},
    };
    for (const auto& sc : sink_cases) {
        const uint32_t n_h = 16u, n_kv = 2u, D = 64u, max_seq = sc.kv_bucket;
        auto q_bf = f32_vec_to_bf16(make_rand_f32(rng, sc.M * n_h * D, -0.5f, 0.5f));
        auto k_bf = f32_vec_to_bf16(make_rand_f32(rng, sc.M * n_kv * D, -0.5f, 0.5f));
        auto v_bf = f32_vec_to_bf16(make_rand_f32(rng, sc.M * n_kv * D, -0.5f, 0.5f));
        auto sinks = make_rand_f32(rng, n_h, -1.5f, 4.5f); // strong positive & negative sinks

        std::vector<uint16_t> kc_bf(n_kv * max_seq * D, 0), vc_bf(n_kv * max_seq * D, 0);
        for (uint32_t h = 0; h < n_kv; ++h) {
            for (uint32_t p = 0; p < sc.pos_start; ++p) {
                for (uint32_t d = 0; d < D; ++d) {
                    kc_bf[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.4f, 0.4f));
                    vc_bf[(h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.4f, 0.4f));
                }
            }
        }
        auto rope_layout = plan_rope_mask_layout(sc.M, D, sc.kv_bucket);
        std::vector<uint8_t> rope_buf;
        fill_rope_and_mask_buffer(rope_buf, rope_layout, sc.pos_start, sc.M, D, sc.kv_bucket, 150000.0f);

        // Exact FP32 CPU reference including per-head virtual sink logit with V=0
        auto q_f = bf16_vec_to_f32(q_bf);
        auto k_f = bf16_vec_to_f32(k_bf);
        auto v_f = bf16_vec_to_f32(v_bf);
        auto kc_f = bf16_vec_to_f32(kc_bf);
        auto vc_f = bf16_vec_to_f32(vc_bf);
        const float* cos_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.cos_off);
        const float* sin_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.sin_off);
        const float* mask_p = reinterpret_cast<const float*>(rope_buf.data() + rope_layout.mask_off);
        auto rope_apply = [&](float* vec, const float* cp, const float* sp) {
            for (uint32_t d = 0; d < D / 2u; ++d) {
                float x0 = vec[d], x1 = vec[d + D / 2u];
                vec[d] = x0 * cp[d] - x1 * sp[d];
                vec[d + D / 2u] = x1 * cp[d] + x0 * sp[d];
            }
        };
        for (uint32_t m = 0; m < sc.M; ++m) {
            for (uint32_t h = 0; h < n_h; ++h)
                rope_apply(&q_f[(m * n_h + h) * D], cos_p + m * (D / 2u), sin_p + m * (D / 2u));
            for (uint32_t h = 0; h < n_kv; ++h) {
                float* kp = &k_f[(m * n_kv + h) * D];
                rope_apply(kp, cos_p + m * (D / 2u), sin_p + m * (D / 2u));
                for (uint32_t d = 0; d < D; ++d) {
                    kc_f[(h * max_seq + sc.pos_start + m) * D + d] = kp[d];
                    vc_f[(h * max_seq + sc.pos_start + m) * D + d] = v_f[(m * n_kv + h) * D + d];
                }
            }
        }
        std::vector<float> ref_out(sc.M * n_h * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t m = 0; m < sc.M; ++m) {
            for (uint32_t h = 0; h < n_h; ++h) {
                const uint32_t hkv = h / (n_h / n_kv);
                std::vector<float> scores(sc.kv_bucket);
                float mx = sinks[h];
                for (uint32_t p = 0; p < sc.kv_bucket; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d)
                        dot += static_cast<double>(q_f[(m * n_h + h) * D + d]) * kc_f[(hkv * max_seq + p) * D + d];
                    scores[p] = static_cast<float>(dot) * scale + mask_p[m * sc.kv_bucket + p];
                    mx = std::max(mx, scores[p]);
                }
                double denom = std::exp(static_cast<double>(sinks[h] - mx));
                std::vector<double> acc(D, 0.0);
                for (uint32_t p = 0; p < sc.kv_bucket; ++p) {
                    double e = std::exp(static_cast<double>(scores[p] - mx));
                    denom += e;
                    for (uint32_t d = 0; d < D; ++d) acc[d] += e * vc_f[(hkv * max_seq + p) * D + d];
                }
                for (uint32_t d = 0; d < D; ++d) ref_out[(m * n_h + h) * D + d] = static_cast<float>(acc[d] / denom);
            }
        }

        const uint64_t off_k = align_up_sz(q_bf.size() * 2u, 256u);
        const uint64_t off_v = align_up_sz(off_k + k_bf.size() * 2u, 256u);
        const uint64_t off_o = align_up_sz(off_v + v_bf.size() * 2u, 256u);
        const uint64_t off_sk = align_up_sz(off_o + sc.M * n_h * D * 2u, 4096u);
        const uint64_t act_sz = align_up_sz(off_sk + 64u * 1024u, 4096u);
        const uint64_t kv_k_sz = align_up_sz(kc_bf.size() * 2u, 4096u);
        const uint64_t kv_v_sz = align_up_sz(vc_bf.size() * 2u, 4096u);
        const uint64_t raw_w_off = static_cast<uint64_t>(sc.pos_start) * D * 2ULL;
        const uint64_t w_base_off = raw_w_off & ~255ULL;
        const uint16_t w_sub256 = static_cast<uint16_t>(raw_w_off & 255ULL);

        for (const CoreTopology& topo : topos) {
            GqaAttentionConfig gc;
            gc.M = sc.M; gc.kv_bucket = sc.kv_bucket; gc.max_seq = max_seq;
            gc.n_heads = n_h; gc.n_kv_heads = n_kv; gc.head_dim = D;
            gc.has_rope = true;
            gc.has_qk_norm = false;
            gc.has_attn_sinks = true;
            gc.tag_attn_sinks = 9; gc.offset_attn_sinks = 0;
            gc.tag_q = 4; gc.offset_q = 0;
            gc.tag_k = 4; gc.offset_k = off_k;
            gc.tag_v = 4; gc.offset_v = off_v;
            gc.tag_out = 4; gc.offset_out = off_o;
            gc.offset_splitk_scratch = off_sk;
            gc.tag_rope_mask = 10;
            gc.offset_rope_cos = rope_layout.cos_off; gc.offset_rope_sin = rope_layout.sin_off;
            gc.offset_attn_mask = rope_layout.mask_off;
            gc.tag_kv_k_read = 5; gc.tag_kv_v_read = 6;
            gc.tag_kv_k_write = 7; gc.tag_kv_v_write = 8;
            gc.offset_kv_k_read = 0; gc.offset_kv_v_read = 0;
            gc.offset_kv_k_write = 0; gc.offset_kv_v_write = 0;
            gc.kv_write_sub256_offs[0] = w_sub256;

            MultiCoreCmdBuffer cmd(topo);
            emit_gqa_attention_4core(cmd, gc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, act_sz, true, true);
            emu.alloc_region(5, kv_k_sz, true, true);
            emu.alloc_region(6, kv_v_sz, true, true);
            emu.alloc_region(9, 4096u, false, true);
            emu.alloc_region(10, align_up_sz(rope_buf.size(), 4096u), false, true);
            emu.bind_alias_region(7, 5, w_base_off, kv_k_sz - w_base_off);
            emu.bind_alias_region(8, 6, w_base_off, kv_v_sz - w_base_off);
            emu.write_region(4, 0, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(4, off_k, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(4, off_v, v_bf.data(), v_bf.size() * 2u);
            emu.write_region(5, 0, kc_bf.data(), kc_bf.size() * 2u);
            emu.write_region(6, 0, vc_bf.data(), vc_bf.size() * 2u);
            emu.write_region(9, 0, sinks.data(), sinks.size() * 4u);
            emu.write_region(10, 0, rope_buf.data(), rope_buf.size());
            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] %s %s: %s\n", sc.name, topo.to_string().c_str(), er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got_bf(sc.M * n_h * D);
            emu.read_region(4, off_o, got_bf.data(), got_bf.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_vec_to_f32(got_bf), 0.999, sc.name);
        }
    }

    // 2. Sparse MoE with SWIGLU_OAI (alpha=1.702, limit=7.0), router bias, SOFTMAX_WEIGHT,
    //    and per-expert gate/up/down biases across On-Chip Decode AND Prefill (CB small + Large buckets)
    {
        const uint32_t H = 128u, FFN_E = 128u, E = 8u, K_TOP = 2u;
        const float alpha = 1.702f, limit = 7.0f;
        std::vector<Dq2PackedWeight> g_exps, u_exps, d_exps;
        for (uint32_t e = 0; e < E; ++e) {
            g_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            u_exps.push_back(make_rand_dq2_weight(rng, FFN_E, H, 4u, 32u));
            d_exps.push_back(make_rand_dq2_weight(rng, H, FFN_E, 4u, 32u));
        }
        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_g));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_u));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_E, E, 4u, 32u, 0, sl_d));
        std::vector<uint8_t> buf_g, buf_u, buf_d;
        pack_moe_sliced_weight(g_exps, sl_g, buf_g);
        pack_moe_sliced_weight(u_exps, sl_u, buf_u);
        pack_moe_sliced_weight(d_exps, sl_d, buf_d);

        auto w_router_bf = f32_vec_to_bf16(make_rand_f32(rng, E * H, -0.5f, 0.5f));
        auto b_router = make_rand_f32(rng, E, -1.0f, 1.0f);
        auto b_gate = make_rand_f32(rng, E * FFN_E, -3.0f, 9.0f);  // exercises upper clamp limit=7.0!
        auto b_up = make_rand_f32(rng, E * FFN_E, -9.0f, 9.0f);    // exercises [-7.0, +7.0] clamp + 1.0!
        auto b_down = make_rand_f32(rng, E * H, -0.5f, 0.5f);
        std::vector<uint32_t> iota(E);
        for (uint32_t e = 0; e < E; ++e) iota[e] = e;

        const uint64_t off_g = 0;
        const uint64_t off_u = align_up_sz(off_g + buf_g.size(), 4096u);
        const uint64_t off_d = align_up_sz(off_u + buf_u.size(), 4096u);
        const uint64_t off_rw = align_up_sz(off_d + buf_d.size(), 4096u);
        const uint64_t off_gb = align_up_sz(off_rw + w_router_bf.size() * 2u, 4096u);
        const uint64_t off_ub = align_up_sz(off_gb + b_gate.size() * 4u, 4096u);
        const uint64_t off_db = align_up_sz(off_ub + b_up.size() * 4u, 4096u);
        const uint64_t w_sz = align_up_sz(off_db + b_down.size() * 4u, 4096u);
        const uint64_t aux_rb_off = 256u;

        auto shift_sl = [](MoeSlicedWeightLayout l, uint64_t base) {
            l.w0_base += base; if (l.p1_kb > 0) l.w1_base += base; l.q_base += base; return l;
        };
        auto sl_g_s = shift_sl(sl_g, off_g), sl_u_s = shift_sl(sl_u, off_u), sl_d_s = shift_sl(sl_d, off_d);

        auto swiglu_oai_ref = [&](float g, float u) -> float {
            float x = std::min(g, limit);
            float y = std::max(-limit, std::min(limit, u));
            return (x / (1.0f + std::exp(-alpha * x))) * (y + 1.0f);
        };

        // 2a. M=1 On-Chip Decode (RouterTopK + OnChipDecode)
        {
            auto x_bf = f32_vec_to_bf16(make_rand_f32(rng, H, -0.8f, 0.8f));
            auto hid_bf = f32_vec_to_bf16(make_rand_f32(rng, H, -0.5f, 0.5f));
            auto x_f = bf16_vec_to_f32(x_bf);
            auto hid_f = bf16_vec_to_f32(hid_bf);
            auto rlogits = matmul_nt_f32(x_f, bf16_vec_to_f32(w_router_bf), 1u, H, E);
            for (uint32_t e = 0; e < E; ++e) rlogits[e] += b_router[e];
            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_TOP; rp.gating_func = MoeGatingFunc::SoftmaxWeight; rp.normalize_weights = false;
            auto route = moe_route_tokens(rlogits.data(), 1u, rp, false);
            std::vector<float> ref = hid_f;
            for (uint32_t k = 0; k < K_TOP; ++k) {
                const uint32_t eid = route.expert_ids[k];
                const float ew = route.expert_weights[k];
                auto gv = matmul_nt_f32(x_f, simulate_dq2_to_f32(g_exps[eid]), 1u, H, FFN_E);
                auto uv = matmul_nt_f32(x_f, simulate_dq2_to_f32(u_exps[eid]), 1u, H, FFN_E);
                std::vector<float> act(FFN_E);
                for (uint32_t i = 0; i < FFN_E; ++i)
                    act[i] = swiglu_oai_ref(gv[i] + b_gate[eid * FFN_E + i], uv[i] + b_up[eid * FFN_E + i]);
                auto dv = matmul_nt_f32(act, simulate_dq2_to_f32(d_exps[eid]), 1u, FFN_E, H);
                for (uint32_t i = 0; i < H; ++i) ref[i] += ew * (dv[i] + b_down[eid * H + i]);
            }

            for (const CoreTopology& topo : topos) {
                MultiCoreCmdBuffer cmd(topo);
                uint16_t msg = 0x18;
                MoeRouterTopKConfig rc;
                rc.hidden_size = H; rc.n_experts = E; rc.top_k = K_TOP;
                rc.gating_func = MoeGatingFunc::SoftmaxWeight; rc.normalize_weights = false;
                rc.has_router_bias = true;
                rc.tag_input = 4; rc.offset_input = 0;
                rc.tag_weight = 9; rc.offset_weight = off_rw;
                rc.tag_aux = 13; rc.offset_iota_u32 = 0; rc.offset_router_bias = aux_rb_off;
                rc.tag_scratch = 4;
                rc.offset_router_scores = 0x8000; rc.offset_top_idx_eu = 0x9000; rc.offset_top_w_eu = 0xA000;
                emit_moe_router_topk_4core(cmd, rc, msg);

                MoeFfnOnChipDecodeConfig oc;
                oc.hidden_size = H; oc.ffn_exp_size = FFN_E; oc.n_experts = E; oc.top_k = K_TOP;
                oc.gate_bits = 4; oc.up_bits = 4; oc.down_bits = 4;
                oc.tag_weights = 9;
                oc.gate_sliced = sl_g_s; oc.up_sliced = sl_u_s; oc.down_sliced = sl_d_s;
                oc.tag_routing = 4;
                oc.offset_top_idx_eu = rc.offset_top_idx_eu; oc.offset_top_w_eu = rc.offset_top_w_eu;
                oc.tag_act = 4; oc.offset_norm_x = 0; oc.offset_hidden = 0x1000; oc.offset_moe_swiglu = 0x2000;
                oc.fuse_residual_add = true;
                oc.glu_act = GluAct::SwigluOai; oc.glu_alpha = alpha; oc.glu_limit = limit;
                oc.has_gate_exps_bias = true; oc.has_up_exps_bias = true; oc.has_down_exps_bias = true;
                oc.tag_exps_bias = 9;
                oc.offset_gate_exps_bias = off_gb; oc.offset_up_exps_bias = off_ub; oc.offset_down_exps_bias = off_db;
                emit_moe_ffn_decode_onchip_4core(cmd, oc, msg);
                cmd.finalize();
                ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

                IsaEmulator emu;
                emu.alloc_region(4, 0x10000, true, true);
                emu.alloc_region(9, w_sz, false, true);
                emu.alloc_region(13, 4096u, false, true);
                emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(4, 0x1000, hid_bf.data(), hid_bf.size() * 2u);
                emu.write_region(9, off_g, buf_g.data(), buf_g.size());
                emu.write_region(9, off_u, buf_u.data(), buf_u.size());
                emu.write_region(9, off_d, buf_d.data(), buf_d.size());
                emu.write_region(9, off_rw, w_router_bf.data(), w_router_bf.size() * 2u);
                emu.write_region(9, off_gb, b_gate.data(), b_gate.size() * 4u);
                emu.write_region(9, off_ub, b_up.data(), b_up.size() * 4u);
                emu.write_region(9, off_db, b_down.data(), b_down.size() * 4u);
                emu.write_region(13, 0, iota.data(), iota.size() * 4u);
                emu.write_region(13, aux_rb_off, b_router.data(), b_router.size() * 4u);
                ASSERT_TRUE(emu.execute(cmd, true).ok);

                std::vector<uint16_t> got_bf(H);
                emu.read_region(4, 0x1000, got_bf.data(), got_bf.size() * 2u);
                assert_accuracy_ok(ref, bf16_vec_to_f32(got_bf), 0.998, "moe_decode_swiglu_oai_bias");
            }
        }

        // 2b. M=20 Prefill: BOTH Cross-Bucket Zero-Bubble (cb=true) AND Large Bucket Template (cb=false)!
        {
            const uint32_t M = 20u;
            auto x_bf = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.7f, 0.7f));
            auto hid_bf = f32_vec_to_bf16(make_rand_f32(rng, M * H, -0.5f, 0.5f));
            auto x_f = bf16_vec_to_f32(x_bf);
            auto hid_f = bf16_vec_to_f32(hid_bf);
            auto rlogits = matmul_nt_f32(x_f, bf16_vec_to_f32(w_router_bf), M, H, E);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t e = 0; e < E; ++e) rlogits[m * E + e] += b_router[e];

            // Verify NPU M>1 Router with router bias first!
            {
                MultiCoreCmdBuffer rcmd(4);
                MoeRouterConfig rc;
                rc.M = M; rc.hidden_size = H; rc.n_experts = E;
                rc.apply_gating_on_npu = false; rc.gating_func = MoeGatingFunc::SoftmaxWeight;
                rc.has_router_bias = true;
                rc.tag_input = 4; rc.offset_input = 0;
                rc.tag_weight = 9; rc.offset_weight = off_rw;
                rc.tag_bias = 13; rc.offset_router_bias = aux_rb_off;
                rc.tag_output = 4; rc.offset_output = 0x8000;
                emit_moe_router_4core(rcmd, rc);
                rcmd.finalize();
                ASSERT_TRUE(verify_cmd_buffer(rcmd).ok);
                IsaEmulator emu;
                emu.alloc_region(4, 0x10000, true, true);
                emu.alloc_region(9, w_sz, false, true);
                emu.alloc_region(13, 4096u, false, true);
                emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(9, off_rw, w_router_bf.data(), w_router_bf.size() * 2u);
                emu.write_region(13, aux_rb_off, b_router.data(), b_router.size() * 4u);
                ASSERT_TRUE(emu.execute(rcmd, true).ok);
                std::vector<float> got_r(M * E);
                emu.read_region(4, 0x8000, got_r.data(), got_r.size() * 4u);
                assert_accuracy_ok(rlogits, got_r, 0.9995, "moe_router_m20_bias");
            }

            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_TOP; rp.gating_func = MoeGatingFunc::SoftmaxWeight; rp.normalize_weights = false;
            auto route = moe_route_tokens(rlogits.data(), M, rp, false);
            std::vector<float> ref = hid_f;
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> xm(x_f.begin() + m * H, x_f.begin() + (m + 1u) * H);
                for (uint32_t k = 0; k < K_TOP; ++k) {
                    const uint32_t eid = route.expert_ids[m * K_TOP + k];
                    const float ew = route.expert_weights[m * K_TOP + k];
                    auto gv = matmul_nt_f32(xm, simulate_dq2_to_f32(g_exps[eid]), 1u, H, FFN_E);
                    auto uv = matmul_nt_f32(xm, simulate_dq2_to_f32(u_exps[eid]), 1u, H, FFN_E);
                    std::vector<float> act(FFN_E);
                    for (uint32_t i = 0; i < FFN_E; ++i)
                        act[i] = swiglu_oai_ref(gv[i] + b_gate[eid * FFN_E + i], uv[i] + b_up[eid * FFN_E + i]);
                    auto dv = matmul_nt_f32(act, simulate_dq2_to_f32(d_exps[eid]), 1u, FFN_E, H);
                    for (uint32_t i = 0; i < H; ++i) ref[m * H + i] += ew * (dv[i] + b_down[eid * H + i]);
                }
            }

            auto scr = plan_moe_scratch_layout(M, H, FFN_E, K_TOP, 0u, false);
            const uint64_t off_hid = align_up_sz(M * H * 2u, 4096u);
            const uint64_t off_scr = align_up_sz(off_hid + M * H * 2u, 4096u);
            const uint64_t act_sz = align_up_sz(off_scr + scr.total_bytes + 4096u, 4096u);

            for (bool cb_zb : {true, false}) {
                for (const CoreTopology& topo : topos) {
                    MoeFfnPrefillConfig pc;
                    pc.M = M; pc.hidden_size = H; pc.ffn_exp_size = FFN_E;
                    pc.gate_bits = 4; pc.up_bits = 4; pc.down_bits = 4;
                    pc.tag_weights = 9;
                    pc.gate_sliced = sl_g_s; pc.up_sliced = sl_u_s; pc.down_sliced = sl_d_s;
                    pc.tag_act = 4;
                    pc.offset_norm_x = 0; pc.offset_hidden = off_hid;
                    pc.offset_packed_in = off_scr + scr.packed_in;
                    pc.offset_packed_swiglu = off_scr + scr.packed_swiglu;
                    pc.offset_packed_out = off_scr + scr.packed_out;
                    pc.cross_bucket_zero_bubble = cb_zb;
                    pc.fuse_residual_add = true;
                    pc.glu_act = GluAct::SwigluOai; pc.glu_alpha = alpha; pc.glu_limit = limit;
                    pc.has_gate_exps_bias = true; pc.has_up_exps_bias = true; pc.has_down_exps_bias = true;
                    pc.tag_exps_bias = 9;
                    pc.offset_gate_exps_bias = off_gb; pc.offset_up_exps_bias = off_ub; pc.offset_down_exps_bias = off_db;

                    MultiCoreCmdBuffer cmd(topo);
                    emit_moe_ffn_prefill_4core(cmd, pc, route);
                    cmd.finalize();
                    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

                    IsaEmulator emu;
                    emu.alloc_region(4, act_sz, true, true);
                    emu.alloc_region(9, w_sz, false, true);
                    emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
                    emu.write_region(4, off_hid, hid_bf.data(), hid_bf.size() * 2u);
                    emu.write_region(9, off_g, buf_g.data(), buf_g.size());
                    emu.write_region(9, off_u, buf_u.data(), buf_u.size());
                    emu.write_region(9, off_d, buf_d.data(), buf_d.size());
                    emu.write_region(9, off_gb, b_gate.data(), b_gate.size() * 4u);
                    emu.write_region(9, off_ub, b_up.data(), b_up.size() * 4u);
                    emu.write_region(9, off_db, b_down.data(), b_down.size() * 4u);
                    ASSERT_TRUE(emu.execute(cmd, true).ok);

                    std::vector<uint16_t> got_bf(M * H);
                    emu.read_region(4, off_hid, got_bf.data(), got_bf.size() * 2u);
                    assert_accuracy_ok(ref, bf16_vec_to_f32(got_bf), 0.998,
                                       cb_zb ? "moe_prefill_cb_swiglu_oai_bias" : "moe_prefill_tpl_swiglu_oai_bias");
                }
            }
        }
    }
}

int main() {
    return test_fw::run_all("test_isa_verifier_emu");
}
