#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_mtp.hpp"
#include "cv84x6/jit_ops.hpp"
#include "test_framework.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv84x6;

static std::string g_plugin_path;

// ============================================================================
// 1. ggml_backend_event Lifecycle & Device Caps
// ============================================================================

TEST_CASE(backend_event_lifecycle_and_caps) {
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);

    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    ASSERT_TRUE(props.caps.events);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);

    ggml_backend_event_t ev = ggml_backend_event_new(dev);
    ASSERT_TRUE(ev != nullptr);
    ggml_backend_event_record(ev, backend);
    ggml_backend_event_wait(backend, ev);
    ggml_backend_event_synchronize(ev);
    ggml_backend_synchronize(backend);
    ggml_backend_event_free(ev);

    ggml_backend_free(backend);
}

// ============================================================================
// 2. Q3_K / IQ3_S / IQ4_NL / IQ4_XS Exact Dequantization & dq2 Repack
// ============================================================================

TEST_CASE(quant_q3k_iq3s_iq4nl_iq4xs_dequant_and_repack) {
    struct QuantSpec {
        ggml_type ggml_tp;
        GgmlType cv_tp;
        uint32_t expected_bits;
        float max_repack_err;
    };
    const QuantSpec specs[] = {
        {GGML_TYPE_Q3_K,   GgmlType::Q3_K,   6u, 0.025f},
        {GGML_TYPE_IQ3_S,  GgmlType::IQ3_S,  4u, 0.025f},
        {GGML_TYPE_IQ4_NL, GgmlType::IQ4_NL, 5u, 0.060f},
        {GGML_TYPE_IQ4_XS, GgmlType::IQ4_XS, 5u, 0.060f},
    };

    const uint32_t K = 512;
    const uint32_t N = 16;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> src_f32(static_cast<size_t>(N) * K);
    for (auto& v : src_f32) v = dist(rng);

    for (const auto& sp : specs) {
        ggml_quantize_init(sp.ggml_tp);
        const auto* traits = ggml_get_type_traits(sp.ggml_tp);
        ASSERT_TRUE(traits != nullptr && traits->from_float_ref != nullptr && traits->to_float != nullptr);

        const size_t row_bytes = ggml_row_size(sp.ggml_tp, K);
        std::vector<uint8_t> raw(static_cast<size_t>(N) * row_bytes, 0);
        std::vector<float> ref_f32(static_cast<size_t>(N) * K, 0.0f);
        for (uint32_t r = 0; r < N; ++r) {
            traits->from_float_ref(src_f32.data() + static_cast<size_t>(r) * K,
                                   raw.data() + static_cast<size_t>(r) * row_bytes, K);
            traits->to_float(raw.data() + static_cast<size_t>(r) * row_bytes,
                             ref_f32.data() + static_cast<size_t>(r) * K, K);
        }

        // 2a. Exact F32 dequantizer parity vs ggml reference
        auto got_f32 = dequantize_raw_to_f32(raw.data(), static_cast<size_t>(N) * K, sp.cv_tp);
        ASSERT_EQ(got_f32.size(), ref_f32.size());
        float max_deq_err = 0.0f;
        for (size_t i = 0; i < ref_f32.size(); ++i) {
            max_deq_err = std::max(max_deq_err, std::fabs(got_f32[i] - ref_f32[i]));
        }
        ASSERT_TRUE(max_deq_err < 1e-5f);

        // 2b. BF16 dequantizer parity
        std::vector<uint16_t> got_bf16(static_cast<size_t>(N) * K);
        dequantize_raw_to_bf16(raw.data(), static_cast<size_t>(N) * K, sp.cv_tp, got_bf16.data(), 1.0f);
        float max_bf16_err = 0.0f;
        for (size_t i = 0; i < ref_f32.size(); ++i) {
            max_bf16_err = std::max(max_bf16_err, std::fabs(bf16_to_f32(got_bf16[i]) - ref_f32[i]));
        }
        ASSERT_TRUE(max_bf16_err < 0.02f);

        // 2c. dq2 repack + simulation check
        GgufTensorInfo info;
        info.name = "test_w";
        info.ndim = 2;
        info.gguf_dims = {K, N};
        info.shape = {N, K};
        info.type = sp.cv_tp;
        info.nbytes = raw.size();
        info.data = raw.data();
        RepackOptions ropts;
        ropts.compact_q5k = true;
        ropts.compact_q6k = true;
        Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, 2, ropts);
        ASSERT_EQ(packed.weight_bits, sp.expected_bits);
        ASSERT_EQ(packed.N, N);
        ASSERT_EQ(packed.K, K);

        auto sim = simulate_dq2_to_f32(packed);
        ASSERT_EQ(sim.size(), ref_f32.size());
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_f32.size(); ++i) {
            dot += static_cast<double>(sim[i]) * ref_f32[i];
            n1 += static_cast<double>(sim[i]) * sim[i];
            n2 += static_cast<double>(ref_f32[i]) * ref_f32[i];
            max_err = std::max(max_err, std::fabs(sim[i] - ref_f32[i]));
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
        ASSERT_TRUE(cos_sim > 0.999);
        ASSERT_TRUE(max_err < sp.max_repack_err);
    }
}

// ============================================================================
// 3. MTP Prologue (concat + eh_proj) JIT & CPU Reference
// ============================================================================

TEST_CASE(mtp_prologue_jit_and_cpu_ref) {
    const uint32_t H = 256;
    const uint32_t M = 4;
    std::vector<float> e_in(M * H), h_in(M * H), ew(H, 1.0f), hw(H, 1.0f);
    std::vector<float> eh_w(H * 2u * H, 0.0f), eh_b(H, 0.1f);
    for (uint32_t i = 0; i < M * H; ++i) {
        e_in[i] = std::sin(static_cast<float>(i) * 0.13f);
        h_in[i] = std::cos(static_cast<float>(i) * 0.07f);
    }
    for (uint32_t n = 0; n < H; ++n) {
        eh_w[n * (2u * H) + n] = 0.5f;
        eh_w[n * (2u * H) + H + n] = 0.5f;
    }

    std::vector<float> out_ref(M * H, 0.0f);
    cpu_ref_mtp_prologue(e_in.data(), h_in.data(), ew.data(), hw.data(),
                         eh_w.data(), eh_b.data(), M, H, 1e-6f, 1e-6f, out_ref.data());
    for (float v : out_ref) {
        ASSERT_TRUE(std::isfinite(v));
    }

    // Verify 4-core JIT command buffer generation for both quantized dq2 and BF16 eh_proj!
    for (bool is_bf16 : {false, true}) {
        for (uint32_t cur_M : {1u, 4u}) {
            auto nl = plan_mtp_neuron_layout(cur_M, 5120u, 17408u, 24u, 4u, 256u, true);
            ASSERT_TRUE(nl.total_bytes > nl.layer_neuron.total_bytes);
            ASSERT_TRUE(nl.e_in >= nl.layer_neuron.total_bytes);
            ASSERT_TRUE(nl.h_in > nl.e_in);
            ASSERT_TRUE(nl.eh_concat > nl.h_in);

            MultiCoreCmdBuffer cmd;
            MtpPrologueConfig cfg;
            cfg.M = cur_M;
            cfg.hidden_size = 5120u;
            cfg.eh_is_bf16 = is_bf16;
            cfg.eh_bits = 4u;
            cfg.eh_group_size = 32u;
            cfg.has_eh_bias = true;
            cfg.offset_e_in = nl.e_in;
            cfg.offset_h_in = nl.h_in;
            cfg.offset_eh_concat = nl.eh_concat;
            cfg.offset_hidden_out = nl.layer_neuron.hidden;
            uint16_t msg = 0x18;
            uint32_t peak = emit_mtp_prologue_4core(cmd, cfg, msg);
            cmd.finalize();
            ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
            }
        }
    }
}

// ============================================================================
// 4. Pure-DAG match_mtp_graph & 4-Core jit_mtp_graph_4core (incl. d2t + top_k + dev h_nextn)
// ============================================================================

TEST_CASE(match_mtp_graph_and_4core_jit) {
    struct MtpCase {
        bool use_dev_h;
        bool use_d2t;
        bool use_topk_tail;
        bool use_h_nextn_dev_out;
        int M;
        int n_outputs;
    };
    const MtpCase cases[] = {
        {false, false, true,  false, 1, 1}, // Draft step (Host mtp_h_input + top_k(10))
        {true,  false, false, true,  4, 0}, // No logits, keep persistent hidden rows
        {true,  false, false, false, 4, 1}, // Catch-up step (device h_nextn_src + inp_out_ids)
        {false, true,  true,  true,  1, 1}, // Draft step with d2t trim + top_k + h_nextn_dev out
        {true,  true,  false, true,  3, 3}, // Multi-token with d2t + h_nextn_dev
    };

    const int H = 512;
    const int FFN = 1024;
    const int n_heads = 8;
    const int n_kv_heads = 4;
    const int head_dim = 64;
    const int rotary_dim = 64;
    const int n_kv = 64;
    const int draft_vocab = 256;
    const int full_vocab = 1024;

    for (const auto& tc : cases) {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        // Token embedding branch (fused GET_ROWS)
        ggml_tensor* tok_embd_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q3_K, H, full_vocab);
        ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.M);
        ggml_tensor* e_in = ggml_get_rows(ctx, tok_embd_w, inp_tokens);

        // Hidden state branch (device GET_ROWS or Host mtp_h_input)
        ggml_tensor* h_nextn_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 16);
        ggml_tensor* h_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.M);
        ggml_tensor* h_in = tc.use_dev_h ? ggml_get_rows(ctx, h_nextn_src, h_rows)
                                         : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, tc.M);

        // Prologue: enorm + hnorm + concat(dim=0) + eh_proj
        ggml_tensor* enorm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* hnorm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* eh_proj_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2 * H, H);
        ggml_tensor* e_norm = ggml_mul(ctx, ggml_rms_norm(ctx, e_in, 1e-6f), enorm_w);
        ggml_tensor* h_norm = ggml_mul(ctx, ggml_rms_norm(ctx, h_in, 1e-6f), hnorm_w);
        ggml_tensor* cat = ggml_concat(ctx, e_norm, h_norm, 0);
        ggml_tensor* cur = ggml_mul_mat(ctx, eh_proj_w, cat);
        ggml_tensor* inpSA = cur;

        // 1 Full-Attention (with QG output gate + QK-Norm + Partial RoPE) + SwiGLU layer
        ggml_tensor* attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), attn_norm_w);

        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, q_dim * 2);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, kv_dim);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, kv_dim);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, q_dim, H);
        ggml_tensor* q_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        ggml_tensor* k_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);

        ggml_tensor* q_full = ggml_mul_mat(ctx, wq, cur);
        ggml_tensor* k_cur = ggml_mul_mat(ctx, wk, cur);
        ggml_tensor* v_cur = ggml_mul_mat(ctx, wv, cur);

        ggml_tensor* q_cur = ggml_view_3d(ctx, q_full, head_dim, n_heads, tc.M,
                                          sizeof(float) * head_dim * 2,
                                          sizeof(float) * head_dim * 2 * n_heads, 0);
        q_cur = ggml_mul(ctx, ggml_rms_norm(ctx, q_cur, 1e-6f), q_nw);
        ggml_tensor* gate = ggml_view_3d(ctx, q_full, head_dim, n_heads, tc.M,
                                         sizeof(float) * head_dim * 2,
                                         sizeof(float) * head_dim * 2 * n_heads,
                                         sizeof(float) * head_dim);
        gate = ggml_cont_2d(ctx, gate, q_dim, tc.M);

        k_cur = ggml_reshape_3d(ctx, k_cur, head_dim, n_kv_heads, tc.M);
        k_cur = ggml_mul(ctx, ggml_rms_norm(ctx, k_cur, 1e-6f), k_nw);
        v_cur = ggml_reshape_3d(ctx, v_cur, head_dim, n_kv_heads, tc.M);

        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.M);
        q_cur = ggml_rope_ext(ctx, q_cur, inp_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NEOX,
                              0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k_cur = ggml_rope_ext(ctx, k_cur, inp_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NEOX,
                              0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, n_kv);
        ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, n_kv);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, tc.M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, tc.M, 1, 1);

        ggml_tensor* k_store = ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k_cur, kv_dim, tc.M), k_idxs);
        ggml_tensor* v_store = ggml_set_rows(ctx, v_cache, ggml_reshape_2d(ctx, v_cur, kv_dim, tc.M), k_idxs);
        ggml_build_forward_expand(gf, k_store);
        ggml_build_forward_expand(gf, v_store);

        ggml_tensor* q_fa = ggml_permute(ctx, q_cur, 0, 2, 1, 3);
        ggml_tensor* k_fa = ggml_permute(ctx, ggml_view_3d(ctx, k_cache, head_dim, n_kv_heads, n_kv,
                                                           head_dim * 2, kv_dim * 2, 0), 0, 2, 1, 3);
        ggml_tensor* v_fa = ggml_permute(ctx, ggml_view_3d(ctx, v_cache, head_dim, n_kv_heads, n_kv,
                                                           head_dim * 2, kv_dim * 2, 0), 0, 2, 1, 3);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, kq_mask, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
        ggml_tensor* attn_flat = ggml_reshape_2d(ctx, fa, q_dim, tc.M);
        attn_flat = ggml_mul(ctx, attn_flat, ggml_sigmoid(ctx, gate));
        cur = ggml_add(ctx, ggml_mul_mat(ctx, wo, attn_flat), inpSA);

        // SwiGLU FFN
        ggml_tensor* ffn_res = cur;
        ggml_tensor* ffn_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* ffn_in = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ffn_nw);
        ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN);
        ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN);
        ggml_tensor* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, FFN, H);
        ggml_tensor* swiglu = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, ffn_in),
                                                ggml_mul_mat(ctx, w_up, ffn_in));
        cur = ggml_add(ctx, ggml_mul_mat(ctx, w_down, swiglu), ffn_res);

        // shared_head_norm -> t_h_nextn
        ggml_tensor* sh_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* h_nextn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), sh_nw);

        ggml_tensor* out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_outputs);
        ggml_tensor* cropped = ggml_get_rows(ctx, h_nextn, out_ids);

        const int lm_vocab = tc.use_d2t ? draft_vocab : full_vocab;
        ggml_tensor* lm_head_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q3_K, H, lm_vocab);
        ggml_tensor* logits = ggml_mul_mat(ctx, lm_head_w, cropped);
        ggml_tensor* raw_logits = logits;
        ggml_tensor* d2t = nullptr;

        if (tc.use_d2t) {
            // Exercise both SET_ROWS index types, including batched verification.
            const auto index_type = tc.n_outputs > 1 ? GGML_TYPE_I64 : GGML_TYPE_I32;
            d2t = ggml_new_tensor_1d(ctx, index_type, draft_vocab);
            ggml_tensor* fill_buf = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, full_vocab, tc.n_outputs),
                                              -std::numeric_limits<float>::infinity());
            logits = ggml_set_rows(ctx, fill_buf,
                                   ggml_reshape_3d(ctx, logits, 1, draft_vocab, tc.n_outputs),
                                   ggml_reshape_3d(ctx, d2t, draft_vocab, 1, 1));
            logits = ggml_reshape_2d(ctx, logits, full_vocab, tc.n_outputs);
        }
        ggml_build_forward_expand(gf, logits);

        // Optional top_k(10) backend sampling tail
        if (tc.use_topk_tail) {
            ggml_tensor* row0 = ggml_view_1d(ctx, logits, full_vocab, 0);
            ggml_tensor* tk = ggml_top_k(ctx, row0, 10);
            ggml_tensor* tk_logits = ggml_get_rows(ctx, ggml_reshape_2d(ctx, row0, 1, full_vocab), tk);
            ggml_build_forward_expand(gf, tk_logits);
        }

        // Optional trailing build_h_nextn_dev() SET_ROWS
        ggml_tensor* h_nextn_dev = nullptr;
        ggml_tensor* h_idxs = nullptr;
        if (tc.use_h_nextn_dev_out) {
            h_nextn_dev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 16);
            h_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, tc.M);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, h_nextn_dev,
                                                        ggml_reshape_2d(ctx, h_nextn, H, tc.M), h_idxs));
        }

        MatchedMtpGraph m;
        ASSERT_TRUE(match_mtp_graph(gf, m));
        ASSERT_EQ(m.hidden_size, static_cast<uint32_t>(H));
        ASSERT_EQ(m.M, static_cast<uint32_t>(tc.M));
        ASSERT_EQ(m.n_outputs, static_cast<uint32_t>(tc.n_outputs));
        ASSERT_EQ(m.layers.size(), 1u);
        ASSERT_TRUE(m.has_fused_e_get_rows);
        ASSERT_EQ(m.tok_embd_weight, tok_embd_w);
        ASSERT_EQ(m.has_dev_h_get_rows, tc.use_dev_h);
        if (tc.use_dev_h) {
            ASSERT_EQ(m.h_nextn_src, h_nextn_src);
            ASSERT_EQ(m.h_rows_ids, h_rows);
        }
        ASSERT_EQ(m.enorm_w, enorm_w);
        ASSERT_EQ(m.hnorm_w, hnorm_w);
        ASSERT_EQ(m.eh_proj_w, eh_proj_w);
        ASSERT_EQ(m.shared_head_norm_w, sh_nw);
        ASSERT_EQ(m.h_nextn_tensor, h_nextn);
        ASSERT_EQ(m.inp_out_ids, out_ids);
        ASSERT_TRUE(m.has_lm_head);
        ASSERT_EQ(m.lm_head_w, lm_head_w);
        ASSERT_EQ(m.raw_logits_tensor, raw_logits);
        ASSERT_EQ(m.logits_tensor, logits);
        ASSERT_EQ(m.has_d2t, tc.use_d2t);
        if (tc.use_d2t) {
            ASSERT_EQ(m.d2t_tensor, d2t);
            ASSERT_EQ(m.draft_vocab_size, static_cast<uint32_t>(draft_vocab));
            ASSERT_EQ(m.full_vocab_size, static_cast<uint32_t>(full_vocab));
        }
        if (tc.use_topk_tail) {
            ASSERT_EQ(m.topk_rows.size(), 1u);
            ASSERT_EQ(m.topk_rows[0].k, 10);
            ASSERT_EQ(m.topk_rows[0].row_idx, 0u);
        }
        if (tc.use_h_nextn_dev_out) {
            ASSERT_EQ(m.h_nextn_dev, h_nextn_dev);
            ASSERT_EQ(m.h_nextn_dev_idxs, h_idxs);
        }
        ASSERT_TRUE(!m.has_unhandled_tail);
        ASSERT_EQ(m.last_node_idx, ggml_graph_n_nodes(gf) - 1);

        ggml_free(ctx);
    }

    // Verify full single-launch 4-core jit_mtp_graph_4core generation (Qwen3.8-27B dims!)
    for (bool fuse_lm : {true, false}) {
        const uint32_t cur_M = fuse_lm ? 1u : 4u;
        auto nl = plan_mtp_neuron_layout(cur_M, 5120u, 17408u, 24u, 4u, 256u, true);
        auto rl = plan_rope_mask_layout(cur_M, 64u, 64u);

        MtpGraphConfig cfg;
        cfg.prologue.M = cur_M;
        cfg.prologue.hidden_size = 5120u;
        cfg.prologue.eh_bits = 4u;
        cfg.prologue.offset_e_in = nl.e_in;
        cfg.prologue.offset_h_in = nl.h_in;
        cfg.prologue.offset_eh_concat = nl.eh_concat;
        cfg.prologue.offset_hidden_out = nl.layer_neuron.hidden;

        cfg.layer.M = cur_M;
        cfg.layer.kv_bucket = 64u;
        cfg.layer.max_seq = 2048u;
        cfg.layer.hidden_size = 5120u;
        cfg.layer.ffn_size = 17408u;
        cfg.layer.n_heads = 24u;
        cfg.layer.n_kv_heads = 4u;
        cfg.layer.head_dim = 256u;
        cfg.layer.rotary_dim = 64u;
        cfg.layer.has_qk_norm = true;
        cfg.layer.attn_output_gate = true;
        cfg.layer.quant.q_bits = 6u;
        cfg.layer.quant.k_bits = 6u;
        cfg.layer.quant.v_bits = 6u;
        cfg.layer.quant.o_bits = 6u;
        cfg.layer.quant.gate_bits = 4u;
        cfg.layer.quant.up_bits = 4u;
        cfg.layer.quant.down_bits = 4u;
        cfg.layer.neuron = nl.layer_neuron;
        cfg.layer.rope_mask = rl;

        cfg.fuse_lm_head = fuse_lm;
        cfg.lm_head_vocab = 248320u;
        cfg.lm_head_bits = 6u; // Q3_K -> W6 g16
        cfg.lm_head_group_size = 32u;

        MultiCoreCmdBuffer cmd = jit_mtp_graph_4core(cfg);
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20);
        }
    }
}

// ============================================================================
// 5. Trunk GDN rs_replay Speculative Rollback JIT & h_nextn_dev Capture
// ============================================================================

TEST_CASE(dense_draft_reduces_only_sharded_projections) {
    for (uint32_t rows : {1u, 3u, 16u}) {
        MtpGraphConfig cfg;
        auto& lc = cfg.layer;
        lc.M = cfg.prologue.M = rows;
        lc.hidden_size = cfg.prologue.hidden_size = 1024;
        lc.n_heads = 8;
        lc.n_kv_heads = 2;
        lc.head_dim = 64;
        lc.rotary_dim = 32;
        lc.ffn_size = 1536;
        lc.max_seq = 2048;
        lc.kv_bucket = 64;
        lc.use_fused_res_norm = rows != 3;
        cfg.lm_head_vocab = 4096;
        cfg.fuse_lm_head = rows == 1;
        const auto nl = plan_mtp_neuron_layout(rows, lc.hidden_size, lc.ffn_size,
                                               lc.n_heads, lc.n_kv_heads, lc.head_dim);
        cfg.prologue.offset_e_in = nl.e_in;
        cfg.prologue.offset_h_in = nl.h_in;
        cfg.prologue.offset_eh_concat = nl.eh_concat;
        lc.neuron = nl.layer_neuron;
        lc.rope_mask = plan_rope_mask_layout(rows, lc.rotary_dim, lc.kv_bucket);
        ASSERT_TRUE(!jit_mtp_graph_4core(cfg).has_cdma());
        cfg.reduce_ffn = true;
        const auto one = jit_mtp_graph_4core(cfg);
        ASSERT_TRUE(one.has_cdma());
        cfg.reduce_attention = true;
        const auto both = jit_mtp_graph_4core(cfg);
        // Each finalized CDMA stream contains one chain end.
        ASSERT_EQ(both.cdma().cmd_count() - 1u, 2u * (one.cdma().cmd_count() - 1u));
        std::vector<MultiCoreCmdBuffer> parts;
        const auto head = jit_mtp_graph_4core(cfg, kCoreNum, 0, &parts);
        ASSERT_EQ(parts.size(), 2u);
        ASSERT_TRUE(!head.has_cdma() && head.core(0).gdma_cmd_count() > 0u);
        for (const auto& part : parts) {
            ASSERT_TRUE(!part.has_cdma() && part.core(0).bdc_cmd_count() > 0u);
        }
        cfg.reduce_ffn = false;
        const auto attn = jit_mtp_graph_4core(cfg);
        ASSERT_EQ(attn.cdma().cmd_count(), one.cdma().cmd_count());

        // 2-chip C2C input broadcast emits symmetric CDMA send/recv commands for
        // e_in, h_in, and rope_mask ahead of the prologue when host_parts is null.
        if (rows <= 8u) {
            MtpGraphConfig bc0 = cfg;
            bc0.reduce_attention = bc0.reduce_ffn = true;
            bc0.c2c_bcast_inputs = true;
            bc0.c2c_rank = 0u;
            bc0.rope_mask_bytes = static_cast<uint32_t>(lc.rope_mask.total_bytes);
            MtpGraphConfig bc1 = bc0;
            bc1.c2c_rank = 1u;
            const auto cmd0 = jit_mtp_graph_4core(bc0);
            const auto cmd1 = jit_mtp_graph_4core(bc1);
            ASSERT_TRUE(cmd0.has_cdma() && cmd1.has_cdma());
            ASSERT_TRUE(cmd0.cdma().cmd_count() > both.cdma().cmd_count());
            ASSERT_EQ(cmd0.cdma().cmd_count(), cmd1.cdma().cmd_count());
        }
    }
}

TEST_CASE(routed_draft_rows_and_core_groups) {
    for (uint32_t n : {1u, 3u, 8u, 23u, 32u}) {
        MtpGraphConfig cfg;
        cfg.is_moe = true;
        cfg.fuse_lm_head = n == 1;
        cfg.lm_head_vocab = 32768;
        cfg.lm_head_bits = 6;
        cfg.prologue.M = cfg.layer.M = cfg.router.M = n;
        cfg.prologue.hidden_size = cfg.layer.hidden_size = 2048;
        cfg.layer.ffn_size = 512;
        cfg.layer.kv_bucket = 128;
        cfg.layer.max_seq = 4096;
        cfg.layer.n_heads = 16;
        cfg.layer.n_kv_heads = 2;
        cfg.layer.head_dim = 256;
        cfg.layer.rotary_dim = 64;
        cfg.layer.has_qk_norm = cfg.layer.attn_output_gate = true;
        auto nl = plan_mtp_neuron_layout(n, 2048, 512, 16, 2, 256);
        cfg.layer.neuron = nl.layer_neuron;
        cfg.layer.rope_mask = plan_rope_mask_layout(n, 64, 128);
        cfg.prologue.offset_e_in = nl.e_in;
        cfg.prologue.offset_h_in = nl.h_in;
        cfg.prologue.offset_eh_concat = nl.eh_concat;
        auto& ffn = cfg.experts;
        ffn.shared_gate_bf16 = n > 1;
        ffn.fuse_residual_add = ffn.has_shared_expert = ffn.has_shared_gate = true;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 256, 4, 32, 0, ffn.gate_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 256, 4, 32, 0, ffn.up_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(2048, 512, 256, 5, 32, 0, ffn.down_sliced));
        const auto scratch = plan_moe_scratch_layout(n, 2048, 512, 8, 512);
        ffn.offset_hidden = nl.layer_neuron.hidden;
        ffn.offset_norm_x = cfg.router.offset_input = nl.layer_neuron.norm;
        ffn.offset_moe_swiglu = nl.total_bytes + scratch.packed_swiglu;
        ffn.offset_shexp_swiglu = nl.total_bytes + scratch.shexp_swiglu;
        cfg.router.offset_router_scores = nl.total_bytes + scratch.total_bytes;
        cfg.router.offset_top_idx_eu = nl.total_bytes + scratch.packed_in;
        cfg.router.offset_top_w_eu = cfg.router.offset_router_scores + n * 256 * sizeof(float);
        for (uint32_t nc : {1u, 2u, 4u}) {
            auto cmd = jit_mtp_graph_4core(cfg, nc, 4 - nc);
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20);
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
            }
        }
        cfg.router.M = n + 1;
        bool rejected = false;
        try {
            jit_mtp_graph_4core(cfg);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
    }
}

TEST_CASE(gdn_rs_replay_jit_and_patch_slots) {
    // Test Qwen3.8-27B GDN dimensions (num_k=16, num_v=48, head_dim=128) across:
    //   - Verify step M=5, n_pend=4, keep=true, n_rep=0..4
    //   - Chunkwise WY prefill M=64, n_pend=4, keep=false, n_rep=2
    struct Case {
        uint32_t M;
        bool keep;
        uint32_t n_rep;
    };
    const Case cases[] = {
        {1u,  false, 0u},
        {5u,  true,  0u},
        {5u,  true,  3u},
        {5u,  true,  4u},
        {64u, false, 2u},
    };

    for (const auto& tc : cases) {
        auto nl = plan_neuron_layout(tc.M, 5120u, 17408u, 24u, 4u, 256u, true, 16u, 48u, 128u, false);
        auto rl = plan_rope_mask_layout(tc.M, 64u, 64u);
        TransformerLayerConfig cfg;
        cfg.M = tc.M;
        cfg.kv_bucket = 64u;
        cfg.max_seq = 2048u;
        cfg.hidden_size = 5120u;
        cfg.ffn_size = 17408u;
        cfg.is_gdn = true;
        cfg.gdn_chunkwise_wy = true;
        cfg.gdn_num_k_heads = 16u;
        cfg.gdn_num_v_heads = 48u;
        cfg.gdn_head_dim = 128u;
        cfg.gdn_conv_kernel = 4u;
        cfg.gdn_n_seqs = 1u;
        cfg.gdn_rec_state_bf16 = true;
        cfg.gdn_is_replay = true;
        cfg.gdn_replay_keep = tc.keep;
        cfg.gdn_replay_n_pend = 4u;
        cfg.gdn_replay_n_rep[0] = tc.n_rep;
        cfg.quant.is_gdn = true;
        cfg.quant.qkv_bits = 5u;
        cfg.quant.z_bits = 4u;
        cfg.quant.alpha_bits = 8u;
        cfg.quant.beta_bits = 8u;
        cfg.quant.ssm_out_bits = 5u;
        cfg.quant.gate_bits = 5u;
        cfg.quant.up_bits = 5u;
        cfg.quant.down_bits = 5u;
        cfg.neuron = nl;
        cfg.rope_mask = rl;

        MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(cfg);
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }

        // Verify spk/spv/spgb PatchTable slots are emitted whenever keep || n_rep > 0!
        const size_t p_spk = cmd.patch_addresses(PatchRole::Custom, kTagGdnSpk, 0x10000ULL, kSlotGdnSpk);
        const size_t p_spv = cmd.patch_addresses(PatchRole::Custom, kTagGdnSpv, 0x20000ULL, kSlotGdnSpv);
        const size_t p_spgb = cmd.patch_addresses(PatchRole::Custom, kTagGdnSpgb, 0x30000ULL, kSlotGdnSpgb);
        if (tc.keep || tc.n_rep > 0u) {
            ASSERT_TRUE(p_spk > 0u);
            ASSERT_TRUE(p_spv > 0u);
            ASSERT_TRUE(p_spgb > 0u);
        }

        // Regression guard: when both keep && n_rep > 0, ALL spk/spv/spgb reads (Stage 4 replay)
        // MUST occur strictly before ANY spk/spv/spgb writes (Stage 4.5 persist) on every core!
        if (tc.keep && tc.n_rep > 0u) {
            const uint32_t replay_slots[3] = {kSlotGdnSpk, kSlotGdnSpv, kSlotGdnSpgb};
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                for (uint32_t sid : replay_slots) {
                    uint32_t max_read_off = 0;
                    uint32_t min_write_off = std::numeric_limits<uint32_t>::max();
                    size_t n_reads = 0, n_writes = 0;
                    for (const auto& ps : cmd.core(c).patch_slots()) {
                        if (ps.role != PatchRole::Custom || ps.slot_id != sid) continue;
                        if (ps.is_dst) {
                            min_write_off = std::min(min_write_off, ps.gdma_byte_offset);
                            n_writes++;
                        } else {
                            max_read_off = std::max(max_read_off, ps.gdma_byte_offset);
                            n_reads++;
                        }
                    }
                    ASSERT_TRUE(n_reads > 0u);
                    ASSERT_TRUE(n_writes > 0u);
                    ASSERT_TRUE(max_read_off < min_write_off);
                }
            }
        }
    }
}

// ============================================================================
// 6. GDN State Checkpoint Save/Restore Zero-Error (set_tensor / get_tensor / cpy_tensor)
// ============================================================================

TEST_CASE(gdn_checkpoint_save_restore_zero_error) {
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_TRUE(buft != nullptr);

    std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);
    ASSERT_TRUE(ctx != nullptr);

    // Allocate two GDN state tensors (live slot + checkpoint slot)
    const int64_t state_elems = 16 * 128 * 128; // 16 heads x 128 x 128 F32
    ggml_tensor* live_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_elems, 2);
    ggml_tensor* ckpt_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_elems, 2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_TRUE(buf != nullptr);

    std::vector<float> orig(static_cast<size_t>(state_elems) * 2u);
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = std::sin(static_cast<float>(i) * 0.0017f) * 3.25f;
    }

    // 1. Write live state -> checkpoint copy via device cpy_tensor -> overwrite live -> restore -> verify bit-exact!
    ggml_backend_tensor_set(live_s, orig.data(), 0, orig.size() * sizeof(float));
    ggml_backend_tensor_copy(live_s, ckpt_s);

    std::vector<float> garbage(orig.size(), -999.0f);
    ggml_backend_tensor_set(live_s, garbage.data(), 0, garbage.size() * sizeof(float));

    ggml_backend_tensor_copy(ckpt_s, live_s);

    std::vector<float> restored(orig.size(), 0.0f);
    ggml_backend_tensor_get(live_s, restored.data(), 0, restored.size() * sizeof(float));

    ASSERT_EQ(std::memcmp(orig.data(), restored.data(), orig.size() * sizeof(float)), 0);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ============================================================================
// 7. Optional d2t Vocab Trim Scatter & Token ID Mapping
// ============================================================================

TEST_CASE(d2t_vocab_scatter_and_id_mapping) {
    const uint32_t draft_v = 4;
    const uint32_t full_v = 16;
    const int32_t d2t[draft_v] = {3, 7, 11, 15};
    const uint16_t draft_bf16[2 * draft_v] = {
        f32_to_bf16(1.5f), f32_to_bf16(-2.0f), f32_to_bf16(4.25f), f32_to_bf16(0.5f),
        f32_to_bf16(-0.5f), f32_to_bf16(3.0f), f32_to_bf16(2.0f), f32_to_bf16(9.5f),
    };
    std::vector<float> full_f32(2 * full_v, 0.0f);
    apply_d2t_scatter_bf16_to_f32(draft_bf16, d2t, 2u, draft_v, full_v, full_f32.data());

    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t i = 0; i < full_v; ++i) {
            float v = full_f32[r * full_v + i];
            int mapped_from = -1;
            for (uint32_t j = 0; j < draft_v; ++j) {
                if (static_cast<uint32_t>(d2t[j]) == i) mapped_from = static_cast<int>(j);
            }
            if (mapped_from >= 0) {
                ASSERT_NEAR(v, bf16_to_f32(draft_bf16[r * draft_v + mapped_from]), 1e-6f);
            } else {
                ASSERT_TRUE(std::isinf(v) && v < 0.0f);
            }
        }
    }

    int32_t ids[4] = {0, 2, 3, 99};
    map_d2t_token_ids(ids, 4u, d2t, draft_v);
    ASSERT_EQ(ids[0], 3);
    ASSERT_EQ(ids[1], 11);
    ASSERT_EQ(ids[2], 15);
    ASSERT_EQ(ids[3], 99); // Out-of-range left untouched safely
}

// ============================================================================
// 8. VisionAttention head_dim=72 (Qwen3.8-27B ViT: H=1152, n_heads=16, D=72)
// ============================================================================

TEST_CASE(vision_attention_head_dim_72_jit) {
    VisionAttentionConfig cfg;
    cfg.S = 256u;
    cfg.n_heads = 16u;
    cfg.head_dim = 72u;
    cfg.tag_act = 0u;
    cfg.tag_rope_mask = 5u;
    MultiCoreCmdBuffer cmd;
    uint32_t peak = emit_vision_attention_4core(cmd, cfg);
    cmd.finalize();
    ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
    }
}

// ============================================================================
// 9. Bottleneck Shared-KV Multi-Layer Assistant MTP Matcher & Prologue JIT
// ============================================================================

TEST_CASE(bottleneck_shared_kv_mtp_match_and_jit) {
    const int H_in = 512, H_draft = 128, FFN = 256, V = 1024, M = 1, MAX_SEQ = 64;
    const int NH = 4, NKV = 2, D0 = 64, D1 = 128;
    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_in, V);
    ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor* inp_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H_in, M);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);

    ggml_tensor* x = ggml_scale(ctx, ggml_get_rows(ctx, tok_embd, inp_tok), std::sqrt(static_cast<float>(H_in)));
    ggml_tensor* xh = ggml_concat(ctx, x, inp_h, 0);
    ggml_tensor* pre_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2 * H_in, H_draft);
    ggml_tensor* cur = ggml_mul_mat(ctx, pre_w, xh);

    ggml_tensor* k_cache0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
    ggml_tensor* v_cache0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
    ggml_tensor* k_cache1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D1, MAX_SEQ, 1);
    ggml_tensor* kq_mask0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SEQ, M);
    ggml_tensor* kq_mask1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SEQ, M);

    const int dims[2] = {D0, D1};
    ggml_tensor* kcs[2] = {k_cache0, k_cache1};
    ggml_tensor* vcs[2] = {v_cache0, k_cache1};
    ggml_tensor* masks[2] = {kq_mask0, kq_mask1};

    for (int il = 0; il < 2; ++il) {
        const int D = dims[il];
        ggml_tensor* inpL = cur;
        ggml_tensor* an = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_draft));
        ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_draft, NH * D), an), D, NH, M);
        q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
        q = ggml_rope_ext(ctx, q, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor* k_v = ggml_permute(ctx, ggml_view_3d(ctx, kcs[il], D, NKV, MAX_SEQ, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
        ggml_tensor* v_v = ggml_permute(ctx, ggml_view_3d(ctx, vcs[il], D, NKV, MAX_SEQ, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), k_v, v_v, masks[il], 1.0f, 0.0f, 0.0f);
        ggml_tensor* ao = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, NH * D, H_draft), ggml_reshape_2d(ctx, fa, NH * D, M));
        ao = ggml_mul(ctx, ggml_rms_norm(ctx, ao, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_draft));
        ggml_tensor* res1 = ggml_add(ctx, ao, inpL);

        ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_draft));
        ggml_tensor* g = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_draft, FFN), fn);
        ggml_tensor* u = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_draft, FFN), fn);
        ggml_tensor* glu = ggml_geglu_split(ctx, g, u);
        ggml_tensor* fd = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, FFN, H_draft), glu);
        fd = ggml_mul(ctx, ggml_rms_norm(ctx, fd, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_draft));
        cur = ggml_mul(ctx, ggml_add(ctx, fd, res1), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    }

    ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_draft));
    ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_draft, V), out_norm);
    ggml_tensor* h_next = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H_draft, H_in), out_norm);
    ggml_tensor* tk = ggml_top_k(ctx, logits, 8);
    ggml_tensor* tk_l = ggml_get_rows(ctx, logits, tk);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, h_next);
    ggml_build_forward_expand(gf, tk_l);

    MatchedMtpGraph matched;
    ASSERT_TRUE(match_mtp_graph(gf, matched));
    ASSERT_TRUE(!matched.has_enorm_hnorm);
    ASSERT_EQ(matched.backbone_hidden_size, static_cast<uint32_t>(H_in));
    ASSERT_EQ(matched.hidden_size, static_cast<uint32_t>(H_draft));
    ASSERT_EQ(matched.layers.size(), static_cast<size_t>(2));
    ASSERT_TRUE(matched.layers[0].kv_shared && matched.layers[1].kv_shared);
    ASSERT_EQ(matched.layers[0].head_dim, static_cast<uint32_t>(D0));
    ASSERT_EQ(matched.layers[1].head_dim, static_cast<uint32_t>(D1));
    ASSERT_TRUE(matched.layers[0].ffn_glu_act == GluAct::GeluTanh);
    ASSERT_TRUE(matched.post_proj_w != nullptr);
    ASSERT_TRUE(matched.has_lm_head);
    ASSERT_EQ(matched.h_nextn_tensor, h_next);
    ASSERT_EQ(matched.logits_tensor, logits);
    ASSERT_EQ(matched.topk_rows.size(), static_cast<size_t>(1));
    ASSERT_TRUE(!matched.has_unhandled_tail);

    // Emit bottleneck no-enorm/hnorm prologue across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(nc);
        uint16_t msg = 0x18;
        MtpPrologueConfig pc;
        pc.M = 1;
        pc.in_hidden_size = H_in;
        pc.hidden_size = H_draft;
        pc.has_enorm_hnorm = false;
        pc.eh_is_bf16 = false;
        pc.eh_bits = 4;
        pc.eh_group_size = 32;
        ASSERT_TRUE(emit_mtp_prologue_4core(cmd, pc, msg) <= kLaneSize);
        cmd.finalize();
        ASSERT_TRUE(cmd.core(0).bdc_cmd_count() > 0);
    }

    // Standalone LLM matcher must NOT steal external-KV-only assistant graphs
    {
        MatchedLlmGraph llm_bad;
        ASSERT_TRUE(!match_transformer_llm_graph(gf, llm_bad));
    }

    ggml_free(ctx);

    // Also verify M=2 with last-layer inp_out_ids crop (n_out=1) matches via match_mtp_graph
    {
        const int M2 = 2;
        std::vector<uint8_t> mem2(32 * 1024 * 1024, 0);
        ggml_init_params p2{mem2.size(), mem2.data(), true};
        ggml_context* ctx2 = ggml_init(p2);

        ggml_tensor* tok_embd2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_Q4_0, H_in, V);
        ggml_tensor* inp_tok2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I32, M2);
        ggml_tensor* inp_h2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, H_in, M2);
        ggml_tensor* inp_pos2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I32, M2);
        ggml_tensor* out_ids2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I32, 1);

        ggml_tensor* x2 = ggml_scale(ctx2, ggml_get_rows(ctx2, tok_embd2, inp_tok2), std::sqrt(static_cast<float>(H_in)));
        ggml_tensor* cur2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, 2 * H_in, H_draft),
                                         ggml_concat(ctx2, x2, inp_h2, 0));
        ggml_tensor* kc2 = ggml_new_tensor_3d(ctx2, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
        ggml_tensor* vc2 = ggml_new_tensor_3d(ctx2, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
        ggml_tensor* km2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F16, MAX_SEQ, M2);

        for (int il = 0; il < 2; ++il) {
            ggml_tensor* inpL2 = cur2;
            ggml_tensor* an2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, inpL2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, H_draft));
            ggml_tensor* q2 = ggml_reshape_3d(ctx2, ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, H_draft, NH * D0), an2), D0, NH, M2);
            q2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, q2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, D0));
            q2 = ggml_rope_ext(ctx2, q2, inp_pos2, nullptr, D0, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* kv_k2 = ggml_permute(ctx2, ggml_view_3d(ctx2, kc2, D0, NKV, MAX_SEQ, D0 * 2, NKV * D0 * 2, 0), 0, 2, 1, 3);
            ggml_tensor* kv_v2 = ggml_permute(ctx2, ggml_view_3d(ctx2, vc2, D0, NKV, MAX_SEQ, D0 * 2, NKV * D0 * 2, 0), 0, 2, 1, 3);
            ggml_tensor* fa2 = ggml_flash_attn_ext(ctx2, ggml_permute(ctx2, q2, 0, 2, 1, 3), kv_k2, kv_v2, km2, 1.0f, 0.0f, 0.0f);
            ggml_tensor* ao2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, NH * D0, H_draft), ggml_reshape_2d(ctx2, fa2, NH * D0, M2));
            if (il == 1) {
                ao2 = ggml_get_rows(ctx2, ao2, out_ids2);
                inpL2 = ggml_get_rows(ctx2, inpL2, out_ids2);
            }
            ao2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, ao2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, H_draft));
            ggml_tensor* res1_2 = ggml_add(ctx2, ao2, inpL2);
            ggml_tensor* fn2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, res1_2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, H_draft));
            ggml_tensor* g2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, H_draft, FFN), fn2);
            ggml_tensor* u2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, H_draft, FFN), fn2);
            ggml_tensor* fd2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, FFN, H_draft), ggml_geglu_split(ctx2, g2, u2));
            fd2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, fd2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, H_draft));
            cur2 = ggml_mul(ctx2, ggml_add(ctx2, fd2, res1_2), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, 1));
        }

        ggml_tensor* on2 = ggml_mul(ctx2, ggml_rms_norm(ctx2, cur2, 1e-6f), ggml_new_tensor_1d(ctx2, GGML_TYPE_F32, H_draft));
        ggml_tensor* lg2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, H_draft, V), on2);
        ggml_tensor* hn2 = ggml_mul_mat(ctx2, ggml_new_tensor_2d(ctx2, GGML_TYPE_Q8_0, H_draft, H_in), on2);
        ggml_cgraph* gf2 = ggml_new_graph_custom(ctx2, 2048, false);
        ggml_build_forward_expand(gf2, lg2);
        ggml_build_forward_expand(gf2, hn2);

        MatchedMtpGraph m2;
        ASSERT_TRUE(match_mtp_graph(gf2, m2));
        ASSERT_TRUE(m2.crop_before_last_ffn);
        ASSERT_EQ(m2.M, 2u);
        ASSERT_EQ(m2.n_outputs, 1u);
        ASSERT_EQ(m2.inp_out_ids, out_ids2);
        ASSERT_EQ(m2.layers.size(), 2u);
        MatchedLlmGraph llm_bad2;
        ASSERT_TRUE(!match_transformer_llm_graph(gf2, llm_bad2));
        ggml_free(ctx2);
    }
}

TEST_CASE(mtp_odd_slot_sub256_alignment_and_repacked_embd_parity) {
    // Regression for:
    //  1) Single-contiguous KV write odd-slot 256 B Tag alignment when head_dim=64 (128 B/slot)
    //     and head_dim=128 across slots 0, 1, 2 and wraparound.
    //  2) Device-resident repacked quantized token_embd.weight producing finite logits matching
    //     a host-resident raw token_embd.weight reference.
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ASSERT_TRUE(dev_buft != nullptr && cpu_buft != nullptr);

    auto quantize_fill = [](ggml_tensor* t, uint32_t seed) {
        const size_t nrows = static_cast<size_t>(t->ne[1]);
        const size_t ncols = static_cast<size_t>(t->ne[0]);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
        std::vector<float> f32(nrows * ncols);
        for (float& v : f32) v = dist(rng);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f32.data(), 0, f32.size() * sizeof(float));
            return;
        }
        ggml_quantize_init(t->type);
        const auto* traits = ggml_get_type_traits(t->type);
        ASSERT_TRUE(traits != nullptr && traits->from_float_ref != nullptr);
        const size_t rb = ggml_row_size(t->type, ncols);
        std::vector<uint8_t> raw(nrows * rb, 0);
        for (size_t r = 0; r < nrows; ++r) {
            traits->from_float_ref(f32.data() + r * ncols, raw.data() + r * rb, ncols);
        }
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    };

    auto run_mtp_seq = [&](int head_dim, bool dev_embd, bool tied_lm_head,
                           const std::vector<int64_t>& cells) -> std::vector<float> {
        const int H = head_dim * 8;
        const int FFN = H * 2;
        const int n_heads = 8;
        const int n_kv_heads = 4;
        const int rotary_dim = head_dim;
        const int n_kv = 64;
        const int vocab = 512;
        const int M = 1;
        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(backend != nullptr);

        ggml_context* wctx = ggml_init({8U * 1024U * 1024U, nullptr, true});
        ggml_context* ectx = ggml_init({4U * 1024U * 1024U, nullptr, true});
        ggml_context* kctx = ggml_init({4U * 1024U * 1024U, nullptr, true});
        ggml_context* ctx = ggml_init({16U * 1024U * 1024U, nullptr, true});
        ASSERT_TRUE(wctx && ectx && kctx && ctx);

        ggml_tensor* tok_embd_w = ggml_new_tensor_2d(dev_embd ? wctx : ectx, GGML_TYPE_Q3_K, H, vocab);
        ggml_tensor* enorm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* hnorm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* eh_proj_w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, 2 * H, H);
        ggml_tensor* attn_norm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* wq = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, H, q_dim * 2);
        ggml_tensor* wk = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, H, kv_dim);
        ggml_tensor* wv = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, H, kv_dim);
        ggml_tensor* wo = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, q_dim, H);
        ggml_tensor* q_nw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, head_dim);
        ggml_tensor* k_nw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, head_dim);
        ggml_tensor* ffn_nw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* w_gate = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, H, FFN);
        ggml_tensor* w_up = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, H, FFN);
        ggml_tensor* w_down = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, FFN, H);
        ggml_tensor* out_nw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* lm_head_w = tied_lm_head ? tok_embd_w : ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, H, vocab);

        ggml_tensor* k_cache = ggml_new_tensor_2d(kctx, GGML_TYPE_F16, kv_dim, n_kv);
        ggml_tensor* v_cache = ggml_new_tensor_2d(kctx, GGML_TYPE_F16, kv_dim, n_kv);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, dev_buft);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t ebuf = dev_embd ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(ectx, cpu_buft);
        if (ebuf) ggml_backend_buffer_set_usage(ebuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t kbuf = ggml_backend_alloc_ctx_tensors_from_buft(kctx, dev_buft);
        ASSERT_TRUE(kbuf != nullptr);
        ggml_backend_buffer_clear(kbuf, 0);

        // Deterministic non-zero weights (identical across dev_embd=true/false)
        quantize_fill(tok_embd_w, 101u);
        std::vector<float> ones_h(H, 1.0f), ones_d(head_dim, 1.0f);
        ggml_backend_tensor_set(enorm_w, ones_h.data(), 0, ones_h.size() * sizeof(float));
        ggml_backend_tensor_set(hnorm_w, ones_h.data(), 0, ones_h.size() * sizeof(float));
        ggml_backend_tensor_set(attn_norm_w, ones_h.data(), 0, ones_h.size() * sizeof(float));
        ggml_backend_tensor_set(ffn_nw, ones_h.data(), 0, ones_h.size() * sizeof(float));
        ggml_backend_tensor_set(out_nw, ones_h.data(), 0, ones_h.size() * sizeof(float));
        ggml_backend_tensor_set(q_nw, ones_d.data(), 0, ones_d.size() * sizeof(float));
        ggml_backend_tensor_set(k_nw, ones_d.data(), 0, ones_d.size() * sizeof(float));
        quantize_fill(eh_proj_w, 102u);
        quantize_fill(wq, 103u);
        quantize_fill(wk, 104u);
        quantize_fill(wv, 105u);
        quantize_fill(wo, 106u);
        quantize_fill(w_gate, 107u);
        quantize_fill(w_up, 108u);
        quantize_fill(w_down, 109u);
        if (!tied_lm_head) quantize_fill(lm_head_w, 110u);

        ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* h_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, M, 1, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* e_in = ggml_get_rows(ctx, tok_embd_w, inp_tokens);
        ggml_tensor* e_norm = ggml_mul(ctx, ggml_rms_norm(ctx, e_in, 1e-6f), enorm_w);
        ggml_tensor* h_norm = ggml_mul(ctx, ggml_rms_norm(ctx, h_in, 1e-6f), hnorm_w);
        ggml_tensor* cur = ggml_mul_mat(ctx, eh_proj_w, ggml_concat(ctx, e_norm, h_norm, 0));
        ggml_tensor* inpSA = cur;

        cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), attn_norm_w);
        ggml_tensor* q_full = ggml_mul_mat(ctx, wq, cur);
        ggml_tensor* k_cur = ggml_mul_mat(ctx, wk, cur);
        ggml_tensor* v_cur = ggml_mul_mat(ctx, wv, cur);
        ggml_tensor* q_cur = ggml_view_3d(ctx, q_full, head_dim, n_heads, M,
                                          sizeof(float) * head_dim * 2,
                                          sizeof(float) * head_dim * 2 * n_heads, 0);
        q_cur = ggml_mul(ctx, ggml_rms_norm(ctx, q_cur, 1e-6f), q_nw);
        ggml_tensor* gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, q_full, head_dim, n_heads, M,
                                                           sizeof(float) * head_dim * 2,
                                                           sizeof(float) * head_dim * 2 * n_heads,
                                                           sizeof(float) * head_dim),
                                         q_dim, M);
        k_cur = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, k_cur, head_dim, n_kv_heads, M), 1e-6f), k_nw);
        v_cur = ggml_reshape_3d(ctx, v_cur, head_dim, n_kv_heads, M);
        q_cur = ggml_rope_ext(ctx, q_cur, inp_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NEOX,
                              0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k_cur = ggml_rope_ext(ctx, k_cur, inp_pos, nullptr, rotary_dim, GGML_ROPE_TYPE_NEOX,
                              0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k_cur, kv_dim, M), k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_reshape_2d(ctx, v_cur, kv_dim, M), k_idxs));
        ggml_tensor* fa = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, q_cur, 0, 2, 1, 3),
            ggml_permute(ctx, ggml_view_3d(ctx, k_cache, head_dim, n_kv_heads, n_kv, head_dim * 2, kv_dim * 2, 0), 0, 2, 1, 3),
            ggml_permute(ctx, ggml_view_3d(ctx, v_cache, head_dim, n_kv_heads, n_kv, head_dim * 2, kv_dim * 2, 0), 0, 2, 1, 3),
            kq_mask, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, wo, ggml_mul(ctx, ggml_reshape_2d(ctx, fa, q_dim, M), ggml_sigmoid(ctx, gate))), inpSA);
        ggml_tensor* inpFF = cur;
        ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ffn_nw);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, w_down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, fn), ggml_mul_mat(ctx, w_up, fn))), inpFF);
        ggml_tensor* logits = ggml_mul_mat(ctx, lm_head_w, ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), out_nw));
        ggml_build_forward_expand(gf, logits);

        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ASSERT_TRUE(cbuf != nullptr);

        std::vector<float> h_vec(H);
        for (int i = 0; i < H; ++i) h_vec[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.5f;
        std::vector<float> last_logits(vocab, 0.0f);
        for (size_t step = 0; step < cells.size(); ++step) {
            const int32_t tok = static_cast<int32_t>((step * 17 + 5) % vocab);
            const int32_t pos = static_cast<int32_t>(step);
            const int64_t cell = cells[step];
            std::vector<ggml_fp16_t> mask(n_kv, ggml_fp32_to_fp16(-INFINITY));
            for (size_t j = 0; j <= step; ++j) mask[static_cast<size_t>(cells[j])] = ggml_fp32_to_fp16(0.0f);

            ggml_backend_tensor_set(inp_tokens, &tok, 0, sizeof(tok));
            ggml_backend_tensor_set(h_in, h_vec.data(), 0, h_vec.size() * sizeof(float));
            ggml_backend_tensor_set(inp_pos, &pos, 0, sizeof(pos));
            ggml_backend_tensor_set(k_idxs, &cell, 0, sizeof(cell));
            ggml_backend_tensor_set(kq_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

            ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(logits, last_logits.data(), 0, last_logits.size() * sizeof(float));
            for (float v : last_logits) ASSERT_TRUE(std::isfinite(v));
        }

        ggml_backend_buffer_free(cbuf);
        ggml_backend_buffer_free(kbuf);
        if (ebuf) ggml_backend_buffer_free(ebuf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        ggml_free(kctx);
        ggml_free(ectx);
        ggml_free(wctx);
        ggml_backend_free(backend);
        return last_logits;
    };

    // 1. Odd/even/wraparound KV slots with head_dim=64 (128 B/slot) & head_dim=128 (256 B/slot)
    const std::vector<int64_t> cells = {0, 1, 2, 63, 0};
    for (int hd : {64, 128}) {
        const auto ref_cpu_embd = run_mtp_seq(hd, /*dev_embd=*/false, /*tied_lm_head=*/false, cells);
        const auto got_dev_embd = run_mtp_seq(hd, /*dev_embd=*/true,  /*tied_lm_head=*/false, cells);
        ASSERT_EQ(ref_cpu_embd.size(), got_dev_embd.size());

        float max_diff = 0.0f;
        size_t ref_arg = 0, got_arg = 0;
        for (size_t i = 0; i < ref_cpu_embd.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref_cpu_embd[i] - got_dev_embd[i]));
            if (ref_cpu_embd[i] > ref_cpu_embd[ref_arg]) ref_arg = i;
            if (got_dev_embd[i] > got_dev_embd[got_arg]) got_arg = i;
        }
        ASSERT_EQ(ref_arg, got_arg);
        ASSERT_TRUE(max_diff <= 0.05f);
    }

    // 2. Tied output/embedding repacked device weight (token_embd_w == lm_head_w)
    const auto tied_logits = run_mtp_seq(64, /*dev_embd=*/true, /*tied_lm_head=*/true, {0, 1, 2});
    ASSERT_TRUE(!tied_logits.empty());
    for (float v : tied_logits) ASSERT_TRUE(std::isfinite(v));
}

int main(int argc, char** argv) {
    if (argc > 1) {
        g_plugin_path = argv[1];
    }
    return test_fw::run_all("test_jit_mtp");
}
