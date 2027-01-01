#include "backend/dense_prefill_rows.hpp"
#include "backend/multi/pp_policy.hpp"
#include "backend/multi/sharding.hpp"
#include "backend/multi/tp_plan_cache.hpp"
#include "backend/multi/tp_prefill.hpp"
#include "backend/multi/tp_program_slab.hpp"
#include "cv84x6/runtime.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

using namespace cv84x6::backend;

TEST_CASE(prefill_selects_only_live_strips_and_retains_output_order) {
    const std::vector<uint32_t> a{0, 1, 4, 5}, b{2, 3, 6, 7};
    ASSERT_TRUE(!prefill_output_rows(a, {3, 7}));
    ASSERT_TRUE(!prefill_output_rows(b, {0, 4}));
    ASSERT_TRUE(!prefill_output_rows(a, {}));
    ASSERT_TRUE(prefill_output_rows(a, {5, 7}));
    ASSERT_TRUE(prefill_output_rows(b, {3, 3}));
    const std::vector<int32_t> selected{6, 1, 6, 5, 3};
    const PrefillOutputRows from_a{{1, 1}, {3, 3}};
    const PrefillOutputRows from_b{{2, 0}, {2, 2}, {1, 4}};
    PrefillOutputRows rows;
    ASSERT_TRUE(prefill_output_rows(a, selected, &rows) && rows == from_a);
    ASSERT_TRUE(prefill_output_rows(b, selected, &rows) && rows == from_b);
    ASSERT_TRUE(!prefill_output_rows(b, {0, 4}, &rows) && rows.empty());
}

TEST_CASE(tp_prefill_requires_matching_projection_tiles_on_both_peers) {
    ggml_tensor down{}, output{}, other{};
    down.type = output.type = GGML_TYPE_Q4_K;
    down.ne[0] = 3072;
    output.ne[0] = 1536;
    down.ne[1] = output.ne[1] = 4096;
    other = output;
    cv84x6::MatchedLlmGraph a;
    a.hidden_size = 4096;
    a.layers.resize(2);
    a.layers[0].is_gdn = true;
    a.layers[0].gdn_wout = &output;
    a.layers[1].wo = &output;
    for (auto& layer : a.layers) layer.w_down = &down;
    auto b = a;
    b.layers[1].wo = &other;
    ASSERT_TRUE(tp_same_projection_tiles(a, b));
    other.type = GGML_TYPE_Q6_K;
    ASSERT_TRUE(!tp_same_projection_tiles(a, b));
    other = output;
    other.ne[0] += 256;
    ASSERT_TRUE(!tp_same_projection_tiles(a, b));
    b = a;
    ++b.layers[0].gdn_num_v_heads;
    ASSERT_TRUE(!tp_same_projection_tiles(a, b));
    b = a;
    ++b.layers[1].ffn_size;
    ASSERT_TRUE(!tp_same_projection_tiles(a, b));
}

TEST_CASE(tp_plan_cache_evicts_before_build_and_recovers_in_fifo_order) {
    TpPlanCache<std::shared_ptr<int>, 2> cache;
    BackendStats stats;
    auto lookup = [&](uint64_t key) {
        return cache.get_or_build(key, stats, 2, [](auto& plans) {
            ASSERT_EQ(plans.size(), 2u);
            for (auto& plan : plans) plan = std::make_shared<int>(0);
        });
    };
    auto* first = lookup(0);
    auto* second = lookup(1);
    std::weak_ptr<int> oldest = first->at(0);
    std::weak_ptr<int> next = second->at(1);
    ASSERT_TRUE(lookup(0) == first); // A hit must not refresh FIFO order.

    bool failed = false;
    try {
        cache.get_or_build(2, stats, 2, [&](auto& plans) {
            ASSERT_TRUE(oldest.expired());
            plans[0] = std::make_shared<int>(1);
            throw std::bad_alloc();
        });
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    ASSERT_TRUE(failed);
    ASSERT_TRUE(lookup(1) == second);
    auto* third = lookup(2);
    ASSERT_EQ(*third->at(0), 0);
    ASSERT_TRUE(!next.expired());
    lookup(3);
    ASSERT_TRUE(next.expired());
    ASSERT_TRUE(lookup(2) == third);
    ASSERT_EQ(stats.plan_cache_hits, 3u);
    ASSERT_EQ(stats.plan_cache_misses, 5u);
}

TEST_CASE(parse_layer_indices_and_nextn) {
    ASSERT_TRUE(parse_blk_layer_index("blk.0.attn_norm.weight").value() == 0u);
    ASSERT_TRUE(parse_blk_layer_index("blk.63.ffn_down.weight").value() == 63u);
    ASSERT_TRUE(!parse_blk_layer_index("token_embd.weight").has_value());
    ASSERT_TRUE(!parse_blk_layer_index("output.weight").has_value());
    ASSERT_TRUE(!parse_blk_layer_index("blk.x.weight").has_value());

    ASSERT_TRUE(parse_cache_layer_index("cache_k_l0").value() == 0u);
    ASSERT_TRUE(parse_cache_layer_index("cache_v_l31").value() == 31u);
    ASSERT_TRUE(parse_cache_layer_index("cache_r_l63").value() == 63u);
    ASSERT_TRUE(parse_cache_layer_index("cache_s_l15").value() == 15u);
    ASSERT_TRUE(parse_cache_layer_index("cache_spk_l7").value() == 7u);
    ASSERT_TRUE(!parse_cache_layer_index("blk.0.attn_q.weight").has_value());

    ASSERT_TRUE(is_nextn_tensor_name("blk.64.nextn.eh_proj.weight"));
    ASSERT_TRUE(!is_nextn_tensor_name("blk.63.ffn_down.weight"));
}

TEST_CASE(classify_tp_weights_full_and_ffn_only) {
    const int64_t ne_ffn_up[4] = {5120, 17408, 1, 1};
    const int64_t ne_ffn_down[4] = {17408, 5120, 1, 1};
    const int64_t ne_q[4] = {5120, 12288, 1, 1};
    const int64_t ne_o[4] = {6144, 5120, 1, 1};
    const int64_t ne_qkv[4] = {5120, 10240, 1, 1};
    const int64_t ne_conv[4] = {4, 10240, 1, 1};
    const int64_t ne_ssma[4] = {48, 1, 1, 1};
    const int64_t ne_norm[4] = {5120, 1, 1, 1};
    const int64_t ne_lm[4] = {5120, 248320, 1, 1};
    const int64_t ne_exp_up[4] = {2048, 512, 256, 1};
    const int64_t ne_exp_dn[4] = {512, 2048, 256, 1};

    // Full TP (ffn_only = false)
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate.weight", GGML_TYPE_Q4_K, ne_ffn_up, 2, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q4_K, ne_ffn_down, 2, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_q.weight", GGML_TYPE_Q4_K, ne_q, 2, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_output.weight", GGML_TYPE_Q4_K, ne_o, 2, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv.weight", GGML_TYPE_Q4_K, ne_qkv, 2, false, true) ==
                TensorShardKind::GdnQkvSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_conv1d.weight", GGML_TYPE_F32, ne_conv, 2, false, true) ==
                TensorShardKind::GdnConvSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_a", GGML_TYPE_F32, ne_ssma, 2, false, true) ==
                TensorShardKind::GdnHead1dSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_norm.weight", GGML_TYPE_F32, ne_norm, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_lm, 2, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("token_embd.weight", GGML_TYPE_Q6_K, ne_lm, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("token_embd.weight", GGML_TYPE_Q6_K, ne_lm, 2, false, false) ==
                TensorShardKind::ColSplit);
    // 16-aligned per-rank vocab (e.g. 202048 / 2 = 101024, %16 == 0, %64 != 0) shards cleanly;
    // unaligned per-rank vocab falls back to Replicated.
    const int64_t ne_lm_16[4] = {6656, 202048, 1, 1};
    const int64_t ne_lm_odd[4] = {6656, 32010, 1, 1};
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q4_K, ne_lm_16, 2, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q4_K, ne_lm_odd, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_exps.weight", GGML_TYPE_Q4_K, ne_exp_up, 2, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q4_K, ne_exp_dn, 2, false, true) ==
                TensorShardKind::RowSplit);

    // FFN-only TP (ffn_only = true): Attention/GDN replicated, FFN/MoE/LM-head sharded
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_q.weight", GGML_TYPE_Q4_K, ne_q, 2, true, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv.weight", GGML_TYPE_Q4_K, ne_qkv, 2, true, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate.weight", GGML_TYPE_Q4_K, ne_ffn_up, 2, true, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q4_K, ne_ffn_down, 2, true, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q4_K, ne_exp_dn, 2, true, true) ==
                TensorShardKind::RowSplit);

    // Cache classification
    const int64_t ne_kv[4] = {1024, 2048, 1, 1};
    const int64_t ne_ssm[4] = {524288, 1, 1, 1};
    const int64_t ne_ple_r[4] = {8192, 9, 1, 1};
    const int64_t ne_idx[4] = {256, 2048, 1, 1};
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l3", ne_kv, 2, false) == TensorShardKind::KvHeadSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_s_l0", ne_ssm, 2, false) == TensorShardKind::GdnStateSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_r_l0", ne_ssm, 2, false) == TensorShardKind::GdnStateSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_ple_r_l1", ne_ple_r, 2, false) == TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_idx_k_l3", ne_idx, 2, false) == TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l3", ne_kv, 2, true) == TensorShardKind::Replicated);

    // Merged HC/GDN/MoE topology tensor classification
    const int64_t ne_qkvz[4] = {2048, 12288, 1, 1};
    const int64_t ne_ba[4] = {2048, 64, 1, 1};
    const int64_t ne_gu_exps[4] = {2048, 1024, 256, 1};
    const int64_t ne_hc[4] = {8192, 68, 1, 1};
    const int64_t ne_ple_k[4] = {2048, 8192, 1, 1};
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv_gate.weight", GGML_TYPE_Q4_K, ne_qkvz, 2, false, true) ==
                TensorShardKind::GdnQkvZSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_beta_alpha.weight", GGML_TYPE_Q8_0, ne_ba, 2, false, true) ==
                TensorShardKind::GdnBetaAlphaSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q4_K, ne_gu_exps, 2, false, true) ==
                TensorShardKind::GateUpExpsSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.hc_attn_down_inject.weight", GGML_TYPE_Q8_0, ne_hc, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.1.ple_key.weight", GGML_TYPE_Q4_K, ne_ple_k, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv_gate.weight", GGML_TYPE_Q4_K, ne_qkvz, 2, true, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q4_K, ne_gu_exps, 2, true, true) ==
                TensorShardKind::GateUpExpsSplit);
}

TEST_CASE(extract_row_k_slice_dense_and_quantized) {
    // 1. Dense F32 [K=8, N=4] -> two halves [K=4, N=4]
    std::vector<float> f32(8 * 4);
    for (size_t i = 0; i < f32.size(); ++i) f32[i] = static_cast<float>(i);
    std::vector<uint8_t> r0, r1;
    extract_row_k_slice(reinterpret_cast<const uint8_t*>(f32.data()), GGML_TYPE_F32, 8, 4, 0, 4, r0);
    extract_row_k_slice(reinterpret_cast<const uint8_t*>(f32.data()), GGML_TYPE_F32, 8, 4, 4, 4, r1);
    ASSERT_EQ(r0.size(), 4u * 4u * sizeof(float));
    ASSERT_EQ(r1.size(), 4u * 4u * sizeof(float));
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t col = 0; col < 4; ++col) {
            float v0 = 0.0f, v1 = 0.0f;
            std::memcpy(&v0, r0.data() + (row * 4 + col) * sizeof(float), sizeof(float));
            std::memcpy(&v1, r1.data() + (row * 4 + col) * sizeof(float), sizeof(float));
            ASSERT_EQ(v0, static_cast<float>(row * 8 + col));
            ASSERT_EQ(v1, static_cast<float>(row * 8 + 4 + col));
        }
    }

    // 2. Quantized Q4_K [K=512 (2 superblocks), N=3] -> two exact superblock halves [K=256, N=3]
    const size_t sb_bytes = ggml_type_size(GGML_TYPE_Q4_K);
    std::vector<uint8_t> q4k(3 * 2 * sb_bytes);
    for (size_t i = 0; i < q4k.size(); ++i) q4k[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    extract_row_k_slice(q4k.data(), GGML_TYPE_Q4_K, 512, 3, 0, 256, r0);
    extract_row_k_slice(q4k.data(), GGML_TYPE_Q4_K, 512, 3, 256, 256, r1);
    ASSERT_EQ(r0.size(), 3 * sb_bytes);
    ASSERT_EQ(r1.size(), 3 * sb_bytes);
    for (uint32_t row = 0; row < 3; ++row) {
        ASSERT_TRUE(std::memcmp(r0.data() + row * sb_bytes, q4k.data() + (row * 2 + 0) * sb_bytes, sb_bytes) == 0);
        ASSERT_TRUE(std::memcmp(r1.data() + row * sb_bytes, q4k.data() + (row * 2 + 1) * sb_bytes, sb_bytes) == 0);
    }

    // 3. Unaligned Q4_K K slice must throw std::invalid_argument
    bool unaligned_threw = false;
    try {
        extract_row_k_slice(q4k.data(), GGML_TYPE_Q4_K, 512, 3, 128, 256, r0);
    } catch (const std::invalid_argument&) {
        unaligned_threw = true;
    }
    ASSERT_TRUE(unaligned_threw);
}

TEST_CASE(pp_layer_split_parse_and_policy) {
    // 1. parse_pp_layer_split_str valid & invalid inputs
    auto s1 = cv84x6::parse_pp_layer_split_str("21,19", 40u, 2u);
    ASSERT_EQ(s1.size(), 2u);
    ASSERT_EQ(s1[0], 21u);
    ASSERT_EQ(s1[1], 19u);

    auto s2 = cv84x6::parse_pp_layer_split_str("22:18", 40u, 2u);
    ASSERT_EQ(s2.size(), 2u);
    ASSERT_EQ(s2[0], 22u);
    ASSERT_EQ(s2[1], 18u);

    auto s3 = cv84x6::parse_pp_layer_split_str("10,15,15", 40u, 3u);
    ASSERT_EQ(s3.size(), 3u);
    ASSERT_EQ(s3[0], 10u);
    ASSERT_EQ(s3[1], 15u);
    ASSERT_EQ(s3[2], 15u);

    // Invalid: sum mismatch, rank count mismatch, zero stage, bad syntax
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("20,19", 40u, 2u).empty());
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("20,10,10", 40u, 2u).empty());
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("0,40", 40u, 2u).empty());
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("abc,20", 40u, 2u).empty());
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("", 40u, 2u).empty());

    // 2. choose_pp_micro_chunk_policy (sync vs inter-ubatch async, MoE/HC vs Dense, env override)
    ASSERT_EQ(choose_pp_micro_chunk_policy(4096u, true, false, false, 0), 1024u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, true, false, 0), 1024u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(1024u, true, true, false, 0), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u, true, true, false, 0), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(256u, true, false, false, 0), 128u);

    // Inter-ubatch async avoids sub-chunking M <= 2048 on MoE/HC so 256-expert weights scan once
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u, true, false, true, 0), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, true, true, 0), 2048u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(4096u, true, true, true, 0), 1024u);

    // Dense sync & inter-ubatch async
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, false, 0), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u, false, false, true, 0), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, true, 0), 256u);

    // Env override clamping
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, false, false, 768), 768u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(256u, true, false, false, 768), 256u);

    // 3. build_pp_pingpong_schedule
    auto sched = build_pp_pingpong_schedule(4u, 2u);
    ASSERT_EQ(sched.n_steps, 5u);
    ASSERT_EQ(sched.chunk_slots.size(), 4u);
    ASSERT_EQ(sched.chunk_slots[0], 0u);
    ASSERT_EQ(sched.chunk_slots[1], 1u);
    ASSERT_EQ(sched.chunk_slots[2], 0u);
    ASSERT_EQ(sched.chunk_slots[3], 1u);
    ASSERT_TRUE(std::fabs(sched.bubble_fraction - 0.2) < 1e-9);
    ASSERT_TRUE(std::fabs(sched.theoretical_speedup - 1.6) < 1e-9);
}

TEST_CASE(pp_qsa_new_pool_chunk_partition) {
    // M = 10 tokens split into 2 chunks: [0..4] (cells 100..104) and [5..9] (cells 105..109)
    std::vector<std::vector<uint32_t>> chunks = {
        {0u, 1u, 2u, 3u, 4u},
        {5u, 6u, 7u, 8u, 9u},
    };
    const int64_t idx_k_idxs[10] = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109};
    const uint32_t kpool = 4u;
    // 4 new pools:
    //   p0: [98, 99, 100, 101] -> prior batch + chunk 0 -> chunk 0
    //   p1: [102, 103, 104, 105] -> crosses chunk 0 & chunk 1 -> chunk 1!
    //   p2: [106, 107, 108, 109] -> all chunk 1 -> chunk 1
    //   p3: [94, 95, 96, 97] -> all prior batch -> chunk 0
    const int32_t pool_idxs[16] = {
        98, 99, 100, 101,
        102, 103, 104, 105,
        106, 107, 108, 109,
        94, 95, 96, 97,
    };
    const int64_t pool_rep[4] = {10, 11, 12, 9};
    // GGML MRoPE/IMRoPE new_pool_pos is SoA [4, n_new_pools]: axis ax at [ax * 4 + p].
    const int32_t pool_pos[16] = {
        10,  11,  12,  9,    // axis 0 (T)
        110, 111, 112, 109,  // axis 1 (H)
        210, 211, 212, 209,  // axis 2 (W)
        310, 311, 312, 309,  // axis 3 (E)
    };

    auto slices = partition_qsa_new_pools_for_chunks(
        chunks, idx_k_idxs, 10u, kpool, pool_idxs, pool_rep, pool_pos, 4u, true);
    ASSERT_EQ(slices.size(), 2u);
    ASSERT_EQ(slices[0].n_new_pools, 2u);
    ASSERT_EQ(slices[1].n_new_pools, 2u);
    ASSERT_EQ(slices[0].new_pool_rep[0], 10);
    ASSERT_EQ(slices[0].new_pool_rep[1], 9);
    ASSERT_EQ(slices[1].new_pool_rep[0], 11);
    ASSERT_EQ(slices[1].new_pool_rep[1], 12);
    ASSERT_EQ(slices[1].new_pool_idxs.size(), 8u);
    ASSERT_EQ(slices[1].new_pool_idxs[0], 102);
    ASSERT_EQ(slices[1].new_pool_idxs[3], 105);
    ASSERT_EQ(slices[0].new_pool_pos.size(), 8u);
    ASSERT_EQ(slices[0].new_pool_pos[0], 10);   // ax 0, p0
    ASSERT_EQ(slices[0].new_pool_pos[1], 9);    // ax 0, p3
    ASSERT_EQ(slices[0].new_pool_pos[2], 110);  // ax 1, p0
    ASSERT_EQ(slices[0].new_pool_pos[3], 109);  // ax 1, p3
    ASSERT_EQ(slices[0].new_pool_pos[6], 310);  // ax 3, p0
    ASSERT_EQ(slices[0].new_pool_pos[7], 309);  // ax 3, p3
    ASSERT_EQ(slices[1].new_pool_pos.size(), 8u);
    ASSERT_EQ(slices[1].new_pool_pos[0], 11);   // ax 0, p1
    ASSERT_EQ(slices[1].new_pool_pos[1], 12);   // ax 0, p2
    ASSERT_EQ(slices[1].new_pool_pos[2], 111);  // ax 1, p1
    ASSERT_EQ(slices[1].new_pool_pos[3], 112);  // ax 1, p2
    ASSERT_EQ(slices[1].new_pool_pos[4], 211);  // ax 2, p1
    ASSERT_EQ(slices[1].new_pool_pos[7], 312);  // ax 3, p2
}

TEST_CASE(quad_chip_tp_sharding_and_pp_policy) {
    // 1. TP=4 weight & cache classification (full TP and FFN-only)
    const int64_t ne_ffn_up[4] = {5120, 17408, 1, 1};
    const int64_t ne_ffn_down[4] = {17408, 5120, 1, 1};
    const int64_t ne_q[4] = {5120, 12288, 1, 1};
    const int64_t ne_o[4] = {6144, 5120, 1, 1};
    const int64_t ne_qkv[4] = {5120, 10240, 1, 1};
    const int64_t ne_conv[4] = {4, 10240, 1, 1};
    const int64_t ne_ssma[4] = {48, 1, 1, 1};
    const int64_t ne_lm[4] = {5120, 248320, 1, 1};
    const int64_t ne_exp_up[4] = {2048, 512, 256, 1};
    const int64_t ne_exp_dn_q4k[4] = {1024, 2048, 256, 1};
    const int64_t ne_exp_dn_small[4] = {512, 2048, 256, 1};
    const int64_t ne_qkvz[4] = {2048, 12288, 1, 1};
    const int64_t ne_ba[4] = {2048, 64, 1, 1};
    const int64_t ne_gu_exps[4] = {2048, 1024, 256, 1};

    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate.weight", GGML_TYPE_Q4_K, ne_ffn_up, 4, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q4_K, ne_ffn_down, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_q.weight", GGML_TYPE_Q4_K, ne_q, 4, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_output.weight", GGML_TYPE_Q4_K, ne_o, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv.weight", GGML_TYPE_Q4_K, ne_qkv, 4, false, true) ==
                TensorShardKind::GdnQkvSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_conv1d.weight", GGML_TYPE_F32, ne_conv, 4, false, true) ==
                TensorShardKind::GdnConvSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_a", GGML_TYPE_F32, ne_ssma, 4, false, true) ==
                TensorShardKind::GdnHead1dSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_lm, 4, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_exps.weight", GGML_TYPE_Q4_K, ne_exp_up, 4, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q4_K, ne_exp_dn_q4k, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::RowSplit);
    // K=512 / 4 = 128 is 32-aligned for lossless sub-superblock DQ2 K-slice on Q4_K/Q5_K/Q6_K/IQ3_S,
    // while Q3_K/IQ4_XS (split-plane only) and unaligned K/4 still fall back to Replicated.
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q4_K, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q4_K, 512, 4));
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q5_K, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q5_K, 512, 4));
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q6_K, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q6_K, 512, 4));
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q5_K, 1536, 4)); // K/4=384 (K%128==0)
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q6_K, 1536, 4));
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_IQ3_S, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_IQ3_S, 512, 4));
    ASSERT_TRUE(!k_divisible_for_sub_block_row_split(GGML_TYPE_Q4_K, 1024, 4));
    ASSERT_TRUE(!k_divisible_for_sub_block_row_split(GGML_TYPE_Q5_K, 512, 2));
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q3_K, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_IQ4_XS, ne_exp_dn_small, 4, false, true) ==
                TensorShardKind::Replicated);
    const int64_t ne_exp_dn_unaligned[4] = {192, 2048, 256, 1};
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q5_K, ne_exp_dn_unaligned, 4, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv_gate.weight", GGML_TYPE_Q4_K, ne_qkvz, 4, false, true) ==
                TensorShardKind::GdnQkvZSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ssm_beta_alpha.weight", GGML_TYPE_Q8_0, ne_ba, 4, false, true) ==
                TensorShardKind::GdnBetaAlphaSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q4_K, ne_gu_exps, 4, false, true) ==
                TensorShardKind::GateUpExpsSplit);

    // FFN-only TP=4
    ASSERT_TRUE(classify_tp_weight_tensor("blk.3.attn_q.weight", GGML_TYPE_Q4_K, ne_q, 4, true, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_qkv_gate.weight", GGML_TYPE_Q4_K, ne_qkvz, 4, true, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q4_K, ne_ffn_down, 4, true, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q4_K, ne_gu_exps, 4, true, true) ==
                TensorShardKind::GateUpExpsSplit);

    // Cache classification for TP=4
    const int64_t ne_kv[4] = {1024, 2048, 1, 1};
    const int64_t ne_ssm[4] = {524288, 1, 1, 1};
    const int64_t ne_ple_r[4] = {8192, 9, 1, 1};
    const int64_t ne_idx[4] = {256, 2048, 1, 1};
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l3", ne_kv, 4, false) == TensorShardKind::KvHeadSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_s_l0", ne_ssm, 4, false) == TensorShardKind::GdnStateSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_r_l0", ne_ssm, 4, false) == TensorShardKind::GdnStateSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_ple_r_l1", ne_ple_r, 4, false) == TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_idx_k_l3", ne_idx, 4, false) == TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l3", ne_kv, 4, true) == TensorShardKind::Replicated);

    // 2. 4-way Q4_K row-K slice extraction (K=1024 -> 4 x 256)
    const size_t sb_bytes = ggml_type_size(GGML_TYPE_Q4_K);
    std::vector<uint8_t> q4k(3u * 4u * sb_bytes);
    for (size_t i = 0; i < q4k.size(); ++i) q4k[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    for (uint32_t r = 0; r < 4u; ++r) {
        std::vector<uint8_t> slice;
        extract_row_k_slice(q4k.data(), GGML_TYPE_Q4_K, 1024u, 3u, r * 256u, 256u, slice);
        ASSERT_EQ(slice.size(), 3u * sb_bytes);
        for (uint32_t row = 0; row < 3u; ++row) {
            ASSERT_TRUE(std::memcmp(slice.data() + row * sb_bytes,
                                    q4k.data() + (row * 4u + r) * sb_bytes, sb_bytes) == 0);
        }
    }

    // 3. PP=4 layer split parsing & homogeneous/heterogeneous weighted splitting
    auto s4 = cv84x6::parse_pp_layer_split_str("10,10,10,10", 40u, 4u);
    ASSERT_EQ(s4.size(), 4u);
    for (size_t r = 0; r < 4u; ++r) ASSERT_EQ(s4[r], 10u);

    auto s4_colon = cv84x6::parse_pp_layer_split_str("9:11:10:10", 40u, 4u);
    ASSERT_EQ(s4_colon.size(), 4u);
    ASSERT_EQ(s4_colon[0], 9u);
    ASSERT_EQ(s4_colon[1], 11u);
    ASSERT_EQ(s4_colon[2], 10u);
    ASSERT_EQ(s4_colon[3], 10u);
    ASSERT_TRUE(cv84x6::parse_pp_layer_split_str("10,10,10,9", 40u, 4u).empty());

    const std::vector<cv84x6::DeviceMode> hom_ep(4u, cv84x6::DeviceMode::PcieEp);
    auto w_hom = cv84x6::compute_weighted_layer_split(40u, hom_ep);
    ASSERT_EQ(w_hom.size(), 4u);
    for (size_t r = 0; r < 4u; ++r) ASSERT_EQ(w_hom[r], 10u);

    const std::vector<cv84x6::DeviceMode> het_4 = {
        cv84x6::DeviceMode::Soc, cv84x6::DeviceMode::PcieEp,
        cv84x6::DeviceMode::PcieEp, cv84x6::DeviceMode::PcieEp,
    };
    auto w_het = cv84x6::compute_weighted_layer_split(41u, het_4);
    ASSERT_EQ(w_het.size(), 4u);
    ASSERT_EQ(w_het[0] + w_het[1] + w_het[2] + w_het[3], 41u);
    ASSERT_TRUE(w_het[0] >= w_het[1]);

    // 4. PP=4 micro-chunk policy & 4-stage pipeline schedule
    ASSERT_EQ(choose_pp_micro_chunk_policy(4096u, true, true, false, 0, 4u), 1024u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, true, false, 0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(1024u, true, false, false, 0, 4u), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u, true, false, false, 0, 4u), 128u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, false, 0, 4u), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u, false, false, false, 0, 4u), 128u);
    // Zero regression on PP=2 default
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, true, false, 0, 2u), 1024u);

    auto sched4 = build_pp_pingpong_schedule(8u, 4u);
    ASSERT_EQ(sched4.n_steps, 11u);
    ASSERT_EQ(sched4.chunk_slots.size(), 8u);
    ASSERT_TRUE(std::fabs(sched4.bubble_fraction - (3.0 / 11.0)) < 1e-9);
    ASSERT_TRUE(std::fabs(sched4.theoretical_speedup - (32.0 / 11.0)) < 1e-9);
}

TEST_CASE(uneven_vocab_16_aligned_colsplit_and_bias) {
    // Non-divisible-by-(N*16) yet 16-aligned vocab: 248144 = 16 * 15509
    // TP=2: 124080 + 124064; TP=4: 62048 + 62032 * 3
    const int64_t ne_lm_248144[4] = {2048, 248144, 1, 1};
    const int64_t ne_bias_248144[4] = {248144, 1, 1, 1};
    for (uint32_t nr : {2u, 4u}) {
        ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_lm_248144, nr, false, true) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_lm_248144, nr, true, true) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("token_embd.weight", GGML_TYPE_Q6_K, ne_lm_248144, nr, false, false) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("token_embd.weight", GGML_TYPE_Q6_K, ne_lm_248144, nr, false, true) ==
                    TensorShardKind::Replicated);
        ASSERT_TRUE(classify_tp_weight_tensor("output.bias", GGML_TYPE_F32, ne_bias_248144, nr, false, true) ==
                    TensorShardKind::GdnHead1dSplit);
    }

    // Arbitrary 16*(k*N + r) with r in {1, 2, 3} for N=4
    for (uint32_t rem = 1u; rem < 4u; ++rem) {
        const int64_t v = static_cast<int64_t>((100u * 4u + rem) * 16u);
        const int64_t ne_w[4] = {1024, v, 1, 1};
        const int64_t ne_b[4] = {v, 1, 1, 1};
        ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q4_K, ne_w, 4u, false, true) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("output.bias", GGML_TYPE_F32, ne_b, 4u, false, true) ==
                    TensorShardKind::GdnHead1dSplit);
    }

    // Extreme edge cases must remain Replicated: not 16-aligned, or smaller than n_ranks * 16
    const int64_t ne_unaligned[4] = {1024, 248152, 1, 1};
    const int64_t ne_too_small[4] = {1024, 48, 1, 1};
    const int64_t ne_bias_small[4] = {48, 1, 1, 1};
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_unaligned, 2u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_unaligned, 4u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("output.weight", GGML_TYPE_Q6_K, ne_too_small, 4u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("output.bias", GGML_TYPE_F32, ne_bias_small, 4u, false, true) ==
                TensorShardKind::Replicated);

    // Unified aligned_shard_len / aligned_shard_offset math invariants
    // 1) Exact even case (248320): degenerates to identical equal split
    for (uint32_t nr : {2u, 4u}) {
        ASSERT_TRUE(is_aligned_shardable(248320, nr, 16u));
        for (uint32_t r = 0; r < nr; ++r) {
            ASSERT_EQ(aligned_shard_len(248320u, nr, r, 16u), 248320u / nr);
            ASSERT_EQ(aligned_shard_offset(248320u, nr, r, 16u), r * (248320u / nr));
        }
    }
    // 2) Uneven 16-aligned vocab 248144 = 16 * 15509
    ASSERT_TRUE(is_aligned_shardable(248144, 2u, 16u));
    ASSERT_EQ(aligned_shard_len(248144u, 2u, 0u, 16u), 124080u);
    ASSERT_EQ(aligned_shard_offset(248144u, 2u, 0u, 16u), 0u);
    ASSERT_EQ(aligned_shard_len(248144u, 2u, 1u, 16u), 124064u);
    ASSERT_EQ(aligned_shard_offset(248144u, 2u, 1u, 16u), 124080u);

    ASSERT_TRUE(is_aligned_shardable(248144, 4u, 16u));
    const uint32_t exp_len4[4] = {62048u, 62032u, 62032u, 62032u};
    const uint32_t exp_off4[4] = {0u, 62048u, 124080u, 186112u};
    for (uint32_t r = 0; r < 4u; ++r) {
        ASSERT_EQ(aligned_shard_len(248144u, 4u, r, 16u), exp_len4[r]);
        ASSERT_EQ(aligned_shard_offset(248144u, 4u, r, 16u), exp_off4[r]);
        ASSERT_EQ(aligned_shard_len(248144u, 4u, r, 16u) % 16u, 0u);
    }

    // 3) Exhaustive coverage + contiguity + ReadyMultiIon-style multi-row scatter/gather for all rem in [0..N-1]
    for (uint32_t nr : {2u, 4u}) {
        for (uint32_t rem = 0u; rem < nr; ++rem) {
            const uint32_t full_v = (7u * nr + rem) * 16u;
            ASSERT_TRUE(is_aligned_shardable(full_v, nr, 16u));
            uint32_t cursor = 0u;
            std::vector<std::vector<float>> rank_shards(nr);
            const uint32_t n_rows = 3u;
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t len = aligned_shard_len(full_v, nr, r, 16u);
                const uint32_t off = aligned_shard_offset(full_v, nr, r, 16u);
                ASSERT_EQ(len % 16u, 0u);
                ASSERT_EQ(off, cursor);
                cursor += len;
                rank_shards[r].resize(static_cast<size_t>(n_rows) * len);
                for (uint32_t row = 0; row < n_rows; ++row) {
                    for (uint32_t c = 0; c < len; ++c) {
                        rank_shards[r][row * len + c] = static_cast<float>(row * full_v + off + c);
                    }
                }
            }
            ASSERT_EQ(cursor, full_v);
            // Reassemble into [n_rows, full_v] and verify exact element-by-element match (incl. partial byte slice)
            std::vector<float> full_out(static_cast<size_t>(n_rows) * full_v, -1.0f);
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t len = aligned_shard_len(full_v, nr, r, 16u);
                const uint32_t off = aligned_shard_offset(full_v, nr, r, 16u);
                for (uint32_t row = 0; row < n_rows; ++row) {
                    std::memcpy(full_out.data() + row * full_v + off,
                                rank_shards[r].data() + row * len,
                                static_cast<size_t>(len) * sizeof(float));
                }
            }
            for (size_t i = 0; i < full_out.size(); ++i) {
                ASSERT_EQ(full_out[i], static_cast<float>(i));
            }
        }
    }
    // Non-16-aligned head count with align=1 (e.g. GDN ssm_a = 48 / 4 = 12) stays exact
    for (uint32_t r = 0; r < 4u; ++r) {
        ASSERT_EQ(aligned_shard_len(48u, 4u, r, 1u), 12u);
        ASSERT_EQ(aligned_shard_offset(48u, 4u, r, 1u), r * 12u);
    }
    ASSERT_TRUE(!is_aligned_shardable(248152, 2u, 16u));
    ASSERT_TRUE(!is_aligned_shardable(48, 4u, 16u));
}

TEST_CASE(uneven_64_aligned_pmoe_ffn_and_experts_tp2_tp4) {
    // Odd-multiple-of-64 FFN=2112 (33*64) and MoE ef=704 (11*64, Q5_0/Q5_1 down_exps + Q4_K gate_up_exps)
    const int64_t ne_dense_up[4] = {2816, 2112, 1, 1};
    const int64_t ne_dense_dn[4] = {2112, 2816, 1, 1};
    const int64_t ne_exp_gu[4]   = {2816, 1408, 128, 1};
    const int64_t ne_exp_dn[4]   = {704, 2816, 128, 1};

    for (uint32_t nr : {2u, 4u}) {
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate.weight", GGML_TYPE_Q8_0, ne_dense_up, nr, false, true) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_up.weight", GGML_TYPE_Q8_0, ne_dense_up, nr, false, true) ==
                    TensorShardKind::ColSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q8_0, ne_dense_dn, nr, false, true) ==
                    TensorShardKind::RowSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q4_K, ne_exp_gu, nr, false, true) ==
                    TensorShardKind::GateUpExpsSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q5_0, ne_exp_dn, nr, false, true) ==
                    TensorShardKind::RowSplit);
        ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_Q5_1, ne_exp_dn, nr, false, true) ==
                    TensorShardKind::RowSplit);
    }

    // Exact 64-aligned uneven partition math:
    // TP=2: 2112 -> [1088, 1024], 704 -> [384, 320]
    ASSERT_EQ(aligned_shard_len(2112u, 2u, 0u, 64u), 1088u);
    ASSERT_EQ(aligned_shard_len(2112u, 2u, 1u, 64u), 1024u);
    ASSERT_EQ(aligned_shard_len(704u, 2u, 0u, 64u), 384u);
    ASSERT_EQ(aligned_shard_len(704u, 2u, 1u, 64u), 320u);
    // TP=4: 2112 -> [576, 512, 512, 512], 704 -> [192, 192, 192, 128]
    ASSERT_EQ(aligned_shard_len(2112u, 4u, 0u, 64u), 576u);
    ASSERT_EQ(aligned_shard_len(2112u, 4u, 1u, 64u), 512u);
    ASSERT_EQ(aligned_shard_len(704u, 4u, 0u, 64u), 192u);
    ASSERT_EQ(aligned_shard_len(704u, 4u, 3u, 64u), 128u);
}

TEST_CASE(sharding_uneven_mxfp4_exps_bias_and_attn_sinks_tp2) {
    // 64-aligned odd-multiple ef=2880 (45*64 -> [1472, 1408] for TP=2) with MXFP4 weights,
    // per-expert F32 biases, router bias, O-proj bias, and per-head attention sinks.
    const int64_t ne_exp_w[4]   = {2880, 2880, 32, 1};
    const int64_t ne_exp_b[4]   = {2880, 32, 1, 1};
    const int64_t ne_rt_b[4]    = {32, 1, 1, 1};
    const int64_t ne_o_b[4]     = {2880, 1, 1, 1};
    const int64_t ne_sinks[4]   = {64, 1, 1, 1};

    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_exps.weight", GGML_TYPE_MXFP4, ne_exp_w, 2u, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_up_exps.weight", GGML_TYPE_MXFP4, ne_exp_w, 2u, false, true) ==
                TensorShardKind::ColSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.weight", GGML_TYPE_MXFP4, ne_exp_w, 2u, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_exps.bias", GGML_TYPE_F32, ne_exp_b, 2u, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_up_exps.bias", GGML_TYPE_F32, ne_exp_b, 2u, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down_exps.bias", GGML_TYPE_F32, ne_exp_b, 2u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_gate_inp.bias", GGML_TYPE_F32, ne_rt_b, 2u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_output.bias", GGML_TYPE_F32, ne_o_b, 2u, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.attn_sinks.weight", GGML_TYPE_F32, ne_sinks, 2u, false, true) ==
                TensorShardKind::GdnHead1dSplit);

    ASSERT_EQ(aligned_shard_len(2880u, 2u, 0u, 64u), 1472u);
    ASSERT_EQ(aligned_shard_len(2880u, 2u, 1u, 64u), 1408u);
    ASSERT_EQ(aligned_shard_offset(2880u, 2u, 1u, 64u), 1472u);
    ASSERT_EQ(aligned_shard_len(64u, 2u, 0u, 1u), 32u);
    ASSERT_EQ(aligned_shard_len(64u, 2u, 1u, 1u), 32u);

    // Non-sub-block FFN/MoE weights (e.g. MXFP4 ef=2880, Q5_0 ef=704) MUST keep 64-aligned uneven
    // splits ([1472, 1408] / [384, 320]) so sliced MoE layouts (N % 64 == 0) remain enabled on all
    // ranks, while sub-superblock K-quant down-projections (e.g. Q4_K K=2112 -> 1056) keep 32-aligned
    // equal splits so repack_and_upload_row_k_slices can unpack evenly.
    ASSERT_TRUE(!k_divisible_for_sub_block_row_split(GGML_TYPE_MXFP4, 2880, 2u));
    ASSERT_EQ(choose_ffn_tp_split_align(2880, 2u, false), 64u);
    ASSERT_EQ(aligned_shard_len(2880u, 2u, 0u, choose_ffn_tp_split_align(2880, 2u, false)), 1472u);
    ASSERT_EQ(aligned_shard_len(2880u, 2u, 1u, choose_ffn_tp_split_align(2880, 2u, false)), 1408u);
    ASSERT_TRUE(!k_divisible_for_sub_block_row_split(GGML_TYPE_Q5_0, 704, 2u));
    ASSERT_EQ(choose_ffn_tp_split_align(704, 2u, false), 64u);
    ASSERT_EQ(aligned_shard_len(704u, 2u, 0u, choose_ffn_tp_split_align(704, 2u, false)), 384u);
    ASSERT_EQ(aligned_shard_len(704u, 2u, 1u, choose_ffn_tp_split_align(704, 2u, false)), 320u);
    ASSERT_TRUE(k_divisible_for_sub_block_row_split(GGML_TYPE_Q4_K, 768, 8u));
    ASSERT_EQ(choose_ffn_tp_split_align(768, 8u, true), 32u);
    ASSERT_EQ(aligned_shard_len(768u, 8u, 0u, choose_ffn_tp_split_align(768, 8u, true)), 96u);
    ASSERT_EQ(aligned_shard_len(768u, 8u, 7u, choose_ffn_tp_split_align(768, 8u, true)), 96u);
}

TEST_CASE(pmoe_tp2_tp4_attention_sharding_and_42l_ple_slice_alignment) {
    // Parallel Dense+MoE 5:1 SWA/Full topology (SWA kv_heads=8 hd=256, Full kv_heads=2 hd=512 k_eq_v):
    // TP=2 shards both SWA (8->4) and Full (2->1) KV caches cleanly; TP=4 uses ffn_only for KV=2.
    const int64_t ne_swa_k[4] = {8 * 256, 4096, 1, 1};
    const int64_t ne_full_k[4] = {2 * 512, 4096, 1, 1};
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l0", ne_swa_k, 2u, false) == TensorShardKind::KvHeadSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l5", ne_full_k, 2u, false) == TensorShardKind::KvHeadSplit);
    ASSERT_TRUE(classify_tp_cache_tensor("cache_k_l5", ne_full_k, 4u, true) == TensorShardKind::Replicated);

    // 42L PLE=256 pruned-segment slicing (seg1_end=24 < 42): prefix PLE dim = 24*256 = 6144
    // must stay 64-aligned (4 cores * 16 lanes) and 256-aligned (K-quant superblock safe).
    constexpr uint32_t kPleDim = 256u;
    constexpr uint32_t kSeg1End = 24u;
    constexpr uint32_t kPrefixPleDim = kSeg1End * kPleDim;
    ASSERT_EQ(kPrefixPleDim, 6144u);
    ASSERT_EQ(kPrefixPleDim % 64u, 0u);
    ASSERT_EQ(kPrefixPleDim % 256u, 0u);
}

TEST_CASE(tp_program_slab_packs_64_layer_plan_into_bounded_slabs) {
    // Simulate a 64-layer non-fused TP plan (64 attn + 64 ffn + 1 head = 129 programs).
    constexpr size_t kNumProgs = 129u;
    std::vector<cv84x6::MultiCoreCmdBuffer> cmds;
    cmds.reserve(kNumProgs);
    for (size_t i = 0; i < kNumProgs; ++i) {
        cv84x6::MultiCoreCmdBuffer cmd(cv84x6::kCoreNum, 0u);
        cmd.emit_all_cores_barrier(static_cast<uint16_t>(0x18u + (i & 0x0Fu)));
        if (i == kNumProgs - 1u) {
            cmd.cdma().emit_nop();
            cmd.cdma().finalize();
        }
        cmd.finalize();
        cmds.push_back(std::move(cmd));
    }

    // 1) Default 32 MiB slab budget packs all 129 programs into <= 2 slabs (1 slab here)
    //    with 4096-byte page alignment, disjoint ranges, and bit-exact stream bytes.
    TpProgramSlabPlan plan;
    for (size_t i = 0; i < kNumProgs; ++i) {
        ASSERT_EQ(plan.add(cmds[i], cv84x6::kCoreNum), i);
    }
    ASSERT_TRUE(plan.slab_bytes.size() >= 1u && plan.slab_bytes.size() <= 2u);
    ASSERT_EQ(plan.entries.size(), kNumProgs);

    std::vector<std::vector<uint8_t>> slab_mem(plan.slab_bytes.size());
    std::vector<uint64_t> slab_bases(plan.slab_bytes.size(), 0ULL);
    for (size_t s = 0; s < plan.slab_bytes.size(); ++s) {
        ASSERT_TRUE(plan.slab_bytes[s] > 0u);
        ASSERT_EQ(plan.slab_bytes[s] % 4096u, 0u);
        ASSERT_TRUE(plan.slab_bytes[s] <= TpProgramSlabPlan::kDefaultMaxSlabBytes);
        slab_mem[s].assign(plan.slab_bytes[s], 0u);
        slab_bases[s] = 0x200000000ULL + static_cast<uint64_t>(s) * 0x10000000ULL;
    }

    // Uninitialized TpProgramRef rejects fill_request
    TpProgramRef empty_ref;
    ASSERT_TRUE(!empty_ref.valid());
    bool threw = false;
    try {
        cv84x6::MultiFullnetRequest dummy;
        empty_ref.fill_request(dummy);
    } catch (const std::logic_error&) {
        threw = true;
    }
    ASSERT_TRUE(threw);

    for (size_t i = 0; i < kNumProgs; ++i) {
        const auto& e = plan.entries[i];
        ASSERT_EQ(e.slab_offset % 4096u, 0u);
        ASSERT_TRUE(e.slab_offset + e.bytes <= plan.slab_bytes[e.slab_index]);
        cv84x6::detail::StaticProgramLayout layout(cmds[i]);
        layout.copy_to(cmds[i], slab_mem[e.slab_index].data() + e.slab_offset);

        TpProgramRef ref = TpProgramSlabPlan::bind_entry(e, slab_bases[e.slab_index]);
        ASSERT_TRUE(ref.valid());
        cv84x6::MultiFullnetRequest req;
        ref.fill_request(req);
        ASSERT_EQ(req.num_cores, cv84x6::kCoreNum);
        const uint64_t sbase = slab_bases[e.slab_index];
        for (uint32_t c = 0; c < cv84x6::kCoreNum; ++c) {
            ASSERT_EQ(req.bdc_cmd_addrs[c] % 4096u, 0u);
            ASSERT_EQ(req.gdma_cmd_addrs[c] % 4096u, 0u);
            const size_t b_off = static_cast<size_t>(req.bdc_cmd_addrs[c] - sbase);
            const size_t g_off = static_cast<size_t>(req.gdma_cmd_addrs[c] - sbase);
            ASSERT_TRUE(b_off + cmds[i].core(c).bdc_size() <= slab_mem[e.slab_index].size());
            ASSERT_TRUE(g_off + cmds[i].core(c).gdma_size() <= slab_mem[e.slab_index].size());
            if (cmds[i].core(c).bdc_size() > 0u) {
                ASSERT_EQ(std::memcmp(slab_mem[e.slab_index].data() + b_off,
                                      cmds[i].core(c).bdc_data(), cmds[i].core(c).bdc_size()), 0);
            }
            if (cmds[i].core(c).gdma_size() > 0u) {
                ASSERT_EQ(std::memcmp(slab_mem[e.slab_index].data() + g_off,
                                      cmds[i].core(c).gdma_data(), cmds[i].core(c).gdma_size()), 0);
            }
        }
        if (i == kNumProgs - 1u) {
            ASSERT_TRUE(req.cdma_cmd_nums[0] > 0u);
            ASSERT_EQ(req.cdma_cmd_addrs[0] % 4096u, 0u);
            const size_t c_off = static_cast<size_t>(req.cdma_cmd_addrs[0] - sbase);
            ASSERT_EQ(std::memcmp(slab_mem[e.slab_index].data() + c_off,
                                  cmds[i].cdma().data(), cmds[i].cdma().size()), 0);
        } else {
            ASSERT_EQ(req.cdma_cmd_nums[0], 0u);
        }
    }

    // 2) Small per-slab cap (256 KiB) cleanly splits across multiple slabs without overflow.
    TpProgramSlabPlan split_plan(256u * 1024u);
    for (size_t i = 0; i < kNumProgs; ++i) {
        split_plan.add(cmds[i], cv84x6::kCoreNum);
    }
    ASSERT_TRUE(split_plan.slab_bytes.size() > 1u);
    for (size_t s : split_plan.slab_bytes) {
        ASSERT_TRUE(s > 0u && s <= 256u * 1024u);
        ASSERT_EQ(s % 4096u, 0u);
    }
}

TEST_CASE(sharded_memset_tensor_scales_range_for_tp_slices) {
    // Replicated / StageOwned preserve full virtual offset and size (clamped to rank_alloc_size).
    {
        auto r = compute_sharded_memset_range(TensorShardKind::Replicated, 2u, 4096u, 512u, 1024u);
        ASSERT_EQ(r.offset, 512u);
        ASSERT_EQ(r.size, 1024u);

        auto oob = compute_sharded_memset_range(TensorShardKind::StageOwned, 2u, 4096u, 4096u, 64u);
        ASSERT_EQ(oob.size, 0u);
    }

    // Slice-sharded caches (KvHeadSplit / GdnStateSplit) scale BOTH offset and size by n_slices
    // so clearing one sequence slot never overwrites an adjacent live sequence slot.
    {
        // TP=2: virtual tensor 2048 B -> rank_alloc_size 1024 B. Clear second slot [512, 1024).
        auto r = compute_sharded_memset_range(TensorShardKind::KvHeadSplit, 2u, 1024u, 512u, 512u);
        ASSERT_EQ(r.offset, 256u);
        ASSERT_EQ(r.size, 256u);

        // Full virtual tensor clear [0, 2048) -> [0, 1024) on each rank.
        auto full = compute_sharded_memset_range(TensorShardKind::GdnStateSplit, 2u, 1024u, 0u, 2048u);
        ASSERT_EQ(full.offset, 0u);
        ASSERT_EQ(full.size, 1024u);

        // TP=4: virtual tensor 4096 B -> rank_alloc_size 1024 B. Clear slot 3 [3072, 4096).
        auto tp4 = compute_sharded_memset_range(TensorShardKind::KvHeadSplit, 4u, 1024u, 3072u, 1024u);
        ASSERT_EQ(tp4.offset, 768u);
        ASSERT_EQ(tp4.size, 256u);

        // Sub-slice odd length rounds up safely without exceeding rank_alloc_size or wrapping.
        auto tiny = compute_sharded_memset_range(TensorShardKind::GdnStateSplit, 2u, 1024u, 0u, 1u);
        ASSERT_EQ(tiny.offset, 0u);
        ASSERT_EQ(tiny.size, 1u);

        auto huge = compute_sharded_memset_range(TensorShardKind::KvHeadSplit, 2u, 1024u, 256u, SIZE_MAX);
        ASSERT_EQ(huge.offset, 128u);
        ASSERT_EQ(huge.size, 1024u - 128u);
    }
}

TEST_CASE(tp_row_split_quant_alignment_and_gqa_validation) {
    // 1. Row-split quantization alignment across Q3_K/Q6_K/Q4_K and TP=2/3/4
    const int64_t ne_512[4] = {512, 256, 1, 1};
    const int64_t ne_768[4] = {768, 256, 1, 1};

    // Q3_K uses split-plane 256-elem superblocks only (no sub-superblock slice)
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_512, 2, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_512, 3, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_512, 4, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_768, 2, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_768, 3, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q3_K, ne_768, 4, false, true) ==
                TensorShardKind::Replicated);

    // Q6_K supports 32-elem sub-superblock slicing when K/n_ranks is 32-aligned
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_512, 2, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_512, 3, false, true) ==
                TensorShardKind::Replicated);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_512, 4, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_768, 2, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_768, 3, false, true) ==
                TensorShardKind::RowSplit);
    ASSERT_TRUE(classify_tp_weight_tensor("blk.0.ffn_down.weight", GGML_TYPE_Q6_K, ne_768, 4, false, true) ==
                TensorShardKind::RowSplit);

    // 2. GQA global head mapping validation across TP=2/3/4
    {
        // 6 Q / 3 KV: valid on TP=3 (2 Q / 1 KV per rank), invalid on TP=2 and TP=4
        auto g63_tp2 = validate_tp_gqa_sharding(6u, 3u, 2u);
        ASSERT_TRUE(!g63_tp2.valid);
        auto g63_tp3 = validate_tp_gqa_sharding(6u, 3u, 3u);
        ASSERT_TRUE(g63_tp3.valid);
        ASSERT_EQ(g63_tp3.kv_group_rep, 1u);
        auto g63_tp4 = validate_tp_gqa_sharding(6u, 3u, 4u);
        ASSERT_TRUE(!g63_tp4.valid);

        // 8 Q / 2 KV: valid on TP=2 (kv split) and TP=4 (2x KV replication), invalid on TP=3
        auto g82_tp2 = validate_tp_gqa_sharding(8u, 2u, 2u);
        ASSERT_TRUE(g82_tp2.valid);
        ASSERT_EQ(g82_tp2.kv_group_rep, 1u);
        auto g82_tp3 = validate_tp_gqa_sharding(8u, 2u, 3u);
        ASSERT_TRUE(!g82_tp3.valid);
        auto g82_tp4 = validate_tp_gqa_sharding(8u, 2u, 4u);
        ASSERT_TRUE(g82_tp4.valid);
        ASSERT_EQ(g82_tp4.kv_group_rep, 2u);

        // MQA (8 Q / 1 KV): valid on TP=2 and TP=4 with full KV replication
        auto mqa_tp2 = validate_tp_gqa_sharding(8u, 1u, 2u);
        ASSERT_TRUE(mqa_tp2.valid);
        ASSERT_EQ(mqa_tp2.kv_group_rep, 2u);
        auto mqa_tp4 = validate_tp_gqa_sharding(8u, 1u, 4u);
        ASSERT_TRUE(mqa_tp4.valid);
        ASSERT_EQ(mqa_tp4.kv_group_rep, 4u);
    }

    // 3. Strict PP layer split validation rejects malformed/mismatched explicit splits
    {
        auto ok = cv84x6::parse_pp_layer_split_strict("1,3", 4u, 2u);
        ASSERT_EQ(ok.size(), 2u);
        ASSERT_EQ(ok[0], 1u);
        ASSERT_EQ(ok[1], 3u);

        for (const char* bad : {"1,2", "1,1,2", "0,4", "abc,2", "1,-1", "2,"}) {
            bool threw = false;
            try {
                (void)cv84x6::parse_pp_layer_split_strict(bad, 4u, 2u);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            ASSERT_TRUE(threw);
        }

        // compute_weighted_layer_split rejects invalid explicit CV84X6_PP_SPLIT without silent fallback
        std::vector<cv84x6::DeviceMode> modes = {cv84x6::DeviceMode::PcieEp, cv84x6::DeviceMode::PcieEp};
        ::setenv("CV84X6_PP_SPLIT", "1,3", 1);
        auto sp = cv84x6::compute_weighted_layer_split(4u, modes);
        ASSERT_EQ(sp.size(), 2u);
        ASSERT_EQ(sp[0], 1u);
        ASSERT_EQ(sp[1], 3u);

        ::setenv("CV84X6_PP_SPLIT", "1,2", 1);
        bool threw = false;
        try {
            (void)cv84x6::compute_weighted_layer_split(4u, modes);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ::unsetenv("CV84X6_PP_SPLIT");
        ASSERT_TRUE(threw);
    }
}

int main() { return test_fw::run_all("multi-chip sharding"); }
