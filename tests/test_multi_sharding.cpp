#include "backend/multi/sharding.hpp"
#include "test_framework.hpp"

#include <cstring>
#include <vector>

using namespace cv84x6::backend;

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

int main() { return test_fw::run_all("multi-chip sharding"); }
